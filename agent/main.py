"""SafeVision Core Shield — CLI entry point & Qt bootstrap.

Delegates real-time 2-4 FPS capture, local ONNX analysis, eco-sleep, calming
modal interruption, and Parent PIN bypass to ``shield.worker.ShieldWorker``.
"""

from __future__ import annotations

import argparse
import getpass
import os
import signal
import sys
import time
from collections.abc import Callable

import mss
import numpy as np
from core.base import AnalysisResult
from core.classifier import AgeProfile
from core.registry import create_analyzer, list_models
from numpy.typing import NDArray
from shield.overlay import LocalizedBlurOverlay
from shield.pin_auth import (
    ParentPinManager,
    hash_pin,
    save_pin_hash_to_env,
    validate_pin_format,
)
from shield.power_monitor import (
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    EcoSleepController,
    PowerMode,
    PowerState,
    get_power_state,
)
from shield.session_state import (
    DEFAULT_BURST_LOCK_THRESHOLD,
    DEFAULT_GRACE_DURATION_SECONDS,
    DEFAULT_GRACE_WINDOW_SECONDS,
    DEFAULT_PARENT_BYPASS_SECONDS,
    AlertAction,
)
from shield.window_tracker import DEFAULT_DIFF_THRESHOLD, has_frame_changed
from shield.worker import (
    DEFAULT_MAX_INFERENCES_PER_TICK,
    FPS,
    MAX_CAPTURE_WIDTH,
    AlertHysteresis,
    ShieldWorker,
    ShieldWorkerConfig,
    capture_resized_rgb,
    format_log_line,
    format_session_summary,
    log_eco_transition,
)

INTERVAL: float = 1.0 / FPS

__all__ = [
    "AlertHysteresis",
    "FPS",
    "INTERVAL",
    "MAX_CAPTURE_WIDTH",
    "capture_resized_rgb",
    "main",
    "run_shield",
    "run_shield_with_blur",
]


def run_shield(
    model_name: str = "siglip2",
    profile: AgeProfile | str = AgeProfile.CHILD_7_10,
    fps: int = FPS,
    max_iterations: int | None = None,
    debug: bool = False,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT_SECONDS,
    power_state_provider: Callable[[], PowerState] = get_power_state,
) -> list[AnalysisResult]:
    """Run headless console monitoring loop at 2-4 FPS with US 1.4 eco-sleep."""
    if not 2 <= fps <= 4:
        raise ValueError(f"fps must stay within eco-design bounds [2, 4], got {fps}")

    eco = EcoSleepController(
        base_interval=1.0 / fps,
        idle_timeout=idle_timeout,
        state_provider=power_state_provider,
    )
    print(f"Initialisation de SafeVision Core Shield (modèle={model_name})...")
    analyzer = create_analyzer(model_name=model_name, profile=profile)
    providers = ", ".join(analyzer.active_providers)
    profile_value = profile.value if isinstance(profile, AgeProfile) else str(profile)
    print(
        f"Bouclier actif (modèle={analyzer.model_name}, {providers}, {fps} FPS, "
        f"profil={profile_value}, éco-veille={int(idle_timeout)}s). "
        "Appuie sur Ctrl+C pour arrêter.\n"
    )

    results: list[AnalysisResult] = []
    last_frame_rgb: NDArray[np.uint8] | None = None
    iteration = 0

    with mss.MSS() as sct:
        monitor = sct.monitors[1]
        try:
            while max_iterations is None or iteration < max_iterations:
                loop_start = time.perf_counter()
                decision = eco.evaluate()
                log_eco_transition(decision, fps=fps)
                if decision.mode == PowerMode.SUSPENDED:
                    last_frame_rgb = None
                    iteration += 1
                    if max_iterations is not None and iteration >= max_iterations:
                        break
                    time.sleep(decision.wait_seconds)
                    continue

                frame_rgb = capture_resized_rgb(sct, monitor)
                frame_changed = has_frame_changed(last_frame_rgb, frame_rgb)
                eco.observe_frame_change(frame_changed)
                if frame_changed:
                    result = analyzer.analyze_frame(frame_rgb)
                    results.append(result)
                    last_frame_rgb = frame_rgb
                    print(format_log_line(result, debug=debug))
                elif debug and decision.mode == PowerMode.ACTIVE:
                    print(f"[PAUSE:{analyzer.model_name}] Écran inchangé (0 ms IA)", flush=True)

                iteration += 1
                if max_iterations is not None and iteration >= max_iterations:
                    break
                time.sleep(max(0.0, decision.wait_seconds - (time.perf_counter() - loop_start)))
        except KeyboardInterrupt:
            print("\nArrêt de SafeVision.")

    return results


def _describe_mode(use_multi_window: bool, box_only: bool, use_calming_modal: bool) -> str:
    scope = "multi-fenêtres" if use_multi_window else "plein écran"
    if box_only:
        return f"cadre {scope}"
    return f"bouclier {scope} + modale d'apaisement" if use_calming_modal else f"floutage {scope} passif"


def run_shield_with_blur(
    model_name: str = "siglip2",
    profile: AgeProfile | str = AgeProfile.CHILD_7_10,
    fps: int = FPS,
    debug: bool = False,
    box_only: bool = False,
    zones: bool = False,
    fullscreen_scan: bool = False,
    diff_threshold: float = DEFAULT_DIFF_THRESHOLD,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT_SECONDS,
    max_inferences_per_tick: int = DEFAULT_MAX_INFERENCES_PER_TICK,
    calming_modal: bool = True,
    grace_seconds: float = DEFAULT_GRACE_DURATION_SECONDS,
    grace_window_seconds: float = DEFAULT_GRACE_WINDOW_SECONDS,
    burst_lock_threshold: int = DEFAULT_BURST_LOCK_THRESHOLD,
    bypass_minutes: float = DEFAULT_PARENT_BYPASS_SECONDS / 60.0,
) -> None:
    """Launch the PySide6 UI on the main thread and ``ShieldWorker`` on a dedicated QThread."""
    if not 2 <= fps <= 4:
        raise ValueError(f"fps must stay within eco-design bounds [2, 4], got {fps}")
    if max_inferences_per_tick < 1:
        raise ValueError(f"max_inferences_per_tick must be >= 1, got {max_inferences_per_tick}")
    if grace_seconds <= 0 or bypass_minutes <= 0:
        raise ValueError("grace_seconds and bypass_minutes must be > 0")

    from PySide6.QtCore import Qt, QThread, QTimer
    from PySide6.QtWidgets import QApplication
    from ui.calming_modal import CalmingInterruptionUI

    use_multi_window = not (fullscreen_scan or zones)
    use_calming_modal = calming_modal and not box_only
    mode_label = _describe_mode(use_multi_window, box_only, use_calming_modal)

    app = QApplication.instance() or QApplication(sys.argv)
    overlay = LocalizedBlurOverlay(show_labels=True, box_only=box_only)
    pin_manager = ParentPinManager() if use_calming_modal else None
    interruption_ui = CalmingInterruptionUI(pin_manager=pin_manager) if use_calming_modal else None
    if pin_manager is not None and not pin_manager.is_configured:
        print(
            "[INFO] Aucun Code PIN parent configuré dans agent/.env "
            "(lance 'python main.py --set-pin' pour activer le déblocage 15 min)."
        )

    print(f"Initialisation de SafeVision Core Shield (modèle={model_name}, {mode_label})...")
    analyzer = create_analyzer(
        model_name=model_name,
        profile=profile,
        localize=zones,
        multi_view=not use_multi_window,
    )
    providers = ", ".join(analyzer.active_providers)
    profile_value = profile.value if isinstance(profile, AgeProfile) else str(profile)
    print(
        f"Bouclier actif (modèle={analyzer.model_name}, {providers}, {fps} FPS, "
        f"profil={profile_value}, mode={mode_label}, max_ia={max_inferences_per_tick}/tick, "
        f"éco-veille={int(idle_timeout)}s). Appuie sur Ctrl+C pour arrêter.\n"
    )

    overlay.widget.show()
    excluded = overlay.ensure_capture_exclusion()
    overlay.widget.hide()

    worker_thread = QThread()
    worker = ShieldWorker(
        analyzer=analyzer,
        config=ShieldWorkerConfig(
            fps=fps,
            debug=debug,
            use_multi_window=use_multi_window,
            use_calming_modal=use_calming_modal,
            capture_excluded=excluded,
            diff_threshold=diff_threshold,
            idle_timeout=idle_timeout,
            max_inferences_per_tick=max_inferences_per_tick,
            grace_seconds=grace_seconds,
            grace_window_seconds=grace_window_seconds,
            burst_lock_threshold=burst_lock_threshold,
            bypass_minutes=bypass_minutes,
            own_pid=os.getpid(),
        ),
    )
    worker.moveToThread(worker_thread)

    queued = Qt.ConnectionType.QueuedConnection
    direct = Qt.ConnectionType.DirectConnection
    worker.patches_ready.connect(overlay.widget.apply_patches, queued)
    worker.window_blurs_ready.connect(overlay.widget.apply_window_blurs, queued)
    worker.request_hide.connect(overlay.widget.hide_for_capture, queued)
    worker.request_restore.connect(overlay.widget.restore_after_capture, queued)

    if interruption_ui is not None:
        worker.alert_modal_ready.connect(interruption_ui.show_alert, queued)
        worker.grace_started.connect(interruption_ui.show_grace_countdown, queued)
        worker.grace_tick.connect(interruption_ui.update_grace_countdown, queued)
        worker.bypass_started.connect(interruption_ui.show_bypass_badge, queued)
        worker.bypass_tick.connect(interruption_ui.update_bypass_badge, queued)
        worker.bypass_ended.connect(interruption_ui.hide_bypass_badge, queued)
        worker.interruption_cleared.connect(interruption_ui.hide_all, queued)
        # DirectConnection: worker_thread runs a blocking loop (not a Qt event loop),
        # so UI->Worker callbacks must execute immediately on the emitting main thread.
        interruption_ui.quit_requested.connect(
            lambda: worker.submit_user_choice(AlertAction.QUIT_APP), direct
        )
        interruption_ui.grace_requested.connect(
            lambda: worker.submit_user_choice(AlertAction.GRACE_5S), direct
        )
        interruption_ui.pin_verified.connect(
            lambda mode: worker.submit_user_choice(AlertAction.PARENT_PIN, pin_mode=mode), direct
        )
        interruption_ui.pin_bruteforce_detected.connect(
            lambda: worker.on_pin_bruteforce(), direct
        )
        interruption_ui.bypass_reactivate_requested.connect(
            lambda: worker.cancel_parent_bypass(), direct
        )

    worker_thread.started.connect(worker.run)

    def _handle_sigint(*_args: object) -> None:
        print("\nArrêt de SafeVision.")
        worker.stop()
        worker.cleanup_audio()
        overlay.clear()
        if interruption_ui is not None:
            interruption_ui.shutdown()
        app.quit()

    signal.signal(signal.SIGINT, _handle_sigint)
    sigint_timer = QTimer()
    sigint_timer.start(200)
    sigint_timer.timeout.connect(lambda: None)

    worker_thread.start()
    try:
        app.exec()
    finally:
        worker.stop()
        worker_thread.quit()
        worker_thread.wait(2000)
        worker.cleanup_audio()
        overlay.clear()
        if interruption_ui is not None:
            interruption_ui.shutdown()
        if use_calming_modal:
            print(format_session_summary(worker.controller.metrics), flush=True)


def _configure_parent_pin_cli() -> None:
    """Interactive CLI helper storing only a salted scrypt hash in local agent/.env."""
    print("Configuration du Code PIN Parent SafeVision (4 à 6 chiffres).")
    first = getpass.getpass("Nouveau Code PIN : ").strip()
    if not validate_pin_format(first):
        print("Erreur : le code PIN doit contenir entre 4 et 6 chiffres uniquement.")
        sys.exit(1)
    if first != getpass.getpass("Confirme le Code PIN : ").strip():
        print("Erreur : les deux saisies ne correspondent pas.")
        sys.exit(1)
    path = save_pin_hash_to_env(hash_pin(first))
    print(f"Code PIN hashé (scrypt) enregistré localement dans {path} (ignoré par Git).")


def main() -> None:
    """CLI entry point for SafeVision Core Shield."""
    available_models = list_models()
    parser = argparse.ArgumentParser(
        description="SafeVision Core Shield — détection locale ONNX, modale d'apaisement & Code PIN"
    )
    parser.add_argument(
        "--set-pin", action="store_true",
        help="Configurer le Code PIN parent localement dans agent/.env (hash scrypt, 0 clair)",
    )
    parser.add_argument(
        "--model", type=str, choices=available_models,
        default="siglip2" if "siglip2" in available_models else available_models[0],
        help=f"Modèle IA local à utiliser ({', '.join(available_models)} ; défaut: siglip2)",
    )
    parser.add_argument(
        "--profile", type=str, choices=[p.value for p in AgeProfile],
        default=AgeProfile.CHILD_7_10.value,
        help="Profil d'âge / sensibilité (défaut: child_7_10)",
    )
    parser.add_argument("--blur", action="store_true", help="Activer la protection visuelle + modale d'apaisement")
    parser.add_argument("--passive-blur", action="store_true", help="Mode diagnostic EPIC 1 sans modale ni mute")
    parser.add_argument("--box-only", action="store_true", help="Afficher uniquement un cadre coloré (diagnostic)")
    parser.add_argument("--fullscreen-scan", action="store_true", help="Analyser l'écran principal entier")
    parser.add_argument("--zones", action="store_true", help="Activer le Quadtree multi-zones (diagnostic)")
    parser.add_argument("--diff-threshold", type=float, default=DEFAULT_DIFF_THRESHOLD, help="Seuil frame-diff (0-255)")
    parser.add_argument("--max-analyses", type=int, default=DEFAULT_MAX_INFERENCES_PER_TICK, help="Max fenêtres/tick")
    parser.add_argument("--idle-timeout", type=float, default=DEFAULT_IDLE_TIMEOUT_SECONDS, help="Secondes avant éco-inactivité")
    parser.add_argument("--grace-seconds", type=float, default=DEFAULT_GRACE_DURATION_SECONDS, help="Durée délai de grâce (s)")
    parser.add_argument("--grace-window", type=float, default=DEFAULT_GRACE_WINDOW_SECONDS, help="Fenêtre anti-spam (s)")
    parser.add_argument("--burst-limit", type=int, default=DEFAULT_BURST_LOCK_THRESHOLD, help="Alertes avant lock PIN parent")
    parser.add_argument("--bypass-minutes", type=float, default=DEFAULT_PARENT_BYPASS_SECONDS / 60.0, help="Durée pause PIN (min)")
    parser.add_argument("--debug", action="store_true", help="Afficher les scores par catégorie (métadonnées texte uniquement)")
    args = parser.parse_args()

    if args.set_pin:
        _configure_parent_pin_cli()
        return

    if args.blur or args.passive_blur or args.box_only:
        run_shield_with_blur(
            model_name=args.model,
            profile=args.profile,
            debug=args.debug,
            box_only=args.box_only and not (args.blur or args.passive_blur),
            zones=args.zones,
            fullscreen_scan=args.fullscreen_scan,
            diff_threshold=args.diff_threshold,
            idle_timeout=args.idle_timeout,
            max_inferences_per_tick=args.max_analyses,
            calming_modal=not args.passive_blur,
            grace_seconds=args.grace_seconds,
            grace_window_seconds=args.grace_window,
            burst_lock_threshold=args.burst_limit,
            bypass_minutes=args.bypass_minutes,
        )
    else:
        run_shield(
            model_name=args.model,
            profile=args.profile,
            debug=args.debug,
            idle_timeout=args.idle_timeout,
        )


if __name__ == "__main__":
    main()

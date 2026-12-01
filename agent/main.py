"""SafeVision Core Shield — pluggable local ONNX capture, active-window blur & eco-sleep."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable
from typing import Any

import mss
import numpy as np
from core.base import AnalysisResult
from core.classifier import AgeProfile
from core.registry import create_analyzer, list_models
from numpy.typing import NDArray
from PIL import Image
from shield.overlay import (
    BlurPatch,
    LocalizedBlurOverlay,
    build_blurred_region_patch,
    build_window_blur_payload,
)
from shield.power_monitor import (
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    EcoDecision,
    EcoSleepController,
    PowerMode,
    PowerState,
    get_power_state,
)
from shield.window_tracker import (
    DEFAULT_DIFF_THRESHOLD,
    ActiveWindow,
    capture_window_rgb,
    get_active_window,
    has_frame_changed,
)

FPS: int = 2
INTERVAL: float = 1.0 / FPS
MAX_CAPTURE_WIDTH: int = 960


class AlertHysteresis:
    """Confirm alerts before blurring and debounce release to eliminate flicker (ADR-010/012)."""

    def __init__(
        self,
        confirm_frames: int = 2,
        clear_frames: int = 2,
        instant_score: float = 0.90,
    ) -> None:
        self.confirm_frames = confirm_frames
        self.clear_frames = clear_frames
        self.instant_score = instant_score
        self.active: bool = False
        self._unsafe_streak: int = 0
        self._safe_streak: int = 0

    @property
    def is_pending(self) -> bool:
        """True when a moderate unsafe frame was seen and awaits confirmation on the next tick."""
        return not self.active and self._unsafe_streak > 0

    def reset(self) -> None:
        """Reset alert state cleanly on window switch or OS sleep suspension."""
        self.active = False
        self._unsafe_streak = 0
        self._safe_streak = 0

    def update(self, result: AnalysisResult) -> bool:
        """Return True when the alert state should be active on screen."""
        if result["is_unsafe"]:
            self._safe_streak = 0
            self._unsafe_streak += 1
            top_score = float(result["alerts"][0]["score"]) if result["alerts"] else 0.0
            if self._unsafe_streak >= self.confirm_frames or top_score >= self.instant_score:
                self.active = True
        else:
            self._unsafe_streak = 0
            if self.active:
                self._safe_streak += 1
                if self._safe_streak >= self.clear_frames:
                    self.active = False
                    self._safe_streak = 0
        return self.active


def capture_resized_rgb(
    sct: Any,
    monitor: dict[str, int],
    max_width: int = MAX_CAPTURE_WIDTH,
) -> NDArray[np.uint8]:
    """Capture a screen monitor in RAM and downscale proportionally to RGB."""
    sct_img = sct.grab(monitor)
    img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")

    width, height = img.size
    if width > max_width:
        target_height = max(1, round(height * (max_width / width)))
        img = img.resize((max_width, target_height), Image.Resampling.BILINEAR)

    return np.ascontiguousarray(np.array(img, dtype=np.uint8))


def _format_log_line(
    result: AnalysisResult,
    debug: bool,
    app_name: str = "",
) -> str:
    """Format console status strictly with anonymized metadata (no visual data)."""
    source = f"{result['model_name']} | {app_name}" if app_name else result["model_name"]
    if result["is_unsafe"]:
        if app_name:
            return (
                f"[ALERTE:{source}] Catégorie '{result['category']}' "
                f"({result['inference_ms']} ms) -> {result['alerts']}"
            )
        region_count = len(result["regions"])
        return (
            f"[ALERTE:{source}] Catégorie '{result['category']}' "
            f"({result['inference_ms']} ms, {region_count} zone(s)) -> {result['alerts']}"
        )
    target = "Fenêtre saine" if app_name else "Écran sain"
    if debug:
        return f"[OK:{source}] {target} ({result['inference_ms']} ms) | scores={result['scores']}"
    return f"[OK:{source}] {target} ({result['inference_ms']} ms)"


def _log_eco_transition(decision: EcoDecision, fps: int) -> None:
    """Emit a single clear French status line whenever the power mode changes."""
    if not decision.transitioned:
        return
    if decision.mode == PowerMode.SUSPENDED:
        print(
            f"[ECO-VEILLE] Capture et IA en pause (0 % CPU) — {decision.reason}",
            flush=True,
        )
    elif decision.mode == PowerMode.ECO_IDLE:
        print(
            f"[ECO-VEILLE] Cadence réduite ({1.0 / decision.wait_seconds:.1f} FPS, 0 ms IA) "
            f"— {decision.reason}",
            flush=True,
        )
    else:
        print(
            f"[REPRISE] Écran actif — reprise de la surveillance ({fps} FPS)",
            flush=True,
        )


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

    interval = 1.0 / fps
    eco = EcoSleepController(
        base_interval=interval,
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
        monitor = sct.monitors[1]  # Primary display

        try:
            while max_iterations is None or iteration < max_iterations:
                loop_start = time.perf_counter()

                decision = eco.evaluate()
                _log_eco_transition(decision, fps=fps)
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
                    print(_format_log_line(result, debug=debug))
                elif debug and decision.mode == PowerMode.ACTIVE:
                    print(
                        f"[PAUSE:{analyzer.model_name}] Écran inchangé (0 ms IA)",
                        flush=True,
                    )

                iteration += 1
                if max_iterations is not None and iteration >= max_iterations:
                    break

                elapsed = time.perf_counter() - loop_start
                time.sleep(max(0.0, decision.wait_seconds - elapsed))

        except KeyboardInterrupt:
            print("\nArrêt de SafeVision.")

    return results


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
) -> None:
    """Run the 2-4 FPS analyzer in a worker thread with PySide6 blur and US 1.4 eco-sleep.

    Suspends both capture and ONNX completely (0% CPU) when the OS signals display
    sleep, screen lock, or an inactive user session, and slows polling when idle on
    a visually static screen.
    """
    if not 2 <= fps <= 4:
        raise ValueError(f"fps must stay within eco-design bounds [2, 4], got {fps}")

    from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
    from PySide6.QtWidgets import QApplication

    use_active_window = not (fullscreen_scan or zones)

    app = QApplication.instance() or QApplication(sys.argv)
    overlay = LocalizedBlurOverlay(show_labels=True, box_only=box_only)
    if use_active_window:
        mode_label = "cadre fenêtre active" if box_only else "floutage fenêtre active"
    else:
        mode_label = "cadre plein écran" if box_only else "floutage plein écran"

    print(f"Initialisation de SafeVision Core Shield (modèle={model_name}, {mode_label})...")
    analyzer = create_analyzer(
        model_name=model_name,
        profile=profile,
        localize=zones,
        multi_view=not use_active_window,
    )
    providers = ", ".join(analyzer.active_providers)
    profile_value = profile.value if isinstance(profile, AgeProfile) else str(profile)
    print(
        f"Bouclier actif (modèle={analyzer.model_name}, {providers}, {fps} FPS, "
        f"profil={profile_value}, mode={mode_label}, éco-veille={int(idle_timeout)}s). "
        "Appuie sur Ctrl+C pour arrêter.\n"
    )

    # Probe capture exclusion support once before starting the capture loop.
    overlay.widget.show()
    excluded = overlay.ensure_capture_exclusion()
    overlay.widget.hide()

    own_pid = os.getpid()

    class _ShieldWorker(QObject):
        patches_ready = Signal(object)
        window_blur_ready = Signal(object)
        window_geometry_ready = Signal(object)
        request_hide = Signal(object)
        request_restore = Signal()

        def __init__(self) -> None:
            super().__init__()
            self._stop_event = threading.Event()
            self._sync_event = threading.Event()

        def stop(self) -> None:
            self._stop_event.set()
            self._sync_event.set()

        def ack_ui(self) -> None:
            self._sync_event.set()

        def _capture_with_exclusion(self, grab_fn: Any) -> Any:
            if not excluded:
                self._sync_event.clear()
                self.request_hide.emit(self.ack_ui)
                self._sync_event.wait(timeout=0.1)
            frame = grab_fn()
            if not excluded:
                self.request_restore.emit()
            return frame

        def _run_active_window_loop(self, sct: Any, interval: float) -> None:
            eco = EcoSleepController(base_interval=interval, idle_timeout=idle_timeout)
            hysteresis = AlertHysteresis(
                confirm_frames=2,
                clear_frames=1,
                instant_score=0.80,
            )
            last_identity: tuple[int, int, str] | None = None
            last_geometry: tuple[int, int, int, int] | None = None
            last_analyzed_rgb: NDArray[np.uint8] | None = None
            was_idle: bool = False

            while not self._stop_event.is_set():
                loop_start = time.perf_counter()

                decision = eco.evaluate()
                _log_eco_transition(decision, fps=fps)
                if decision.mode == PowerMode.SUSPENDED:
                    if last_identity is not None or hysteresis.active:
                        hysteresis.reset()
                        last_identity = None
                        last_geometry = None
                        last_analyzed_rgb = None
                        was_idle = False
                        self.window_blur_ready.emit(None)
                    self._stop_event.wait(decision.wait_seconds)
                    continue

                win: ActiveWindow | None = get_active_window(exclude_pid=own_pid)
                if win is None:
                    eco.observe_frame_change(False)
                    if last_identity is not None or hysteresis.active:
                        hysteresis.reset()
                        last_identity = None
                        last_geometry = None
                        last_analyzed_rgb = None
                        self.window_blur_ready.emit(None)
                        if debug:
                            print(
                                f"[PAUSE:{analyzer.model_name}] Aucune fenêtre active — analyse suspendue",
                                flush=True,
                            )
                    elapsed = time.perf_counter() - loop_start
                    self._stop_event.wait(max(0.0, decision.wait_seconds - elapsed))
                    continue

                frame_rgb = self._capture_with_exclusion(lambda: capture_window_rgb(sct, win))
                if frame_rgb is None:
                    elapsed = time.perf_counter() - loop_start
                    self._stop_event.wait(max(0.0, decision.wait_seconds - elapsed))
                    continue

                window_switched = win.identity != last_identity
                if window_switched:
                    hysteresis.reset()
                    last_analyzed_rgb = None
                    was_idle = False

                frame_changed = has_frame_changed(
                    last_analyzed_rgb,
                    frame_rgb,
                    threshold=diff_threshold,
                )
                eco.observe_frame_change(frame_changed or window_switched)
                need_inference = window_switched or hysteresis.is_pending or frame_changed

                if not need_inference:
                    # Window pixels did not change: keep current state at 0 ms ONNX cost.
                    if hysteresis.active and win.geometry != last_geometry:
                        self.window_geometry_ready.emit(win.geometry)
                    last_geometry = win.geometry
                    if debug and not was_idle:
                        state = "flou maintenu" if hysteresis.active else "fenêtre saine"
                        print(
                            f"[PAUSE:{analyzer.model_name} | {win.app_name}] "
                            f"Image inchangée ({state}, 0 ms IA)",
                            flush=True,
                        )
                        was_idle = True
                    elapsed = time.perf_counter() - loop_start
                    self._stop_event.wait(max(0.0, decision.wait_seconds - elapsed))
                    continue

                was_idle = False
                try:
                    result = analyzer.analyze_frame(frame_rgb)
                except Exception:
                    traceback.print_exc()
                    self._stop_event.wait(interval)
                    continue

                last_identity = win.identity
                last_geometry = win.geometry
                last_analyzed_rgb = frame_rgb

                should_blur = hysteresis.update(result)
                print(_format_log_line(result, debug=debug, app_name=win.app_name), flush=True)

                if should_blur:
                    top_score = float(result["alerts"][0]["score"]) if result["alerts"] else 0.0
                    payload = build_window_blur_payload(
                        frame_rgb=frame_rgb,
                        geometry=win.geometry,
                        category=result["category"],
                        score=top_score,
                        app_name=win.app_name,
                    )
                    self.window_blur_ready.emit(payload)
                else:
                    self.window_blur_ready.emit(None)

                elapsed = time.perf_counter() - loop_start
                self._stop_event.wait(max(0.0, decision.wait_seconds - elapsed))

        def _run_fullscreen_loop(self, sct: Any, interval: float) -> None:
            monitor = sct.monitors[1]
            eco = EcoSleepController(base_interval=interval, idle_timeout=idle_timeout)
            hysteresis = AlertHysteresis(confirm_frames=2, clear_frames=2, instant_score=0.90)
            last_patches: list[BlurPatch] = []
            last_frame_rgb: NDArray[np.uint8] | None = None

            while not self._stop_event.is_set():
                loop_start = time.perf_counter()

                decision = eco.evaluate()
                _log_eco_transition(decision, fps=fps)
                if decision.mode == PowerMode.SUSPENDED:
                    if last_patches or hysteresis.active:
                        hysteresis.reset()
                        last_patches = []
                        self.patches_ready.emit([])
                    last_frame_rgb = None
                    self._stop_event.wait(decision.wait_seconds)
                    continue

                frame_rgb = self._capture_with_exclusion(lambda: capture_resized_rgb(sct, monitor))
                frame_changed = has_frame_changed(
                    last_frame_rgb,
                    frame_rgb,
                    threshold=diff_threshold,
                )
                eco.observe_frame_change(frame_changed)

                if not frame_changed and not hysteresis.is_pending:
                    elapsed = time.perf_counter() - loop_start
                    self._stop_event.wait(max(0.0, decision.wait_seconds - elapsed))
                    continue

                try:
                    result = analyzer.analyze_frame(frame_rgb)
                except Exception:
                    traceback.print_exc()
                    self._stop_event.wait(interval)
                    continue

                last_frame_rgb = frame_rgb
                should_blur = hysteresis.update(result)
                print(_format_log_line(result, debug=debug), flush=True)

                if should_blur:
                    if result["is_unsafe"] and result["regions"]:
                        last_patches = [
                            build_blurred_region_patch(frame_rgb, region)
                            for region in result["regions"]
                        ]
                    self.patches_ready.emit(last_patches)
                else:
                    last_patches = []
                    self.patches_ready.emit([])

                elapsed = time.perf_counter() - loop_start
                self._stop_event.wait(max(0.0, decision.wait_seconds - elapsed))

        def run(self) -> None:
            interval = 1.0 / fps
            with mss.MSS() as sct:
                if use_active_window:
                    self._run_active_window_loop(sct, interval)
                else:
                    self._run_fullscreen_loop(sct, interval)

    worker_thread = QThread()
    worker = _ShieldWorker()
    worker.moveToThread(worker_thread)

    # QueuedConnection guarantees all QWidget/AppKit updates execute on the main GUI thread.
    worker.patches_ready.connect(
        overlay.widget.apply_patches,
        Qt.ConnectionType.QueuedConnection,
    )
    worker.window_blur_ready.connect(
        overlay.widget.apply_window_blur,
        Qt.ConnectionType.QueuedConnection,
    )
    worker.window_geometry_ready.connect(
        overlay.widget.reposition_window_blur,
        Qt.ConnectionType.QueuedConnection,
    )
    worker.request_hide.connect(
        overlay.widget.hide_for_capture,
        Qt.ConnectionType.QueuedConnection,
    )
    worker.request_restore.connect(
        overlay.widget.restore_after_capture,
        Qt.ConnectionType.QueuedConnection,
    )
    worker_thread.started.connect(worker.run)

    # Allow Ctrl+C (SIGINT) to terminate the Qt event loop cleanly on all OSes.
    def _handle_sigint(*_args: object) -> None:
        print("\nArrêt de SafeVision.")
        worker.stop()
        overlay.clear()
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
        overlay.clear()


def main() -> None:
    """CLI entry point for SafeVision Core Shield."""
    available_models = list_models()
    parser = argparse.ArgumentParser(
        description="SafeVision Core Shield — détection locale ONNX, floutage & éco-veille"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=available_models,
        default="siglip2" if "siglip2" in available_models else available_models[0],
        help=f"Modèle IA local à utiliser ({', '.join(available_models)} ; défaut: siglip2)",
    )
    parser.add_argument(
        "--profile",
        type=str,
        choices=[p.value for p in AgeProfile],
        default=AgeProfile.CHILD_7_10.value,
        help="Profil d'âge / sensibilité (défaut: child_7_10)",
    )
    parser.add_argument(
        "--blur",
        action="store_true",
        help="Activer le floutage PySide6 sur la fenêtre active tant que son image ne change pas",
    )
    parser.add_argument(
        "--box-only",
        action="store_true",
        help="Afficher uniquement un cadre coloré (sans flou) autour de la fenêtre / zone détectée",
    )
    parser.add_argument(
        "--fullscreen-scan",
        action="store_true",
        help="Analyser tout l'écran principal au lieu de suivre uniquement la fenêtre active",
    )
    parser.add_argument(
        "--zones",
        action="store_true",
        help="Activer le Quadtree détaillé multi-zones plein écran (diagnostic lent)",
    )
    parser.add_argument(
        "--diff-threshold",
        type=float,
        default=DEFAULT_DIFF_THRESHOLD,
        help=f"Seuil de changement visuel (0-255) pour relancer l'IA (défaut: {DEFAULT_DIFF_THRESHOLD})",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=DEFAULT_IDLE_TIMEOUT_SECONDS,
        help=(
            "Secondes d'inactivité clavier/souris avant cadence éco sur écran fixe "
            f"(0 = désactivé, défaut: {int(DEFAULT_IDLE_TIMEOUT_SECONDS)})"
        ),
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Afficher les scores par catégorie et l'état de pause IA (métadonnées texte uniquement)",
    )
    args = parser.parse_args()

    if args.blur or args.box_only:
        run_shield_with_blur(
            model_name=args.model,
            profile=args.profile,
            debug=args.debug,
            box_only=args.box_only and not args.blur,
            zones=args.zones,
            fullscreen_scan=args.fullscreen_scan,
            diff_threshold=args.diff_threshold,
            idle_timeout=args.idle_timeout,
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

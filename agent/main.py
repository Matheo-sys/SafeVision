"""SafeVision Core Shield — local ONNX multi-window shield, blur overlay & eco-sleep."""

from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mss
import numpy as np
from core.base import AnalysisResult
from core.classifier import AgeProfile
from core.registry import create_analyzer, list_models
from numpy.typing import NDArray
from PIL import Image
from shield.app_controller import close_offending_app
from shield.audio import SystemAudioController
from shield.overlay import (
    BlurPatch,
    LocalizedBlurOverlay,
    WindowBlurPayload,
    build_blurred_region_patch,
    build_fullscreen_blur_payloads,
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
from shield.session_state import (
    DEFAULT_BURST_LOCK_THRESHOLD,
    DEFAULT_GRACE_DURATION_SECONDS,
    DEFAULT_GRACE_WINDOW_SECONDS,
    AlertAction,
    AlertIncident,
    InterruptionController,
    SessionMetrics,
    ShieldState,
)
from shield.window_tracker import (
    DEFAULT_DIFF_THRESHOLD,
    ActiveWindow,
    capture_monitors_bgra,
    compute_occluding_rects,
    crop_window_from_monitors,
    get_active_window,
    has_frame_changed,
    list_visible_windows,
)

FPS: int = 2
INTERVAL: float = 1.0 / FPS
MAX_CAPTURE_WIDTH: int = 960
DEFAULT_MAX_INFERENCES_PER_TICK: int = 2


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


@dataclass
class _WindowShieldState:
    """Per-window inference cache and hysteresis state for zero-cost static holds."""

    hysteresis: AlertHysteresis
    last_analyzed_rgb: NDArray[np.uint8] | None = None
    last_blurred_rgb: NDArray[np.uint8] | None = None
    last_category: str = "safe"
    last_score: float = 0.0
    last_checked_tick: int = -1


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


def _format_session_summary(metrics: SessionMetrics) -> str:
    """Format strictly anonymized end-of-session metrics (zero visual data)."""
    summary = metrics.to_summary_dict()
    base = (
        f"[SESSION] Alertes={summary['alert_count']} | "
        f"Quitter={summary['quit_app_count']} | "
        f"Sorties autonomes (5s)={summary['grace_exits_count']} | "
        f"Fermetures auto (T+5s)={summary['grace_killed_count']} | "
        f"Alertes parent (rafale)={summary['parent_burst_alerts_sent']} | "
        f"Déblocages PIN={summary['parent_bypass_count']}"
    )
    if summary["needs_parent_dialogue"]:
        base += " | Conseil médiation : > 30 alertes sur la session (dialogue parent conseillé)"
    return base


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
) -> None:
    """Run the 2-4 FPS analyzer in a worker thread with blur overlay, US 2.1 modal & eco-sleep.

    By default, grabs each physical monitor ONCE per tick, slices every visible
    non-occluded window in RAM, skips static windows at 0 ms ONNX cost, and caps
    ONNX inference to ``max_inferences_per_tick`` (round-robin). On confirmed alert
    (unless ``calming_modal=False`` or ``box_only=True``), triggers ADR-010 calm
    interruption: full-screen blur across all monitors, temporary system audio mute,
    0 % CPU AI pause, and the Stitch-aligned calming modal (Quitter / 5 s / Code Parent).
    """
    if not 2 <= fps <= 4:
        raise ValueError(f"fps must stay within eco-design bounds [2, 4], got {fps}")
    if max_inferences_per_tick < 1:
        raise ValueError(
            f"max_inferences_per_tick must be >= 1, got {max_inferences_per_tick}"
        )
    if grace_seconds <= 0:
        raise ValueError(f"grace_seconds must be > 0, got {grace_seconds}")

    from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
    from PySide6.QtWidgets import QApplication
    from ui.calming_modal import AlertModalPayload, CalmingInterruptionUI

    use_multi_window = not (fullscreen_scan or zones)
    use_calming_modal = calming_modal and not box_only

    app = QApplication.instance() or QApplication(sys.argv)
    overlay = LocalizedBlurOverlay(show_labels=True, box_only=box_only)
    interruption_ui = CalmingInterruptionUI() if use_calming_modal else None

    if use_multi_window:
        if box_only:
            mode_label = "cadre multi-fenêtres"
        elif use_calming_modal:
            mode_label = "bouclier multi-fenêtres + modale d'apaisement"
        else:
            mode_label = "floutage multi-fenêtres passif"
    else:
        if box_only:
            mode_label = "cadre plein écran"
        elif use_calming_modal:
            mode_label = "floutage plein écran + modale d'apaisement"
        else:
            mode_label = "floutage plein écran passif"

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

    # Probe capture exclusion support once before starting the capture loop.
    overlay.widget.show()
    excluded = overlay.ensure_capture_exclusion()
    overlay.widget.hide()

    own_pid = os.getpid()

    class _ShieldWorker(QObject):
        patches_ready = Signal(object)
        window_blurs_ready = Signal(object)
        request_hide = Signal(object)
        request_restore = Signal()
        alert_modal_ready = Signal(object)
        grace_started = Signal(int)
        grace_tick = Signal(int)
        interruption_cleared = Signal()

        def __init__(self) -> None:
            super().__init__()
            self._stop_event = threading.Event()
            self._sync_event = threading.Event()
            self._choice_event = threading.Event()
            self._choice_lock = threading.Lock()
            self._pending_choice: AlertAction | None = None
            self.controller = InterruptionController(
                grace_duration_seconds=grace_seconds,
                grace_window_seconds=grace_window_seconds,
                burst_window_seconds=grace_window_seconds,
                burst_lock_threshold=burst_lock_threshold,
            )
            self._audio = SystemAudioController()

        def stop(self) -> None:
            self._stop_event.set()
            self._sync_event.set()
            self._choice_event.set()

        def cleanup_audio(self) -> None:
            self._audio.restore()

        def ack_ui(self) -> None:
            self._sync_event.set()

        def submit_user_choice(self, action: AlertAction) -> None:
            """Thread-safe slot helper called from the Qt main thread on modal button click."""
            with self._choice_lock:
                self._pending_choice = action
                self._choice_event.set()

        def on_parent_pin_clicked(self) -> None:
            print(
                "[CODE-PARENT] Accès Code PIN parent demandé (branchement complet prévu dans US 2.2).",
                flush=True,
            )

        def _capture_with_exclusion(self, grab_fn: Any) -> Any:
            if not excluded:
                self._sync_event.clear()
                self.request_hide.emit(self.ack_ui)
                self._sync_event.wait(timeout=0.1)
            frame = grab_fn()
            if not excluded:
                self.request_restore.emit()
            return frame

        def _recheck_multi_window_after_grace(
            self,
            sct: Any,
            incident: AlertIncident,
        ) -> bool:
            """Run one fresh silent check at T+5s to see if unsafe content is still visible."""
            visible_windows = list_visible_windows(exclude_pid=own_pid)
            if not visible_windows:
                return False
            monitors = self._capture_with_exclusion(lambda: capture_monitors_bgra(sct))
            if not monitors:
                return False

            # Prioritize the previously offending window/app first.
            ordered = sorted(
                visible_windows,
                key=lambda w: (
                    0
                    if (w.pid == incident.pid and w.window_id == incident.window_id)
                    else (1 if w.pid == incident.pid else 2)
                ),
            )
            checked = 0
            for win in ordered:
                if checked >= max(2, max_inferences_per_tick):
                    break
                crop_rgb = crop_window_from_monitors(win, monitors)
                if crop_rgb is None:
                    continue
                checked += 1
                try:
                    result = analyzer.analyze_frame(crop_rgb)
                except Exception:
                    traceback.print_exc()
                    continue
                print(
                    _format_log_line(result, debug=debug, app_name=win.app_name),
                    flush=True,
                )
                if result["is_unsafe"]:
                    return True
            return False

        def _handle_confirmed_alert(
            self,
            incident: AlertIncident,
            monitors: list[Any],
            recheck_fn: Callable[[], bool],
        ) -> None:
            """Execute ADR-010 ALERT_PAUSED (0 % CPU) -> Quit or 5s Grace flow."""
            if not self.controller.on_confirmed_alert(incident):
                return

            self.window_blurs_ready.emit([])
            self.patches_ready.emit([])
            muted = self._audio.mute_temporarily()
            escalation = self.controller.escalation_level
            if self.controller.state == ShieldState.PARENT_LOCKED:
                print(
                    f"[ALERTE-PARENT] Alerte #{self.controller.metrics.alert_count} "
                    f"({incident.category}, {incident.app_name}) — rafale atteinte : "
                    "événement anonymisé 'parent_burst_alert' émis (0 image), "
                    "écran verrouillé jusqu'au Code PIN parent (0 % CPU).",
                    flush=True,
                )
            else:
                warn_tag = " [PRÉ-ALERTE PARENT]" if escalation == "warning" else ""
                print(
                    f"[PAUSE-BIENVEILLANTE]{warn_tag} Alerte #{self.controller.metrics.alert_count} "
                    f"({incident.category}, {incident.app_name}) — floutage plein écran, "
                    f"{'son coupé' if muted else 'son inchangé'}, IA en pause (0 % CPU).",
                    flush=True,
                )

            with self._choice_lock:
                self._pending_choice = None
                self._choice_event.clear()

            self.alert_modal_ready.emit(
                AlertModalPayload(
                    category=incident.category,
                    app_name=incident.app_name,
                    grace_attempts_remaining=self.controller.grace_attempts_remaining,
                    max_grace_attempts=self.controller.max_grace_attempts,
                    grace_duration_seconds=max(1, int(round(grace_seconds))),
                    monitor_blurs=tuple(build_fullscreen_blur_payloads(monitors)),
                    grace_block_reason=self.controller.grace_block_reason,
                    escalation_level=escalation,
                )
            )

            while not self._stop_event.is_set():
                if not self._choice_event.wait(timeout=0.25):
                    continue
                with self._choice_lock:
                    choice = self._pending_choice
                    self._pending_choice = None
                    self._choice_event.clear()

                if choice == AlertAction.PARENT_PIN:
                    # Invoked by US 2.2 once a valid Parent PIN unlocks PARENT_LOCKED or starts bypass.
                    if self.controller.state == ShieldState.PARENT_LOCKED:
                        target = self.controller.unlock_parent_lock()
                        self.interruption_cleared.emit()
                        if target is not None:
                            close_offending_app(
                                target.pid, target.app_name, target.window_id, own_pid=own_pid
                            )
                        self._audio.restore()
                        self._stop_event.wait(0.4)
                        return
                    if self.controller.is_bypass_active():
                        self.interruption_cleared.emit()
                        self._audio.restore()
                        return

                if choice == AlertAction.QUIT_APP:
                    target = self.controller.choose_quit()
                    self.interruption_cleared.emit()
                    if target is not None:
                        res = close_offending_app(
                            target.pid, target.app_name, target.window_id, own_pid=own_pid
                        )
                        print(f"[QUITTER] {res.app_name} -> {res.method} (ok={res.success})", flush=True)
                    self._audio.restore()
                    self._stop_event.wait(0.4)
                    return

                if choice == AlertAction.GRACE_5S and self.controller.choose_grace_5s():
                    self._run_grace_window(recheck_fn)
                    return

            self.interruption_cleared.emit()
            self._audio.restore()

        def _run_grace_window(self, recheck_fn: Callable[[], bool]) -> None:
            total_sec = max(1, int(math.ceil(grace_seconds)))
            print(
                f"[GRACE-5S] Délai de grâce {total_sec} s "
                f"(essai {self.controller.grace_attempts_used}/{self.controller.max_grace_attempts}).",
                flush=True,
            )
            self.grace_started.emit(total_sec)
            last_shown = total_sec
            while not self._stop_event.is_set() and not self.controller.is_grace_expired():
                rem = self.controller.grace_seconds_remaining
                sec_display = max(1, int(math.ceil(rem)))
                if sec_display != last_shown:
                    last_shown = sec_display
                    self.grace_tick.emit(sec_display)
                self._stop_event.wait(min(0.25, max(0.05, rem)))

            self.interruption_cleared.emit()
            if self._stop_event.is_set():
                self._audio.restore()
                return

            outcome, target = self.controller.complete_grace_check(still_unsafe=recheck_fn())
            if outcome == "resolved":
                print("[AUTO-RÉGULATION] Écran redevenu sain après 5 s — reprise.", flush=True)
            elif outcome == "auto_close" and target is not None:
                res = close_offending_app(
                    target.pid, target.app_name, target.window_id, own_pid=own_pid
                )
                print(
                    f"[GRACE-5S] Alerte persistante à T+{total_sec}s -> "
                    f"fermeture auto {res.app_name} ({res.method}, ok={res.success}).",
                    flush=True,
                )
                self._stop_event.wait(0.4)
            self._audio.restore()

        def _run_multi_window_loop(self, sct: Any, interval: float) -> None:
            eco = EcoSleepController(base_interval=interval, idle_timeout=idle_timeout)
            window_states: dict[tuple[int, int, str], _WindowShieldState] = {}
            last_emitted_sig: tuple[object, ...] = ()
            was_all_idle: bool = False
            tick: int = 0

            while not self._stop_event.is_set():
                loop_start = time.perf_counter()
                tick += 1

                # Parent PIN 15-min bypass hook (US 2.2) — 0 % CPU passive wait.
                if self.controller.is_bypass_active():
                    if window_states or last_emitted_sig:
                        window_states.clear()
                        last_emitted_sig = ()
                        self.window_blurs_ready.emit([])
                    self._stop_event.wait(1.0)
                    continue

                decision = eco.evaluate()
                _log_eco_transition(decision, fps=fps)
                if decision.mode == PowerMode.SUSPENDED:
                    if window_states or last_emitted_sig:
                        window_states.clear()
                        last_emitted_sig = ()
                        was_all_idle = False
                        self.window_blurs_ready.emit([])
                    self._stop_event.wait(decision.wait_seconds)
                    continue

                visible_windows: list[ActiveWindow] = list_visible_windows(exclude_pid=own_pid)
                if not visible_windows:
                    eco.observe_frame_change(False)
                    if window_states or last_emitted_sig:
                        window_states.clear()
                        last_emitted_sig = ()
                        self.window_blurs_ready.emit([])
                    elapsed = time.perf_counter() - loop_start
                    self._stop_event.wait(max(0.0, decision.wait_seconds - elapsed))
                    continue

                # Drop closed, minimized, or completely occluded windows immediately.
                visible_keys = {w.identity for w in visible_windows}
                for stale_key in [k for k in window_states if k not in visible_keys]:
                    del window_states[stale_key]

                # Single OS grab per physical monitor, then zero-copy RAM slicing per window.
                monitors = self._capture_with_exclusion(lambda: capture_monitors_bgra(sct))
                if not monitors:
                    elapsed = time.perf_counter() - loop_start
                    self._stop_event.wait(max(0.0, decision.wait_seconds - elapsed))
                    continue

                candidates: list[
                    tuple[int, int, ActiveWindow, _WindowShieldState, NDArray[np.uint8]]
                ] = []
                for idx, win in enumerate(visible_windows):
                    state = window_states.get(win.identity)
                    if state is None:
                        state = _WindowShieldState(
                            hysteresis=AlertHysteresis(
                                confirm_frames=2,
                                clear_frames=1,
                                instant_score=0.80,
                            )
                        )
                        window_states[win.identity] = state

                    crop_rgb = crop_window_from_monitors(win, monitors)
                    if crop_rgb is None:
                        continue

                    changed = has_frame_changed(
                        state.last_analyzed_rgb,
                        crop_rgb,
                        threshold=diff_threshold,
                    )
                    if changed or state.hysteresis.is_pending:
                        candidates.append((state.last_checked_tick, idx, win, state, crop_rgb))

                eco.observe_frame_change(bool(candidates))

                triggered_incident: AlertIncident | None = None
                if candidates:
                    was_all_idle = False
                    # Round-robin fairness: brand-new (-1) & longest-unscanned windows go first.
                    candidates.sort(key=lambda item: (item[0], item[1]))
                    for _prev_tick, _idx, win, state, crop_rgb in candidates[
                        :max_inferences_per_tick
                    ]:
                        try:
                            result = analyzer.analyze_frame(crop_rgb)
                        except Exception:
                            traceback.print_exc()
                            continue

                        state.last_analyzed_rgb = crop_rgb
                        state.last_checked_tick = tick
                        should_blur = state.hysteresis.update(result)
                        print(
                            _format_log_line(result, debug=debug, app_name=win.app_name),
                            flush=True,
                        )

                        if should_blur:
                            top_score = (
                                float(result["alerts"][0]["score"]) if result["alerts"] else 0.0
                            )
                            if use_calming_modal:
                                triggered_incident = AlertIncident(
                                    category=result["category"],
                                    score=top_score,
                                    pid=win.pid,
                                    app_name=win.app_name,
                                    window_id=win.window_id,
                                )
                                break
                            built = build_window_blur_payload(
                                frame_rgb=crop_rgb,
                                geometry=win.geometry,
                                category=result["category"],
                                score=top_score,
                                app_name=win.app_name,
                                window_key=win.identity,
                            )
                            state.last_blurred_rgb = built.blurred_rgb
                            state.last_category = result["category"]
                            state.last_score = top_score
                        else:
                            state.last_blurred_rgb = None
                elif debug and not was_all_idle and decision.mode == PowerMode.ACTIVE:
                    blurred_count = sum(
                        1 for s in window_states.values() if s.hysteresis.active
                    )
                    print(
                        f"[PAUSE:{analyzer.model_name}] {len(visible_windows)} fenêtre(s) fixe(s) "
                        f"({blurred_count} floutée(s), 0 ms IA)",
                        flush=True,
                    )
                    was_all_idle = True

                if triggered_incident is not None and use_calming_modal:
                    incident_ref = triggered_incident
                    self._handle_confirmed_alert(
                        incident=incident_ref,
                        monitors=monitors,
                        recheck_fn=lambda: self._recheck_multi_window_after_grace(
                            sct, incident_ref
                        ),
                    )
                    window_states.clear()
                    last_emitted_sig = ()
                    was_all_idle = False
                    continue

                if use_calming_modal:
                    elapsed = time.perf_counter() - loop_start
                    self._stop_event.wait(max(0.0, decision.wait_seconds - elapsed))
                    continue

                # Passive EPIC 1 multi-window overlay mode (--passive-blur / --box-only).
                payloads: list[WindowBlurPayload] = []
                for idx, win in enumerate(visible_windows):
                    state = window_states.get(win.identity)
                    if state is None or not state.hysteresis.active or state.last_blurred_rgb is None:
                        continue
                    occluders = compute_occluding_rects(win, visible_windows[:idx])
                    payloads.append(
                        WindowBlurPayload(
                            x=win.x,
                            y=win.y,
                            width=win.width,
                            height=win.height,
                            blurred_rgb=state.last_blurred_rgb,
                            category=state.last_category,
                            score=state.last_score,
                            app_name=win.app_name,
                            window_key=win.identity,
                            occluding_rects=occluders,
                        )
                    )

                sig = tuple(
                    (
                        p.window_key,
                        p.x,
                        p.y,
                        p.width,
                        p.height,
                        p.occluding_rects,
                        p.category,
                        id(p.blurred_rgb),
                    )
                    for p in payloads
                )
                if sig != last_emitted_sig:
                    last_emitted_sig = sig
                    self.window_blurs_ready.emit(payloads)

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

                if self.controller.is_bypass_active():
                    if last_patches or hysteresis.active:
                        hysteresis.reset()
                        last_patches = []
                        self.patches_ready.emit([])
                    self._stop_event.wait(1.0)
                    continue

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

                if should_blur and use_calming_modal:
                    active_win = get_active_window(exclude_pid=own_pid)
                    top_score = float(result["alerts"][0]["score"]) if result["alerts"] else 0.0
                    incident = AlertIncident(
                        category=result["category"],
                        score=top_score,
                        pid=active_win.pid if active_win else 0,
                        app_name=active_win.app_name if active_win else "",
                        window_id=active_win.window_id if active_win else 0,
                    )
                    monitors = self._capture_with_exclusion(lambda: capture_monitors_bgra(sct))

                    def _recheck_fullscreen() -> bool:
                        fresh = self._capture_with_exclusion(
                            lambda: capture_resized_rgb(sct, monitor)
                        )
                        res_check = analyzer.analyze_frame(fresh)
                        print(_format_log_line(res_check, debug=debug), flush=True)
                        return bool(res_check["is_unsafe"])

                    self._handle_confirmed_alert(
                        incident=incident,
                        monitors=monitors,
                        recheck_fn=_recheck_fullscreen,
                    )
                    hysteresis.reset()
                    last_frame_rgb = None
                    last_patches = []
                    continue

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
                if use_multi_window:
                    self._run_multi_window_loop(sct, interval)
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
    worker.window_blurs_ready.connect(
        overlay.widget.apply_window_blurs,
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
    if interruption_ui is not None:
        worker.alert_modal_ready.connect(
            interruption_ui.show_alert,
            Qt.ConnectionType.QueuedConnection,
        )
        worker.grace_started.connect(
            interruption_ui.show_grace_countdown,
            Qt.ConnectionType.QueuedConnection,
        )
        worker.grace_tick.connect(
            interruption_ui.update_grace_countdown,
            Qt.ConnectionType.QueuedConnection,
        )
        worker.interruption_cleared.connect(
            interruption_ui.hide_all,
            Qt.ConnectionType.QueuedConnection,
        )
        interruption_ui.quit_requested.connect(
            lambda: worker.submit_user_choice(AlertAction.QUIT_APP)
        )
        interruption_ui.grace_requested.connect(
            lambda: worker.submit_user_choice(AlertAction.GRACE_5S)
        )
        interruption_ui.parent_pin_requested.connect(worker.on_parent_pin_clicked)

    worker_thread.started.connect(worker.run)

    # Allow Ctrl+C (SIGINT) to terminate the Qt event loop cleanly on all OSes.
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
            print(_format_session_summary(worker.controller.metrics), flush=True)


def main() -> None:
    """CLI entry point for SafeVision Core Shield."""
    available_models = list_models()
    parser = argparse.ArgumentParser(
        description="SafeVision Core Shield — détection locale ONNX, modale d'apaisement & éco-veille"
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
        help="Activer la protection visuelle PySide6 + modale d'apaisement (US 2.1)",
    )
    parser.add_argument(
        "--passive-blur",
        action="store_true",
        help="Mode diagnostic EPIC 1 : floutage click-through multi-fenêtres sans modale ni mute",
    )
    parser.add_argument(
        "--grace-seconds",
        type=float,
        default=DEFAULT_GRACE_DURATION_SECONDS,
        help=(
            "Durée en secondes du délai de grâce '5 s pour quitter' "
            f"(défaut: {int(DEFAULT_GRACE_DURATION_SECONDS)})"
        ),
    )
    parser.add_argument(
        "--grace-window",
        type=float,
        default=DEFAULT_GRACE_WINDOW_SECONDS,
        help=(
            "Fenêtre glissante anti-spam (secondes) limitant à 2 essais '5 s' "
            f"(défaut: {int(DEFAULT_GRACE_WINDOW_SECONDS)})"
        ),
    )
    parser.add_argument(
        "--burst-limit",
        type=int,
        default=DEFAULT_BURST_LOCK_THRESHOLD,
        help=(
            "Nombre d'alertes dans la fenêtre anti-spam avant envoi d'alerte parent "
            f"& verrouillage PIN (pré-alerte à N-1, défaut: {DEFAULT_BURST_LOCK_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--box-only",
        action="store_true",
        help="Afficher uniquement un cadre coloré (sans flou ni modale) autour des zones détectées",
    )
    parser.add_argument(
        "--fullscreen-scan",
        action="store_true",
        help="Analyser tout l'écran principal au lieu du découpage multi-fenêtres",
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
        "--max-analyses",
        type=int,
        default=DEFAULT_MAX_INFERENCES_PER_TICK,
        help=(
            "Nombre max de fenêtres en mouvement analysées par tick en round-robin "
            f"(défaut: {DEFAULT_MAX_INFERENCES_PER_TICK})"
        ),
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

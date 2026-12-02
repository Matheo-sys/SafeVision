"""Background QThread worker, hysteresis & monitoring loops for SafeVision Core Shield.

Separates real-time capture, local ONNX inference, eco-sleep, calming interruption,
and process-scoped Parent PIN bypass from the CLI entry point in ``agent/main.py``.
"""

from __future__ import annotations

import math
import os
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mss
import numpy as np
from core.base import AnalysisResult, BaseAnalyzer
from numpy.typing import NDArray
from PIL import Image
from PySide6.QtCore import QObject, Signal
from shield.app_controller import close_offending_app
from shield.audio import SystemAudioController
from shield.overlay import (
    BlurPatch,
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
)
from shield.session_state import (
    DEFAULT_BURST_LOCK_THRESHOLD,
    DEFAULT_GRACE_DURATION_SECONDS,
    DEFAULT_GRACE_WINDOW_SECONDS,
    DEFAULT_PARENT_BYPASS_SECONDS,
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
from ui.calming_modal import AlertModalPayload

FPS: int = 2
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
        self.active = False
        self._unsafe_streak = 0
        self._safe_streak = 0

    def update(self, result: AnalysisResult) -> bool:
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
class WindowShieldState:
    """Per-window inference cache and hysteresis state for zero-cost static holds."""

    hysteresis: AlertHysteresis
    last_analyzed_rgb: NDArray[np.uint8] | None = None
    last_blurred_rgb: NDArray[np.uint8] | None = None
    last_category: str = "safe"
    last_score: float = 0.0
    last_checked_tick: int = -1


@dataclass(frozen=True)
class ShieldWorkerConfig:
    """Immutable runtime parameters passed to ``ShieldWorker``."""

    fps: int = FPS
    debug: bool = False
    use_multi_window: bool = True
    use_calming_modal: bool = True
    capture_excluded: bool = True
    diff_threshold: float = DEFAULT_DIFF_THRESHOLD
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT_SECONDS
    max_inferences_per_tick: int = DEFAULT_MAX_INFERENCES_PER_TICK
    grace_seconds: float = DEFAULT_GRACE_DURATION_SECONDS
    grace_window_seconds: float = DEFAULT_GRACE_WINDOW_SECONDS
    burst_lock_threshold: int = DEFAULT_BURST_LOCK_THRESHOLD
    bypass_minutes: float = DEFAULT_PARENT_BYPASS_SECONDS / 60.0
    own_pid: int = 0

    @property
    def bypass_seconds(self) -> float:
        return self.bypass_minutes * 60.0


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


def format_log_line(result: AnalysisResult, debug: bool, app_name: str = "") -> str:
    """Format console status strictly with anonymized metadata (no visual data)."""
    source = f"{result['model_name']} | {app_name}" if app_name else result["model_name"]
    if result["is_unsafe"]:
        if app_name:
            return (
                f"[ALERTE:{source}] Catégorie '{result['category']}' "
                f"({result['inference_ms']} ms) -> {result['alerts']}"
            )
        return (
            f"[ALERTE:{source}] Catégorie '{result['category']}' "
            f"({result['inference_ms']} ms, {len(result['regions'])} zone(s)) -> {result['alerts']}"
        )
    target = "Fenêtre saine" if app_name else "Écran sain"
    if debug:
        return f"[OK:{source}] {target} ({result['inference_ms']} ms) | scores={result['scores']}"
    return f"[OK:{source}] {target} ({result['inference_ms']} ms)"


def log_eco_transition(decision: EcoDecision, fps: int) -> None:
    """Emit a single French status line whenever the power mode changes."""
    if not decision.transitioned:
        return
    if decision.mode == PowerMode.SUSPENDED:
        print(f"[ECO-VEILLE] Capture et IA en pause (0 % CPU) — {decision.reason}", flush=True)
    elif decision.mode == PowerMode.ECO_IDLE:
        print(
            f"[ECO-VEILLE] Cadence réduite ({1.0 / decision.wait_seconds:.1f} FPS, 0 ms IA) "
            f"— {decision.reason}",
            flush=True,
        )
    else:
        print(f"[REPRISE] Écran actif — reprise de la surveillance ({fps} FPS)", flush=True)


def format_session_summary(metrics: SessionMetrics) -> str:
    """Format strictly anonymized end-of-session metrics (zero visual data)."""
    s = metrics.to_summary_dict()
    base = (
        f"[SESSION] Alertes={s['alert_count']} | Quitter={s['quit_app_count']} | "
        f"Sorties autonomes (5s)={s['grace_exits_count']} | "
        f"Fermetures auto (T+5s)={s['grace_killed_count']} | "
        f"Alertes parent (rafale)={s['parent_burst_alerts_sent']} | "
        f"Déblocages PIN={s['parent_bypass_count']}"
    )
    if s["needs_parent_dialogue"]:
        base += " | Conseil médiation : > 30 alertes sur la session (dialogue parent conseillé)"
    return base


class ShieldWorker(QObject):
    """Real-time 2-4 FPS shield worker running on a dedicated QThread."""

    patches_ready = Signal(object)
    window_blurs_ready = Signal(object)
    request_hide = Signal(object)
    request_restore = Signal()
    alert_modal_ready = Signal(object)
    grace_started = Signal(int)
    grace_tick = Signal(int)
    bypass_started = Signal(int, str)
    bypass_tick = Signal(int, str)
    bypass_ended = Signal()
    interruption_cleared = Signal()

    def __init__(self, analyzer: BaseAnalyzer, config: ShieldWorkerConfig) -> None:
        super().__init__()
        self._analyzer = analyzer
        self._cfg = config
        self._own_pid = config.own_pid or os.getpid()

        self._stop_event = threading.Event()
        self._sync_event = threading.Event()
        self._choice_event = threading.Event()
        self._bypass_cancel_event = threading.Event()
        self._choice_lock = threading.Lock()
        self._pending_choice: AlertAction | None = None
        self._pending_pin_mode: str = ""

        self.controller = InterruptionController(
            grace_duration_seconds=config.grace_seconds,
            grace_window_seconds=config.grace_window_seconds,
            burst_window_seconds=config.grace_window_seconds,
            burst_lock_threshold=config.burst_lock_threshold,
        )
        self._audio = SystemAudioController()

    def stop(self) -> None:
        self._stop_event.set()
        self._sync_event.set()
        self._choice_event.set()
        self._bypass_cancel_event.set()

    def cleanup_audio(self) -> None:
        self._audio.restore()

    def ack_ui(self) -> None:
        self._sync_event.set()

    def submit_user_choice(self, action: AlertAction, pin_mode: str = "") -> None:
        """Thread-safe slot helper called from the Qt main thread on modal button click."""
        with self._choice_lock:
            self._pending_choice = action
            self._pending_pin_mode = pin_mode
            self._choice_event.set()

    def on_pin_bruteforce(self) -> None:
        with self._choice_lock:
            self.controller.record_pin_bruteforce()
        print(
            "[ALERTE-SECURITE] 3 codes PIN erronés : saisie bloquée 60 s — "
            "événement anonymisé 'pin_bruteforce_attempt' enregistré (alerte e-mail parent).",
            flush=True,
        )

    def cancel_parent_bypass(self) -> None:
        self._bypass_cancel_event.set()

    def _capture_with_exclusion(self, grab_fn: Callable[[], Any]) -> Any:
        if not self._cfg.capture_excluded:
            self._sync_event.clear()
            self.request_hide.emit(self.ack_ui)
            self._sync_event.wait(timeout=0.1)
        frame = grab_fn()
        if not self._cfg.capture_excluded:
            self.request_restore.emit()
        return frame

    def _wait_global_bypass(self) -> None:
        """Sleep at 0 % CPU during a global fallback pause until expiry or reactivation."""
        self._bypass_cancel_event.clear()
        last_shown = -1
        while not self._stop_event.is_set() and self.controller.is_bypass_active():
            if self._bypass_cancel_event.is_set():
                self.controller.cancel_parent_bypass()
                self.bypass_ended.emit()
                print("[CODE-PARENT] Bouclier réactivé par le parent — reprise.", flush=True)
                return
            rem_sec = max(0, int(math.ceil(self.controller.bypass_seconds_remaining)))
            if rem_sec != last_shown:
                last_shown = rem_sec
                self.bypass_tick.emit(rem_sec, "")
            self._bypass_cancel_event.wait(
                timeout=min(1.0, max(0.1, self.controller.bypass_seconds_remaining))
            )
        self.bypass_ended.emit()
        if not self._stop_event.is_set():
            print("[CODE-PARENT] Fin de la pause parent — reprise automatique.", flush=True)

    def _recheck_multi_window_after_grace(self, sct: Any, incident: AlertIncident) -> bool:
        """Run one fresh silent check at T+5s while respecting Z-order occlusion & bypasses."""
        visible_windows = list_visible_windows(exclude_pid=self._own_pid)
        if not visible_windows:
            return False
        monitors = self._capture_with_exclusion(lambda: capture_monitors_bgra(sct))
        if not monitors:
            return False

        front_map = {w.identity: visible_windows[:i] for i, w in enumerate(visible_windows)}
        ordered = sorted(
            visible_windows,
            key=lambda w: (
                0 if (w.pid == incident.pid and w.window_id == incident.window_id)
                else (1 if w.pid == incident.pid else 2)
            ),
        )
        checked = 0
        limit = max(2, self._cfg.max_inferences_per_tick)
        for win in ordered:
            if self.controller.is_process_bypassed(win.pid):
                continue
            if checked >= limit:
                break
            crop_rgb = crop_window_from_monitors(
                win, monitors, occluding_windows=front_map[win.identity]
            )
            if crop_rgb is None:
                continue
            checked += 1
            try:
                result = self._analyzer.analyze_frame(crop_rgb)
            except Exception:
                traceback.print_exc()
                continue
            print(format_log_line(result, debug=self._cfg.debug, app_name=win.app_name), flush=True)
            if result["is_unsafe"]:
                return True
        return False

    def _run_grace_window(self, recheck_fn: Callable[[], bool]) -> None:
        total_sec = max(1, int(math.ceil(self._cfg.grace_seconds)))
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
                target.pid, target.app_name, target.window_id, own_pid=self._own_pid
            )
            print(
                f"[GRACE-5S] Alerte persistante à T+{total_sec}s -> "
                f"fermeture auto {res.app_name} ({res.method}, ok={res.success}).",
                flush=True,
            )
            self._stop_event.wait(0.4)
        self._audio.restore()

    def _handle_confirmed_alert(
        self,
        incident: AlertIncident,
        monitors: list[Any],
        recheck_fn: Callable[[], bool],
    ) -> None:
        """Execute ADR-010/019/020 ALERT_PAUSED (0 % CPU) -> Quit / 5s Grace / Parent PIN."""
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
            self._pending_pin_mode = ""
            self._choice_event.clear()

        self.alert_modal_ready.emit(
            AlertModalPayload(
                category=incident.category,
                app_name=incident.app_name,
                grace_attempts_remaining=self.controller.grace_attempts_remaining,
                max_grace_attempts=self.controller.max_grace_attempts,
                grace_duration_seconds=max(1, int(round(self._cfg.grace_seconds))),
                monitor_blurs=tuple(build_fullscreen_blur_payloads(monitors)),
                grace_block_reason=self.controller.grace_block_reason,
                escalation_level=escalation,
                bypass_minutes=max(1, int(round(self._cfg.bypass_minutes))),
            )
        )

        while not self._stop_event.is_set():
            if not self._choice_event.wait(timeout=0.25):
                continue
            with self._choice_lock:
                choice = self._pending_choice
                pin_mode = self._pending_pin_mode
                self._pending_choice = None
                self._pending_pin_mode = ""
                self._choice_event.clear()

            if choice == AlertAction.PARENT_PIN:
                if pin_mode == "unlock" or self.controller.state == ShieldState.PARENT_LOCKED:
                    target = self.controller.unlock_parent_lock()
                    self.interruption_cleared.emit()
                    if target is not None:
                        res = close_offending_app(
                            target.pid, target.app_name, target.window_id, own_pid=self._own_pid
                        )
                        print(
                            f"[CODE-PARENT] Verrouillage levé ({res.app_name} -> {res.method}) — reprise.",
                            flush=True,
                        )
                    self._audio.restore()
                    self._stop_event.wait(0.4)
                    return

                self.controller.start_parent_bypass(duration_seconds=self._cfg.bypass_seconds)
                self._bypass_cancel_event.clear()
                self._audio.restore()
                scope_label = self.controller.bypass_scope_label()
                self.bypass_started.emit(max(1, int(math.ceil(self._cfg.bypass_seconds))), scope_label)
                scope_text = f"sur {scope_label}" if scope_label else "globale"
                print(
                    f"[CODE-PARENT] Pause parent activée {scope_text} "
                    f"({int(round(self._cfg.bypass_minutes))} min) — autres apps protégées.",
                    flush=True,
                )
                return

            if choice == AlertAction.QUIT_APP:
                target = self.controller.choose_quit()
                self.interruption_cleared.emit()
                if target is not None:
                    res = close_offending_app(
                        target.pid, target.app_name, target.window_id, own_pid=self._own_pid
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

    def _emit_passive_overlays(
        self,
        visible_windows: list[ActiveWindow],
        window_states: dict[tuple[int, int, str], WindowShieldState],
        last_emitted_sig: tuple[object, ...],
    ) -> tuple[object, ...]:
        """Update passive EPIC 1 Z-order blur surfaces (--passive-blur / --box-only)."""
        payloads: list[WindowBlurPayload] = []
        for idx, win in enumerate(visible_windows):
            if self.controller.is_process_bypassed(win.pid):
                window_states.pop(win.identity, None)
                continue
            state = window_states.get(win.identity)
            if state is None or not state.hysteresis.active or state.last_blurred_rgb is None:
                continue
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
                    occluding_rects=compute_occluding_rects(win, visible_windows[:idx]),
                )
            )
        sig = tuple(
            (p.window_key, p.x, p.y, p.width, p.height, p.occluding_rects, p.category, id(p.blurred_rgb))
            for p in payloads
        )
        if sig != last_emitted_sig:
            self.window_blurs_ready.emit(payloads)
            return sig
        return last_emitted_sig

    def _run_multi_window_loop(self, sct: Any, interval: float) -> None:
        eco = EcoSleepController(base_interval=interval, idle_timeout=self._cfg.idle_timeout)
        window_states: dict[tuple[int, int, str], WindowShieldState] = {}
        last_emitted_sig: tuple[object, ...] = ()
        was_all_idle = False
        had_scoped_bypass = False
        last_bypass_sec = -1
        tick = 0

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            tick += 1

            # Handle parent early reactivation from the corner badge.
            if self._bypass_cancel_event.is_set():
                self._bypass_cancel_event.clear()
                if self.controller.has_active_process_bypasses() or self.controller.is_bypass_active():
                    self.controller.cancel_parent_bypass()
                    window_states.clear()
                    had_scoped_bypass = False
                    last_bypass_sec = -1
                    self.bypass_ended.emit()
                    print(
                        "[CODE-PARENT] Bouclier réactivé par le parent — toutes les apps sont protégées.",
                        flush=True,
                    )

            if self.controller.is_bypass_active():
                if window_states or last_emitted_sig:
                    window_states.clear()
                    last_emitted_sig = ()
                    self.window_blurs_ready.emit([])
                self._wait_global_bypass()
                continue

            if self.controller.has_active_process_bypasses():
                had_scoped_bypass = True
                rem_sec = max(1, int(math.ceil(self.controller.bypass_seconds_remaining)))
                if rem_sec != last_bypass_sec:
                    last_bypass_sec = rem_sec
                    self.bypass_tick.emit(rem_sec, self.controller.bypass_scope_label())
            elif had_scoped_bypass:
                had_scoped_bypass = False
                last_bypass_sec = -1
                window_states.clear()
                self.bypass_ended.emit()
                print(
                    "[CODE-PARENT] Fin de la pause parent — surveillance rétablie sur toutes les apps.",
                    flush=True,
                )

            decision = eco.evaluate()
            log_eco_transition(decision, fps=self._cfg.fps)
            if decision.mode == PowerMode.SUSPENDED:
                if window_states or last_emitted_sig:
                    window_states.clear()
                    last_emitted_sig = ()
                    was_all_idle = False
                    self.window_blurs_ready.emit([])
                self._stop_event.wait(decision.wait_seconds)
                continue

            visible_windows = list_visible_windows(exclude_pid=self._own_pid)
            if not visible_windows:
                eco.observe_frame_change(False)
                if window_states or last_emitted_sig:
                    window_states.clear()
                    last_emitted_sig = ()
                    self.window_blurs_ready.emit([])
                self._stop_event.wait(max(0.0, decision.wait_seconds - (time.perf_counter() - loop_start)))
                continue

            visible_keys = {w.identity for w in visible_windows}
            for stale_key in [k for k in window_states if k not in visible_keys]:
                del window_states[stale_key]

            monitors = self._capture_with_exclusion(lambda: capture_monitors_bgra(sct))
            if not monitors:
                self._stop_event.wait(max(0.0, decision.wait_seconds - (time.perf_counter() - loop_start)))
                continue

            candidates: list[tuple[int, int, ActiveWindow, WindowShieldState, NDArray[np.uint8]]] = []
            for idx, win in enumerate(visible_windows):
                if self.controller.is_process_bypassed(win.pid):
                    window_states.pop(win.identity, None)
                    continue
                state = window_states.get(win.identity)
                if state is None:
                    state = WindowShieldState(
                        hysteresis=AlertHysteresis(confirm_frames=2, clear_frames=1, instant_score=0.80)
                    )
                    window_states[win.identity] = state

                crop_rgb = crop_window_from_monitors(
                    win, monitors, occluding_windows=visible_windows[:idx]
                )
                if crop_rgb is None:
                    continue
                if (
                    has_frame_changed(state.last_analyzed_rgb, crop_rgb, threshold=self._cfg.diff_threshold)
                    or state.hysteresis.is_pending
                ):
                    candidates.append((state.last_checked_tick, idx, win, state, crop_rgb))

            eco.observe_frame_change(bool(candidates))

            triggered_incident: AlertIncident | None = None
            if candidates:
                was_all_idle = False
                candidates.sort(key=lambda item: (item[0], item[1]))
                for _prev, _idx, win, state, crop_rgb in candidates[: self._cfg.max_inferences_per_tick]:
                    try:
                        result = self._analyzer.analyze_frame(crop_rgb)
                    except Exception:
                        traceback.print_exc()
                        continue

                    state.last_analyzed_rgb = crop_rgb
                    state.last_checked_tick = tick
                    should_blur = state.hysteresis.update(result)
                    print(
                        format_log_line(result, debug=self._cfg.debug, app_name=win.app_name),
                        flush=True,
                    )
                    if should_blur:
                        top_score = float(result["alerts"][0]["score"]) if result["alerts"] else 0.0
                        if self._cfg.use_calming_modal:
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
            elif self._cfg.debug and not was_all_idle and decision.mode == PowerMode.ACTIVE:
                blurred = sum(1 for s in window_states.values() if s.hysteresis.active)
                print(
                    f"[PAUSE:{self._analyzer.model_name}] {len(visible_windows)} fenêtre(s) fixe(s) "
                    f"({blurred} floutée(s), 0 ms IA)",
                    flush=True,
                )
                was_all_idle = True

            if triggered_incident is not None and self._cfg.use_calming_modal:
                incident_ref = triggered_incident
                self._handle_confirmed_alert(
                    incident=incident_ref,
                    monitors=monitors,
                    recheck_fn=lambda: self._recheck_multi_window_after_grace(sct, incident_ref),
                )
                window_states.clear()
                last_emitted_sig = ()
                was_all_idle = False
                continue

            if not self._cfg.use_calming_modal:
                last_emitted_sig = self._emit_passive_overlays(
                    visible_windows, window_states, last_emitted_sig
                )

            self._stop_event.wait(max(0.0, decision.wait_seconds - (time.perf_counter() - loop_start)))

    def _run_fullscreen_loop(self, sct: Any, interval: float) -> None:
        monitor = sct.monitors[1]
        eco = EcoSleepController(base_interval=interval, idle_timeout=self._cfg.idle_timeout)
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
                self._wait_global_bypass()
                continue

            decision = eco.evaluate()
            log_eco_transition(decision, fps=self._cfg.fps)
            if decision.mode == PowerMode.SUSPENDED:
                if last_patches or hysteresis.active:
                    hysteresis.reset()
                    last_patches = []
                    self.patches_ready.emit([])
                last_frame_rgb = None
                self._stop_event.wait(decision.wait_seconds)
                continue

            frame_rgb = self._capture_with_exclusion(lambda: capture_resized_rgb(sct, monitor))
            changed = has_frame_changed(last_frame_rgb, frame_rgb, threshold=self._cfg.diff_threshold)
            eco.observe_frame_change(changed)
            if not changed and not hysteresis.is_pending:
                self._stop_event.wait(max(0.0, decision.wait_seconds - (time.perf_counter() - loop_start)))
                continue

            try:
                result = self._analyzer.analyze_frame(frame_rgb)
            except Exception:
                traceback.print_exc()
                self._stop_event.wait(interval)
                continue

            last_frame_rgb = frame_rgb
            should_blur = hysteresis.update(result)
            print(format_log_line(result, debug=self._cfg.debug), flush=True)

            if should_blur and self._cfg.use_calming_modal:
                active = get_active_window(exclude_pid=self._own_pid)
                top_score = float(result["alerts"][0]["score"]) if result["alerts"] else 0.0
                incident = AlertIncident(
                    category=result["category"],
                    score=top_score,
                    pid=active.pid if active else 0,
                    app_name=active.app_name if active else "",
                    window_id=active.window_id if active else 0,
                )
                monitors = self._capture_with_exclusion(lambda: capture_monitors_bgra(sct))

                def _recheck_fullscreen() -> bool:
                    fresh = self._capture_with_exclusion(lambda: capture_resized_rgb(sct, monitor))
                    check_res = self._analyzer.analyze_frame(fresh)
                    print(format_log_line(check_res, debug=self._cfg.debug), flush=True)
                    return bool(check_res["is_unsafe"])

                self._handle_confirmed_alert(incident, monitors, _recheck_fullscreen)
                hysteresis.reset()
                last_frame_rgb = None
                last_patches = []
                continue

            if should_blur:
                if result["is_unsafe"] and result["regions"]:
                    last_patches = [build_blurred_region_patch(frame_rgb, r) for r in result["regions"]]
                self.patches_ready.emit(last_patches)
            else:
                last_patches = []
                self.patches_ready.emit([])

            self._stop_event.wait(max(0.0, decision.wait_seconds - (time.perf_counter() - loop_start)))

    def run(self) -> None:
        interval = 1.0 / self._cfg.fps
        with mss.MSS() as sct:
            if self._cfg.use_multi_window:
                self._run_multi_window_loop(sct, interval)
            else:
                self._run_fullscreen_loop(sct, interval)

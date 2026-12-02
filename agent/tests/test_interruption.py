"""Unit and offscreen PySide6 UI tests for US 2.1 calming interruption flow (ADR-010)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from shield.app_controller import (  # noqa: E402
    close_offending_app,
    is_browser_app,
    is_protected_process,
)
from shield.audio import SystemAudioController  # noqa: E402
from shield.overlay import build_fullscreen_blur_payloads  # noqa: E402
from shield.session_state import (  # noqa: E402
    DIALOGUE_ALERT_THRESHOLD,
    MAX_GRACE_ATTEMPTS,
    AlertIncident,
    InterruptionController,
    ShieldState,
)
from shield.window_tracker import MonitorSnapshot  # noqa: E402


class _FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeAudioBackend:
    def __init__(self, initially_muted: bool = False, fail_set: bool = False) -> None:
        self.muted = initially_muted
        self.fail_set = fail_set
        self.set_calls: list[bool] = []

    def is_muted(self) -> bool | None:
        return self.muted

    def set_muted(self, muted: bool) -> bool:
        self.set_calls.append(muted)
        if self.fail_set:
            return False
        self.muted = muted
        return True


class InterruptionStateMachineTests(unittest.TestCase):
    """Verify every ADR-010 transition, 2-try anti-abuse cap, metrics & US 2.2 hooks."""

    def test_confirmed_alert_enters_paused_and_increments_session_metrics(self) -> None:
        clock = _FakeClock()
        ctrl = InterruptionController(clock=clock)
        incident = AlertIncident(
            category="adult_explicit",
            score=0.96,
            pid=4242,
            app_name="Google Chrome",
            window_id=77,
        )

        self.assertTrue(ctrl.on_confirmed_alert(incident))
        self.assertEqual(ctrl.state, ShieldState.ALERT_PAUSED)
        self.assertEqual(ctrl.metrics.alert_count, 1)
        self.assertEqual(ctrl.metrics.alerts_by_category["adult_explicit"], 1)
        # Re-entering while already paused is ignored.
        self.assertFalse(ctrl.on_confirmed_alert(incident))
        self.assertEqual(ctrl.metrics.alert_count, 1)

    def test_choose_quit_logs_action_and_returns_to_monitoring(self) -> None:
        clock = _FakeClock()
        ctrl = InterruptionController(clock=clock)
        incident = AlertIncident(category="gore", score=0.88, pid=3001, app_name="Roblox")
        ctrl.on_confirmed_alert(incident)

        target = ctrl.choose_quit()
        self.assertEqual(target, incident)
        self.assertEqual(ctrl.state, ShieldState.MONITORING)
        self.assertEqual(ctrl.metrics.quit_app_count, 1)
        self.assertEqual(ctrl.metrics.incidents[-1].action_taken, "quit_app")
        self.assertEqual(ctrl.metrics.incidents[-1].category, "gore")

    def test_grace_5s_resolved_credits_autonomous_exit_without_resetting_window(self) -> None:
        clock = _FakeClock()
        ctrl = InterruptionController(clock=clock, grace_duration_seconds=5.0)
        incident = AlertIncident(category="violence", score=0.82, pid=5000, app_name="Safari")
        ctrl.on_confirmed_alert(incident)

        self.assertTrue(ctrl.choose_grace_5s())
        self.assertEqual(ctrl.state, ShieldState.GRACE_5S)
        self.assertEqual(ctrl.grace_attempts_used, 1)
        self.assertFalse(ctrl.is_grace_expired())

        clock.advance(5.0)
        self.assertTrue(ctrl.is_grace_expired())

        outcome, target = ctrl.complete_grace_check(still_unsafe=False)
        self.assertEqual(outcome, "resolved")
        self.assertIsNone(target)
        self.assertEqual(ctrl.state, ShieldState.MONITORING)
        self.assertEqual(ctrl.metrics.grace_exits_count, 1)
        # Anti-spam: closing the image does NOT reset the sliding 10-min grace window!
        self.assertEqual(ctrl.grace_attempts_used, 1)

    def test_repeat_offending_app_spam_locks_grace_immediately_on_second_alert(self) -> None:
        """Spamming open/close on Aperçu (Preview) must lock 5s grace on the 2nd alert."""
        clock = _FakeClock()
        ctrl = InterruptionController(
            clock=clock,
            grace_window_seconds=600.0,
            app_repeat_window_seconds=300.0,
        )
        preview = AlertIncident(category="adult_explicit", score=0.95, pid=5001, app_name="Preview")

        # 1st alert: 5s allowed; user closes image cleanly before T+5s.
        self.assertTrue(ctrl.on_confirmed_alert(preview))
        self.assertTrue(ctrl.can_use_grace)
        self.assertEqual(ctrl.grace_block_reason, "")
        self.assertTrue(ctrl.choose_grace_5s())
        clock.advance(5.0)
        self.assertEqual(ctrl.complete_grace_check(still_unsafe=False), ("resolved", None))

        # 2nd alert on Preview 10s later: repeat-app guard locks 5s immediately!
        clock.advance(10.0)
        self.assertTrue(ctrl.on_confirmed_alert(preview))
        self.assertTrue(ctrl.is_repeat_app_alert)
        self.assertFalse(ctrl.can_use_grace)
        self.assertEqual(ctrl.grace_block_reason, "repeat_app")
        self.assertFalse(ctrl.choose_grace_5s())

    def test_global_sliding_window_enforces_2_tries_across_distinct_apps_then_recovers(self) -> None:
        clock = _FakeClock()
        ctrl = InterruptionController(
            clock=clock,
            max_grace_attempts=MAX_GRACE_ATTEMPTS,
            grace_duration_seconds=5.0,
            grace_window_seconds=600.0,
            app_repeat_window_seconds=300.0,
        )

        # Use 2 grace tries across 2 different apps within 10 min.
        for idx, app_name in enumerate(("Safari", "Google Chrome"), start=1):
            inc = AlertIncident(category="adult_suggestive", score=0.91, pid=5100 + idx, app_name=app_name)
            self.assertTrue(ctrl.on_confirmed_alert(inc))
            self.assertTrue(ctrl.can_use_grace)
            self.assertTrue(ctrl.choose_grace_5s())
            clock.advance(5.0)
            outcome, target = ctrl.complete_grace_check(still_unsafe=True)
            self.assertEqual(outcome, "auto_close")
            self.assertEqual(target, inc)

        # 3rd alert on a brand-new app within 10 min hits global_cap.
        inc3 = AlertIncident(category="gore", score=0.93, pid=5200, app_name="Roblox")
        self.assertTrue(ctrl.on_confirmed_alert(inc3))
        self.assertFalse(ctrl.can_use_grace)
        self.assertEqual(ctrl.grace_block_reason, "global_cap")
        self.assertEqual(ctrl.grace_attempts_remaining, 0)
        self.assertFalse(ctrl.choose_grace_5s())
        self.assertEqual(ctrl.metrics.grace_killed_count, 2)
        ctrl.choose_quit()

        # After 10 minutes of calm, the sliding window expires cleanly.
        clock.advance(601.0)
        self.assertEqual(ctrl.grace_attempts_used, 0)
        self.assertTrue(ctrl.on_confirmed_alert(inc3))
        self.assertTrue(ctrl.can_use_grace)
        self.assertEqual(ctrl.grace_attempts_remaining, 2)

    def test_dialogue_advice_triggers_strictly_above_30_alerts(self) -> None:
        clock = _FakeClock()
        ctrl = InterruptionController(clock=clock)
        for idx in range(DIALOGUE_ALERT_THRESHOLD):
            clock.advance(700.0)  # Space out alerts so burst lock doesn't trigger here
            ctrl.on_confirmed_alert(AlertIncident(category="violence", score=0.9, pid=100 + idx, app_name="App"))
            ctrl.choose_quit()
        self.assertEqual(ctrl.metrics.alert_count, DIALOGUE_ALERT_THRESHOLD)
        self.assertFalse(ctrl.metrics.needs_parent_dialogue)

        clock.advance(700.0)
        ctrl.on_confirmed_alert(AlertIncident(category="violence", score=0.9, pid=999, app_name="App"))
        self.assertTrue(ctrl.metrics.needs_parent_dialogue)
        summary = ctrl.metrics.to_summary_dict()
        self.assertTrue(summary["needs_parent_dialogue"])
        # Privacy by Design: strictly text metadata, never image/frame keys.
        for forbidden in ("image", "frame", "screenshot", "pixels"):
            self.assertNotIn(forbidden, summary)

    def test_burst_escalation_warns_at_n_minus_1_then_locks_and_unlocks_with_pin(self) -> None:
        """At N-1 alerts in window: warn child; at N: send parent alert + PARENT_LOCKED until PIN."""
        clock = _FakeClock()
        ctrl = InterruptionController(
            clock=clock,
            burst_window_seconds=600.0,
            burst_lock_threshold=4,
        )
        inc = AlertIncident(category="adult_explicit", score=0.95, pid=8001, app_name="Preview")

        # Alerts 1 and 2: normal pause (escalation_level == 'none')
        for _ in range(2):
            self.assertTrue(ctrl.on_confirmed_alert(inc))
            self.assertEqual(ctrl.state, ShieldState.ALERT_PAUSED)
            self.assertEqual(ctrl.escalation_level, "none")
            ctrl.choose_quit()
            clock.advance(5.0)

        # Alert 3 (N-1): pre-warning shown, child can still choose Quit
        self.assertTrue(ctrl.on_confirmed_alert(inc))
        self.assertEqual(ctrl.state, ShieldState.ALERT_PAUSED)
        self.assertEqual(ctrl.escalation_level, "warning")
        self.assertEqual(ctrl.metrics.parent_burst_alerts_sent, 0)
        ctrl.choose_quit()
        clock.advance(5.0)

        # Alert 4 (N): anonymized parent alert emitted + PARENT_LOCKED (Quit & 5s disabled!)
        self.assertTrue(ctrl.on_confirmed_alert(inc))
        self.assertEqual(ctrl.state, ShieldState.PARENT_LOCKED)
        self.assertEqual(ctrl.escalation_level, "parent_locked")
        self.assertEqual(ctrl.metrics.parent_burst_alerts_sent, 1)
        self.assertEqual(ctrl.metrics.incidents[-1].action_taken, "parent_burst_alert")
        self.assertIsNone(ctrl.choose_quit())
        self.assertFalse(ctrl.choose_grace_5s())

        # Valid Parent PIN unlocks and resets anti-spam windows so normal monitoring resumes.
        unlocked = ctrl.unlock_parent_lock()
        self.assertEqual(unlocked, inc)
        self.assertEqual(ctrl.state, ShieldState.MONITORING)
        self.assertEqual(ctrl.escalation_level, "none")
        self.assertEqual(ctrl.recent_burst_alert_count, 0)
        self.assertEqual(ctrl.metrics.incidents[-1].action_taken, "parent_lock_unlocked")

    def test_us22_parent_bypass_15m_scoped_to_offending_processes_and_early_cancel(self) -> None:
        clock = _FakeClock()
        ctrl = InterruptionController(clock=clock)
        preview = AlertIncident(category="adult_explicit", score=0.92, pid=7000, app_name="Aperçu")
        roblox = AlertIncident(category="gore", score=0.90, pid=8000, app_name="Roblox")

        # Parent pauses Aperçu (pid=7000) for 15 min -> Aperçu is bypassed, Roblox stays guarded!
        ctrl.on_confirmed_alert(preview)
        ctrl.start_parent_bypass(duration_seconds=900.0)
        self.assertEqual(ctrl.state, ShieldState.MONITORING)
        self.assertTrue(ctrl.is_process_bypassed(7000))
        self.assertFalse(ctrl.is_process_bypassed(8000))
        self.assertFalse(ctrl.on_confirmed_alert(preview))
        self.assertEqual(ctrl.bypass_scope_label(), "Aperçu")

        # Alert on a DIFFERENT process (Roblox) MUST still trigger immediately!
        self.assertTrue(ctrl.on_confirmed_alert(roblox))
        self.assertEqual(ctrl.state, ShieldState.ALERT_PAUSED)
        # Parent also pauses Roblox -> both processes are tracked simultaneously.
        ctrl.start_parent_bypass(duration_seconds=900.0)
        self.assertTrue(ctrl.is_process_bypassed(7000))
        self.assertTrue(ctrl.is_process_bypassed(8000))
        self.assertEqual(ctrl.bypass_scope_label(), "2 apps")

        # Early reactivation by parent cancels all scoped bypasses immediately.
        ctrl.cancel_parent_bypass()
        self.assertFalse(ctrl.has_active_process_bypasses())
        self.assertFalse(ctrl.is_process_bypassed(7000))
        self.assertFalse(ctrl.is_process_bypassed(8000))

        # Expiration after 15 minutes restores monitoring automatically.
        ctrl.on_confirmed_alert(preview)
        ctrl.start_parent_bypass(duration_seconds=900.0)
        clock.advance(901.0)
        self.assertFalse(ctrl.is_process_bypassed(7000))
        self.assertFalse(ctrl.has_active_process_bypasses())

    def test_us22_pin_bruteforce_event_recorded_anonymously(self) -> None:
        ctrl = InterruptionController()
        rec = ctrl.record_pin_bruteforce()
        self.assertEqual(rec.category, "security")
        self.assertEqual(rec.action_taken, "pin_bruteforce_attempt")
        self.assertEqual(ctrl.metrics.pin_bruteforce_count, 1)


class SystemAudioControllerTests(unittest.TestCase):
    """Verify temporary mute/restore never unmutes an already-muted machine."""

    def test_mute_and_restore_when_initially_unmuted(self) -> None:
        backend = _FakeAudioBackend(initially_muted=False)
        audio = SystemAudioController(backend=backend)

        self.assertTrue(audio.mute_temporarily())
        self.assertTrue(backend.muted)
        self.assertTrue(audio.is_temporarily_muted)
        # Idempotent second mute does not emit redundant OS calls.
        self.assertTrue(audio.mute_temporarily())
        self.assertEqual(backend.set_calls, [True])

        self.assertTrue(audio.restore())
        self.assertFalse(backend.muted)
        self.assertFalse(audio.is_temporarily_muted)
        self.assertEqual(backend.set_calls, [True, False])

    def test_mute_does_not_unmute_when_already_muted_by_user(self) -> None:
        backend = _FakeAudioBackend(initially_muted=True)
        audio = SystemAudioController(backend=backend)

        self.assertTrue(audio.mute_temporarily())
        self.assertEqual(backend.set_calls, [])
        self.assertTrue(audio.restore())
        self.assertTrue(backend.muted)
        self.assertEqual(backend.set_calls, [])

    def test_mute_handles_backend_failure_gracefully(self) -> None:
        backend = _FakeAudioBackend(initially_muted=False, fail_set=True)
        audio = SystemAudioController(backend=backend)
        self.assertFalse(audio.mute_temporarily())
        self.assertFalse(audio.is_temporarily_muted)
        self.assertTrue(audio.restore())


class AppControllerTests(unittest.TestCase):
    """Verify system-process protection, browser tab priority & SIGTERM->SIGKILL escalation."""

    def test_protected_system_processes_are_never_terminated(self) -> None:
        own_pid = 9999
        for pid, name in (
            (1, "launchd"),
            (0, "anything"),
            (own_pid, "Python"),
            (500, "Finder"),
            (501, "Dock"),
            (502, "WindowServer"),
            (503, "explorer.exe"),
            (504, "SafeVision"),
            (505, ""),
        ):
            self.assertTrue(is_protected_process(pid, name, own_pid=own_pid))
            called = False

            def _fail_kill(_pid: int, _force: bool, _wid: int) -> bool:
                nonlocal called
                called = True
                return True

            res = close_offending_app(
                pid,
                name,
                own_pid=own_pid,
                signal_sender=_fail_kill,
                alive_checker=lambda _p: True,
                sleep_fn=lambda _s: None,
            )
            self.assertFalse(res.success)
            self.assertEqual(res.method, "protected_skipped")
            self.assertFalse(called)

    def test_browser_prioritizes_closing_active_tab_over_killing_process(self) -> None:
        self.assertTrue(is_browser_app("Google Chrome"))
        self.assertTrue(is_browser_app("Safari"))
        self.assertFalse(is_browser_app("Roblox"))

        tab_closed = False
        killed = False

        def _tab_closer(_pid: int, _name: str, _wid: int) -> bool:
            nonlocal tab_closed
            tab_closed = True
            return True

        def _signal_sender(_pid: int, _force: bool, _wid: int) -> bool:
            nonlocal killed
            killed = True
            return True

        res = close_offending_app(
            4321,
            "Google Chrome",
            window_id=12,
            own_pid=9999,
            tab_closer=_tab_closer,
            signal_sender=_signal_sender,
            alive_checker=lambda _p: True,
            sleep_fn=lambda _s: None,
        )
        self.assertTrue(res.success)
        self.assertEqual(res.method, "browser_tab_closed")
        self.assertTrue(tab_closed)
        self.assertFalse(killed)

    def test_non_browser_uses_sigterm_then_escalates_to_sigkill_if_stuck(self) -> None:
        signals_sent: list[bool] = []

        def _signal_sender(_pid: int, force: bool, _wid: int) -> bool:
            signals_sent.append(force)
            return True

        res = close_offending_app(
            4444,
            "Roblox",
            own_pid=9999,
            graceful_timeout=0.2,
            signal_sender=_signal_sender,
            alive_checker=lambda _p: True,
            sleep_fn=lambda _s: None,
        )
        self.assertTrue(res.success)
        self.assertEqual(res.method, "sigkill")
        self.assertEqual(signals_sent, [False, True])


class FullscreenBlurPayloadTests(unittest.TestCase):
    """Verify full-monitor RAM blur payload generation across multiple screens."""

    def test_build_fullscreen_blur_payloads_covers_all_monitors_in_ram(self) -> None:
        mon1 = MonitorSnapshot(
            left=0,
            top=0,
            width=1512,
            height=982,
            bgra=np.full((400, 600, 4), (40, 80, 120, 255), dtype=np.uint8),
        )
        mon2 = MonitorSnapshot(
            left=1512,
            top=0,
            width=2560,
            height=1080,
            bgra=np.full((360, 800, 4), (10, 20, 30, 255), dtype=np.uint8),
        )
        payloads = build_fullscreen_blur_payloads([mon1, mon2])
        self.assertEqual(len(payloads), 2)
        self.assertEqual((payloads[0].x, payloads[0].width), (0, 1512))
        self.assertEqual((payloads[1].x, payloads[1].width), (1512, 2560))
        self.assertEqual(payloads[0].blurred_rgb.ndim, 3)
        self.assertEqual(payloads[0].blurred_rgb.shape[2], 3)


class CalmingModalOffscreenUiTests(unittest.TestCase):
    """Verify PySide6 Stitch-aligned calming modal behavior in headless offscreen mode."""

    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_modal_labels_button_states_close_lock_and_pin_placeholder(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QCloseEvent, QKeyEvent
        from ui.calming_modal import AlertModalPayload, CalmingInterruptionUI

        ui = CalmingInterruptionUI()
        try:
            mon_blurs = build_fullscreen_blur_payloads(
                [
                    MonitorSnapshot(
                        left=0,
                        top=0,
                        width=800,
                        height=600,
                        bgra=np.full((200, 300, 4), 120, dtype=np.uint8),
                    ),
                    MonitorSnapshot(
                        left=800,
                        top=0,
                        width=800,
                        height=600,
                        bgra=np.full((200, 300, 4), 90, dtype=np.uint8),
                    ),
                ]
            )
            payload = AlertModalPayload(
                category="adult_explicit",
                app_name="Google Chrome",
                grace_attempts_remaining=2,
                max_grace_attempts=2,
                grace_duration_seconds=5,
                monitor_blurs=tuple(mon_blurs),
            )
            ui.show_alert(payload)

            self.assertEqual(ui.modal.quit_button.text(), "Fermer l'onglet")
            self.assertTrue(ui.modal.grace_button.isEnabled())
            self.assertIn("5 s", ui.modal.grace_button.text())
            # Primary monitor blur lives inside ui.modal; 2nd monitor gets 1 extra backdrop.
            self.assertEqual(ui.modal.geometry().width(), 800)
            self.assertEqual(len(ui._backdrops), 1)

            # Closing via closeEvent or Escape must be rejected while locked.
            close_ev = QCloseEvent()
            ui.modal.closeEvent(close_ev)
            self.assertFalse(close_ev.isAccepted())
            esc_ev = QKeyEvent(
                QKeyEvent.Type.KeyPress,
                Qt.Key.Key_Escape,
                Qt.KeyboardModifier.NoModifier,
            )
            ui.modal.keyPressEvent(esc_ev)
            self.assertTrue(ui.modal.isVisible())

            # Clicking Parent PIN opens the numeric keypad sub-view without closing.
            pin_signals: list[bool] = []
            ui.parent_pin_requested.connect(lambda: pin_signals.append(True))
            ui.modal.parent_pin_button.click()
            self.assertEqual(len(pin_signals), 1)
            self.assertIs(ui.modal._stack.currentWidget(), ui.modal.pin_keypad)
            ui.modal.back_from_pin_button.click()
            self.assertIs(ui.modal._stack.currentWidget(), ui.modal._main_page)

            # Repeat offending app disables 5s grace and shows child-friendly peach reminder.
            payload_repeat = AlertModalPayload(
                category="gore",
                app_name="Aperçu",
                grace_attempts_remaining=0,
                max_grace_attempts=2,
                grace_duration_seconds=5,
                monitor_blurs=tuple(mon_blurs),
                grace_block_reason="repeat_app",
            )
            ui.modal.configure_for_incident(payload_repeat)
            self.assertEqual(ui.modal.quit_button.text(), "Quitter l'application")
            self.assertFalse(ui.modal.grace_button.isEnabled())
            self.assertFalse(ui.modal.repeat_notice_label.isHidden())
            self.assertIn("Aperçu", ui.modal.repeat_notice_label.text())

            # PARENT_LOCKED hides Quit & 5s and exposes only the Parent PIN unlock CTA.
            payload_locked = AlertModalPayload(
                category="adult_explicit",
                app_name="Aperçu",
                grace_attempts_remaining=0,
                max_grace_attempts=2,
                grace_duration_seconds=5,
                monitor_blurs=tuple(mon_blurs),
                grace_block_reason="parent_locked",
                escalation_level="parent_locked",
            )
            ui.modal.configure_for_incident(payload_locked)
            self.assertTrue(ui.modal.quit_button.isHidden())
            self.assertTrue(ui.modal.grace_button.isHidden())
            self.assertFalse(ui.modal.parent_unlock_button.isHidden())
            self.assertIn("code PIN", ui.modal.repeat_notice_label.text())

            # Transition to 5s countdown hides modal/backdrops and shows badge.
            ui.show_grace_countdown(5)
            self.assertFalse(ui.modal.isVisible())
            self.assertEqual(len(ui._backdrops), 0)
            self.assertTrue(ui.grace_badge.isVisible())

            ui.hide_all()
            self.assertFalse(ui.grace_badge.isVisible())
        finally:
            ui.shutdown()


if __name__ == "__main__":
    unittest.main()

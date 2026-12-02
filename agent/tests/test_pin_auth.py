"""Unit and offscreen PySide6 UI tests for US 2.2 Parent PIN & 15-min bypass."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from shield.overlay import build_fullscreen_blur_payloads  # noqa: E402
from shield.pin_auth import (  # noqa: E402
    ParentPinManager,
    hash_pin,
    load_pin_hash_from_env,
    save_pin_hash_to_env,
    validate_pin_format,
    verify_pin,
)
from shield.window_tracker import (  # noqa: E402
    OCCLUSION_MASK_RGB,
    ActiveWindow,
    MonitorSnapshot,
    crop_window_from_monitors,
)


class _FakeClock:
    def __init__(self, now: float = 500.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class PinHashingAndEnvTests(unittest.TestCase):
    """Verify scrypt hashing, random salt, constant-time check & .env persistence."""

    def test_validate_pin_format_enforces_4_to_6_digits(self) -> None:
        self.assertTrue(validate_pin_format("1234"))
        self.assertTrue(validate_pin_format("004299"))
        for bad in ("", "123", "1234567", "12ab", "12 34"):
            self.assertFalse(validate_pin_format(bad))
            with self.assertRaises(ValueError):
                hash_pin(bad)

    def test_scrypt_hash_uses_random_salt_and_verifies_correctly(self) -> None:
        h1 = hash_pin("2580")
        h2 = hash_pin("2580")
        self.assertNotEqual(h1, h2)
        self.assertTrue(h1.startswith("scrypt$"))
        self.assertNotIn("2580", h1)
        self.assertTrue(verify_pin("2580", h1))
        self.assertTrue(verify_pin("2580", h2))
        self.assertFalse(verify_pin("2581", h1))
        self.assertFalse(verify_pin("2580", "malformed$hash"))

    def test_save_and_load_pin_hash_in_env_preserves_other_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("OTHER_KEY=hello\n", encoding="utf-8")
            encoded = hash_pin("7391")
            save_pin_hash_to_env(encoded, env_path=env_file)

            raw = env_file.read_text(encoding="utf-8")
            self.assertIn("OTHER_KEY=hello", raw)
            self.assertNotIn("7391", raw)
            self.assertEqual(load_pin_hash_from_env(env_path=env_file), encoded)


class ParentPinAntiBruteforceTests(unittest.TestCase):
    """Verify 3-failure -> 60s lockout & pin_bruteforce_attempt flag (ADR-010)."""

    def test_three_wrong_attempts_trigger_60s_lockout_and_bruteforce_signal(self) -> None:
        clock = _FakeClock()
        mgr = ParentPinManager(pin_hash=hash_pin("4242"), clock=clock)

        r1 = mgr.check_pin("0000")
        self.assertFalse(r1.success)
        self.assertFalse(r1.locked)
        self.assertFalse(r1.bruteforce_triggered)
        self.assertEqual(r1.attempts_remaining, 2)

        r2 = mgr.check_pin("1111")
        self.assertFalse(r2.success)
        self.assertFalse(r2.locked)
        self.assertEqual(r2.attempts_remaining, 1)

        r3 = mgr.check_pin("9999")
        self.assertFalse(r3.success)
        self.assertTrue(r3.locked)
        self.assertTrue(r3.bruteforce_triggered)
        self.assertEqual(r3.lock_seconds_remaining, 60)

        # Even the right PIN is blocked during the 60s lockout window!
        r_blocked = mgr.check_pin("4242")
        self.assertFalse(r_blocked.success)
        self.assertTrue(r_blocked.locked)
        self.assertFalse(r_blocked.bruteforce_triggered)

        # After 60 seconds, valid PIN succeeds cleanly.
        clock.advance(60.5)
        self.assertFalse(mgr.is_locked)
        r_ok = mgr.check_pin("4242")
        self.assertTrue(r_ok.success)
        self.assertEqual(r_ok.attempts_remaining, 3)

    def test_occluding_foreground_window_is_masked_out_of_background_crop(self) -> None:
        """A bypassed foreground Aperçu window over wide Chrome (> max_width) must mask cleanly."""
        # Wide 1200x800 screen triggers the PIL resize branch (> max_width=640) where NumPy views can be read-only.
        bgra = np.zeros((800, 1200, 4), dtype=np.uint8)
        bgra[:, :, 0] = 255  # Blue in BGRA
        bgra[:, :, 3] = 255
        bgra[200:600, 300:900] = (0, 0, 255, 255)  # Pure red foreground Aperçu

        mon = MonitorSnapshot(left=0, top=0, width=1200, height=800, bgra=bgra)
        chrome = ActiveWindow("Google Chrome", pid=100, x=0, y=0, width=1200, height=800, window_id=1)
        apercu = ActiveWindow("Aperçu", pid=200, x=300, y=200, width=600, height=400, window_id=2)

        crop = crop_window_from_monitors(chrome, [mon], max_width=640, occluding_windows=[apercu])
        self.assertIsNotNone(crop)
        assert crop is not None
        self.assertTrue(crop.flags.writeable)
        # Visible corner of Chrome stays pure blue (0, 0, 255)
        self.assertEqual(tuple(crop[10, 10].tolist()), (0, 0, 255))
        # Center covered by Aperçu is masked to neutral gray (never Aperçu's red!)
        ch, cw = crop.shape[:2]
        self.assertEqual(tuple(crop[ch // 2, cw // 2].tolist()), OCCLUSION_MASK_RGB)


class PinKeypadOffscreenUiTests(unittest.TestCase):
    """Verify PySide6 PinKeypadWidget & ParentBypassBadge in offscreen mode."""

    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_pin_keypad_validates_locks_on_bruteforce_and_shows_bypass_badge(self) -> None:
        from ui.calming_modal import AlertModalPayload, CalmingInterruptionUI

        clock = _FakeClock()
        mgr = ParentPinManager(pin_hash=hash_pin("1234"), clock=clock)
        ui = CalmingInterruptionUI(pin_manager=mgr)
        try:
            blurs = build_fullscreen_blur_payloads(
                [MonitorSnapshot(0, 0, 800, 600, np.full((100, 100, 4), 100, dtype=np.uint8))]
            )
            ui.show_alert(
                AlertModalPayload(
                    category="adult_explicit",
                    app_name="Aperçu",
                    grace_attempts_remaining=2,
                    max_grace_attempts=2,
                    grace_duration_seconds=5,
                    monitor_blurs=tuple(blurs),
                )
            )
            ui.modal.parent_pin_button.click()
            pad = ui.modal.pin_keypad

            bruteforce_events: list[bool] = []
            verified_modes: list[str] = []
            ui.pin_bruteforce_detected.connect(lambda: bruteforce_events.append(True))
            ui.pin_verified.connect(lambda mode: verified_modes.append(mode))

            # 3 wrong attempts -> bruteforce signal + keypad locked
            for _ in range(3):
                for d in "9999":
                    pad.append_digit(d)
                # Plaintext digits must never appear in dots display
                self.assertNotIn("9", pad._dots_label.text())
                pad.submit()

            self.assertEqual(len(bruteforce_events), 1)
            self.assertEqual(verified_modes, [])
            self.assertFalse(pad.confirm_button.isEnabled())

            # Unlock after 60s -> valid PIN emits "bypass"
            clock.advance(61.0)
            pad._refresh_lock_state()
            for d in "1234":
                pad.append_digit(d)
            pad.submit()
            self.assertEqual(verified_modes, ["bypass"])

            # ParentBypassBadge displays scoped app + MM:SS and emits reactivate_requested
            reactivations: list[bool] = []
            ui.bypass_reactivate_requested.connect(lambda: reactivations.append(True))
            ui.show_bypass_badge(892, "Aperçu")
            self.assertTrue(ui.bypass_badge.isVisible())
            self.assertIn("Aperçu", ui.bypass_badge._label.text())
            self.assertIn("14:52", ui.bypass_badge._label.text())
            ui.bypass_badge.reactivate_button.click()
            self.assertEqual(len(reactivations), 1)
        finally:
            ui.shutdown()

    def test_reactivate_signal_wakes_worker_on_busy_qthread(self) -> None:
        """Clicking Réactiver must set _bypass_cancel_event even while worker_thread loops."""
        from unittest.mock import MagicMock

        from PySide6.QtCore import Qt, QThread
        from shield.worker import ShieldWorker, ShieldWorkerConfig
        from ui.calming_modal import CalmingInterruptionUI

        worker_thread = QThread()
        worker = ShieldWorker(analyzer=MagicMock(), config=ShieldWorkerConfig())
        worker.moveToThread(worker_thread)
        ui = CalmingInterruptionUI(pin_manager=ParentPinManager(pin_hash=hash_pin("1234")))
        try:
            ui.bypass_reactivate_requested.connect(
                lambda: worker.cancel_parent_bypass(), Qt.ConnectionType.DirectConnection
            )
            ui.pin_bruteforce_detected.connect(
                lambda: worker.on_pin_bruteforce(), Qt.ConnectionType.DirectConnection
            )
            self.assertFalse(worker._bypass_cancel_event.is_set())
            ui.bypass_badge.reactivate_button.click()
            self.assertTrue(worker._bypass_cancel_event.is_set())

            ui.pin_bruteforce_detected.emit()
            self.assertEqual(worker.controller.metrics.pin_bruteforce_count, 1)
        finally:
            ui.shutdown()


if __name__ == "__main__":
    unittest.main()

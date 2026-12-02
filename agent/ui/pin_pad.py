"""Stitch-aligned Parent PIN numeric keypad & 15-min bypass badge (US 2.2 / ADR-010)."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from shield.overlay import apply_capture_exclusion
from shield.pin_auth import MAX_PIN_LENGTH, MIN_PIN_LENGTH, ParentPinManager

from .theme import build_modal_qss


class PinKeypadWidget(QWidget):
    """Tactile 0-9 Parent PIN keypad with masked dots and 60s anti-bruteforce lock."""

    back_requested = Signal()
    pin_verified = Signal(str)  # "bypass" (15 min pause) or "unlock" (PARENT_LOCKED)
    bruteforce_detected = Signal()

    def __init__(self, pin_manager: ParentPinManager) -> None:
        super().__init__()
        self._pin_manager = pin_manager
        self._digits: str = ""
        self._mode: str = "bypass"
        self._bypass_minutes: int = 15
        self._digit_buttons: list[QPushButton] = []

        self._lock_timer = QTimer(self)
        self._lock_timer.setInterval(1000)
        self._lock_timer.timeout.connect(self._refresh_lock_state)

        self._build_ui()
        self._refresh_display()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 8)
        layout.setSpacing(14)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addStretch(1)

        self._title = QLabel("Code Parent (Pause 15 min)")
        self._title.setObjectName("modalTitle")
        self._title.setStyleSheet("font-size: 21px;")
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._title)

        self._subtitle = QLabel("Saisis le code PIN parent (4 à 6 chiffres) pour continuer.")
        self._subtitle.setObjectName("modalSubtitle")
        self._subtitle.setWordWrap(True)
        self._subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._subtitle)

        self._dots_label = QLabel("○ ○ ○ ○")
        self._dots_label.setObjectName("pinDots")
        self._dots_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._dots_label.setFixedSize(260, 58)
        layout.addWidget(self._dots_label, alignment=Qt.AlignmentFlag.AlignHCenter)

        self.feedback_label = QLabel("")
        self.feedback_label.setObjectName("pinFeedback")
        self.feedback_label.setWordWrap(True)
        self.feedback_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.feedback_label.hide()
        layout.addWidget(self.feedback_label)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for idx, digit in enumerate("123456789"):
            btn = self._make_key_button(digit, lambda _c=False, d=digit: self.append_digit(d))
            grid.addWidget(btn, idx // 3, idx % 3)

        self.backspace_button = self._make_key_button("⌫", self.backspace)
        zero_btn = self._make_key_button("0", lambda _c=False: self.append_digit("0"))
        self.confirm_button = QPushButton("✓")
        self.confirm_button.setObjectName("pinConfirmBtn")
        self.confirm_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.confirm_button.setFixedSize(78, 52)
        self.confirm_button.clicked.connect(self.submit)

        grid.addWidget(self.backspace_button, 3, 0)
        grid.addWidget(zero_btn, 3, 1)
        grid.addWidget(self.confirm_button, 3, 2)
        layout.addLayout(grid)

        self.back_button = QPushButton("← Retour aux choix")
        self.back_button.setObjectName("parentPinBtn")
        self.back_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.back_button.clicked.connect(self._on_back)
        layout.addWidget(self.back_button, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(1)

    def _make_key_button(self, text: str, handler: object) -> QPushButton:
        btn = QPushButton(text)
        btn.setObjectName("pinKeyBtn")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFixedSize(78, 52)
        btn.clicked.connect(handler)  # type: ignore[arg-type]
        self._digit_buttons.append(btn)
        return btn

    def prepare(self, mode: str = "bypass", bypass_minutes: int = 15, app_name: str = "") -> None:
        """Reset input digits and adapt labels for scoped bypass (15 min) or parent lock unlock."""
        self._mode = mode
        self._bypass_minutes = max(1, int(bypass_minutes))
        self._digits = ""
        if mode == "unlock":
            self._title.setText("Déverrouillage Parent 🔒")
            self._subtitle.setText(
                "Entre le code PIN parent pour lever le verrouillage et reprendre la protection."
            )
        else:
            target = f"« {app_name} »" if app_name else "cette application"
            self._title.setText(f"Code Parent — Pause {self._bypass_minutes} min 🔒")
            self._subtitle.setText(
                f"Saisis le code PIN parent pour mettre en pause {target} pendant "
                f"{self._bypass_minutes} min (les autres applications restent protégées)."
            )
        self.feedback_label.hide()
        self._refresh_lock_state()
        self._refresh_display()

    def stop_timers(self) -> None:
        self._lock_timer.stop()

    def _on_back(self) -> None:
        self._digits = ""
        self._lock_timer.stop()
        self.back_requested.emit()

    def append_digit(self, digit: str) -> None:
        if self._pin_manager.is_locked or not digit.isdigit():
            return
        if len(self._digits) >= MAX_PIN_LENGTH:
            return
        self._digits += digit
        self._refresh_display()

    def backspace(self) -> None:
        if self._pin_manager.is_locked or not self._digits:
            return
        self._digits = self._digits[:-1]
        self._refresh_display()

    def handle_key(self, key: int, text: str) -> bool:
        """Accept physical keyboard digits, Backspace, and Enter while PIN view is active."""
        if text and len(text) == 1 and text.isdigit():
            self.append_digit(text)
            return True
        if key == Qt.Key.Key_Backspace:
            self.backspace()
            return True
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if len(self._digits) >= MIN_PIN_LENGTH:
                self.submit()
            return True
        return False

    def submit(self) -> None:
        if len(self._digits) < MIN_PIN_LENGTH:
            return
        candidate = self._digits
        self._digits = ""
        result = self._pin_manager.check_pin(candidate)

        if result.success:
            self._lock_timer.stop()
            self.feedback_label.hide()
            self._refresh_display()
            self.pin_verified.emit(self._mode)
            return

        self.feedback_label.setText(result.message_fr)
        self.feedback_label.show()
        if result.bruteforce_triggered:
            self.bruteforce_detected.emit()
        if result.locked:
            self._lock_timer.start()
        self._refresh_lock_state()
        self._refresh_display()

    def _refresh_lock_state(self) -> None:
        rem = self._pin_manager.lock_seconds_remaining
        locked = rem > 0
        for btn in self._digit_buttons:
            btn.setEnabled(not locked)
        if locked:
            self.feedback_label.setText(
                f"🔒 Trop d'essais incorrects — réessaie dans {rem} s."
            )
            self.feedback_label.show()
            if not self._lock_timer.isActive():
                self._lock_timer.start()
        elif self._lock_timer.isActive():
            self._lock_timer.stop()
            self.feedback_label.hide()
        self._refresh_display()

    def _refresh_display(self) -> None:
        count = len(self._digits)
        total_slots = max(MIN_PIN_LENGTH, count)
        self._dots_label.setText(" ".join("●" if i < count else "○" for i in range(total_slots)))
        can_submit = (not self._pin_manager.is_locked) and (count >= MIN_PIN_LENGTH)
        self.confirm_button.setEnabled(can_submit)


class ParentBypassBadge(QWidget):
    """Discreet clickable corner pill during the 15-min parent PIN pause (US 2.2)."""

    reactivate_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._configured = False
        flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
        if sys.platform != "darwin":
            flags |= Qt.WindowType.Tool
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setStyleSheet(build_modal_qss())

        outer = QHBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        frame = QFrame()
        frame.setObjectName("bypassBadgeFrame")
        inner = QHBoxLayout(frame)
        inner.setContentsMargins(14, 8, 10, 8)
        inner.setSpacing(10)

        self._label = QLabel("🛡️ Pause parent : 15:00")
        self._label.setObjectName("bypassBadgeText")
        self.reactivate_button = QPushButton("Réactiver")
        self.reactivate_button.setObjectName("bypassReactivateBtn")
        self.reactivate_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reactivate_button.clicked.connect(self.reactivate_requested.emit)

        inner.addWidget(self._label)
        inner.addWidget(self.reactivate_button)
        outer.addWidget(frame)

    def show_remaining(self, seconds_remaining: int, scope_label: str = "") -> None:
        sec = max(0, int(seconds_remaining))
        prefix = f"🛡️ Pause ({scope_label})" if scope_label else "🛡️ Pause parent"
        self._label.setText(f"{prefix} : {sec // 60:02d}:{sec % 60:02d}")
        self.adjustSize()
        screen = QApplication.primaryScreen()
        if screen is not None:
            geom = screen.availableGeometry()
            self.move(geom.x() + geom.width() - self.width() - 20, geom.y() + 18)
        if not self.isVisible():
            self.show()
            if not self._configured:
                apply_capture_exclusion(
                    int(self.winId()),
                    platform_name=QGuiApplication.platformName(),
                    click_through=False,
                    window_level=26,
                )
                self._configured = True
            self.raise_()

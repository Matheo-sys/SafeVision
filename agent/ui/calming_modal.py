"""Stitch-aligned calming interruption modal & full-screen blur backdrop (US 2.1 / ADR-010).

Renders the primary monitor's frosted blurred backdrop directly inside CalmingModal
with the rounded card centered via QVBoxLayout(AlignCenter): guarantees pixel-exact
centering on any resolution/Retina display and eliminates macOS translucent shadow artifacts.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QByteArray, QObject, QPointF, QRectF, Qt, QTimer, Signal, Slot
from PySide6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QImage,
    QKeyEvent,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from shield.app_controller import is_browser_app
from shield.overlay import (
    MonitorBlurPayload,
    apply_capture_exclusion,
    format_category_label_fr,
)
from shield.pin_auth import ParentPinManager

from .pin_pad import ParentBypassBadge, PinKeypadWidget
from .theme import SHIELD_MASCOT_SVG, build_modal_qss, ui_font_family

BREATHING_TOTAL_SECONDS: int = 60
BREATHING_HALF_CYCLE_SECONDS: float = 4.0


@dataclass(frozen=True)
class AlertModalPayload:
    """Data emitted from the worker thread to the Qt main thread on ALERT_PAUSED."""

    category: str
    app_name: str
    grace_attempts_remaining: int
    max_grace_attempts: int
    grace_duration_seconds: int
    monitor_blurs: tuple[MonitorBlurPayload, ...]
    grace_block_reason: str = ""  # "", "repeat_app", "global_cap", or "parent_locked"
    escalation_level: str = "none"  # "none", "warning", or "parent_locked"
    bypass_minutes: int = 15


def _blocking_window_flags() -> Qt.WindowType:
    flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
    if sys.platform != "darwin":
        flags |= Qt.WindowType.Tool
    return flags


def _make_qimage(arr: np.ndarray) -> tuple[QImage, bytes]:
    h, w = arr.shape[:2]
    raw = arr.tobytes()
    return QImage(raw, w, h, 3 * w, QImage.Format.Format_RGB888), raw


def _paint_frosted_backdrop(widget: QWidget, qimg: QImage | None) -> None:
    """Paint the full-monitor RAM blur + frosted slate wash + subtle mint/sky aurora."""
    painter = QPainter(widget)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    rect = QRectF(0.0, 0.0, float(widget.width()), float(widget.height()))

    if qimg is not None:
        painter.drawImage(rect, qimg)
        painter.fillRect(rect, QColor(38, 49, 67, 118))
    else:
        painter.fillRect(rect, QColor(38, 49, 67, 225))

    radius = max(rect.width(), rect.height()) * 0.45
    mint = QRadialGradient(QPointF(0.0, 0.0), radius)
    mint.setColorAt(0.0, QColor(108, 248, 187, 80))
    mint.setColorAt(1.0, QColor(108, 248, 187, 0))
    painter.fillRect(rect, mint)

    sky = QRadialGradient(QPointF(rect.width(), rect.height()), radius)
    sky.setColorAt(0.0, QColor(204, 229, 255, 95))
    sky.setColorAt(1.0, QColor(204, 229, 255, 0))
    painter.fillRect(rect, sky)
    painter.end()


class _BreathingSphereWidget(QWidget):
    """Smooth concentric guided-breathing sphere (4s inhale / 4s exhale over 60s)."""

    progress_updated = Signal(int, int)  # elapsed_sec, total_sec

    def __init__(self, total_seconds: int = BREATHING_TOTAL_SECONDS) -> None:
        super().__init__()
        self._total = total_seconds
        self._elapsed = 0.0
        self._phase = "INSPIRE..."
        self._factor = 0.25
        self.setFixedSize(200, 174)

        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._on_tick)

    def start_session(self) -> None:
        self._elapsed = 0.0
        self._phase = "INSPIRE..."
        self._factor = 0.25
        self.progress_updated.emit(0, self._total)
        self._timer.start()
        self.update()

    def stop_session(self) -> None:
        self._timer.stop()

    def _on_tick(self) -> None:
        prev_sec = int(self._elapsed)
        self._elapsed += 0.04
        cycle = 2.0 * BREATHING_HALF_CYCLE_SECONDS
        pos = self._elapsed % cycle

        if self._elapsed >= self._total:
            self._phase = "BRAVO !"
            self._factor = 0.72 + 0.08 * math.sin(self._elapsed * 1.5)
        elif pos < BREATHING_HALF_CYCLE_SECONDS:
            self._phase = "INSPIRE..."
            self._factor = 0.5 - 0.5 * math.cos(math.pi * pos / BREATHING_HALF_CYCLE_SECONDS)
        else:
            self._phase = "EXPIRE..."
            t = (pos - BREATHING_HALF_CYCLE_SECONDS) / BREATHING_HALF_CYCLE_SECONDS
            self._factor = 0.5 + 0.5 * math.cos(math.pi * t)

        curr_sec = min(self._total, int(self._elapsed))
        if curr_sec != prev_sec or self._elapsed >= self._total:
            self.progress_updated.emit(curr_sec, self._total)
        self.update()

    def paintEvent(self, event: object) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx, cy, f = self.width() / 2.0, 68.0, self._factor

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(108, 248, 187, int(90 + 50 * f)))
        p.drawEllipse(QPointF(cx, cy), 52.0 + 16.0 * f, 52.0 + 16.0 * f)
        p.setBrush(QColor(204, 229, 255, int(130 + 60 * f)))
        p.drawEllipse(QPointF(cx, cy), 41.0 + 11.0 * f, 41.0 + 11.0 * f)

        r_core = 32.0 + 8.0 * f
        grad = QLinearGradient(QPointF(cx - r_core, cy + r_core), QPointF(cx + r_core, cy - r_core))
        grad.setColorAt(0.0, QColor("#6ffbbe"))
        grad.setColorAt(1.0, QColor("#93ccff"))
        p.setBrush(grad)
        p.drawEllipse(QPointF(cx, cy), r_core, r_core)

        # Minimalist air/breeze icon
        p.setPen(QPen(QColor("#006c49"), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        for dy, x1, x2, curl in ((-5, -11, 6, -6), (7, -9, 4, 5)):
            path = QPainterPath(QPointF(cx + x1, cy + dy))
            path.lineTo(cx + x2, cy + dy)
            path.cubicTo(cx + x2 + 5, cy + dy, cx + x2 + 5, cy + dy + curl, cx + x2, cy + dy + curl)
            p.drawPath(path)
        p.drawLine(QPointF(cx - 13, cy + 1), QPointF(cx + 10, cy + 1))

        # Status pill ("• INSPIRE..." / "• EXPIRE..." / "• BRAVO !")
        pill_rect = QRectF(cx - 61.0, 138.0, 122.0, 26.0)
        pill = QPainterPath()
        pill.addRoundedRect(pill_rect, 13.0, 13.0)
        p.setPen(QPen(QColor(216, 227, 251, 210), 1.0))
        p.setBrush(QColor(255, 255, 255, 245))
        p.drawPath(pill)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#006c49"))
        p.drawEllipse(QPointF(pill_rect.x() + 18.0, pill_rect.center().y()), 3.8, 3.8)
        font = QFont(ui_font_family(), 10)
        font.setBold(True)
        p.setFont(font)
        p.setPen(QColor("#006c49"))
        p.drawText(
            QRectF(pill_rect.x() + 26.0, pill_rect.y(), 88.0, 26.0),
            Qt.AlignmentFlag.AlignCenter,
            self._phase,
        )
        p.end()


class FullscreenBlurBackdrop(QWidget):
    """Blocking full-monitor frosted blur veil for secondary displays."""

    def __init__(self, payload: MonitorBlurPayload) -> None:
        super().__init__()
        self._allow_close = False
        self._configured = False
        self.setWindowFlags(_blocking_window_flags())
        self._qimg, self._raw_bytes = _make_qimage(payload.blurred_rgb)
        self.setGeometry(payload.x, payload.y, payload.width, payload.height)

    def show_blocking(self) -> None:
        self.show()
        if not self._configured:
            apply_capture_exclusion(
                int(self.winId()),
                platform_name=QGuiApplication.platformName(),
                click_through=False,
                window_level=25,
            )
            self._configured = True
        self.raise_()
        self.update()

    def allow_and_close(self) -> None:
        self._allow_close = True
        self.hide()
        self.close()

    def closeEvent(self, event: object) -> None:  # noqa: N802
        event.accept() if self._allow_close else event.ignore()  # type: ignore[attr-defined]

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        event.accept()

    def paintEvent(self, event: object) -> None:  # noqa: N802
        _paint_frosted_backdrop(self, self._qimg)


class CalmingModal(QWidget):
    """Full-screen frosted modal centering the Stitch calming card & Parent PIN keypad."""

    quit_clicked = Signal()
    grace_clicked = Signal()
    parent_pin_clicked = Signal()
    pin_verified = Signal(str)  # "bypass" or "unlock"
    pin_bruteforce_detected = Signal()

    def __init__(
        self,
        pin_manager: ParentPinManager | None = None,
        has_external_pin_handler: bool = False,
    ) -> None:
        super().__init__()
        self._allow_close = False
        self._has_external_pin_handler = has_external_pin_handler
        self._pin_manager = pin_manager or ParentPinManager()
        self._configured = False
        self._current_escalation = "none"
        self._current_bypass_minutes = 15
        self._current_app_name = ""
        self._backdrop_qimg: QImage | None = None
        self._backdrop_raw: bytes = b""

        self.setWindowFlags(_blocking_window_flags())
        self.setStyleSheet(build_modal_qss())
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)

        self._card = QFrame(self)
        self._card.setObjectName("calmingCard")
        self._card.setFixedWidth(596)

        card_layout = QVBoxLayout(self._card)
        card_layout.setContentsMargins(36, 26, 36, 24)
        self._stack = QStackedWidget(self._card)
        self._main_page = self._build_main_page()
        self.pin_keypad = PinKeypadWidget(self._pin_manager)
        self.pin_keypad.back_requested.connect(self.show_main_view)
        self.pin_keypad.pin_verified.connect(self.pin_verified.emit)
        self.pin_keypad.bruteforce_detected.connect(self.pin_bruteforce_detected.emit)
        self.back_from_pin_button = self.pin_keypad.back_button

        self._stack.addWidget(self._main_page)
        self._stack.addWidget(self.pin_keypad)
        card_layout.addWidget(self._stack)

        # Dead-center alignment on the full screen without manual coordinate math.
        root.addWidget(self._card, alignment=Qt.AlignmentFlag.AlignCenter)

    def _build_main_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        mascot = QSvgWidget()
        mascot.load(QByteArray(SHIELD_MASCOT_SVG))
        mascot.setFixedSize(96, 84)
        layout.addWidget(mascot, alignment=Qt.AlignmentFlag.AlignHCenter)

        self._title_label = QLabel("Oups ! Faisons une petite pause 🌿")
        self._title_label.setObjectName("modalTitle")
        self._title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._title_label)

        subtitle = QLabel(
            "Ce contenu n'est pas adapté pour ton âge. Pas d'inquiétude, "
            "c'est tout à fait normal de faire une pause ! Tu peux souffler un instant "
            "ou choisir comment continuer."
        )
        subtitle.setObjectName("modalSubtitle")
        subtitle.setWordWrap(True)
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(subtitle)

        self._category_pill = QLabel("Bouclier actif • Contenu sensible")
        self._category_pill.setObjectName("categoryPill")
        self._category_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._category_pill, alignment=Qt.AlignmentFlag.AlignHCenter)

        # Gentle Warm Peach reminder shown only on repeat app alert or global 5s cap
        self.repeat_notice_label = QLabel("")
        self.repeat_notice_label.setObjectName("repeatNotice")
        self.repeat_notice_label.setWordWrap(True)
        self.repeat_notice_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.repeat_notice_label.hide()
        layout.addWidget(self.repeat_notice_label)

        # Breathing & mindfulness module (Stitch 0012bd8e)
        box = QFrame()
        box.setObjectName("breathingBox")
        box_layout = QVBoxLayout(box)
        box_layout.setContentsMargins(24, 14, 24, 18)
        box_layout.setSpacing(10)

        self._breathing_sphere = _BreathingSphereWidget()
        self._breathing_sphere.progress_updated.connect(self._on_breathing_progress)
        box_layout.addWidget(self._breathing_sphere, alignment=Qt.AlignmentFlag.AlignHCenter)

        timer_row = QHBoxLayout()
        timer_row.setContentsMargins(24, 0, 24, 0)
        hint = QLabel("⏱ Temps d'apaisement")
        hint.setObjectName("timerHint")
        self._countdown_label = QLabel("1:00 / 1:00")
        self._countdown_label.setObjectName("timerValue")
        timer_row.addWidget(hint)
        timer_row.addStretch(1)
        timer_row.addWidget(self._countdown_label)
        box_layout.addLayout(timer_row)

        self._progress_bar = QProgressBar()
        self._progress_bar.setObjectName("calmProgress")
        self._progress_bar.setRange(0, BREATHING_TOTAL_SECONDS)
        self._progress_bar.setTextVisible(False)
        bar_row = QHBoxLayout()
        bar_row.setContentsMargins(24, 0, 24, 0)
        bar_row.addWidget(self._progress_bar)
        box_layout.addLayout(bar_row)
        layout.addWidget(box)

        # Dual central buttons: Quitter / Fermer l'onglet + 5 s pour quitter
        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
        self.quit_button = QPushButton("Quitter l'application")
        self.quit_button.setObjectName("primaryQuitBtn")
        self.quit_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.quit_button.setMinimumHeight(54)
        self.quit_button.clicked.connect(self.quit_clicked.emit)

        self.grace_button = QPushButton("5 s pour quitter (2 essais)")
        self.grace_button.setObjectName("graceBtn")
        self.grace_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.grace_button.setMinimumHeight(54)
        self.grace_button.clicked.connect(self.grace_clicked.emit)

        btn_row.addWidget(self.quit_button, stretch=1)
        btn_row.addWidget(self.grace_button, stretch=1)
        layout.addLayout(btn_row)

        # Exclusive CTA shown when escalation_level == "parent_locked" (PIN required)
        self.parent_unlock_button = QPushButton("🔒  Déverrouiller avec le Code Parent (PIN)")
        self.parent_unlock_button.setObjectName("parentUnlockBtn")
        self.parent_unlock_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.parent_unlock_button.setMinimumHeight(54)
        self.parent_unlock_button.clicked.connect(self._on_parent_pin_clicked)
        self.parent_unlock_button.hide()
        layout.addWidget(self.parent_unlock_button)

        # Parent PIN hook (US 2.2)
        self.parent_pin_button = QPushButton("🔒  Demander l'aide d'un parent (Code PIN)")
        self.parent_pin_button.setObjectName("parentPinBtn")
        self.parent_pin_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.parent_pin_button.clicked.connect(self._on_parent_pin_clicked)
        layout.addWidget(self.parent_pin_button, alignment=Qt.AlignmentFlag.AlignHCenter)

        watermark = QLabel("🛡️ Bouclier Intelligent SafeVision • Protection active & bienveillante")
        watermark.setObjectName("watermark")
        watermark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(watermark)
        return page

    @Slot(int, int)
    def _on_breathing_progress(self, elapsed: int, total: int) -> None:
        rem = max(0, total - elapsed)
        self._progress_bar.setValue(min(total, elapsed))
        if rem == 0:
            self._countdown_label.setText("Terminé ! Prends ton temps 🌟")
        else:
            self._countdown_label.setText(f"{rem // 60}:{rem % 60:02d} / 1:00")

    def _on_parent_pin_clicked(self) -> None:
        self.parent_pin_clicked.emit()
        if not self._has_external_pin_handler:
            mode = "unlock" if self._current_escalation == "parent_locked" else "bypass"
            self.pin_keypad.prepare(
                mode=mode,
                bypass_minutes=self._current_bypass_minutes,
                app_name=self._current_app_name,
            )
            self._stack.setCurrentWidget(self.pin_keypad)

    def show_main_view(self) -> None:
        self._stack.setCurrentWidget(self._main_page)

    def set_backdrop(self, monitor_blur: MonitorBlurPayload | None) -> None:
        if monitor_blur is None:
            self._backdrop_qimg = None
            self._backdrop_raw = b""
            screen = QApplication.primaryScreen()
            if screen is not None:
                self.setGeometry(screen.geometry())
            return
        self._backdrop_qimg, self._backdrop_raw = _make_qimage(monitor_blur.blurred_rgb)
        self.setGeometry(
            monitor_blur.x, monitor_blur.y, monitor_blur.width, monitor_blur.height
        )

    def configure_for_incident(self, payload: AlertModalPayload) -> None:
        self._stack.setCurrentWidget(self._main_page)
        self._current_escalation = payload.escalation_level
        self._current_bypass_minutes = max(1, int(payload.bypass_minutes))
        self._current_app_name = payload.app_name
        cat = format_category_label_fr(payload.category)
        suffix = f" ({payload.app_name})" if payload.app_name else ""
        self._category_pill.setText(f"Bouclier actif • {cat}{suffix}")

        is_browser = bool(payload.app_name and is_browser_app(payload.app_name))
        self.quit_button.setText("Fermer l'onglet" if is_browser else "Quitter l'application")

        sec = max(1, int(payload.grace_duration_seconds))
        rem = payload.grace_attempts_remaining

        if payload.escalation_level == "parent_locked":
            self._title_label.setText("Petite pause avec un parent 🔒")
            self.repeat_notice_label.setText(
                "📩 Un message vient d'être envoyé pour prévenir tes parents (sans aucune image). "
                "Demande à un parent d'entrer son code PIN pour déverrouiller l'écran et "
                "reprendre tranquillement."
            )
            self.repeat_notice_label.show()
            self.quit_button.hide()
            self.grace_button.hide()
            self.parent_pin_button.hide()
            self.parent_unlock_button.show()
            self._breathing_sphere.start_session()
            return

        self._title_label.setText("Oups ! Faisons une petite pause 🌿")
        self.quit_button.show()
        self.grace_button.show()
        self.parent_pin_button.show()
        self.parent_unlock_button.hide()

        if payload.escalation_level == "warning":
            self.repeat_notice_label.setText(
                "🧡 Petit rappel important : on vient de repérer plusieurs images pas "
                "adaptées en peu de temps. À la prochaine alerte, un parent sera prévenu "
                "pour en parler avec toi, et son code PIN sera nécessaire pour continuer."
            )
            self.repeat_notice_label.show()
            if rem > 0:
                self.grace_button.setEnabled(True)
                self.grace_button.setText(f"{sec} s pour quitter ({rem} {'essai' if rem == 1 else 'essais'})")
            else:
                self.grace_button.setEnabled(False)
                self.grace_button.setText("Délai 5 s en pause")
        elif payload.grace_block_reason == "repeat_app":
            app_ref = f" dans {payload.app_name}" if payload.app_name else " dans cette application"
            self.repeat_notice_label.setText(
                f"💛 Petit rappel : ça fait plusieurs fois qu'on repère des images pas "
                f"adaptées{app_ref}. Pour te protéger tranquillement, le délai de {sec} s "
                f"fait une pause ici — ferme l'application ou viens en parler avec un parent !"
            )
            self.repeat_notice_label.show()
            self.grace_button.setEnabled(False)
            self.grace_button.setText("Délai 5 s en pause")
        elif payload.grace_block_reason == "global_cap" or rem <= 0:
            self.repeat_notice_label.setText(
                f"💛 Petit rappel : tu as déjà utilisé tes {payload.max_grace_attempts} essais "
                f"rapides. Prends un instant pour souffler, ferme l'application ou appelle un "
                f"parent si besoin !"
            )
            self.repeat_notice_label.show()
            self.grace_button.setEnabled(False)
            self.grace_button.setText("Essais 5 s utilisés")
        else:
            self.repeat_notice_label.hide()
            self.grace_button.setEnabled(True)
            self.grace_button.setText(f"{sec} s pour quitter ({rem} {'essai' if rem == 1 else 'essais'})")

        self._breathing_sphere.start_session()

    def show_centered(self) -> None:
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
        self.activateWindow()
        self.update()

    def hide_modal(self) -> None:
        self._breathing_sphere.stop_session()
        self.pin_keypad.stop_timers()
        if self.isVisible():
            self.hide()

    def allow_and_close(self) -> None:
        self._allow_close = True
        self._breathing_sphere.stop_session()
        self.pin_keypad.stop_timers()
        self.hide()
        self.close()

    def paintEvent(self, event: object) -> None:  # noqa: N802
        _paint_frosted_backdrop(self, self._backdrop_qimg)

    def closeEvent(self, event: object) -> None:  # noqa: N802
        event.accept() if self._allow_close else event.ignore()  # type: ignore[attr-defined]

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        mods = event.modifiers() & (
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier
        )
        if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_F4) or (
            mods and event.key() in (Qt.Key.Key_W, Qt.Key.Key_Q)
        ):
            event.accept()
            return
        if self._stack.currentWidget() is self.pin_keypad and self.pin_keypad.handle_key(
            event.key(), event.text()
        ):
            event.accept()
            return
        super().keyPressEvent(event)


class GraceCountdownBadge(QWidget):
    """Discreet click-through corner countdown pill shown during GRACE_5S."""

    def __init__(self) -> None:
        super().__init__()
        self._configured = False
        flags = (
            _blocking_window_flags()
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setStyleSheet(build_modal_qss())

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        self._label = QLabel("🌿 5 s pour quitter l'image...")
        self._label.setObjectName("graceBadgeLabel")
        layout.addWidget(self._label)

    def show_seconds(self, seconds: int) -> None:
        self._label.setText(f"🌿 {max(1, int(seconds))} s pour changer d'image ou fermer l'onglet...")
        self.adjustSize()
        screen = QApplication.primaryScreen()
        if screen is not None:
            geom = screen.availableGeometry()
            self.move(geom.x() + geom.width() - self.width() - 24, geom.y() + 20)
        if not self.isVisible():
            self.show()
            if not self._configured:
                apply_capture_exclusion(
                    int(self.winId()),
                    platform_name=QGuiApplication.platformName(),
                    click_through=True,
                    window_level=26,
                )
                self._configured = True
            self.raise_()


class CalmingInterruptionUI(QObject):
    """Main-thread Qt coordinator for modal, backdrops, 5s badge & 15-min bypass badge."""

    quit_requested = Signal()
    grace_requested = Signal()
    parent_pin_requested = Signal()
    pin_verified = Signal(str)
    pin_bruteforce_detected = Signal()
    bypass_reactivate_requested = Signal()

    def __init__(
        self,
        pin_manager: ParentPinManager | None = None,
        has_external_pin_handler: bool = False,
    ) -> None:
        super().__init__()
        self._backdrops: list[FullscreenBlurBackdrop] = []
        self.modal = CalmingModal(
            pin_manager=pin_manager,
            has_external_pin_handler=has_external_pin_handler,
        )
        self.grace_badge = GraceCountdownBadge()
        self.bypass_badge = ParentBypassBadge()

        self.modal.quit_clicked.connect(self.quit_requested.emit)
        self.modal.grace_clicked.connect(self.grace_requested.emit)
        self.modal.parent_pin_clicked.connect(self.parent_pin_requested.emit)
        self.modal.pin_verified.connect(self.pin_verified.emit)
        self.modal.pin_bruteforce_detected.connect(self.pin_bruteforce_detected.emit)
        self.bypass_badge.reactivate_requested.connect(self.bypass_reactivate_requested.emit)

    def _clear_backdrops(self) -> None:
        for backdrop in self._backdrops:
            backdrop.allow_and_close()
            backdrop.deleteLater()
        self._backdrops.clear()

    @Slot(object)
    def show_alert(self, payload: AlertModalPayload) -> None:
        """Cover primary display with modal+blur and secondary displays with blur backdrops."""
        self.grace_badge.hide()
        self.bypass_badge.hide()
        self._clear_backdrops()

        primary_blur = payload.monitor_blurs[0] if payload.monitor_blurs else None
        for extra_blur in payload.monitor_blurs[1:]:
            backdrop = FullscreenBlurBackdrop(extra_blur)
            backdrop.show_blocking()
            self._backdrops.append(backdrop)

        self.modal.set_backdrop(primary_blur)
        self.modal.configure_for_incident(payload)
        self.modal.show_centered()

    @Slot(int)
    def show_grace_countdown(self, seconds: int) -> None:
        self.modal.hide_modal()
        self.bypass_badge.hide()
        self._clear_backdrops()
        self.grace_badge.show_seconds(seconds)

    @Slot(int)
    def update_grace_countdown(self, seconds: int) -> None:
        if self.grace_badge.isVisible():
            self.grace_badge.show_seconds(seconds)

    @Slot(int, str)
    def show_bypass_badge(self, seconds_remaining: int, scope_label: str = "") -> None:
        self.modal.hide_modal()
        self.grace_badge.hide()
        self._clear_backdrops()
        self.bypass_badge.show_remaining(seconds_remaining, scope_label=scope_label)

    @Slot(int, str)
    def update_bypass_badge(self, seconds_remaining: int, scope_label: str = "") -> None:
        if self.bypass_badge.isVisible():
            self.bypass_badge.show_remaining(seconds_remaining, scope_label=scope_label)

    @Slot()
    def hide_bypass_badge(self) -> None:
        if self.bypass_badge.isVisible():
            self.bypass_badge.hide()

    @Slot()
    def hide_all(self) -> None:
        self.modal.hide_modal()
        self.grace_badge.hide()
        self.bypass_badge.hide()
        self._clear_backdrops()

    def shutdown(self) -> None:
        self.grace_badge.hide()
        self.grace_badge.close()
        self.bypass_badge.hide()
        self.bypass_badge.close()
        self.modal.allow_and_close()
        self._clear_backdrops()

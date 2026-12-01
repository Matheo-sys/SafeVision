"""Cross-platform blur overlay (Windows, macOS, Linux) via PySide6.

Supports two rendering modes without touching disk:
1. Active-window blur (default product behavior, US 1.3): moves the click-through
   overlay directly onto the focused application window rectangle (multi-monitor
   compatible) with a calm, non-punitive SafeVision message.
2. Localized region patches (`--fullscreen-scan` / `--zones`): renders blurred
   sub-rectangles over the primary display for diagnostic testing.
"""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from core.base import RegionBox
from numpy.typing import NDArray
from PIL import Image, ImageFilter

DEFAULT_BLUR_RADIUS: float = 22.0
WINDOW_BLUR_RADIUS: float = 28.0

_CATEGORY_LABELS_FR: dict[str, str] = {
    "adult": "Contenu réservé aux adultes",
    "adult_explicit": "Contenu réservé aux adultes",
    "adult_suggestive": "Contenu inadapté",
    "violence": "Scène violente",
    "gore": "Image choquante",
}


@dataclass(frozen=True)
class BlurPatch:
    """In-RAM blurred image patch paired with its normalized screen RegionBox."""

    region: RegionBox
    blurred_rgb: NDArray[np.uint8]


@dataclass(frozen=True)
class WindowBlurPayload:
    """In-RAM blurred snapshot and exact screen geometry of the active window."""

    x: int
    y: int
    width: int
    height: int
    blurred_rgb: NDArray[np.uint8]
    category: str
    score: float
    app_name: str = ""


def format_category_label_fr(category: str) -> str:
    """Translate an internal English risk category into a calm French UI label."""
    return _CATEGORY_LABELS_FR.get(category, "Contenu sensible")


def build_blurred_region_patch(
    frame_rgb: NDArray[np.uint8],
    region: RegionBox,
    blur_radius: float = DEFAULT_BLUR_RADIUS,
) -> BlurPatch:
    """Crop and Gaussian-blur only the unsafe region in RAM (zero disk I/O)."""
    height, width = frame_rgb.shape[:2]
    x1 = max(0, min(width - 1, int(round(region["x"] * width))))
    y1 = max(0, min(height - 1, int(round(region["y"] * height))))
    x2 = max(x1 + 1, min(width, int(round((region["x"] + region["w"]) * width))))
    y2 = max(y1 + 1, min(height, int(round((region["y"] + region["h"]) * height))))

    crop = Image.fromarray(frame_rgb[y1:y2, x1:x2], mode="RGB")
    # Downscale large crops slightly before blurring to keep GaussianBlur < 2 ms.
    if crop.width > 320 or crop.height > 320:
        crop.thumbnail((320, 320), Image.Resampling.BILINEAR)
    blurred = crop.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return BlurPatch(
        region=region,
        blurred_rgb=np.ascontiguousarray(np.asarray(blurred, dtype=np.uint8)),
    )


def build_window_blur_payload(
    frame_rgb: NDArray[np.uint8],
    geometry: tuple[int, int, int, int],
    category: str,
    score: float,
    app_name: str = "",
    blur_radius: float = WINDOW_BLUR_RADIUS,
) -> WindowBlurPayload:
    """Gaussian-blur an active window capture strictly in RAM (< 2 ms)."""
    img = Image.fromarray(frame_rgb, mode="RGB")
    if img.width > 320 or img.height > 320:
        img.thumbnail((320, 320), Image.Resampling.BILINEAR)
    blurred = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    x, y, width, height = geometry
    return WindowBlurPayload(
        x=x,
        y=y,
        width=width,
        height=height,
        blurred_rgb=np.ascontiguousarray(np.asarray(blurred, dtype=np.uint8)),
        category=category,
        score=score,
        app_name=app_name,
    )


def apply_capture_exclusion(win_id: int, platform_name: str = "") -> bool:
    """Exclude the overlay window from OS screen capture so mss avoids flickering.

    Returns True when native OS capture exclusion is active (macOS / Windows),
    or False on platforms requiring a hide/show fallback around capture (Linux/offscreen).
    """
    if not win_id:
        return False

    if sys.platform == "win32" and platform_name in ("", "windows"):
        try:
            wda_exclude_from_capture = 0x00000011
            ok = ctypes.windll.user32.SetWindowDisplayAffinity(  # type: ignore[attr-defined]
                ctypes.c_void_p(win_id),
                ctypes.c_uint(wda_exclude_from_capture),
            )
            return bool(ok)
        except Exception:
            return False

    if sys.platform == "darwin" and platform_name in ("", "cocoa"):
        try:
            libobjc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
            sel_register = libobjc.sel_registerName
            sel_register.argtypes = [ctypes.c_char_p]
            sel_register.restype = ctypes.c_void_p

            # Explicit CFUNCTYPE wrappers avoid arm64 variadic ABI issues on objc_msgSend.
            msg_send_ptr = ctypes.CFUNCTYPE(
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
            )(("objc_msgSend", libobjc))
            msg_send_ulong = ctypes.CFUNCTYPE(
                None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong
            )(("objc_msgSend", libobjc))
            msg_send_long = ctypes.CFUNCTYPE(
                None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long
            )(("objc_msgSend", libobjc))
            msg_send_bool = ctypes.CFUNCTYPE(
                None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool
            )(("objc_msgSend", libobjc))

            ns_view = ctypes.c_void_p(win_id)
            ns_window = msg_send_ptr(ns_view, sel_register(b"window"))
            if not ns_window:
                return False

            # NSWindowSharingNone (0) hides the overlay from mss/CGWindowListCreateImage
            # while keeping it visible to the user's eyes.
            msg_send_ulong(ns_window, sel_register(b"setSharingType:"), 0)

            # Keep visible even when Safari/Chrome/Roblox/Preview is the active app.
            msg_send_bool(ns_window, sel_register(b"setHidesOnDeactivate:"), False)

            # Native click-through so switching images/tabs works seamlessly under the blur.
            msg_send_bool(ns_window, sel_register(b"setIgnoresMouseEvents:"), True)

            # Float above normal & fullscreen windows (NSStatusWindowLevel = 25).
            msg_send_long(ns_window, sel_register(b"setLevel:"), 25)

            # Allow overlay above fullscreen apps & across Spaces (CanJoinAllSpaces | FullScreenAuxiliary).
            behavior = (1 << 0) | (1 << 8)
            msg_send_ulong(
                ns_window,
                sel_register(b"setCollectionBehavior:"),
                behavior,
            )
            return True
        except Exception:
            return False

    return False


class LocalizedBlurOverlay:
    """Transparent click-through PySide6 overlay for active-window or region blur."""

    def __init__(self, show_labels: bool = True, box_only: bool = False) -> None:
        from PySide6.QtCore import QRectF, Qt, Slot
        from PySide6.QtGui import (
            QColor,
            QFont,
            QImage,
            QPainter,
            QPainterPath,
            QPen,
        )
        from PySide6.QtWidgets import QApplication, QWidget

        self._show_labels = show_labels
        self._box_only = box_only
        self._patches: list[tuple[RegionBox, QImage, bytes]] = []
        self._window_blur: tuple[WindowBlurPayload, QImage, bytes] | None = None
        self.capture_excluded: bool = False

        outer = self

        class _OverlayWidget(QWidget):
            def __init__(self) -> None:
                super().__init__()
                flags = (
                    Qt.WindowType.FramelessWindowHint
                    | Qt.WindowType.WindowStaysOnTopHint
                    | Qt.WindowType.WindowTransparentForInput
                    | Qt.WindowType.WindowDoesNotAcceptFocus
                )
                # Qt.WindowType.Tool hides the taskbar entry on Windows/Linux, but on
                # macOS it creates an NSPanel that auto-hides whenever another app has focus.
                if sys.platform != "darwin":
                    flags |= Qt.WindowType.Tool
                self.setWindowFlags(flags)
                self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
                self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
                self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

                screen = QApplication.primaryScreen()
                if screen is not None:
                    self.setGeometry(screen.geometry())

            @Slot(object)
            def apply_patches(self, patches: Sequence[BlurPatch]) -> None:
                """Main-thread Qt slot updating blurred screen regions safely."""
                outer.set_patches(patches)

            @Slot(object)
            def apply_window_blur(self, payload: WindowBlurPayload | None) -> None:
                """Main-thread Qt slot blurring (or clearing) the active window safely."""
                outer.set_window_blur(payload)

            @Slot(object)
            def reposition_window_blur(self, geometry: tuple[int, int, int, int]) -> None:
                """Main-thread Qt slot following a moved/resized blurred window without re-blurring."""
                outer.reposition_window_blur(geometry)

            @Slot(object)
            def hide_for_capture(self, ack_callback: object) -> None:
                """Main-thread Qt slot hiding the overlay briefly on Linux X11."""
                if self.isVisible():
                    self.hide()
                    QApplication.processEvents()
                if callable(ack_callback):
                    ack_callback()

            @Slot()
            def restore_after_capture(self) -> None:
                """Main-thread Qt slot restoring the overlay after capture."""
                if (outer._patches or outer._window_blur is not None) and not self.isVisible():
                    self.show()

            def _paint_window_blur(self, painter: QPainter) -> None:
                assert outer._window_blur is not None
                payload, qimg, _buf = outer._window_blur
                rect = QRectF(0.0, 0.0, float(self.width()), float(self.height()))
                if rect.width() < 12.0 or rect.height() < 12.0:
                    return

                inset = rect.adjusted(1.5, 1.5, -1.5, -1.5)
                path = QPainterPath()
                path.addRoundedRect(inset, 12.0, 12.0)

                painter.save()
                painter.setClipPath(path)
                if outer._box_only:
                    painter.fillPath(path, QColor(255, 140, 75, 36))
                else:
                    painter.drawImage(inset, qimg)
                    # Calm frosted veil aligned with SafeVision's reassuring UX philosophy.
                    painter.fillPath(path, QColor(18, 26, 40, 145))
                painter.restore()

                border_color = (
                    QColor(255, 110, 80, 235)
                    if outer._box_only
                    else QColor(120, 195, 255, 200)
                )
                painter.setPen(QPen(border_color, 2.5))
                painter.drawPath(path)

                if outer._show_labels and rect.width() >= 220 and rect.height() >= 90:
                    card_w = min(420.0, rect.width() - 32.0)
                    card_h = 74.0 if rect.height() >= 140 else 44.0
                    card_rect = QRectF(
                        (rect.width() - card_w) / 2.0,
                        (rect.height() - card_h) / 2.0,
                        card_w,
                        card_h,
                    )
                    card_path = QPainterPath()
                    card_path.addRoundedRect(card_rect, 14.0, 14.0)
                    painter.fillPath(card_path, QColor(14, 22, 36, 215))
                    painter.setPen(QPen(QColor(130, 205, 255, 160), 1.5))
                    painter.drawPath(card_path)

                    title_font = QFont("Helvetica", 12)
                    title_font.setBold(True)
                    painter.setFont(title_font)
                    painter.setPen(QColor(245, 249, 255, 245))
                    title = f"SafeVision • {format_category_label_fr(payload.category)}"

                    if card_h >= 70.0:
                        title_rect = QRectF(card_rect.x() + 12, card_rect.y() + 10, card_w - 24, 26)
                        painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, title)

                        sub_font = QFont("Helvetica", 10)
                        painter.setFont(sub_font)
                        painter.setPen(QColor(195, 215, 238, 225))
                        subtitle = "Change d'image ou de fenêtre pour reprendre sereinement."
                        sub_rect = QRectF(card_rect.x() + 12, card_rect.y() + 40, card_w - 24, 24)
                        painter.drawText(sub_rect, Qt.AlignmentFlag.AlignCenter, subtitle)
                    else:
                        painter.drawText(card_rect, Qt.AlignmentFlag.AlignCenter, title)

            def paintEvent(self, event: object) -> None:  # noqa: N802
                if outer._window_blur is None and not outer._patches:
                    return

                painter = QPainter(self)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

                if outer._window_blur is not None:
                    self._paint_window_blur(painter)
                    painter.end()
                    return

                win_w = float(self.width())
                win_h = float(self.height())

                for region, qimg, _buf in outer._patches:
                    rect = QRectF(
                        region["x"] * win_w,
                        region["y"] * win_h,
                        region["w"] * win_w,
                        region["h"] * win_h,
                    )
                    if rect.width() < 6.0 or rect.height() < 6.0:
                        continue
                    rect = rect.adjusted(2.0, 2.0, -2.0, -2.0)

                    path = QPainterPath()
                    path.addRoundedRect(rect, 10.0, 10.0)

                    painter.save()
                    painter.setClipPath(path)
                    if outer._box_only:
                        painter.fillPath(path, QColor(255, 90, 70, 32))
                    else:
                        painter.drawImage(rect, qimg)
                        painter.fillPath(path, QColor(20, 28, 40, 105))
                    painter.restore()

                    border_color = (
                        QColor(255, 95, 75, 235)
                        if outer._box_only
                        else QColor(255, 165, 80, 225)
                    )
                    painter.setPen(QPen(border_color, 2.5))
                    painter.drawPath(path)

                    if outer._show_labels and rect.width() >= 70 and rect.height() >= 28:
                        label = f"{region['category']} ({region['score']:.2f})"
                        font = QFont("Helvetica", 9)
                        font.setBold(True)
                        painter.setFont(font)
                        badge_h = min(22.0, rect.height())
                        badge_rect = QRectF(rect.x() + 4.0, rect.y() + 4.0, rect.width() - 8.0, badge_h)
                        painter.fillRect(badge_rect, QColor(15, 20, 30, 180))
                        painter.setPen(QColor(255, 255, 255, 240))
                        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, label)

                painter.end()

        self._QImage = QImage
        self._QApplication = QApplication
        self.widget = _OverlayWidget()

    def ensure_capture_exclusion(self, force: bool = False) -> bool:
        """Apply native OS capture exclusion and floating window attributes."""
        if force or not self.capture_excluded:
            from PySide6.QtGui import QGuiApplication

            platform_name = QGuiApplication.platformName()
            self.capture_excluded = apply_capture_exclusion(
                int(self.widget.winId()),
                platform_name=platform_name,
            )
        return self.capture_excluded

    def _to_qimage(self, arr: NDArray[np.uint8]) -> tuple[object, bytes]:
        h, w = arr.shape[:2]
        raw_bytes = arr.tobytes()
        qimg = self._QImage(
            raw_bytes,
            w,
            h,
            3 * w,
            self._QImage.Format.Format_RGB888,
        )
        return qimg, raw_bytes

    def set_window_blur(self, payload: WindowBlurPayload | None) -> None:
        """Cover exactly the active window rectangle with a blurred overlay (or hide)."""
        self._patches = []
        if payload is None:
            self._window_blur = None
            if self.widget.isVisible():
                self.widget.hide()
            return

        qimg, raw_bytes = self._to_qimage(payload.blurred_rgb)
        self._window_blur = (payload, qimg, raw_bytes)  # type: ignore[assignment]
        self.widget.setGeometry(payload.x, payload.y, payload.width, payload.height)
        if not self.widget.isVisible():
            self.widget.show()
            self.ensure_capture_exclusion(force=True)
            self.widget.raise_()
        self.widget.update()

    def reposition_window_blur(self, geometry: tuple[int, int, int, int]) -> None:
        """Update only the overlay coordinates when the blurred window moves or resizes."""
        if self._window_blur is None:
            return
        x, y, width, height = geometry
        cur = self.widget.geometry()
        if (cur.x(), cur.y(), cur.width(), cur.height()) != (x, y, width, height):
            self.widget.setGeometry(x, y, width, height)
            self.widget.update()

    def set_patches(self, patches: Sequence[BlurPatch]) -> None:
        """Update localized region patches over the primary display (hides when empty)."""
        self._window_blur = None
        converted: list[tuple[RegionBox, object, bytes]] = []
        for patch in patches:
            qimg, raw_bytes = self._to_qimage(patch.blurred_rgb)
            converted.append((patch.region, qimg, raw_bytes))

        self._patches = converted  # type: ignore[assignment]
        if self._patches:
            screen = self._QApplication.primaryScreen()
            if screen is not None:
                self.widget.setGeometry(screen.geometry())
            if not self.widget.isVisible():
                self.widget.show()
                self.ensure_capture_exclusion(force=True)
                self.widget.raise_()
            self.widget.update()
        else:
            if self.widget.isVisible():
                self.widget.hide()

    def clear(self) -> None:
        """Remove all blur overlays immediately."""
        self._window_blur = None
        self._patches = []
        if self.widget.isVisible():
            self.widget.hide()

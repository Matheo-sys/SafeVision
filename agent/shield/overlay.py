"""Cross-platform localized blur overlay (Windows, macOS, Linux) via PySide6.

Renders a Gaussian blur strictly over the detected RegionBox rectangles while
leaving the rest of the screen sharp, visible, and fully click-through.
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


@dataclass(frozen=True)
class BlurPatch:
    """In-RAM blurred image patch paired with its normalized screen RegionBox."""

    region: RegionBox
    blurred_rgb: NDArray[np.uint8]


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

            # Keep visible even when Safari/Chrome/Roblox/Terminal is the active app.
            msg_send_bool(ns_window, sel_register(b"setHidesOnDeactivate:"), False)

            # Native click-through so scrolling/clicking works seamlessly under blurred areas.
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
    """Transparent click-through PySide6 overlay blurring only alert regions."""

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
                if outer._patches and not self.isVisible():
                    self.show()

            def paintEvent(self, event: object) -> None:  # noqa: N802
                if not outer._patches:
                    return

                painter = QPainter(self)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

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
                    # Subtle 2 px inset keeps adjacent distinct boxes visually crisp.
                    rect = rect.adjusted(2.0, 2.0, -2.0, -2.0)

                    path = QPainterPath()
                    path.addRoundedRect(rect, 10.0, 10.0)

                    painter.save()
                    painter.setClipPath(path)
                    if outer._box_only:
                        painter.fillPath(path, QColor(255, 90, 70, 32))
                    else:
                        painter.drawImage(rect, qimg)
                        # Gentle frosted veil matching SafeVision's calm UX philosophy.
                        painter.fillPath(path, QColor(20, 28, 40, 105))
                    painter.restore()

                    # Crisp frame so even tiny 12.5%x12.5% squares are clearly visible during testing.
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

    def set_patches(self, patches: Sequence[BlurPatch]) -> None:
        """Update the blurred rectangles on screen (hides cleanly when safe)."""
        converted: list[tuple[RegionBox, object, bytes]] = []
        for patch in patches:
            arr = patch.blurred_rgb
            h, w = arr.shape[:2]
            raw_bytes = arr.tobytes()
            qimg = self._QImage(
                raw_bytes,
                w,
                h,
                3 * w,
                self._QImage.Format.Format_RGB888,
            )
            converted.append((patch.region, qimg, raw_bytes))

        self._patches = converted  # type: ignore[assignment]
        if self._patches:
            if not self.widget.isVisible():
                self.widget.show()
                self.ensure_capture_exclusion(force=True)
                self.widget.raise_()
            self.widget.update()
        else:
            if self.widget.isVisible():
                self.widget.hide()

    def clear(self) -> None:
        """Remove all blur regions immediately."""
        self.set_patches([])

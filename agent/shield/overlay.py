"""Cross-platform blur overlay (Windows, macOS, Linux) via PySide6.

Supports three rendering modes without touching disk:
1. Multi-window blur (default product behavior, ADR-017): maintains one
   lightweight click-through QWidget per unsafe visible window across all
   monitors, clipping out higher Z-order safe windows via QRegion so foreground
   safe apps stay sharp while background unsafe windows remain blurred.
2. Single active-window blur (`apply_window_blur` / `reposition_window_blur`).
3. Localized region patches (`--fullscreen-scan` / `--zones`) on primary display.
"""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from core.base import RegionBox
from numpy.typing import NDArray
from PIL import Image, ImageFilter

if TYPE_CHECKING:
    from .window_tracker import MonitorSnapshot

DEFAULT_BLUR_RADIUS: float = 22.0
WINDOW_BLUR_RADIUS: float = 28.0
FULLSCREEN_BLUR_RADIUS: float = 30.0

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
    """In-RAM blurred snapshot and screen geometry of a visible unsafe window."""

    x: int
    y: int
    width: int
    height: int
    blurred_rgb: NDArray[np.uint8]
    category: str
    score: float
    app_name: str = ""
    window_key: tuple[int, int, str] = (0, 0, "")
    occluding_rects: tuple[tuple[int, int, int, int], ...] = ()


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
    window_key: tuple[int, int, str] = (0, 0, ""),
    occluding_rects: tuple[tuple[int, int, int, int], ...] = (),
) -> WindowBlurPayload:
    """Gaussian-blur a visible window capture strictly in RAM (< 2 ms)."""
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
        window_key=window_key,
        occluding_rects=occluding_rects,
    )


@dataclass(frozen=True)
class MonitorBlurPayload:
    """In-RAM blurred full-monitor backdrop snapshot for ALERT_PAUSED (ADR-010)."""

    x: int
    y: int
    width: int
    height: int
    blurred_rgb: NDArray[np.uint8]


def build_fullscreen_blur_payloads(
    monitors: Sequence[MonitorSnapshot],
    blur_radius: float = FULLSCREEN_BLUR_RADIUS,
    max_width: int = 320,
) -> list[MonitorBlurPayload]:
    """Blur every connected monitor snapshot strictly in RAM for full-screen protection."""
    payloads: list[MonitorBlurPayload] = []
    for mon in monitors:
        if mon.width <= 0 or mon.height <= 0 or mon.bgra.size == 0:
            continue
        pix_h, pix_w = mon.bgra.shape[:2]
        step = max(1, pix_w // max_width)
        rgb = np.ascontiguousarray(mon.bgra[::step, ::step, 2::-1])
        img = Image.fromarray(rgb, mode="RGB")
        if img.width > max_width or img.height > max_width:
            img.thumbnail((max_width, max_width), Image.Resampling.BILINEAR)
        blurred = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        payloads.append(
            MonitorBlurPayload(
                x=mon.left,
                y=mon.top,
                width=mon.width,
                height=mon.height,
                blurred_rgb=np.ascontiguousarray(np.asarray(blurred, dtype=np.uint8)),
            )
        )
    return payloads


def apply_capture_exclusion(
    win_id: int,
    platform_name: str = "",
    *,
    click_through: bool = True,
    window_level: int = 25,
) -> bool:
    """Exclude the overlay/modal window from OS screen capture so mss avoids flickering.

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

            # NSWindowSharingNone (0) hides the surface from mss/CGWindowListCreateImage
            # while keeping it visible to the user's eyes.
            msg_send_ulong(ns_window, sel_register(b"setSharingType:"), 0)

            # Keep visible even when another app is active.
            msg_send_bool(ns_window, sel_register(b"setHidesOnDeactivate:"), False)

            # Remove macOS native rectangular window shadow around frameless/rounded surfaces.
            msg_send_bool(ns_window, sel_register(b"setHasShadow:"), False)

            # Click-through for passive blur/countdown, interactive for blocking backdrop/modal.
            msg_send_bool(ns_window, sel_register(b"setIgnoresMouseEvents:"), click_through)

            # Float above normal & fullscreen windows (NSStatusWindowLevel = 25, modal = 26).
            msg_send_long(ns_window, sel_register(b"setLevel:"), window_level)

            # Allow surface above fullscreen apps & across Spaces (CanJoinAllSpaces | FullScreenAuxiliary).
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


def _paint_window_blur_surface(
    widget: object,
    painter: object,
    payload: WindowBlurPayload,
    qimg: object,
    show_labels: bool,
    box_only: bool,
) -> None:
    """Shared painter for a single blurred window surface with Z-order QRegion clipping."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QPainterPath, QPen, QRegion

    w = int(widget.width())  # type: ignore[attr-defined]
    h = int(widget.height())  # type: ignore[attr-defined]
    if w < 12 or h < 12:
        return

    if payload.occluding_rects:
        clip = QRegion(0, 0, w, h)
        for ox, oy, ow, oh in payload.occluding_rects:
            clip = clip.subtracted(QRegion(ox, oy, ow, oh))
        if clip.isEmpty():
            return
        painter.setClipRegion(clip)  # type: ignore[attr-defined]

    rect = QRectF(0.0, 0.0, float(w), float(h))
    inset = rect.adjusted(1.5, 1.5, -1.5, -1.5)
    path = QPainterPath()
    path.addRoundedRect(inset, 12.0, 12.0)

    painter.save()  # type: ignore[attr-defined]
    painter.setClipPath(path, Qt.ClipOperation.IntersectClip)  # type: ignore[attr-defined]
    if box_only:
        painter.fillPath(path, QColor(255, 140, 75, 36))  # type: ignore[attr-defined]
    else:
        painter.drawImage(inset, qimg)  # type: ignore[attr-defined]
        # Calm frosted veil aligned with SafeVision's reassuring UX philosophy.
        painter.fillPath(path, QColor(18, 26, 40, 145))  # type: ignore[attr-defined]
    painter.restore()  # type: ignore[attr-defined]

    border_color = (
        QColor(255, 110, 80, 235) if box_only else QColor(120, 195, 255, 200)
    )
    painter.setPen(QPen(border_color, 2.5))  # type: ignore[attr-defined]
    painter.drawPath(path)  # type: ignore[attr-defined]

    if show_labels and rect.width() >= 220 and rect.height() >= 90:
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
        painter.fillPath(card_path, QColor(14, 22, 36, 215))  # type: ignore[attr-defined]
        painter.setPen(QPen(QColor(130, 205, 255, 160), 1.5))  # type: ignore[attr-defined]
        painter.drawPath(card_path)  # type: ignore[attr-defined]

        title_font = QFont("Helvetica", 12)
        title_font.setBold(True)
        painter.setFont(title_font)  # type: ignore[attr-defined]
        painter.setPen(QColor(245, 249, 255, 245))  # type: ignore[attr-defined]
        title = f"SafeVision • {format_category_label_fr(payload.category)}"

        if card_h >= 70.0:
            title_rect = QRectF(card_rect.x() + 12, card_rect.y() + 10, card_w - 24, 26)
            painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, title)  # type: ignore[attr-defined]

            sub_font = QFont("Helvetica", 10)
            painter.setFont(sub_font)  # type: ignore[attr-defined]
            painter.setPen(QColor(195, 215, 238, 225))  # type: ignore[attr-defined]
            subtitle = "Change d'image ou de fenêtre pour reprendre sereinement."
            sub_rect = QRectF(card_rect.x() + 12, card_rect.y() + 40, card_w - 24, 24)
            painter.drawText(sub_rect, Qt.AlignmentFlag.AlignCenter, subtitle)  # type: ignore[attr-defined]
        else:
            painter.drawText(card_rect, Qt.AlignmentFlag.AlignCenter, title)  # type: ignore[attr-defined]


class LocalizedBlurOverlay:
    """Transparent click-through PySide6 overlay manager (multi-window or region patches)."""

    def __init__(self, show_labels: bool = True, box_only: bool = False) -> None:
        from PySide6.QtCore import QRectF, Qt, Slot
        from PySide6.QtGui import (
            QColor,
            QFont,
            QGuiApplication,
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
        self._multi_surfaces: dict[tuple[int, int, str], object] = {}
        self.capture_excluded: bool = False

        outer = self

        def _configure_overlay_widget(w: QWidget) -> None:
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
            w.setWindowFlags(flags)
            w.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            w.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        class _WindowBlurSurface(QWidget):
            """Lightweight independent blur surface for one visible unsafe window."""

            def __init__(self) -> None:
                super().__init__()
                _configure_overlay_widget(self)
                self._entry: tuple[WindowBlurPayload, QImage, bytes] | None = None
                self._excluded: bool = False

            def update_entry(self, payload: WindowBlurPayload, qimg: QImage, raw: bytes) -> None:
                self._entry = (payload, qimg, raw)
                cur = self.geometry()
                if (cur.x(), cur.y(), cur.width(), cur.height()) != (
                    payload.x,
                    payload.y,
                    payload.width,
                    payload.height,
                ):
                    self.setGeometry(payload.x, payload.y, payload.width, payload.height)
                if not self.isVisible():
                    self.show()
                    if not self._excluded:
                        self._excluded = apply_capture_exclusion(
                            int(self.winId()),
                            platform_name=QGuiApplication.platformName(),
                        )
                    self.raise_()
                self.update()

            def paintEvent(self, event: object) -> None:  # noqa: N802
                if self._entry is None:
                    return
                payload, qimg, _buf = self._entry
                painter = QPainter(self)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                _paint_window_blur_surface(
                    self,
                    painter,
                    payload,
                    qimg,
                    show_labels=outer._show_labels,
                    box_only=outer._box_only,
                )
                painter.end()

        class _OverlayWidget(QWidget):
            def __init__(self) -> None:
                super().__init__()
                _configure_overlay_widget(self)
                screen = QApplication.primaryScreen()
                if screen is not None:
                    self.setGeometry(screen.geometry())

            @Slot(object)
            def apply_patches(self, patches: Sequence[BlurPatch]) -> None:
                """Main-thread Qt slot updating blurred screen regions safely."""
                outer.set_patches(patches)

            @Slot(object)
            def apply_window_blur(self, payload: WindowBlurPayload | None) -> None:
                """Main-thread Qt slot blurring (or clearing) a single active window."""
                outer.set_window_blur(payload)

            @Slot(object)
            def apply_window_blurs(self, payloads: Sequence[WindowBlurPayload]) -> None:
                """Main-thread Qt slot updating all visible unsafe windows simultaneously."""
                outer.set_window_blurs(payloads)

            @Slot(object)
            def reposition_window_blur(self, geometry: tuple[int, int, int, int]) -> None:
                """Main-thread Qt slot following a moved/resized single blurred window."""
                outer.reposition_window_blur(geometry)

            @Slot(object)
            def hide_for_capture(self, ack_callback: object) -> None:
                """Main-thread Qt slot hiding all overlays briefly on Linux X11."""
                changed = False
                if self.isVisible():
                    self.hide()
                    changed = True
                for surface in outer._multi_surfaces.values():
                    if surface.isVisible():  # type: ignore[attr-defined]
                        surface.hide()  # type: ignore[attr-defined]
                        changed = True
                if changed:
                    QApplication.processEvents()
                if callable(ack_callback):
                    ack_callback()

            @Slot()
            def restore_after_capture(self) -> None:
                """Main-thread Qt slot restoring active overlays after capture."""
                if (outer._patches or outer._window_blur is not None) and not self.isVisible():
                    self.show()
                for surface in outer._multi_surfaces.values():
                    if surface._entry is not None and not surface.isVisible():  # type: ignore[attr-defined]
                        surface.show()  # type: ignore[attr-defined]

            def paintEvent(self, event: object) -> None:  # noqa: N802
                if outer._window_blur is None and not outer._patches:
                    return

                painter = QPainter(self)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

                if outer._window_blur is not None:
                    payload, qimg, _buf = outer._window_blur
                    _paint_window_blur_surface(
                        self,
                        painter,
                        payload,
                        qimg,
                        show_labels=outer._show_labels,
                        box_only=outer._box_only,
                    )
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
        self._SurfaceClass = _WindowBlurSurface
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

    def _hide_all_multi_surfaces(self) -> None:
        for surface in self._multi_surfaces.values():
            surface._entry = None  # type: ignore[attr-defined]
            if surface.isVisible():  # type: ignore[attr-defined]
                surface.hide()  # type: ignore[attr-defined]
        self._multi_surfaces.clear()

    def set_window_blurs(self, payloads: Sequence[WindowBlurPayload]) -> None:
        """Render one independent Z-order-clipped blur overlay per unsafe visible window."""
        self._patches = []
        self._window_blur = None
        if self.widget.isVisible():
            self.widget.hide()

        active_keys: set[tuple[int, int, str]] = set()
        for payload in payloads:
            key = payload.window_key
            active_keys.add(key)
            surface = self._multi_surfaces.get(key)
            if surface is None:
                surface = self._SurfaceClass()
                self._multi_surfaces[key] = surface
            qimg, raw_bytes = self._to_qimage(payload.blurred_rgb)
            surface.update_entry(payload, qimg, raw_bytes)  # type: ignore[attr-defined]

        stale_keys = [k for k in self._multi_surfaces if k not in active_keys]
        for key in stale_keys:
            surface = self._multi_surfaces.pop(key)
            surface._entry = None  # type: ignore[attr-defined]
            if surface.isVisible():  # type: ignore[attr-defined]
                surface.hide()  # type: ignore[attr-defined]
            surface.deleteLater()  # type: ignore[attr-defined]

    def set_window_blur(self, payload: WindowBlurPayload | None) -> None:
        """Cover a single active window rectangle with a blurred overlay (or hide)."""
        self._hide_all_multi_surfaces()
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
        """Update only the overlay coordinates when a single blurred window moves or resizes."""
        if self._window_blur is None:
            return
        x, y, width, height = geometry
        cur = self.widget.geometry()
        if (cur.x(), cur.y(), cur.width(), cur.height()) != (x, y, width, height):
            self.widget.setGeometry(x, y, width, height)
            self.widget.update()

    def set_patches(self, patches: Sequence[BlurPatch]) -> None:
        """Update localized region patches over the primary display (hides when empty)."""
        self._hide_all_multi_surfaces()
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
        self._hide_all_multi_surfaces()
        self._window_blur = None
        self._patches = []
        if self.widget.isVisible():
            self.widget.hide()

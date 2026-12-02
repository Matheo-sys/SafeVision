"""Cross-platform visible-window tracker & single-grab RAM frame-diff utilities.

Lists all non-occluded application windows in front-to-back Z-order across
macOS (CoreGraphics), Windows (Win32 EnumWindows), and Linux, captures each
connected display ONCE per tick, slices each window straight from RAM (Retina
DPI-aware), and computes sub-millisecond perceptual diffs so static windows
cost 0 ms of ONNX inference.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

DEFAULT_MIN_WINDOW_SIZE: int = 120
DEFAULT_DIFF_THRESHOLD: float = 2.5
DEFAULT_DIFF_GRID_SIZE: int = 64
MAX_WINDOW_CAPTURE_WIDTH: int = 640
MIN_VISIBLE_WINDOW_RATIO: float = 0.05
MAX_TRACKED_WINDOWS: int = 12
OCCLUSION_MASK_RGB: tuple[int, int, int] = (240, 242, 246)

_MACOS_IGNORED_OWNERS: frozenset[str] = frozenset(
    {
        "Dock",
        "Window Server",
        "Control Center",
        "Notification Center",
        "Spotlight",
        "SystemUIServer",
        "Wallpaper",
        "screencaptureui",
        "loginwindow",
        "CursorUIViewService",
    }
)


@dataclass(frozen=True)
class ActiveWindow:
    """Geometry and process metadata of a visible application window."""

    app_name: str
    pid: int
    x: int
    y: int
    width: int
    height: int
    window_id: int = 0

    @property
    def identity(self) -> tuple[int, int, str]:
        """Stable key identifying a specific window instance across frames."""
        return (self.pid, self.window_id, self.app_name)

    @property
    def geometry(self) -> tuple[int, int, int, int]:
        """Logical screen rectangle (x, y, width, height) matching mss and Qt."""
        return (self.x, self.y, self.width, self.height)


@dataclass(frozen=True)
class MonitorSnapshot:
    """Single in-RAM BGRA capture of one physical monitor paired with logical bounds."""

    left: int
    top: int
    width: int
    height: int
    bgra: NDArray[np.uint8]  # Shape: (pixel_h, pixel_w, 4)


def compute_occluding_rects(
    window: ActiveWindow,
    front_windows: Sequence[ActiveWindow],
) -> tuple[tuple[int, int, int, int], ...]:
    """Return local (x, y, w, h) rectangles where higher Z-order windows cover ``window``."""
    wx1, wy1 = window.x, window.y
    wx2, wy2 = window.x + window.width, window.y + window.height
    rects: list[tuple[int, int, int, int]] = []
    for front in front_windows:
        ix1 = max(wx1, front.x)
        iy1 = max(wy1, front.y)
        ix2 = min(wx2, front.x + front.width)
        iy2 = min(wy2, front.y + front.height)
        if ix2 > ix1 and iy2 > iy1:
            rects.append((ix1 - wx1, iy1 - wy1, ix2 - ix1, iy2 - iy1))
    return tuple(rects)


def estimate_visible_ratio(
    window: ActiveWindow,
    occluding_rects: Sequence[tuple[int, int, int, int]],
    grid: int = 20,
) -> float:
    """Estimate fraction [0, 1] of ``window`` not covered by front windows (< 0.02 ms)."""
    if not occluding_rects:
        return 1.0
    if window.width <= 0 or window.height <= 0:
        return 0.0

    # Fast-path: single front window completely covers this window
    for ox, oy, ow, oh in occluding_rects:
        if ox <= 0 and oy <= 0 and ow >= window.width and oh >= window.height:
            return 0.0

    covered = np.zeros((grid, grid), dtype=np.bool_)
    sx = grid / float(window.width)
    sy = grid / float(window.height)
    for ox, oy, ow, oh in occluding_rects:
        gx1 = max(0, min(grid, int(ox * sx)))
        gy1 = max(0, min(grid, int(oy * sy)))
        gx2 = max(0, min(grid, int(np.ceil((ox + ow) * sx))))
        gy2 = max(0, min(grid, int(np.ceil((oy + oh) * sy))))
        covered[gy1:gy2, gx1:gx2] = True

    return float(1.0 - np.mean(covered))


def filter_occluded_windows(
    windows_front_to_back: Sequence[ActiveWindow],
    min_visible_ratio: float = MIN_VISIBLE_WINDOW_RATIO,
    max_windows: int = MAX_TRACKED_WINDOWS,
) -> list[ActiveWindow]:
    """Keep only windows with enough unoccluded visible area on screen."""
    visible: list[ActiveWindow] = []
    for win in windows_front_to_back:
        occluders = compute_occluding_rects(win, visible)
        if estimate_visible_ratio(win, occluders) >= min_visible_ratio:
            visible.append(win)
            if len(visible) >= max_windows:
                break
    return visible


class _CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _CGSize(ctypes.Structure):
    _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]


class _CGRect(ctypes.Structure):
    _fields_ = [("origin", _CGPoint), ("size", _CGSize)]


class _MacOSWindowAPI:
    """Cached CoreGraphics/CoreFoundation ctypes bindings (zero Accessibility needed)."""

    def __init__(self) -> None:
        cg_path = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
        cf_path = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        self.cg = ctypes.cdll.LoadLibrary(cg_path)
        self.cf = ctypes.cdll.LoadLibrary(cf_path)

        self.cg.CGWindowListCopyWindowInfo.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        self.cg.CGWindowListCopyWindowInfo.restype = ctypes.c_void_p

        self.cg.CGRectMakeWithDictionaryRepresentation.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_CGRect),
        ]
        self.cg.CGRectMakeWithDictionaryRepresentation.restype = ctypes.c_bool

        self.cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
        self.cf.CFArrayGetCount.restype = ctypes.c_long

        self.cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
        self.cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p

        self.cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.cf.CFDictionaryGetValue.restype = ctypes.c_void_p

        self.cf.CFStringCreateWithCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        self.cf.CFStringCreateWithCString.restype = ctypes.c_void_p

        self.cf.CFStringGetCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_long,
            ctypes.c_uint32,
        ]
        self.cf.CFStringGetCString.restype = ctypes.c_bool

        self.cf.CFNumberGetValue.argtypes = [
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.c_void_p,
        ]
        self.cf.CFNumberGetValue.restype = ctypes.c_bool

        self.cf.CFRelease.argtypes = [ctypes.c_void_p]
        self.cf.CFRelease.restype = None

        utf8 = 0x08000100
        self.k_layer = self.cf.CFStringCreateWithCString(None, b"kCGWindowLayer", utf8)
        self.k_owner = self.cf.CFStringCreateWithCString(None, b"kCGWindowOwnerName", utf8)
        self.k_pid = self.cf.CFStringCreateWithCString(None, b"kCGWindowOwnerPID", utf8)
        self.k_num = self.cf.CFStringCreateWithCString(None, b"kCGWindowNumber", utf8)
        self.k_bounds = self.cf.CFStringCreateWithCString(None, b"kCGWindowBounds", utf8)
        self.k_alpha = self.cf.CFStringCreateWithCString(None, b"kCGWindowAlpha", utf8)
        self._utf8 = utf8

    def _cf_int(self, dict_ref: int, key: int, default: int = 0) -> int:
        val_ref = self.cf.CFDictionaryGetValue(dict_ref, key)
        if not val_ref:
            return default
        out = ctypes.c_longlong(0)
        if self.cf.CFNumberGetValue(val_ref, 4, ctypes.byref(out)):
            return int(out.value)
        return default

    def _cf_float(self, dict_ref: int, key: int, default: float = 1.0) -> float:
        val_ref = self.cf.CFDictionaryGetValue(dict_ref, key)
        if not val_ref:
            return default
        out = ctypes.c_double(default)
        if self.cf.CFNumberGetValue(val_ref, 6, ctypes.byref(out)):
            return float(out.value)
        return default

    def _cf_str(self, dict_ref: int, key: int) -> str:
        val_ref = self.cf.CFDictionaryGetValue(dict_ref, key)
        if not val_ref:
            return ""
        buf = ctypes.create_string_buffer(256)
        if self.cf.CFStringGetCString(val_ref, buf, len(buf), self._utf8):
            return buf.value.decode("utf-8", errors="replace")
        return ""

    def list_windows(
        self,
        exclude_pid: int | None,
        min_width: int,
        min_height: int,
    ) -> list[ActiveWindow]:
        # kCGWindowListOptionOnScreenOnly (1) | kCGWindowListExcludeDesktopElements (16)
        window_list = self.cg.CGWindowListCopyWindowInfo(1 | 16, 0)
        if not window_list:
            return []
        windows: list[ActiveWindow] = []
        try:
            count = int(self.cf.CFArrayGetCount(window_list))
            for idx in range(count):
                info = self.cf.CFArrayGetValueAtIndex(window_list, idx)
                if not info:
                    continue
                if self._cf_int(info, self.k_layer, default=-1) != 0:
                    continue
                if self._cf_float(info, self.k_alpha, default=1.0) <= 0.01:
                    continue

                pid = self._cf_int(info, self.k_pid, default=0)
                if exclude_pid is not None and pid == exclude_pid:
                    continue

                owner = self._cf_str(info, self.k_owner)
                if not owner or owner in _MACOS_IGNORED_OWNERS:
                    continue

                bounds_ref = self.cf.CFDictionaryGetValue(info, self.k_bounds)
                if not bounds_ref:
                    continue
                rect = _CGRect()
                if not self.cg.CGRectMakeWithDictionaryRepresentation(
                    bounds_ref, ctypes.byref(rect)
                ):
                    continue

                w = int(round(rect.size.width))
                h = int(round(rect.size.height))
                if w < min_width or h < min_height:
                    continue

                windows.append(
                    ActiveWindow(
                        app_name=owner,
                        pid=pid,
                        x=int(round(rect.origin.x)),
                        y=int(round(rect.origin.y)),
                        width=w,
                        height=h,
                        window_id=self._cf_int(info, self.k_num, default=0),
                    )
                )
        finally:
            self.cf.CFRelease(window_list)
        return windows


_MACOS_API: _MacOSWindowAPI | None = None


def _list_windows_macos(
    exclude_pid: int | None,
    min_width: int,
    min_height: int,
) -> list[ActiveWindow]:
    global _MACOS_API
    try:
        if _MACOS_API is None:
            _MACOS_API = _MacOSWindowAPI()
        return _MACOS_API.list_windows(exclude_pid, min_width, min_height)
    except Exception:
        return []


def _list_windows_windows(
    exclude_pid: int | None,
    min_width: int,
    min_height: int,
) -> list[ActiveWindow]:
    try:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        dwmapi = getattr(ctypes.windll, "dwmapi", None)

        class _RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long),
                ("top", ctypes.c_long),
                ("right", ctypes.c_long),
                ("bottom", ctypes.c_long),
            ]

        windows: list[ActiveWindow] = []
        enum_proc_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def _callback(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(ctypes.c_void_p(hwnd)):
                return True
            if user32.IsIconic(ctypes.c_void_p(hwnd)):
                return True

            if dwmapi is not None:
                cloaked = ctypes.c_int(0)
                # DWMWA_CLOAKED = 14
                res = dwmapi.DwmGetWindowAttribute(
                    ctypes.c_void_p(hwnd),
                    ctypes.c_uint(14),
                    ctypes.byref(cloaked),
                    ctypes.sizeof(cloaked),
                )
                if res == 0 and cloaked.value != 0:
                    return True

            pid = ctypes.c_ulong(0)
            user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
            if exclude_pid is not None and int(pid.value) == exclude_pid:
                return True

            rect = _RECT()
            if not user32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(rect)):
                return True
            width = int(rect.right - rect.left)
            height = int(rect.bottom - rect.top)
            if width < min_width or height < min_height:
                return True

            app_name = ""
            handle = kernel32.OpenProcess(0x1000, False, pid.value)
            if handle:
                try:
                    buf = ctypes.create_unicode_buffer(512)
                    size = ctypes.c_ulong(len(buf))
                    if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                        app_name = os.path.basename(buf.value)
                finally:
                    kernel32.CloseHandle(handle)
            if not app_name:
                title_buf = ctypes.create_unicode_buffer(256)
                user32.GetWindowTextW(ctypes.c_void_p(hwnd), title_buf, len(title_buf))
                app_name = title_buf.value or f"pid:{pid.value}"

            windows.append(
                ActiveWindow(
                    app_name=app_name,
                    pid=int(pid.value),
                    x=int(rect.left),
                    y=int(rect.top),
                    width=width,
                    height=height,
                    window_id=int(hwnd),
                )
            )
            return True

        user32.EnumWindows(enum_proc_type(_callback), 0)
        return windows
    except Exception:
        return []


def _get_active_window_linux(
    exclude_pid: int | None,
    min_width: int,
    min_height: int,
) -> ActiveWindow | None:
    try:
        geom = subprocess.run(
            ["xdotool", "getactivewindow", "getwindowgeometry", "--shell"],
            capture_output=True,
            text=True,
            timeout=0.25,
            check=False,
        )
        if geom.returncode != 0:
            return None

        values: dict[str, int] = {}
        for line in geom.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                try:
                    values[k.strip()] = int(v.strip())
                except ValueError:
                    continue

        width = values.get("WIDTH", 0)
        height = values.get("HEIGHT", 0)
        if width < min_width or height < min_height:
            return None

        win_id = values.get("WINDOW", 0)
        pid_proc = subprocess.run(
            ["xdotool", "getwindowpid", str(win_id)],
            capture_output=True,
            text=True,
            timeout=0.25,
            check=False,
        )
        pid = int(pid_proc.stdout.strip()) if pid_proc.returncode == 0 else 0
        if exclude_pid is not None and pid == exclude_pid:
            return None

        app_name = f"pid:{pid}"
        if pid > 0:
            try:
                with open(f"/proc/{pid}/comm", encoding="utf-8") as fh:
                    app_name = fh.read().strip() or app_name
            except OSError:
                pass

        return ActiveWindow(
            app_name=app_name,
            pid=pid,
            x=values.get("X", 0),
            y=values.get("Y", 0),
            width=width,
            height=height,
            window_id=win_id,
        )
    except Exception:
        return None


def list_visible_windows(
    exclude_pid: int | None = None,
    min_width: int = DEFAULT_MIN_WINDOW_SIZE,
    min_height: int = DEFAULT_MIN_WINDOW_SIZE,
    max_windows: int = MAX_TRACKED_WINDOWS,
) -> list[ActiveWindow]:
    """Return visible non-occluded application windows in front-to-back Z-order."""
    if sys.platform == "darwin":
        raw = _list_windows_macos(exclude_pid, min_width, min_height)
        return filter_occluded_windows(raw, max_windows=max_windows)
    if sys.platform == "win32":
        raw = _list_windows_windows(exclude_pid, min_width, min_height)
        return filter_occluded_windows(raw, max_windows=max_windows)
    if sys.platform.startswith("linux"):
        active = _get_active_window_linux(exclude_pid, min_width, min_height)
        return [active] if active is not None else []
    return []


def get_active_window(
    exclude_pid: int | None = None,
    min_width: int = DEFAULT_MIN_WINDOW_SIZE,
    min_height: int = DEFAULT_MIN_WINDOW_SIZE,
) -> ActiveWindow | None:
    """Return the frontmost focused application window across macOS, Windows, and Linux."""
    visible = list_visible_windows(
        exclude_pid=exclude_pid,
        min_width=min_width,
        min_height=min_height,
        max_windows=1,
    )
    return visible[0] if visible else None


def capture_monitors_bgra(sct: Any) -> list[MonitorSnapshot]:
    """Grab each physical monitor ONCE per tick into zero-copy BGRA numpy views."""
    monitors = sct.monitors[1:] if len(sct.monitors) > 1 else sct.monitors[:1]
    snapshots: list[MonitorSnapshot] = []
    for mon in monitors:
        w = int(mon["width"])
        h = int(mon["height"])
        if w <= 0 or h <= 0:
            continue
        sct_img = sct.grab(mon)
        img_w, img_h = sct_img.size
        bgra = np.frombuffer(sct_img.bgra, dtype=np.uint8).reshape((img_h, img_w, 4))
        snapshots.append(
            MonitorSnapshot(
                left=int(mon["left"]),
                top=int(mon["top"]),
                width=w,
                height=h,
                bgra=bgra,
            )
        )
    return snapshots


def crop_window_from_monitors(
    window: ActiveWindow,
    monitors: Sequence[MonitorSnapshot],
    max_width: int = MAX_WINDOW_CAPTURE_WIDTH,
    occluding_windows: Sequence[ActiveWindow] = (),
) -> NDArray[np.uint8] | None:
    """Slice ``window`` in RAM from the best-overlapping monitor snapshot (Retina-safe).

    When ``occluding_windows`` (higher Z-order windows sitting in front of ``window``)
    are provided, their overlapping pixels are masked with neutral gray so foreground
    windows (e.g. a parent-bypassed app) never bleed into background window classification.
    """
    best_mon: MonitorSnapshot | None = None
    best_area = 0
    best_rect = (0, 0, 0, 0)

    wx1, wy1 = window.x, window.y
    wx2, wy2 = window.x + window.width, window.y + window.height

    for mon in monitors:
        ix1 = max(wx1, mon.left)
        iy1 = max(wy1, mon.top)
        ix2 = min(wx2, mon.left + mon.width)
        iy2 = min(wy2, mon.top + mon.height)
        area = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if area > best_area:
            best_area = area
            best_mon = mon
            best_rect = (ix1, iy1, ix2, iy2)

    if best_mon is None or best_area < 256:
        return None

    ix1, iy1, ix2, iy2 = best_rect
    pixel_h, pixel_w = best_mon.bgra.shape[:2]
    scale_x = pixel_w / float(best_mon.width)
    scale_y = pixel_h / float(best_mon.height)

    px1 = max(0, min(pixel_w - 1, int(round((ix1 - best_mon.left) * scale_x))))
    py1 = max(0, min(pixel_h - 1, int(round((iy1 - best_mon.top) * scale_y))))
    px2 = max(px1 + 1, min(pixel_w, int(round((ix2 - best_mon.left) * scale_x))))
    py2 = max(py1 + 1, min(pixel_h, int(round((iy2 - best_mon.top) * scale_y))))

    crop_w = px2 - px1
    crop_h = py2 - py1
    if crop_w < 16 or crop_h < 16:
        return None

    # Fast integer stride downsampling avoids allocating huge 4K/Retina RGB buffers.
    step = max(1, crop_w // max_width)
    rgb = np.ascontiguousarray(best_mon.bgra[py1:py2:step, px1:px2:step, 2::-1])
    if rgb.shape[1] > max_width:
        target_h = max(1, round(rgb.shape[0] * (max_width / rgb.shape[1])))
        resized = Image.fromarray(rgb, mode="RGB").resize(
            (max_width, target_h), Image.Resampling.BILINEAR
        )
        rgb = np.array(resized, dtype=np.uint8, copy=True)

    if occluding_windows and ix2 > ix1 and iy2 > iy1:
        if not rgb.flags.writeable:
            rgb = rgb.copy()
        ch, cw = rgb.shape[:2]
        sx = cw / float(ix2 - ix1)
        sy = ch / float(iy2 - iy1)
        for front in occluding_windows:
            ox1 = max(ix1, front.x)
            oy1 = max(iy1, front.y)
            ox2 = min(ix2, front.x + front.width)
            oy2 = min(iy2, front.y + front.height)
            if ox2 <= ox1 or oy2 <= oy1:
                continue
            rx1 = max(0, min(cw, int(round((ox1 - ix1) * sx))))
            ry1 = max(0, min(ch, int(round((oy1 - iy1) * sy))))
            rx2 = max(rx1, min(cw, int(round((ox2 - ix1) * sx))))
            ry2 = max(ry1, min(ch, int(round((oy2 - iy1) * sy))))
            if rx2 > rx1 and ry2 > ry1:
                rgb[ry1:ry2, rx1:rx2] = OCCLUSION_MASK_RGB

    return rgb


def clamp_window_to_bounds(
    window: ActiveWindow,
    bounds: dict[str, int],
) -> dict[str, int] | None:
    """Clamp window coordinates inside the virtual desktop bounds for safe mss.grab()."""
    b_left = int(bounds["left"])
    b_top = int(bounds["top"])
    b_right = b_left + int(bounds["width"])
    b_bottom = b_top + int(bounds["height"])

    x1 = max(b_left, window.x)
    y1 = max(b_top, window.y)
    x2 = min(b_right, window.x + window.width)
    y2 = min(b_bottom, window.y + window.height)

    clamped_w = x2 - x1
    clamped_h = y2 - y1
    if clamped_w < 16 or clamped_h < 16:
        return None

    return {"left": x1, "top": y1, "width": clamped_w, "height": clamped_h}


def capture_window_rgb(
    sct: Any,
    window: ActiveWindow,
    max_width: int = MAX_WINDOW_CAPTURE_WIDTH,
) -> NDArray[np.uint8] | None:
    """Capture a single window directly in RAM as an RGB uint8 array."""
    virtual_bounds = sct.monitors[0]
    region = clamp_window_to_bounds(window, virtual_bounds)
    if region is None:
        return None

    sct_img = sct.grab(region)
    img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")

    width, height = img.size
    if width > max_width:
        target_height = max(1, round(height * (max_width / width)))
        img = img.resize((max_width, target_height), Image.Resampling.BILINEAR)

    return np.ascontiguousarray(np.array(img, dtype=np.uint8))


def compute_frame_diff(
    prev_rgb: NDArray[np.uint8],
    curr_rgb: NDArray[np.uint8],
    grid_size: int = DEFAULT_DIFF_GRID_SIZE,
) -> float:
    """Compute Mean Absolute Difference (0-255) on 64x64 thumbnails in RAM (< 0.2 ms)."""
    prev_thumb = np.asarray(
        Image.fromarray(prev_rgb, mode="RGB").resize(
            (grid_size, grid_size), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )
    curr_thumb = np.asarray(
        Image.fromarray(curr_rgb, mode="RGB").resize(
            (grid_size, grid_size), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )
    return float(np.mean(np.abs(prev_thumb - curr_thumb)))


def has_frame_changed(
    prev_rgb: NDArray[np.uint8] | None,
    curr_rgb: NDArray[np.uint8],
    threshold: float = DEFAULT_DIFF_THRESHOLD,
) -> bool:
    """Return True when the window visual content changed meaningfully since last inference."""
    if prev_rgb is None:
        return True
    return compute_frame_diff(prev_rgb, curr_rgb) >= threshold

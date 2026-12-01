"""Cross-platform active window tracker & fast in-RAM frame-change detector.

Tracks the foreground application window geometry (macOS CoreGraphics, Windows
Win32, Linux xdotool) and computes a sub-millisecond perceptual diff in RAM so
SafeVision skips redundant ONNX inference while the active window stays static.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

DEFAULT_MIN_WINDOW_SIZE: int = 120
DEFAULT_DIFF_THRESHOLD: float = 2.5
DEFAULT_DIFF_GRID_SIZE: int = 64
MAX_WINDOW_CAPTURE_WIDTH: int = 960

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
    """Geometry and process metadata of the currently focused application window."""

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
        # kCFNumberSInt64Type = 4
        if self.cf.CFNumberGetValue(val_ref, 4, ctypes.byref(out)):
            return int(out.value)
        return default

    def _cf_float(self, dict_ref: int, key: int, default: float = 1.0) -> float:
        val_ref = self.cf.CFDictionaryGetValue(dict_ref, key)
        if not val_ref:
            return default
        out = ctypes.c_double(default)
        # kCFNumberFloat64Type = 6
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

    def get_frontmost_window(
        self,
        exclude_pid: int | None,
        min_width: int,
        min_height: int,
    ) -> ActiveWindow | None:
        # kCGWindowListOptionOnScreenOnly (1) | kCGWindowListExcludeDesktopElements (16)
        window_list = self.cg.CGWindowListCopyWindowInfo(1 | 16, 0)
        if not window_list:
            return None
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

                return ActiveWindow(
                    app_name=owner,
                    pid=pid,
                    x=int(round(rect.origin.x)),
                    y=int(round(rect.origin.y)),
                    width=w,
                    height=h,
                    window_id=self._cf_int(info, self.k_num, default=0),
                )
        finally:
            self.cf.CFRelease(window_list)
        return None


_MACOS_API: _MacOSWindowAPI | None = None


def _get_active_window_macos(
    exclude_pid: int | None,
    min_width: int,
    min_height: int,
) -> ActiveWindow | None:
    global _MACOS_API
    try:
        if _MACOS_API is None:
            _MACOS_API = _MacOSWindowAPI()
        return _MACOS_API.get_frontmost_window(exclude_pid, min_width, min_height)
    except Exception:
        return None


def _get_active_window_windows(
    exclude_pid: int | None,
    min_width: int,
    min_height: int,
) -> ActiveWindow | None:
    try:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]

        hwnd = int(user32.GetForegroundWindow())
        if not hwnd:
            return None

        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
        if exclude_pid is not None and int(pid.value) == exclude_pid:
            return None

        class _RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long),
                ("top", ctypes.c_long),
                ("right", ctypes.c_long),
                ("bottom", ctypes.c_long),
            ]

        rect = _RECT()
        if not user32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(rect)):
            return None

        width = int(rect.right - rect.left)
        height = int(rect.bottom - rect.top)
        if width < min_width or height < min_height:
            return None

        app_name = ""
        # PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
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

        return ActiveWindow(
            app_name=app_name,
            pid=int(pid.value),
            x=int(rect.left),
            y=int(rect.top),
            width=width,
            height=height,
            window_id=hwnd,
        )
    except Exception:
        return None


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


def get_active_window(
    exclude_pid: int | None = None,
    min_width: int = DEFAULT_MIN_WINDOW_SIZE,
    min_height: int = DEFAULT_MIN_WINDOW_SIZE,
) -> ActiveWindow | None:
    """Return the currently focused application window across macOS, Windows, and Linux."""
    if sys.platform == "darwin":
        return _get_active_window_macos(exclude_pid, min_width, min_height)
    if sys.platform == "win32":
        return _get_active_window_windows(exclude_pid, min_width, min_height)
    if sys.platform.startswith("linux"):
        return _get_active_window_linux(exclude_pid, min_width, min_height)
    return None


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
    """Capture only the active window region directly in RAM as an RGB uint8 array."""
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

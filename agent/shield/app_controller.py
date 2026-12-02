"""Safe cross-platform browser tab & offending application closer (ADR-010 / US 2.1).

Strictly forbids terminating system processes (Finder, Dock, WindowServer,
explorer.exe, SafeVision, PID <= 1) and prioritizes closing only the active
browser tab to preserve homework tabs.
"""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

# Normalized lowercase process stems (without .exe) that MUST NEVER be terminated.
PROTECTED_SYSTEM_PROCESSES: frozenset[str] = frozenset(
    {
        "safevision",
        # macOS
        "finder", "dock", "windowserver", "window server", "loginwindow",
        "systemuiserver", "controlcenter", "control center",
        "notificationcenter", "notification center", "spotlight",
        "wallpaper", "launchd", "kernel_task", "coreaudiod",
        # Windows
        "explorer", "dwm", "winlogon", "csrss", "lsass", "services",
        "svchost", "system", "taskmgr", "shellexperiencehost",
        "startmenuexperiencehost",
        # Linux
        "systemd", "init", "xorg", "xwayland", "gnome-shell",
        "plasmashell", "kwin_x11", "kwin_wayland",
    }
)

# Hardcoded macOS AppleScript allowlist -> (app_name, tab_property) (OWASP anti-injection).
_MACOS_BROWSER_SCRIPTS: dict[str, tuple[str, str]] = {
    "google chrome": ("Google Chrome", "active tab"),
    "google chrome canary": ("Google Chrome Canary", "active tab"),
    "brave browser": ("Brave Browser", "active tab"),
    "microsoft edge": ("Microsoft Edge", "active tab"),
    "arc": ("Arc", "active tab"),
    "opera": ("Opera", "active tab"),
    "vivaldi": ("Vivaldi", "active tab"),
    "chromium": ("Chromium", "active tab"),
    "safari": ("Safari", "current tab"),
    "safari technology preview": ("Safari Technology Preview", "current tab"),
}

BROWSER_PROCESS_NAMES: frozenset[str] = frozenset(
    {
        *_MACOS_BROWSER_SCRIPTS.keys(),
        "firefox", "firefox developer edition", "chrome", "msedge", "brave",
    }
)


@dataclass(frozen=True)
class CloseResult:
    """Outcome of closing an offending browser tab or application process."""

    success: bool
    method: str
    app_name: str
    pid: int


def _normalize_app_name(app_name: str) -> str:
    name = app_name.strip().lower()
    return name[:-4] if name.endswith(".exe") else name


def is_protected_process(
    pid: int,
    app_name: str,
    own_pid: int | None = None,
) -> bool:
    """Return True if terminating this process is strictly forbidden (ADR-010)."""
    current_pid = os.getpid() if own_pid is None else own_pid
    if pid <= 1 or pid == current_pid:
        return True
    normalized = _normalize_app_name(app_name)
    return not normalized or normalized in PROTECTED_SYSTEM_PROCESSES


def is_browser_app(app_name: str) -> bool:
    """Return True if ``app_name`` is a recognized web browser supporting tab closure."""
    return _normalize_app_name(app_name) in BROWSER_PROCESS_NAMES


def _run_ok(args: list[str], timeout: float = 1.5) -> bool:
    try:
        proc = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout, check=False
        )
        return proc.returncode == 0
    except Exception:
        return False


def _close_browser_tab_native(_pid: int, app_name: str, window_id: int) -> bool:
    normalized = _normalize_app_name(app_name)
    if sys.platform == "darwin" and normalized in _MACOS_BROWSER_SCRIPTS:
        safe_name, tab_prop = _MACOS_BROWSER_SCRIPTS[normalized]
        script = (
            f'tell application "{safe_name}"\n'
            f"  if (count of windows) > 0 then close {tab_prop} of front window\n"
            "end tell"
        )
        return _run_ok(["osascript", "-e", script])

    if sys.platform.startswith("linux") and window_id > 0:
        return _run_ok(["xdotool", "windowactivate", "--sync", str(window_id), "key", "ctrl+w"])
    return False


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = k32.OpenProcess(0x1000, False, pid)
            if not handle:
                return False
            try:
                code = ctypes.c_ulong(0)
                return bool(k32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
            finally:
                k32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _send_signal_native(pid: int, force: bool, window_id: int = 0) -> bool:
    if sys.platform == "win32":
        try:
            if not force and window_id > 0:
                ctypes.windll.user32.PostMessageW(ctypes.c_void_p(window_id), 0x0010, 0, 0)  # type: ignore[attr-defined]
                return True
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = k32.OpenProcess(0x0001, False, pid)
            if not handle:
                return False
            try:
                return bool(k32.TerminateProcess(handle, 1))
            finally:
                k32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, signal.SIGKILL if force else signal.SIGTERM)
        return True
    except ProcessLookupError:
        return True
    except PermissionError:
        return False


def close_offending_app(
    pid: int,
    app_name: str,
    window_id: int = 0,
    *,
    own_pid: int | None = None,
    graceful_timeout: float = 1.2,
    tab_closer: Callable[[int, str, int], bool] | None = None,
    signal_sender: Callable[[int, bool, int], bool] | None = None,
    alive_checker: Callable[[int], bool] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> CloseResult:
    """Close an offending browser tab or application cleanly with system-process protection."""
    if is_protected_process(pid, app_name, own_pid=own_pid):
        return CloseResult(False, "protected_skipped", app_name, pid)

    close_tab = tab_closer or _close_browser_tab_native
    send_sig = signal_sender or _send_signal_native
    is_alive = alive_checker or _is_pid_alive

    if is_browser_app(app_name) and close_tab(pid, app_name, window_id):
        return CloseResult(True, "browser_tab_closed", app_name, pid)
    if not is_alive(pid):
        return CloseResult(True, "already_gone", app_name, pid)

    if send_sig(pid, False, window_id):
        for _ in range(max(1, int(round(graceful_timeout / 0.1)))):
            if not is_alive(pid):
                return CloseResult(True, "sigterm", app_name, pid)
            sleep_fn(0.1)

    if is_alive(pid) and send_sig(pid, True, window_id):
        return CloseResult(True, "sigkill", app_name, pid)

    still_alive = is_alive(pid)
    return CloseResult(not still_alive, "failed" if still_alive else "sigterm", app_name, pid)

"""Cross-platform OS power, screen-lock, and inactivity monitor (US 1.4 Eco-Sleep).

Suspends screen capture and ONNX inference completely (0% CPU) whenever the OS
reports display sleep, screen lock, or an inactive user session. Also lowers
polling cadence during prolonged user inactivity *only* when the screen is
visually static, so passive video playback stays continuously protected.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

DEFAULT_IDLE_TIMEOUT_SECONDS: float = 60.0
DEFAULT_ECO_IDLE_INTERVAL_SECONDS: float = 2.0
DEFAULT_SUSPENDED_POLL_INTERVAL_SECONDS: float = 1.0
STATIC_FRAMES_BEFORE_ECO_IDLE: int = 2


class PowerMode(str, Enum):
    """Operating power modes for the SafeVision Core Shield loop."""

    ACTIVE = "active"
    ECO_IDLE = "eco_idle"
    SUSPENDED = "suspended"


@dataclass(frozen=True)
class PowerState:
    """Instantaneous OS display, lock, session, and HID inactivity snapshot."""

    display_asleep: bool = False
    screen_locked: bool = False
    session_active: bool = True
    idle_seconds: float = 0.0

    @property
    def should_suspend(self) -> bool:
        """True when capture and AI inference must pause completely (0% CPU)."""
        return self.display_asleep or self.screen_locked or not self.session_active

    @property
    def suspend_reason(self) -> str:
        """Human-readable French explanation for eco-sleep transition logs."""
        if self.display_asleep:
            return "écran éteint / en veille"
        if self.screen_locked:
            return "écran verrouillé"
        if not self.session_active:
            return "session utilisateur inactive"
        return ""


@dataclass(frozen=True)
class EcoDecision:
    """Actionable loop pacing decision produced by EcoSleepController."""

    mode: PowerMode
    wait_seconds: float
    transitioned: bool
    reason: str
    power_state: PowerState


class _MacOSPowerAPI:
    """Cached CoreGraphics/CoreFoundation bindings for macOS power & lock state."""

    def __init__(self) -> None:
        cg_path = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
        cf_path = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        self.cg = ctypes.cdll.LoadLibrary(cg_path)
        self.cf = ctypes.cdll.LoadLibrary(cf_path)

        self.cg.CGMainDisplayID.argtypes = []
        self.cg.CGMainDisplayID.restype = ctypes.c_uint32

        self.cg.CGGetOnlineDisplayList.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self.cg.CGGetOnlineDisplayList.restype = ctypes.c_int32

        self.cg.CGDisplayIsAsleep.argtypes = [ctypes.c_uint32]
        self.cg.CGDisplayIsAsleep.restype = ctypes.c_uint32

        self.cg.CGEventSourceSecondsSinceLastEventType.argtypes = [
            ctypes.c_int32,
            ctypes.c_uint32,
        ]
        self.cg.CGEventSourceSecondsSinceLastEventType.restype = ctypes.c_double

        self.cg.CGSessionCopyCurrentDictionary.argtypes = []
        self.cg.CGSessionCopyCurrentDictionary.restype = ctypes.c_void_p

        self.cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.cf.CFDictionaryGetValue.restype = ctypes.c_void_p

        self.cf.CFStringCreateWithCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        self.cf.CFStringCreateWithCString.restype = ctypes.c_void_p

        self.cf.CFBooleanGetValue.argtypes = [ctypes.c_void_p]
        self.cf.CFBooleanGetValue.restype = ctypes.c_bool

        self.cf.CFRelease.argtypes = [ctypes.c_void_p]
        self.cf.CFRelease.restype = None

        utf8 = 0x08000100
        self.k_screen_locked = self.cf.CFStringCreateWithCString(
            None, b"CGSSessionScreenIsLocked", utf8
        )
        self.k_on_console = self.cf.CFStringCreateWithCString(
            None, b"kCGSessionOnConsoleKey", utf8
        )

    def _are_all_displays_asleep(self) -> bool:
        max_displays = 16
        displays = (ctypes.c_uint32 * max_displays)()
        count = ctypes.c_uint32(0)
        err = self.cg.CGGetOnlineDisplayList(max_displays, displays, ctypes.byref(count))
        if err == 0 and count.value > 0:
            return all(bool(self.cg.CGDisplayIsAsleep(displays[i])) for i in range(count.value))
        main_id = self.cg.CGMainDisplayID()
        return bool(self.cg.CGDisplayIsAsleep(main_id))

    def read_state(self) -> PowerState:
        display_asleep = self._are_all_displays_asleep()

        screen_locked = False
        session_active = True
        sess = self.cg.CGSessionCopyCurrentDictionary()
        if sess:
            try:
                locked_ref = self.cf.CFDictionaryGetValue(sess, self.k_screen_locked)
                if locked_ref:
                    screen_locked = bool(self.cf.CFBooleanGetValue(locked_ref))
                console_ref = self.cf.CFDictionaryGetValue(sess, self.k_on_console)
                if console_ref:
                    session_active = bool(self.cf.CFBooleanGetValue(console_ref))
            finally:
                self.cf.CFRelease(sess)

        # kCGEventSourceStateHIDSystemState = 1, kCGAnyInputEventType = 0xFFFFFFFF
        raw_idle = float(self.cg.CGEventSourceSecondsSinceLastEventType(1, 0xFFFFFFFF))
        idle_seconds = max(0.0, raw_idle) if raw_idle < 1e9 else 0.0

        return PowerState(
            display_asleep=display_asleep,
            screen_locked=screen_locked,
            session_active=session_active,
            idle_seconds=idle_seconds,
        )


_MACOS_POWER_API: _MacOSPowerAPI | None = None


def _get_power_state_macos() -> PowerState:
    global _MACOS_POWER_API
    try:
        if _MACOS_POWER_API is None:
            _MACOS_POWER_API = _MacOSPowerAPI()
        return _MACOS_POWER_API.read_state()
    except Exception:
        return PowerState()


def _get_power_state_windows() -> PowerState:
    try:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]

        # OpenInputDesktop fails when the workstation is locked or on a secure desktop.
        desktop_readobjects = 0x0001
        hdesk = user32.OpenInputDesktop(0, False, desktop_readobjects)
        if hdesk:
            user32.CloseDesktop(hdesk)
            screen_locked = False
        else:
            screen_locked = True

        class _LASTINPUTINFO(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint32)]

        lii = _LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        idle_seconds = 0.0
        if user32.GetLastInputInfo(ctypes.byref(lii)):
            now_ms = int(kernel32.GetTickCount()) & 0xFFFFFFFF
            elapsed_ms = (now_ms - int(lii.dwTime)) & 0xFFFFFFFF
            idle_seconds = elapsed_ms / 1000.0

        return PowerState(
            display_asleep=False,
            screen_locked=screen_locked,
            session_active=not screen_locked,
            idle_seconds=idle_seconds,
        )
    except Exception:
        return PowerState()


def _get_power_state_linux() -> PowerState:
    display_asleep = False
    screen_locked = False
    idle_seconds = 0.0

    try:
        dpms = subprocess.run(
            ["xset", "q"],
            capture_output=True,
            text=True,
            timeout=0.15,
            check=False,
        )
        if dpms.returncode == 0:
            out = dpms.stdout
            if any(
                marker in out
                for marker in (
                    "Monitor is Off",
                    "Monitor is in Standby",
                    "Monitor is in Suspend",
                )
            ):
                display_asleep = True
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass

    session_id = os.environ.get("XDG_SESSION_ID", "auto")
    try:
        lock = subprocess.run(
            ["loginctl", "show-session", session_id, "-p", "LockedHint", "--value"],
            capture_output=True,
            text=True,
            timeout=0.15,
            check=False,
        )
        if lock.returncode == 0 and lock.stdout.strip().lower() == "yes":
            screen_locked = True
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass

    try:
        idle = subprocess.run(
            ["xprintidle"],
            capture_output=True,
            text=True,
            timeout=0.15,
            check=False,
        )
        if idle.returncode == 0:
            idle_seconds = max(0.0, int(idle.stdout.strip()) / 1000.0)
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError, OSError):
        pass

    return PowerState(
        display_asleep=display_asleep,
        screen_locked=screen_locked,
        session_active=True,
        idle_seconds=idle_seconds,
    )


def get_power_state() -> PowerState:
    """Query the current OS display sleep, lock, and HID inactivity state."""
    if sys.platform == "darwin":
        return _get_power_state_macos()
    if sys.platform == "win32":
        return _get_power_state_windows()
    if sys.platform.startswith("linux"):
        return _get_power_state_linux()
    return PowerState()


class EcoSleepController:
    """State machine managing US 1.4 eco-sleep suspension and idle throttling."""

    def __init__(
        self,
        base_interval: float,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT_SECONDS,
        eco_idle_interval: float = DEFAULT_ECO_IDLE_INTERVAL_SECONDS,
        suspended_poll_interval: float = DEFAULT_SUSPENDED_POLL_INTERVAL_SECONDS,
        state_provider: Callable[[], PowerState] = get_power_state,
    ) -> None:
        if base_interval <= 0.0:
            raise ValueError(f"base_interval must be > 0, got {base_interval}")
        if idle_timeout < 0.0:
            raise ValueError(f"idle_timeout must be >= 0, got {idle_timeout}")
        if eco_idle_interval < base_interval:
            raise ValueError(
                f"eco_idle_interval ({eco_idle_interval}) must be >= base_interval ({base_interval})"
            )
        if suspended_poll_interval < 0.2:
            raise ValueError(
                f"suspended_poll_interval must be >= 0.2s, got {suspended_poll_interval}"
            )

        self.base_interval = base_interval
        self.idle_timeout = idle_timeout
        self.eco_idle_interval = eco_idle_interval
        self.suspended_poll_interval = suspended_poll_interval
        self._state_provider = state_provider

        self._mode: PowerMode = PowerMode.ACTIVE
        self._static_streak: int = 0

    @property
    def mode(self) -> PowerMode:
        """Current power mode of the shield loop."""
        return self._mode

    def observe_frame_change(self, frame_changed: bool) -> None:
        """Track whether the screen is visually static so video playback stays at full FPS."""
        if frame_changed:
            self._static_streak = 0
        else:
            self._static_streak += 1

    def evaluate(self) -> EcoDecision:
        """Poll OS power state and return the next operating mode and wait duration."""
        state = self._state_provider()

        if state.should_suspend:
            next_mode = PowerMode.SUSPENDED
            wait_seconds = self.suspended_poll_interval
            reason = state.suspend_reason
            self._static_streak = 0
        elif (
            self.idle_timeout > 0.0
            and state.idle_seconds >= self.idle_timeout
            and self._static_streak >= STATIC_FRAMES_BEFORE_ECO_IDLE
        ):
            next_mode = PowerMode.ECO_IDLE
            wait_seconds = self.eco_idle_interval
            reason = f"inactivité {int(state.idle_seconds)} s + écran fixe"
        else:
            next_mode = PowerMode.ACTIVE
            wait_seconds = self.base_interval
            reason = "écran actif"

        transitioned = next_mode != self._mode
        self._mode = next_mode
        return EcoDecision(
            mode=next_mode,
            wait_seconds=wait_seconds,
            transitioned=transitioned,
            reason=reason,
            power_state=state,
        )

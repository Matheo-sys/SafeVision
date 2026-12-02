"""Cross-platform temporary system audio mute controller (ADR-010 / US 2.1)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from typing import Protocol


class AudioBackend(Protocol):
    """Minimal OS audio mute interface for deterministic testing."""

    def is_muted(self) -> bool | None: ...

    def set_muted(self, muted: bool) -> bool: ...


def _run_cmd(args: list[str], timeout: float = 1.5) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout, check=False
        )
        return proc.returncode == 0, proc.stdout.strip().lower()
    except Exception:
        return False, ""


class _MacOSAudioBackend:
    def is_muted(self) -> bool | None:
        ok, out = _run_cmd(["osascript", "-e", "output muted of (get volume settings)"])
        if ok and out in ("true", "false"):
            return out == "true"
        return None

    def set_muted(self, muted: bool) -> bool:
        verb = "with" if muted else "without"
        ok, _ = _run_cmd(["osascript", "-e", f"set volume {verb} output muted"])
        return ok


class _LinuxAudioBackend:
    def is_muted(self) -> bool | None:
        if shutil.which("pactl"):
            ok, out = _run_cmd(["pactl", "get-sink-mute", "@DEFAULT_SINK@"], 1.0)
            if ok and ("yes" in out or "no" in out):
                return "yes" in out
        if shutil.which("amixer"):
            ok, out = _run_cmd(["amixer", "get", "Master"], 1.0)
            if ok and ("[off]" in out or "[on]" in out):
                return "[off]" in out
        return None

    def set_muted(self, muted: bool) -> bool:
        if shutil.which("pactl"):
            ok, _ = _run_cmd(
                ["pactl", "set-sink-mute", "@DEFAULT_SINK@", "1" if muted else "0"], 1.0
            )
            if ok:
                return True
        if shutil.which("amixer"):
            ok, _ = _run_cmd(
                ["amixer", "set", "Master", "mute" if muted else "unmute"], 1.0
            )
            return ok
        return False


class _NullAudioBackend:
    """Safe no-op fallback on platforms without a configured CLI mute tool."""

    def is_muted(self) -> bool | None:
        return None

    def set_muted(self, muted: bool) -> bool:
        return False


def _default_audio_backend() -> AudioBackend:
    if sys.platform == "darwin":
        return _MacOSAudioBackend()
    if sys.platform.startswith("linux"):
        return _LinuxAudioBackend()
    return _NullAudioBackend()


class SystemAudioController:
    """Idempotent temporary mute/restore preserving the user's prior mute state."""

    def __init__(self, backend: AudioBackend | None = None) -> None:
        self._backend: AudioBackend = backend or _default_audio_backend()
        self._active_mute: bool = False
        self._was_already_muted: bool = False

    @property
    def is_temporarily_muted(self) -> bool:
        return self._active_mute

    def mute_temporarily(self) -> bool:
        if self._active_mute:
            return True
        current = self._backend.is_muted()
        self._was_already_muted = bool(current) if current is not None else False
        if self._was_already_muted:
            self._active_mute = True
            return True
        if self._backend.set_muted(True):
            self._active_mute = True
            return True
        return False

    def restore(self) -> bool:
        if not self._active_mute:
            return True
        was_muted = self._was_already_muted
        self._active_mute = False
        self._was_already_muted = False
        return True if was_muted else self._backend.set_muted(False)

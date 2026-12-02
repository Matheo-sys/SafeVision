"""OWASP-compliant local Parent PIN hashing, .env storage & anti-bruteforce (US 2.2).

Uses Python's stdlib memory-hard ``hashlib.scrypt`` (N=32768, r=8, p=1, 16-byte
CSPRNG salt, constant-time ``hmac.compare_digest``) so zero plaintext PIN ever
exists in source code, logs, or disk. Enforces 3-attempt lockout for 60 seconds
and signals ``pin_bruteforce_attempt`` for parent email notification (ADR-010).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ENV_PIN_HASH_KEY: str = "SAFEVISION_PARENT_PIN_HASH"
MIN_PIN_LENGTH: int = 4
MAX_PIN_LENGTH: int = 6
MAX_PIN_ATTEMPTS: int = 3
PIN_LOCKOUT_SECONDS: float = 60.0

# OWASP-recommended memory-hard scrypt parameters (~32 MiB RAM, ~40 ms on laptop CPU).
_SCRYPT_N: int = 32768
_SCRYPT_R: int = 8
_SCRYPT_P: int = 1
_SCRYPT_DKLEN: int = 32
_SCRYPT_MAXMEM: int = 64 * 1024 * 1024


@dataclass(frozen=True)
class PinCheckResult:
    """Outcome of a single Parent PIN verification attempt."""

    success: bool
    locked: bool
    lock_seconds_remaining: int
    attempts_remaining: int
    bruteforce_triggered: bool
    message_fr: str


def validate_pin_format(pin: str) -> bool:
    """Return True when ``pin`` is strictly 4 to 6 ASCII digits."""
    return pin.isascii() and pin.isdigit() and MIN_PIN_LENGTH <= len(pin) <= MAX_PIN_LENGTH


def hash_pin(pin: str, *, n: int = _SCRYPT_N, r: int = _SCRYPT_R, p: int = _SCRYPT_P) -> str:
    """Hash a validated numeric PIN with a fresh 16-byte random salt via scrypt."""
    if not validate_pin_format(pin):
        raise ValueError(
            f"Le code PIN doit contenir entre {MIN_PIN_LENGTH} et {MAX_PIN_LENGTH} chiffres."
        )
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(
        pin.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        maxmem=_SCRYPT_MAXMEM,
        dklen=_SCRYPT_DKLEN,
    )
    salt_b64 = base64.urlsafe_b64encode(salt).decode("ascii")
    dk_b64 = base64.urlsafe_b64encode(dk).decode("ascii")
    return f"scrypt${n}${r}${p}${salt_b64}${dk_b64}"


def verify_pin(pin: str, stored_hash: str) -> bool:
    """Verify ``pin`` against an encoded scrypt hash in constant time."""
    if not pin or not stored_hash:
        return False
    parts = stored_hash.strip().split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt = base64.urlsafe_b64decode(parts[4].encode("ascii"))
        expected = base64.urlsafe_b64decode(parts[5].encode("ascii"))
        candidate = hashlib.scrypt(
            pin.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            maxmem=_SCRYPT_MAXMEM,
            dklen=len(expected),
        )
    except Exception:
        return False
    return hmac.compare_digest(candidate, expected)


def default_env_path() -> Path:
    """Return the local gitignored ``agent/.env`` path."""
    return Path(__file__).resolve().parents[1] / ".env"


def load_pin_hash_from_env(env_path: Path | None = None) -> str:
    """Read ``SAFEVISION_PARENT_PIN_HASH`` from process environment or local ``.env``."""
    direct = os.environ.get(ENV_PIN_HASH_KEY, "").strip()
    if direct:
        return direct

    path = env_path or default_env_path()
    if not path.is_file():
        return ""
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == ENV_PIN_HASH_KEY:
                return value.strip().strip('"').strip("'")
    except OSError:
        return ""
    return ""


def save_pin_hash_to_env(pin_hash: str, env_path: Path | None = None) -> Path:
    """Persist only the salted PIN hash in local gitignored ``agent/.env`` (chmod 600)."""
    path = env_path or default_env_path()
    lines: list[str] = []
    replaced = False

    if path.is_file():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if stripped.startswith(f"{ENV_PIN_HASH_KEY}="):
                lines.append(f"{ENV_PIN_HASH_KEY}={pin_hash}")
                replaced = True
            else:
                lines.append(raw_line)
    if not replaced:
        lines.append(f"{ENV_PIN_HASH_KEY}={pin_hash}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return path


class ParentPinManager:
    """Stateful Parent PIN verifier with 3-strike / 60s anti-bruteforce lockout."""

    def __init__(
        self,
        pin_hash: str | None = None,
        *,
        env_path: Path | None = None,
        max_attempts: int = MAX_PIN_ATTEMPTS,
        lockout_seconds: float = PIN_LOCKOUT_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._pin_hash: str = (
            pin_hash.strip() if pin_hash is not None else load_pin_hash_from_env(env_path)
        )
        self.max_attempts = max(1, max_attempts)
        self.lockout_seconds = max(1.0, lockout_seconds)
        self._clock = clock
        self._failed_attempts: int = 0
        self._locked_until: float = 0.0

    @property
    def is_configured(self) -> bool:
        return bool(self._pin_hash)

    @property
    def lock_seconds_remaining(self) -> int:
        rem = self._locked_until - self._clock()
        if rem <= 0:
            self._locked_until = 0.0
            return 0
        return int(rem + 0.999)

    @property
    def is_locked(self) -> bool:
        return self.lock_seconds_remaining > 0

    @property
    def attempts_remaining(self) -> int:
        if self.is_locked:
            return 0
        return max(0, self.max_attempts - self._failed_attempts)

    def check_pin(self, candidate: str) -> PinCheckResult:
        """Validate ``candidate`` PIN and update anti-bruteforce lockout state."""
        if not self.is_configured:
            return PinCheckResult(
                success=False,
                locked=False,
                lock_seconds_remaining=0,
                attempts_remaining=0,
                bruteforce_triggered=False,
                message_fr=(
                    "Aucun Code PIN parent n'est encore configuré. "
                    "Lance « python main.py --set-pin » pour le définir."
                ),
            )

        rem_lock = self.lock_seconds_remaining
        if rem_lock > 0:
            return PinCheckResult(
                success=False,
                locked=True,
                lock_seconds_remaining=rem_lock,
                attempts_remaining=0,
                bruteforce_triggered=False,
                message_fr=f"Saisie temporairement bloquée — réessaie dans {rem_lock} s.",
            )

        if verify_pin(candidate, self._pin_hash):
            self._failed_attempts = 0
            self._locked_until = 0.0
            return PinCheckResult(
                success=True,
                locked=False,
                lock_seconds_remaining=0,
                attempts_remaining=self.max_attempts,
                bruteforce_triggered=False,
                message_fr="Code PIN validé !",
            )

        self._failed_attempts += 1
        if self._failed_attempts >= self.max_attempts:
            self._failed_attempts = 0
            self._locked_until = self._clock() + self.lockout_seconds
            lock_sec = self.lock_seconds_remaining
            return PinCheckResult(
                success=False,
                locked=True,
                lock_seconds_remaining=lock_sec,
                attempts_remaining=0,
                bruteforce_triggered=True,
                message_fr=(
                    f"3 essais incorrects : saisie bloquée {lock_sec} s et "
                    "alerte envoyée au parent."
                ),
            )

        left = self.max_attempts - self._failed_attempts
        word = "essai restant" if left == 1 else "essais restants"
        return PinCheckResult(
            success=False,
            locked=False,
            lock_seconds_remaining=0,
            attempts_remaining=left,
            bruteforce_triggered=False,
            message_fr=f"Code PIN incorrect — {left} {word}.",
        )

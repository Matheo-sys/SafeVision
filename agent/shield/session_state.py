"""Interruption state machine and anonymized session metrics (ADR-010 / US 2.1).

Privacy by Design: stores only anonymized text metadata (timestamps, risk
categories, actions taken, counters) in RAM — never screenshots or URLs.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

MAX_GRACE_ATTEMPTS: int = 2
DEFAULT_GRACE_DURATION_SECONDS: float = 5.0
DEFAULT_GRACE_WINDOW_SECONDS: float = 600.0  # 10 min global sliding window
DEFAULT_APP_REPEAT_WINDOW_SECONDS: float = 300.0  # 5 min per-app repeat window
APP_REPEAT_ALERT_THRESHOLD: int = 2
DEFAULT_BURST_WINDOW_SECONDS: float = 600.0  # 10 min burst escalation window
DEFAULT_BURST_LOCK_THRESHOLD: int = 5  # Warning at N-1 (4th), parent lock at N (5th)
DEFAULT_PARENT_BYPASS_SECONDS: float = 900.0
DIALOGUE_ALERT_THRESHOLD: int = 30


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class ShieldState(str, Enum):
    MONITORING = "monitoring"
    ALERT_PAUSED = "alert_paused"
    GRACE_5S = "grace_5s"
    PARENT_LOCKED = "parent_locked"
    PARENT_BYPASS_15M = "parent_bypass_15m"


class AlertAction(str, Enum):
    QUIT_APP = "quit_app"
    GRACE_5S = "grace_5s"
    PARENT_PIN = "parent_pin"


@dataclass(frozen=True)
class AlertIncident:
    category: str
    score: float
    pid: int
    app_name: str
    window_id: int = 0
    timestamp_utc: str = field(default_factory=utc_now_iso)


@dataclass(frozen=True)
class IncidentRecord:
    timestamp_utc: str
    category: str
    action_taken: str


@dataclass
class SessionMetrics:
    """In-memory anonymized counters for end-of-session child & parent recaps."""

    started_at_utc: str = field(default_factory=utc_now_iso)
    alert_count: int = 0
    alerts_by_category: dict[str, int] = field(default_factory=dict)
    quit_app_count: int = 0
    grace_exits_count: int = 0
    grace_killed_count: int = 0
    parent_bypass_count: int = 0
    pin_bruteforce_count: int = 0
    parent_burst_alerts_sent: int = 0
    incidents: list[IncidentRecord] = field(default_factory=list)

    @property
    def needs_parent_dialogue(self) -> bool:
        return self.alert_count > DIALOGUE_ALERT_THRESHOLD

    def record_alert(self, category: str) -> None:
        self.alert_count += 1
        self.alerts_by_category[category] = self.alerts_by_category.get(category, 0) + 1

    def record_action(
        self, category: str, action_taken: str, timestamp_utc: str | None = None
    ) -> IncidentRecord:
        entry = IncidentRecord(timestamp_utc or utc_now_iso(), category, action_taken)
        self.incidents.append(entry)
        return entry

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "started_at_utc": self.started_at_utc,
            "alert_count": self.alert_count,
            "alerts_by_category": dict(self.alerts_by_category),
            "quit_app_count": self.quit_app_count,
            "grace_exits_count": self.grace_exits_count,
            "grace_killed_count": self.grace_killed_count,
            "parent_bypass_count": self.parent_bypass_count,
            "pin_bruteforce_count": self.pin_bruteforce_count,
            "parent_burst_alerts_sent": self.parent_burst_alerts_sent,
            "needs_parent_dialogue": self.needs_parent_dialogue,
            "incidents_logged": len(self.incidents),
        }


class InterruptionController:
    """State machine governing ADR-010/019 calm interruption, anti-spam & parent lock.

    Progressive anti-spam escalation:
    - Global sliding window: max ``max_grace_attempts`` (2) uses of '5 s' within 10 min.
    - Per-app repeat guard: >= 2 alerts on the same app within 5 min locks '5 s' on it.
    - Burst escalation: at ``burst_lock_threshold - 1`` alerts within 10 min, warns the
      child that a parent will be alerted next time; at ``burst_lock_threshold``, emits
      an anonymized ``parent_burst_alert`` event and enters ``PARENT_LOCKED`` (only
      parent PIN unlock resumes ``MONITORING``).
    """

    def __init__(
        self,
        max_grace_attempts: int = MAX_GRACE_ATTEMPTS,
        grace_duration_seconds: float = DEFAULT_GRACE_DURATION_SECONDS,
        grace_window_seconds: float = DEFAULT_GRACE_WINDOW_SECONDS,
        app_repeat_window_seconds: float = DEFAULT_APP_REPEAT_WINDOW_SECONDS,
        app_repeat_threshold: int = APP_REPEAT_ALERT_THRESHOLD,
        burst_window_seconds: float = DEFAULT_BURST_WINDOW_SECONDS,
        burst_lock_threshold: int = DEFAULT_BURST_LOCK_THRESHOLD,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_grace_attempts < 0:
            raise ValueError(f"max_grace_attempts must be >= 0, got {max_grace_attempts}")
        if grace_duration_seconds <= 0:
            raise ValueError(f"grace_duration_seconds must be > 0, got {grace_duration_seconds}")
        if grace_window_seconds <= 0 or app_repeat_window_seconds <= 0 or burst_window_seconds <= 0:
            raise ValueError("anti-spam window durations must be > 0")
        if burst_lock_threshold < 2:
            raise ValueError(f"burst_lock_threshold must be >= 2, got {burst_lock_threshold}")

        self.max_grace_attempts = max_grace_attempts
        self.grace_duration_seconds = grace_duration_seconds
        self.grace_window_seconds = grace_window_seconds
        self.app_repeat_window_seconds = app_repeat_window_seconds
        self.app_repeat_threshold = app_repeat_threshold
        self.burst_window_seconds = burst_window_seconds
        self.burst_lock_threshold = burst_lock_threshold
        self._clock = clock

        self.state: ShieldState = ShieldState.MONITORING
        self.active_incident: AlertIncident | None = None
        self._grace_timestamps: list[float] = []
        self._recent_alert_timestamps: list[float] = []
        self._app_alert_timestamps: dict[str, list[float]] = {}
        self._bypassed_processes: dict[int, tuple[str, float]] = {}  # pid -> (app_name, deadline)
        self._grace_deadline: float = 0.0
        self._bypass_deadline: float = 0.0
        self.metrics: SessionMetrics = SessionMetrics()

    @staticmethod
    def _app_key(app_name: str) -> str:
        return app_name.strip().lower()

    def _prune_windows(self) -> None:
        now = self._clock()
        self._grace_timestamps = [
            ts for ts in self._grace_timestamps if now - ts < self.grace_window_seconds
        ]
        self._recent_alert_timestamps = [
            ts for ts in self._recent_alert_timestamps if now - ts < self.burst_window_seconds
        ]
        for pid in [p for p, (_name, dl) in self._bypassed_processes.items() if now >= dl]:
            del self._bypassed_processes[pid]
        for key in list(self._app_alert_timestamps):
            recent = [
                ts for ts in self._app_alert_timestamps[key]
                if now - ts < self.app_repeat_window_seconds
            ]
            if recent:
                self._app_alert_timestamps[key] = recent
            else:
                del self._app_alert_timestamps[key]

    @property
    def recent_burst_alert_count(self) -> int:
        self._prune_windows()
        return len(self._recent_alert_timestamps)

    @property
    def escalation_level(self) -> str:
        """Return 'parent_locked', 'warning' (next alert locks), or 'none'."""
        if self.state == ShieldState.PARENT_LOCKED:
            return "parent_locked"
        if self.recent_burst_alert_count >= self.burst_lock_threshold - 1:
            return "warning"
        return "none"

    @property
    def grace_attempts_used(self) -> int:
        self._prune_windows()
        return len(self._grace_timestamps)

    @property
    def active_app_alert_count(self) -> int:
        if self.active_incident is None:
            return 0
        key = self._app_key(self.active_incident.app_name)
        if not key:
            return 0
        self._prune_windows()
        return len(self._app_alert_timestamps.get(key, ()))

    @property
    def is_repeat_app_alert(self) -> bool:
        return self.active_app_alert_count >= self.app_repeat_threshold

    @property
    def grace_block_reason(self) -> str:
        """Return 'parent_locked', 'repeat_app', 'global_cap', or ''."""
        if self.state == ShieldState.PARENT_LOCKED:
            return "parent_locked"
        if self.is_repeat_app_alert:
            return "repeat_app"
        if self.grace_attempts_used >= self.max_grace_attempts:
            return "global_cap"
        return ""

    @property
    def can_use_grace(self) -> bool:
        return self.grace_block_reason == ""

    @property
    def grace_attempts_remaining(self) -> int:
        if not self.can_use_grace:
            return 0
        return max(0, self.max_grace_attempts - self.grace_attempts_used)

    @property
    def grace_seconds_remaining(self) -> float:
        return max(0.0, self._grace_deadline - self._clock()) if self.state == ShieldState.GRACE_5S else 0.0

    @property
    def bypass_seconds_remaining(self) -> float:
        self._prune_windows()
        now = self._clock()
        global_rem = (
            max(0.0, self._bypass_deadline - now)
            if self.state == ShieldState.PARENT_BYPASS_15M
            else 0.0
        )
        proc_rem = max(
            (max(0.0, dl - now) for _name, dl in self._bypassed_processes.values()),
            default=0.0,
        )
        return max(global_rem, proc_rem)

    def is_bypass_active(self) -> bool:
        """True when a global (fullscreen fallback) bypass is currently active."""
        if self.state != ShieldState.PARENT_BYPASS_15M:
            return False
        if self._clock() >= self._bypass_deadline:
            self.state = ShieldState.MONITORING
            self._bypass_deadline = 0.0
            return False
        return True

    def is_process_bypassed(self, pid: int) -> bool:
        """True when ``pid`` is covered by an active parent pause (scoped or global)."""
        if self.is_bypass_active():
            return True
        if pid <= 0:
            return False
        self._prune_windows()
        return pid in self._bypassed_processes

    def has_active_process_bypasses(self) -> bool:
        self._prune_windows()
        return bool(self._bypassed_processes)

    def active_bypassed_apps(self) -> list[str]:
        self._prune_windows()
        return [name or f"pid:{pid}" for pid, (name, _dl) in self._bypassed_processes.items()]

    def bypass_scope_label(self) -> str:
        apps = self.active_bypassed_apps()
        if not apps:
            return ""
        if len(apps) == 1:
            return apps[0]
        return f"{len(apps)} apps"

    def on_confirmed_alert(self, incident: AlertIncident) -> bool:
        if self.is_process_bypassed(incident.pid) or self.state in (
            ShieldState.ALERT_PAUSED,
            ShieldState.PARENT_LOCKED,
        ):
            return False
        self._prune_windows()
        now = self._clock()
        self.active_incident = incident
        self.metrics.record_alert(incident.category)
        self._recent_alert_timestamps.append(now)
        key = self._app_key(incident.app_name)
        if key:
            self._app_alert_timestamps.setdefault(key, []).append(now)

        if len(self._recent_alert_timestamps) >= self.burst_lock_threshold:
            self.state = ShieldState.PARENT_LOCKED
            self.metrics.parent_burst_alerts_sent += 1
            self.metrics.record_action(incident.category, "parent_burst_alert", incident.timestamp_utc)
        else:
            self.state = ShieldState.ALERT_PAUSED
        return True

    def choose_quit(self) -> AlertIncident | None:
        if self.state != ShieldState.ALERT_PAUSED or self.active_incident is None:
            return None
        incident = self.active_incident
        self.metrics.quit_app_count += 1
        self.metrics.record_action(incident.category, "quit_app", incident.timestamp_utc)
        self.active_incident = None
        self.state = ShieldState.MONITORING
        return incident

    def choose_grace_5s(self) -> bool:
        if self.state != ShieldState.ALERT_PAUSED or self.active_incident is None or not self.can_use_grace:
            return False
        now = self._clock()
        self._grace_timestamps.append(now)
        self._grace_deadline = now + self.grace_duration_seconds
        self.state = ShieldState.GRACE_5S
        return True

    def is_grace_expired(self) -> bool:
        return self.state == ShieldState.GRACE_5S and self._clock() >= self._grace_deadline

    def complete_grace_check(self, still_unsafe: bool) -> tuple[str, AlertIncident | None]:
        if self.state != ShieldState.GRACE_5S:
            return ("ignored", None)
        incident = self.active_incident
        self.active_incident = None
        self._grace_deadline = 0.0
        self.state = ShieldState.MONITORING

        if not still_unsafe:
            self.metrics.grace_exits_count += 1
            if incident is not None:
                self.metrics.record_action(incident.category, "grace_5s_resolved")
            return ("resolved", None)

        self.metrics.grace_killed_count += 1
        if incident is not None:
            self.metrics.record_action(incident.category, "grace_5s_killed")
        return ("auto_close", incident)

    def unlock_parent_lock(self) -> AlertIncident | None:
        """Unlock PARENT_LOCKED after valid Parent PIN (US 2.2) and resume normal monitoring."""
        if self.state != ShieldState.PARENT_LOCKED:
            return None
        incident = self.active_incident
        category = incident.category if incident else "security"
        self.metrics.record_action(category, "parent_lock_unlocked")
        self.active_incident = None
        self._recent_alert_timestamps.clear()
        self._grace_timestamps.clear()
        self._app_alert_timestamps.clear()
        self.state = ShieldState.MONITORING
        return incident

    def start_parent_bypass(
        self,
        duration_seconds: float = DEFAULT_PARENT_BYPASS_SECONDS,
        *,
        pid: int | None = None,
        app_name: str | None = None,
    ) -> None:
        """Pause protection for 15 min scoped to the offending PID(s) (or global if no PID)."""
        if duration_seconds <= 0:
            raise ValueError(f"duration_seconds must be > 0, got {duration_seconds}")
        incident = self.active_incident
        target_pid = incident.pid if (pid is None and incident is not None) else (pid or 0)
        target_app = (
            incident.app_name if (app_name is None and incident is not None) else (app_name or "")
        )
        category = incident.category if incident else "safe"
        self.metrics.parent_bypass_count += 1
        self.metrics.record_action(category, "pin_bypass_15m")
        self.active_incident = None
        # Parent confirmation (false positive / homework) cleanly resets anti-spam caps.
        self._recent_alert_timestamps.clear()
        self._grace_timestamps.clear()
        self._app_alert_timestamps.clear()
        self._grace_deadline = 0.0

        deadline = self._clock() + duration_seconds
        if target_pid > 0:
            # Scoped bypass: only the offending process(es) are paused; all other apps stay guarded!
            self._bypassed_processes[target_pid] = (target_app, deadline)
            self.state = ShieldState.MONITORING
        else:
            # Global fallback when no specific window PID is available (e.g. fullscreen-scan).
            self._bypass_deadline = deadline
            self.state = ShieldState.PARENT_BYPASS_15M

    def cancel_parent_bypass(self, pid: int | None = None) -> None:
        if pid is not None:
            self._bypassed_processes.pop(pid, None)
            return
        self._bypassed_processes.clear()
        if self.state == ShieldState.PARENT_BYPASS_15M:
            self._bypass_deadline = 0.0
            self.state = ShieldState.MONITORING

    def record_pin_bruteforce(self) -> IncidentRecord:
        self.metrics.pin_bruteforce_count += 1
        return self.metrics.record_action("security", "pin_bruteforce_attempt")

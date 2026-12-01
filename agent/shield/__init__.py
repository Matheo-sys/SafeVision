"""Cross-platform screen protection overlay, window tracking, and eco-sleep modules."""

from .overlay import (
    BlurPatch,
    LocalizedBlurOverlay,
    WindowBlurPayload,
    apply_capture_exclusion,
    build_blurred_region_patch,
    build_window_blur_payload,
)
from .power_monitor import (
    DEFAULT_ECO_IDLE_INTERVAL_SECONDS,
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    DEFAULT_SUSPENDED_POLL_INTERVAL_SECONDS,
    EcoDecision,
    EcoSleepController,
    PowerMode,
    PowerState,
    get_power_state,
)
from .window_tracker import (
    ActiveWindow,
    capture_window_rgb,
    clamp_window_to_bounds,
    compute_frame_diff,
    get_active_window,
    has_frame_changed,
)

__all__ = [
    "ActiveWindow",
    "BlurPatch",
    "DEFAULT_ECO_IDLE_INTERVAL_SECONDS",
    "DEFAULT_IDLE_TIMEOUT_SECONDS",
    "DEFAULT_SUSPENDED_POLL_INTERVAL_SECONDS",
    "EcoDecision",
    "EcoSleepController",
    "LocalizedBlurOverlay",
    "PowerMode",
    "PowerState",
    "WindowBlurPayload",
    "apply_capture_exclusion",
    "build_blurred_region_patch",
    "build_window_blur_payload",
    "capture_window_rgb",
    "clamp_window_to_bounds",
    "compute_frame_diff",
    "get_active_window",
    "get_power_state",
    "has_frame_changed",
]

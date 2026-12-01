"""Cross-platform screen protection overlay and window tracking modules for SafeVision."""

from .overlay import (
    BlurPatch,
    LocalizedBlurOverlay,
    WindowBlurPayload,
    apply_capture_exclusion,
    build_blurred_region_patch,
    build_window_blur_payload,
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
    "LocalizedBlurOverlay",
    "WindowBlurPayload",
    "apply_capture_exclusion",
    "build_blurred_region_patch",
    "build_window_blur_payload",
    "capture_window_rgb",
    "clamp_window_to_bounds",
    "compute_frame_diff",
    "get_active_window",
    "has_frame_changed",
]

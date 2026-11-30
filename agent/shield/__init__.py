"""Cross-platform screen protection overlay modules for SafeVision."""

from .overlay import (
    BlurPatch,
    LocalizedBlurOverlay,
    apply_capture_exclusion,
    build_blurred_region_patch,
)

__all__ = [
    "BlurPatch",
    "LocalizedBlurOverlay",
    "apply_capture_exclusion",
    "build_blurred_region_patch",
]

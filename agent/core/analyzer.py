"""Backwards-compatible facade over the pluggable SafeVision analyzer registry."""

from __future__ import annotations

from .base import (
    AnalysisResult,
    BaseAnalyzer,
    RegionBox,
    clamp_region,
    merge_overlapping_regions,
)
from .models.clip_onnx import (
    ClipOnnxAnalyzer,
    compute_category_probabilities,
    ensure_model_files,
    generate_grid_tiles,
    preprocess_rgb_frame,
)
from .registry import create_analyzer, list_models, register_model

# Default LocalAnalyzer alias points to the CLIP ViT-B/32 ONNX plugin.
LocalAnalyzer = ClipOnnxAnalyzer

__all__ = [
    "AnalysisResult",
    "BaseAnalyzer",
    "ClipOnnxAnalyzer",
    "LocalAnalyzer",
    "RegionBox",
    "clamp_region",
    "compute_category_probabilities",
    "create_analyzer",
    "ensure_model_files",
    "generate_grid_tiles",
    "list_models",
    "merge_overlapping_regions",
    "preprocess_rgb_frame",
    "register_model",
]

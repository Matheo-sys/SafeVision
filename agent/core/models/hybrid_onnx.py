"""Hybrid analyzer: CLIP detects all risk categories, NudeNet/grid localizes zones."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..base import AnalysisResult, BaseAnalyzer, RegionBox
from ..classifier import AgeProfile, RiskCategory
from ..registry import register_model
from .clip_onnx import ClipOnnxAnalyzer
from .nudenet_onnx import NudeNetOnnxAnalyzer

ADULT_CATEGORIES: frozenset[str] = frozenset(
    {
        "adult",
        RiskCategory.ADULT_EXPLICIT.value,
        RiskCategory.ADULT_SUGGESTIVE.value,
    }
)


@register_model("hybrid")
class HybridOnnxAnalyzer(BaseAnalyzer):
    """Combines CLIP's broad scene understanding with tight NudeNet/grid boxes."""

    model_name = "hybrid"

    def __init__(
        self,
        profile: AgeProfile | str = AgeProfile.CHILD_7_10,
        providers: Sequence[str] | None = None,
        model_dir: Path | str | None = None,
        custom_thresholds: Mapping[str, float] | None = None,
    ) -> None:
        self._clip = ClipOnnxAnalyzer(
            profile=profile,
            providers=providers,
            model_dir=model_dir,
            custom_thresholds=custom_thresholds,
            localize=False,
        )
        self._nudenet = NudeNetOnnxAnalyzer(
            profile=profile,
            providers=providers,
        )

    @property
    def active_providers(self) -> list[str]:
        return self._clip.active_providers

    def analyze_frame(self, img_rgb: NDArray[np.uint8]) -> AnalysisResult:
        """Run fast CLIP full-frame pass; localize tightly only when unsafe."""
        start = time.perf_counter()
        result = self._clip.analyze_frame(img_rgb)

        regions: list[RegionBox] = []
        if result["is_unsafe"]:
            # Prefer tight NudeNet bounding boxes on adult photos when available;
            # fall back to CLIP's tile localization for 3D/Roblox, lingerie, violence, gore.
            if result["category"] in ADULT_CATEGORIES:
                nude_regions, _, _ = self._nudenet.detect_regions(img_rgb)
                regions = nude_regions
            if not regions:
                regions = self._clip.localize_regions(img_rgb)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return {
            "is_unsafe": result["is_unsafe"],
            "category": result["category"],
            "alerts": result["alerts"],
            "regions": regions,
            "scores": result["scores"],
            "inference_ms": round(elapsed_ms, 2),
            "model_name": self.model_name,
        }

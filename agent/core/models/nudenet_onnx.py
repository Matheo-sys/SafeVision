"""Local NudeNet 320n ONNX analyzer with native bounding-box localization."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from ..base import (
    AnalysisResult,
    BaseAnalyzer,
    RegionBox,
    clamp_region,
    merge_overlapping_regions,
)
from ..classifier import AgeProfile, CategoryAlert, RiskCategory
from ..registry import register_model

EXPLICIT_CLASSES: frozenset[str] = frozenset(
    {
        "FEMALE_GENITALIA_EXPOSED",
        "MALE_GENITALIA_EXPOSED",
        "FEMALE_BREAST_EXPOSED",
        "ANUS_EXPOSED",
        "BUTTOCKS_EXPOSED",
    }
)

SUGGESTIVE_CLASSES: frozenset[str] = frozenset(
    {
        "FEMALE_BREAST_COVERED",
        "FEMALE_GENITALIA_COVERED",
        "BUTTOCKS_COVERED",
        "ANUS_COVERED",
    }
)

DEFAULT_PROVIDERS: tuple[str, ...] = (
    "CoreMLExecutionProvider",
    "CPUExecutionProvider",
)

PROFILE_NUDENET_THRESHOLDS: dict[AgeProfile, tuple[float, float]] = {
    # (explicit_threshold, suggestive_threshold)
    AgeProfile.CHILD_7_10: (0.45, 0.50),
    AgeProfile.TEEN_11_14: (0.50, 0.65),
    AgeProfile.ADULT_RECOVERY: (0.50, 0.60),
}


@register_model("nudenet")
class NudeNetOnnxAnalyzer(BaseAnalyzer):
    """NudeNet 320n detector providing tight anatomical bounding boxes."""

    model_name = "nudenet"

    def __init__(
        self,
        profile: AgeProfile | str = AgeProfile.CHILD_7_10,
        providers: Sequence[str] | None = None,
        model_path: str | None = None,
        box_padding: float = 0.15,
    ) -> None:
        import nudenet
        from nudenet import NudeDetector

        self.profile: AgeProfile = (
            profile if isinstance(profile, AgeProfile) else AgeProfile(profile)
        )
        self.explicit_threshold, self.suggestive_threshold = PROFILE_NUDENET_THRESHOLDS[
            self.profile
        ]
        self.box_padding: float = box_padding

        requested = (
            list(providers) if providers is not None else list(DEFAULT_PROVIDERS)
        )
        available = set(ort.get_available_providers())
        selected = [p for p in requested if p in available] or ["CPUExecutionProvider"]

        self.detector = NudeDetector(model_path=model_path, providers=selected)

        # nudenet 3.4.2 ignores providers in __init__; rebind session for CoreML/GPU.
        active = self.detector.onnx_session.get_providers()
        if selected[0] != "CPUExecutionProvider" and selected[0] not in active:
            resolved_model = model_path or os.path.join(
                os.path.dirname(nudenet.__file__),
                "320n.onnx",
            )
            try:
                self.detector.onnx_session = ort.InferenceSession(
                    resolved_model,
                    providers=selected,
                )
            except Exception:
                pass

    @property
    def active_providers(self) -> list[str]:
        return list(self.detector.onnx_session.get_providers())

    def detect_regions(self, img_rgb: NDArray[np.uint8]) -> tuple[list[RegionBox], list[CategoryAlert], dict[str, float]]:
        """Run NudeDetector on RGB frame and return normalized RegionBoxes + alerts."""
        height, width = img_rgb.shape[:2]
        detections = self.detector.detect(img_rgb)

        regions: list[RegionBox] = []
        alerts: list[CategoryAlert] = []
        max_explicit = 0.0
        max_suggestive = 0.0

        for det in detections:
            label = str(det["class"])
            score = float(det["score"])
            box = det["box"]  # [x, y, w, h] in pixels

            category: str | None = None
            threshold = 1.0
            if label in EXPLICIT_CLASSES:
                max_explicit = max(max_explicit, score)
                if score >= self.explicit_threshold:
                    category = RiskCategory.ADULT_EXPLICIT.value
                    threshold = self.explicit_threshold
            elif label in SUGGESTIVE_CLASSES:
                max_suggestive = max(max_suggestive, score)
                if score >= self.suggestive_threshold:
                    category = RiskCategory.ADULT_SUGGESTIVE.value
                    threshold = self.suggestive_threshold

            if category is not None:
                nx = float(box[0]) / max(width, 1)
                ny = float(box[1]) / max(height, 1)
                nw = float(box[2]) / max(width, 1)
                nh = float(box[3]) / max(height, 1)
                regions.append(
                    clamp_region(
                        nx,
                        ny,
                        nw,
                        nh,
                        category=category,
                        score=score,
                        padding=self.box_padding,
                    )
                )
                alerts.append(
                    {
                        "category": category,
                        "score": round(score, 3),
                        "threshold": threshold,
                    }
                )

        alerts.sort(key=lambda item: item["score"], reverse=True)
        merged_regions = merge_overlapping_regions(regions, gap=0.02)
        adult_score = round(max(max_explicit, max_suggestive), 3)
        scores = {
            RiskCategory.SAFE.value: round(max(0.0, 1.0 - adult_score), 3),
            RiskCategory.ADULT_EXPLICIT.value: round(max_explicit, 3),
            RiskCategory.ADULT_SUGGESTIVE.value: round(max_suggestive, 3),
            RiskCategory.VIOLENCE.value: 0.0,
            RiskCategory.GORE.value: 0.0,
            "adult": adult_score,
        }
        return merged_regions, alerts, scores

    def analyze_frame(self, img_rgb: NDArray[np.uint8]) -> AnalysisResult:
        """Run NudeNet on an in-memory RGB frame and return localized regions."""
        if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
            raise ValueError(
                f"Expected a 3-channel RGB image array (H, W, 3), got shape {img_rgb.shape}"
            )

        start = time.perf_counter()
        regions, alerts, scores = self.detect_regions(img_rgb)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return {
            "is_unsafe": len(alerts) > 0,
            "category": alerts[0]["category"] if alerts else RiskCategory.SAFE.value,
            "alerts": alerts,
            "regions": regions,
            "scores": scores,
            "inference_ms": round(elapsed_ms, 2),
            "model_name": self.model_name,
        }

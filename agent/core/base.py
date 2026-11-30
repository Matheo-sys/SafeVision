"""Unified analyzer interface and shared region/result contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar, TypedDict

import numpy as np
from numpy.typing import NDArray

from .classifier import CategoryAlert


class RegionBox(TypedDict):
    """Normalized [0.0, 1.0] screen region to blur (resolution-independent)."""

    x: float
    y: float
    w: float
    h: float
    category: str
    score: float


class AnalysisResult(TypedDict):
    """Unified anonymized inference output returned by every registered model."""

    is_unsafe: bool
    category: str
    alerts: list[CategoryAlert]
    regions: list[RegionBox]
    scores: dict[str, float]
    inference_ms: float
    model_name: str


def clamp_region(
    x: float,
    y: float,
    w: float,
    h: float,
    category: str,
    score: float,
    padding: float = 0.0,
) -> RegionBox:
    """Create a normalized RegionBox safely clamped inside [0.0, 1.0]."""
    x1 = max(0.0, x - w * padding)
    y1 = max(0.0, y - h * padding)
    x2 = min(1.0, x + w * (1.0 + padding))
    y2 = min(1.0, y + h * (1.0 + padding))
    return {
        "x": round(x1, 4),
        "y": round(y1, 4),
        "w": round(max(0.0, x2 - x1), 4),
        "h": round(max(0.0, y2 - y1), 4),
        "category": category,
        "score": round(float(score), 3),
    }


def merge_overlapping_regions(
    regions: Sequence[RegionBox],
    gap: float = 0.02,
) -> list[RegionBox]:
    """Merge touching or overlapping RegionBoxes into clean blur rectangles."""
    if len(regions) <= 1:
        return list(regions)

    boxes = [dict(r) for r in regions]
    merged = True
    while merged:
        merged = False
        result: list[dict[str, object]] = []
        used = [False] * len(boxes)

        for i in range(len(boxes)):
            if used[i]:
                continue
            cur = boxes[i]
            used[i] = True
            ax1 = float(cur["x"])
            ay1 = float(cur["y"])
            ax2 = ax1 + float(cur["w"])
            ay2 = ay1 + float(cur["h"])
            best_score = float(cur["score"])
            best_cat = str(cur["category"])

            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                other = boxes[j]
                bx1 = float(other["x"])
                by1 = float(other["y"])
                bx2 = bx1 + float(other["w"])
                by2 = by1 + float(other["h"])

                overlaps_x = ax1 <= bx2 + gap and bx1 <= ax2 + gap
                overlaps_y = ay1 <= by2 + gap and by1 <= ay2 + gap
                if overlaps_x and overlaps_y:
                    ax1 = min(ax1, bx1)
                    ay1 = min(ay1, by1)
                    ax2 = max(ax2, bx2)
                    ay2 = max(ay2, by2)
                    other_score = float(other["score"])
                    if other_score > best_score:
                        best_score = other_score
                        best_cat = str(other["category"])
                    used[j] = True
                    merged = True

            result.append(
                {
                    "x": round(ax1, 4),
                    "y": round(ay1, 4),
                    "w": round(ax2 - ax1, 4),
                    "h": round(ay2 - ay1, 4),
                    "category": best_cat,
                    "score": round(best_score, 3),
                }
            )
        boxes = result

    return [
        {
            "x": float(b["x"]),
            "y": float(b["y"]),
            "w": float(b["w"]),
            "h": float(b["h"]),
            "category": str(b["category"]),
            "score": float(b["score"]),
        }
        for b in boxes
    ]


class BaseAnalyzer(ABC):
    """Minimal contract every local AI model plugin must implement."""

    model_name: ClassVar[str]

    @property
    @abstractmethod
    def active_providers(self) -> list[str]:
        """Return active inference execution providers (e.g. CoreML, CPU)."""

    @abstractmethod
    def analyze_frame(self, img_rgb: NDArray[np.uint8]) -> AnalysisResult:
        """Analyze an in-memory RGB frame and return anonymized metadata + regions."""

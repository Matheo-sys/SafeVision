"""Unified analyzer interface and shared region/result contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import ClassVar, TypedDict

import numpy as np
from numpy.typing import NDArray

from .classifier import CategoryAlert, RiskCategory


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


def subdivide_box(
    x: float,
    y: float,
    w: float,
    h: float,
) -> list[tuple[float, float, float, float]]:
    """Split a normalized box into four equal 2x2 sub-tiles."""
    hw = w / 2.0
    hh = h / 2.0
    return [
        (x, y, hw, hh),
        (x + hw, y, hw, hh),
        (x, y + hh, hw, hh),
        (x + hw, y + hh, hw, hh),
    ]


def _decision_max_risk(decision: Mapping[str, object]) -> float:
    scores = decision["scores"]
    if not isinstance(scores, Mapping):
        return 0.0
    return max(
        float(scores.get("adult", 0.0)),
        float(scores.get("violence", 0.0)),
        float(scores.get("gore", 0.0)),
    )


def localize_quadtree_tight(
    evaluate_boxes: Callable[
        [Sequence[tuple[float, float, float, float]]],
        list[tuple[tuple[float, float, float, float], Mapping[str, object]]],
    ],
    max_depth: int = 3,
    max_branches: int = 1,
    refine_risk_threshold: float = 0.30,
) -> list[RegionBox]:
    """Zoom progressively (2x2 -> 4x4 -> 8x8) to produce the tightest unsafe square(s).

    At depth 3, each sub-tile covers 12.5% x 12.5% (1.56% of the screen),
    minimizing visual obstruction while highlighting the exact hotspot.
    """
    # Level 1: 2x2 quadrants (50% x 50%)
    level1 = evaluate_boxes(subdivide_box(0.0, 0.0, 1.0, 1.0))
    suspect_l1 = [
        item
        for item in level1
        if bool(item[1]["is_unsafe"]) or _decision_max_risk(item[1]) >= refine_risk_threshold
    ]
    if not suspect_l1:
        suspect_l1 = [max(level1, key=lambda item: _decision_max_risk(item[1]))]
    suspect_l1.sort(key=lambda item: _decision_max_risk(item[1]), reverse=True)

    # Level 2: 4x4 sub-tiles (25% x 25%) inside the top suspect quadrant(s)
    l2_boxes: list[tuple[float, float, float, float]] = []
    for (qx, qy, qw, qh), _ in suspect_l1[:max_branches]:
        l2_boxes.extend(subdivide_box(qx, qy, qw, qh))
    level2 = evaluate_boxes(l2_boxes)

    hot_l2 = [item for item in level2 if bool(item[1]["is_unsafe"])]
    if not hot_l2:
        hot_l2 = [max(level2, key=lambda item: _decision_max_risk(item[1]))]
    hot_l2.sort(key=lambda item: _decision_max_risk(item[1]), reverse=True)

    if max_depth <= 2:
        return [
            clamp_region(
                b[0],
                b[1],
                b[2],
                b[3],
                category=str(d["category"])
                if d["category"] != RiskCategory.SAFE.value
                else "adult",
                score=_decision_max_risk(d),
            )
            for b, d in hot_l2
        ]

    # Level 3: 8x8 fine squares (12.5% x 12.5%) inside the hottest Level-2 tile(s)
    l3_boxes: list[tuple[float, float, float, float]] = []
    for (tx, ty, tw, th), _ in hot_l2[:max_branches]:
        l3_boxes.extend(subdivide_box(tx, ty, tw, th))
    level3 = evaluate_boxes(l3_boxes)

    hot_l3 = [item for item in level3 if bool(item[1]["is_unsafe"])]
    if not hot_l3:
        # Keep only the single highest-risk 12.5% x 12.5% square right on the peak
        hot_l3 = [max(level3, key=lambda item: _decision_max_risk(item[1]))]

    regions: list[RegionBox] = []
    for (fx, fy, fw, fh), dec in hot_l3:
        alerts = dec.get("alerts")
        if isinstance(alerts, list) and alerts:
            score = float(alerts[0]["score"])
        else:
            score = _decision_max_risk(dec)
        cat = str(dec["category"])
        if cat == RiskCategory.SAFE.value:
            cat = "adult"
        regions.append(clamp_region(fx, fy, fw, fh, category=cat, score=score))
    return regions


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

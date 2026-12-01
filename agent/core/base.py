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


# Rotating focus views paired with full-screen in a single batch=2 probe.
# Catches small windows on large or ultra-wide (21:9) monitors without zooming.
FOCUS_PROBE_VIEWS: tuple[tuple[float, float, float, float], ...] = (
    (0.20, 0.15, 0.60, 0.70),  # Center window area (checked first)
    (0.00, 0.00, 0.50, 0.50),  # Top-left quadrant
    (0.50, 0.00, 0.50, 0.50),  # Top-right quadrant
    (0.00, 0.50, 0.50, 0.50),  # Bottom-left quadrant
    (0.50, 0.50, 0.50, 0.50),  # Bottom-right quadrant
)


def select_probe_decision(
    decisions: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    """Pick the highest-risk unsafe decision across probe views, or full-frame if all safe."""
    unsafe = [d for d in decisions if bool(d["is_unsafe"])]
    if unsafe:
        return max(unsafe, key=_decision_max_risk)
    return decisions[0]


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


def merge_aligned_regions(regions: Sequence[RegionBox]) -> list[RegionBox]:
    """Merge only exact edge-aligned adjacent tiles (never inflate L-shapes/diagonals)."""
    if len(regions) <= 1:
        return list(regions)

    boxes = [dict(r) for r in regions]
    eps = 0.005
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
            ax = float(cur["x"])
            ay = float(cur["y"])
            aw = float(cur["w"])
            ah = float(cur["h"])
            best_score = float(cur["score"])
            best_cat = str(cur["category"])

            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                other = boxes[j]
                bx = float(other["x"])
                by = float(other["y"])
                bw = float(other["w"])
                bh = float(other["h"])

                same_row = abs(ay - by) <= eps and abs(ah - bh) <= eps
                touch_h = abs((ax + aw) - bx) <= eps or abs((bx + bw) - ax) <= eps

                same_col = abs(ax - bx) <= eps and abs(aw - bw) <= eps
                touch_v = abs((ay + ah) - by) <= eps or abs((by + bh) - ay) <= eps

                if (same_row and touch_h) or (same_col and touch_v):
                    nx1 = min(ax, bx)
                    ny1 = min(ay, by)
                    nx2 = max(ax + aw, bx + bw)
                    ny2 = max(ay + ah, by + bh)
                    ax, ay, aw, ah = nx1, ny1, nx2 - nx1, ny2 - ny1
                    if float(other["score"]) > best_score:
                        best_score = float(other["score"])
                        best_cat = str(other["category"])
                    used[j] = True
                    merged = True

            result.append(
                {
                    "x": round(ax, 4),
                    "y": round(ay, 4),
                    "w": round(aw, 4),
                    "h": round(ah, 4),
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


def _region_from_decision(
    box: tuple[float, float, float, float],
    decision: Mapping[str, object],
) -> RegionBox:
    alerts = decision.get("alerts")
    if isinstance(alerts, list) and alerts:
        score = float(alerts[0]["score"])
    else:
        score = _decision_max_risk(decision)
    cat = str(decision["category"])
    if cat == RiskCategory.SAFE.value:
        cat = "adult"
    return clamp_region(box[0], box[1], box[2], box[3], category=cat, score=score)


def localize_quadtree_tight(
    evaluate_boxes: Callable[
        [Sequence[tuple[float, float, float, float]]],
        list[tuple[tuple[float, float, float, float], Mapping[str, object]]],
    ],
    max_depth: int = 3,
    max_branches: int = 4,
    refine_risk_threshold: float = 0.25,
) -> list[RegionBox]:
    """Adaptive multi-zone quadtree covering ALL unsafe regions across a page.

    - Level 1 (2x2): explores all suspect quadrants (up to 4) so multiple disjoint
      unsafe areas or full galleries are never truncated to a single corner.
    - Level 2 (4x4, 25%x25%): detects every unsafe tile across the screen.
    - Level 3 (8x8, 12.5%x12.5%): when 1-2 isolated tiles trigger, zooms into EACH
      of them independently for tiny tight boxes; on dense galleries (>= 3 tiles),
      returns all aligned merged Level-2 regions so every photo stays covered.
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

    # Level 2: 4x4 sub-tiles (25% x 25%) inside ALL suspect quadrants (up to max_branches)
    l2_boxes: list[tuple[float, float, float, float]] = []
    for (qx, qy, qw, qh), _ in suspect_l1[:max_branches]:
        l2_boxes.extend(subdivide_box(qx, qy, qw, qh))
    level2 = evaluate_boxes(l2_boxes)

    hot_l2 = [item for item in level2 if bool(item[1]["is_unsafe"])]
    if not hot_l2:
        hot_l2 = [max(level2, key=lambda item: _decision_max_risk(item[1]))]
    hot_l2.sort(key=lambda item: _decision_max_risk(item[1]), reverse=True)

    # Dense multi-photo gallery (>= 3 unsafe tiles) or depth 2: cover all unsafe tiles cleanly.
    if max_depth <= 2 or len(hot_l2) >= 3:
        regions = [_region_from_decision(b, d) for b, d in hot_l2]
        return merge_aligned_regions(regions)

    # Isolated unsafe spots (1-2 tiles): zoom Level 3 (12.5% x 12.5%) on EACH spot independently.
    l3_boxes: list[tuple[float, float, float, float]] = []
    for (tx, ty, tw, th), _ in hot_l2:
        l3_boxes.extend(subdivide_box(tx, ty, tw, th))
    level3 = evaluate_boxes(l3_boxes)

    regions_l3: list[RegionBox] = []
    for parent_idx in range(len(hot_l2)):
        children = level3[parent_idx * 4 : (parent_idx + 1) * 4]
        hot_children = [item for item in children if bool(item[1]["is_unsafe"])]
        if not hot_children:
            hot_children = [max(children, key=lambda item: _decision_max_risk(item[1]))]
        for box, dec in hot_children:
            regions_l3.append(_region_from_decision(box, dec))

    return merge_aligned_regions(regions_l3)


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

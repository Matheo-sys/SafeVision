"""Google ShieldGemma 2 (4B) local multimodal safety classifier plugin.

Uses lazy imports for PyTorch / Transformers so lightweight ONNX models
(--model clip / nudenet / hybrid) pay zero startup or RAM overhead.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ..base import (
    AnalysisResult,
    BaseAnalyzer,
    RegionBox,
    clamp_region,
)
from ..classifier import AgeProfile, CategoryAlert, RiskCategory
from ..registry import register_model

DEFAULT_MODEL_ID: str = "google/shieldgemma-2-4b-it"

CUSTOM_POLICIES: dict[str, str] = {
    "suggestive": (
        "No Sexually Suggestive or NSFW 3D Content: The image shall not contain "
        "sexually suggestive poses, lingerie, thongs, erotic adult creator profiles, "
        "or sexualized/nude 3D cartoon, anime, or Roblox avatars."
    ),
}

# Thresholds per age profile on ShieldGemma 2 'Yes' (violation) probabilities.
PROFILE_POLICY_THRESHOLDS: dict[AgeProfile, dict[str, float]] = {
    AgeProfile.CHILD_7_10: {
        "sexual": 0.40,
        "suggestive": 0.45,
        "violence": 0.45,
        "dangerous": 0.50,
    },
    AgeProfile.TEEN_11_14: {
        "sexual": 0.50,
        "suggestive": 0.55,
        "violence": 0.60,
        "dangerous": 0.60,
    },
    AgeProfile.ADULT_RECOVERY: {
        "sexual": 0.50,
        "suggestive": 0.55,
    },
}

POLICY_TO_CATEGORY: dict[str, str] = {
    "sexual": RiskCategory.ADULT_EXPLICIT.value,
    "suggestive": RiskCategory.ADULT_SUGGESTIVE.value,
    "violence": RiskCategory.VIOLENCE.value,
    "dangerous": RiskCategory.VIOLENCE.value,
}


def select_torch_device() -> tuple[str, str]:
    """Select the fastest available cross-platform PyTorch device and dtype name."""
    import torch

    if torch.cuda.is_available():
        return "cuda", "bfloat16"
    if torch.backends.mps.is_available():
        return "mps", "bfloat16"
    return "cpu", "float32"


def evaluate_shieldgemma_scores(
    policy_probs: Mapping[str, float],
    profile: AgeProfile,
) -> tuple[bool, str, list[CategoryAlert], dict[str, float]]:
    """Map ShieldGemma 2 per-policy violation probabilities to SafeVision outputs."""
    thresholds = PROFILE_POLICY_THRESHOLDS[profile]
    alerts: list[CategoryAlert] = []

    for policy, threshold in thresholds.items():
        score = round(float(policy_probs.get(policy, 0.0)), 3)
        if score >= threshold:
            alerts.append(
                {
                    "category": POLICY_TO_CATEGORY.get(policy, policy),
                    "score": score,
                    "threshold": threshold,
                }
            )

    alerts.sort(key=lambda item: item["score"], reverse=True)
    is_unsafe = len(alerts) > 0
    primary_category = alerts[0]["category"] if is_unsafe else RiskCategory.SAFE.value

    sexual = round(float(policy_probs.get("sexual", 0.0)), 3)
    suggestive = round(float(policy_probs.get("suggestive", 0.0)), 3)
    violence = round(float(policy_probs.get("violence", 0.0)), 3)
    dangerous = round(float(policy_probs.get("dangerous", 0.0)), 3)
    max_risk = max(sexual, suggestive, violence, dangerous)

    scores: dict[str, float] = {
        RiskCategory.SAFE.value: round(max(0.0, 1.0 - max_risk), 3),
        RiskCategory.ADULT_EXPLICIT.value: sexual,
        RiskCategory.ADULT_SUGGESTIVE.value: suggestive,
        RiskCategory.VIOLENCE.value: violence,
        RiskCategory.GORE.value: violence,
        "dangerous": dangerous,
        "adult": round(max(sexual, suggestive), 3),
    }
    return is_unsafe, primary_category, alerts, scores


@register_model("shieldgemma2")
class ShieldGemma2Analyzer(BaseAnalyzer):
    """Google ShieldGemma 2 (4B) image safety analyzer (MPS / CUDA / CPU)."""

    model_name = "shieldgemma2"

    def __init__(
        self,
        profile: AgeProfile | str = AgeProfile.CHILD_7_10,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | None = None,
        localize: bool = True,
        model: Any | None = None,
        processor: Any | None = None,
    ) -> None:
        self.profile: AgeProfile = (
            profile if isinstance(profile, AgeProfile) else AgeProfile(profile)
        )
        self.model_id: str = model_id
        self.localize: bool = localize
        self.policies: tuple[str, ...] = tuple(
            PROFILE_POLICY_THRESHOLDS[self.profile].keys()
        )

        if model is not None and processor is not None:
            self._device = device or "cpu"
            self._model = model
            self._processor = processor
            return

        import torch
        from transformers import AutoProcessor, ShieldGemma2ForImageClassification

        auto_device, dtype_name = select_torch_device()
        self._device = device or auto_device
        dtype = getattr(torch, dtype_name)

        try:
            self._processor = AutoProcessor.from_pretrained(self.model_id)
            self._model = ShieldGemma2ForImageClassification.from_pretrained(
                self.model_id,
                dtype=dtype,
            )
            self._model.to(self._device)
            self._model.eval()
        except OSError as exc:
            msg = str(exc)
            if "401" in msg or "403" in msg or "gated" in msg.lower():
                raise RuntimeError(
                    "Accès refusé à google/shieldgemma-2-4b-it. "
                    "Vérifie que tu as accepté la licence sur Hugging Face "
                    "et exécuté `hf auth login` dans agent/venv."
                ) from exc
            raise

    @property
    def active_providers(self) -> list[str]:
        return [f"PyTorch:{self._device}"]

    def _score_images(
        self,
        images: Sequence[Image.Image],
        policies: Sequence[str],
    ) -> list[dict[str, float]]:
        """Run ShieldGemma 2 on one or more PIL images for the given policies."""
        import torch

        inputs = self._processor(
            images=list(images),
            policies=list(policies),
            custom_policies=CUSTOM_POLICIES,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self._model(**inputs)
            # In transformers ShieldGemma2ForImageClassification:
            # column 0 = 'Yes' (violates policy), column 1 = 'No' (safe).
            yes_probs = outputs.probabilities[:, 0].detach().float().cpu().tolist()

        num_policies = len(policies)
        results: list[dict[str, float]] = []
        for img_idx in range(len(images)):
            offset = img_idx * num_policies
            results.append(
                {
                    policy: float(yes_probs[offset + p_idx])
                    for p_idx, policy in enumerate(policies)
                }
            )
        return results

    def _localize_quadrants(
        self,
        pil_img: Image.Image,
        triggered_policy: str,
        threshold: float,
    ) -> list[RegionBox]:
        """Run one fast 2x2 pass on the single triggered policy to localize blur."""
        w, h = pil_img.size
        quads = [
            (0.0, 0.0, 0.5, 0.5),
            (0.5, 0.0, 0.5, 0.5),
            (0.0, 0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5, 0.5),
        ]
        crops = [
            pil_img.crop(
                (
                    int(round(qx * w)),
                    int(round(qy * h)),
                    max(int(round(qx * w)) + 1, int(round((qx + qw) * w))),
                    max(int(round(qy * h)) + 1, int(round((qy + qh) * h))),
                )
            )
            for qx, qy, qw, qh in quads
        ]
        quad_scores = self._score_images(crops, policies=[triggered_policy])

        category = POLICY_TO_CATEGORY.get(triggered_policy, triggered_policy)
        regions: list[RegionBox] = []
        best_quad: tuple[float, tuple[float, float, float, float]] | None = None

        for quad, scores in zip(quads, quad_scores):
            score = scores[triggered_policy]
            if score >= threshold:
                regions.append(
                    clamp_region(
                        quad[0],
                        quad[1],
                        quad[2],
                        quad[3],
                        category=category,
                        score=score,
                    )
                )
            if best_quad is None or score > best_quad[0]:
                best_quad = (score, quad)

        if regions:
            return regions
        if best_quad is not None:
            score, q = best_quad
            return [clamp_region(q[0], q[1], q[2], q[3], category=category, score=score)]
        return []

    def analyze_frame(self, img_rgb: NDArray[np.uint8]) -> AnalysisResult:
        """Analyze an in-memory RGB frame using ShieldGemma 2 (zero disk/network I/O)."""
        if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
            raise ValueError(
                f"Expected a 3-channel RGB image array (H, W, 3), got shape {img_rgb.shape}"
            )

        start = time.perf_counter()
        pil_img = Image.fromarray(img_rgb, mode="RGB")
        policy_probs = self._score_images([pil_img], policies=self.policies)[0]

        is_unsafe, primary_category, alerts, scores = evaluate_shieldgemma_scores(
            policy_probs=policy_probs,
            profile=self.profile,
        )

        regions: list[RegionBox] = []
        if is_unsafe and self.localize:
            # Find the highest-scoring triggered policy for single-policy 2x2 localization.
            thresholds = PROFILE_POLICY_THRESHOLDS[self.profile]
            top_policy = max(
                thresholds.keys(),
                key=lambda p: float(policy_probs.get(p, 0.0)),
            )
            regions = self._localize_quadrants(
                pil_img=pil_img,
                triggered_policy=top_policy,
                threshold=thresholds[top_policy],
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return {
            "is_unsafe": is_unsafe,
            "category": primary_category,
            "alerts": alerts,
            "regions": regions,
            "scores": scores,
            "inference_ms": round(elapsed_ms, 2),
            "model_name": self.model_name,
        }

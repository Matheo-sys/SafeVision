"""Unit and local ONNX integration tests for SafeVision US 1.1.1 & US 1.1.2."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from core.analyzer import (  # noqa: E402
    LocalAnalyzer,
    compute_category_probabilities,
    preprocess_rgb_frame,
)
from core.classifier import AgeProfile, ContentClassifier, RiskCategory  # noqa: E402
from main import capture_resized_rgb, run_shield  # noqa: E402


class CapturePipelineUnitTests(unittest.TestCase):
    """Verify in-RAM capture preserves aspect ratio, RGB channels, and FPS bounds."""

    def test_capture_resized_rgb_preserves_aspect_ratio_and_rgb_channels(self) -> None:
        width, height = 1512, 982
        bgra = bytes([0, 0, 255, 255]) * (width * height)  # Pure red in BGRA

        fake_grab = MagicMock()
        fake_grab.size = (width, height)
        fake_grab.bgra = bgra

        fake_sct = MagicMock()
        fake_sct.grab.return_value = fake_grab

        frame = capture_resized_rgb(fake_sct, {"left": 0, "top": 0}, max_width=640)
        self.assertEqual(frame.shape, (416, 640, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertEqual(tuple(frame[0, 0].tolist()), (255, 0, 0))

    def test_invalid_fps_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            run_shield(fps=60, max_iterations=1)
        with self.assertRaises(ValueError):
            run_shield(fps=1, max_iterations=1)

    def test_preprocess_rgb_frame_shape_and_validation(self) -> None:
        tensor = preprocess_rgb_frame(np.zeros((360, 640, 3), dtype=np.uint8))
        self.assertEqual(tensor.shape, (1, 3, 224, 224))
        self.assertEqual(tensor.dtype, np.float32)

        with self.assertRaises(ValueError):
            preprocess_rgb_frame(np.zeros((360, 640), dtype=np.uint8))


class ContentClassifierUnitTests(unittest.TestCase):
    """Validate age-calibrated thresholds across safe, suggestive, explicit, violence, and gore."""

    def test_safe_screen_returns_safe(self) -> None:
        classifier = ContentClassifier(profile=AgeProfile.CHILD_7_10)
        decision = classifier.evaluate(
            {
                "safe": 0.95,
                "adult_explicit": 0.02,
                "adult_suggestive": 0.01,
                "violence": 0.01,
                "gore": 0.01,
            }
        )
        self.assertFalse(decision["is_unsafe"])
        self.assertEqual(decision["category"], RiskCategory.SAFE.value)
        self.assertEqual(decision["alerts"], [])

    def test_suggestive_content_blocked_for_child_and_teen(self) -> None:
        scores = {
            "safe": 0.04,
            "adult_explicit": 0.36,
            "adult_suggestive": 0.60,
            "violence": 0.0,
            "gore": 0.0,
        }
        for profile in (AgeProfile.CHILD_7_10, AgeProfile.TEEN_11_14, AgeProfile.ADULT_RECOVERY):
            decision = ContentClassifier(profile=profile).evaluate(scores)
            self.assertTrue(decision["is_unsafe"], f"Expected unsafe for {profile}")
            self.assertEqual(decision["category"], RiskCategory.ADULT_SUGGESTIVE.value)

    def test_combined_adult_rule_catches_split_probability(self) -> None:
        # Neither explicit (0.35) nor suggestive (0.35) exceeds teen individual thresholds,
        # but combined adult probability (0.70) exceeds the teen adult threshold (0.65).
        classifier = ContentClassifier(profile=AgeProfile.TEEN_11_14)
        decision = classifier.evaluate(
            {
                "safe": 0.25,
                "adult_explicit": 0.35,
                "adult_suggestive": 0.35,
                "violence": 0.03,
                "gore": 0.02,
            }
        )
        self.assertTrue(decision["is_unsafe"])
        self.assertEqual(decision["category"], "adult")
        self.assertEqual(decision["scores"]["adult"], 0.7)

    def test_age_profile_differentiates_violence_sensitivity(self) -> None:
        moderate_violence = {
            "safe": 0.45,
            "adult_explicit": 0.01,
            "adult_suggestive": 0.01,
            "violence": 0.50,
            "gore": 0.03,
        }
        child_decision = ContentClassifier(profile=AgeProfile.CHILD_7_10).evaluate(
            moderate_violence
        )
        teen_decision = ContentClassifier(profile=AgeProfile.TEEN_11_14).evaluate(
            moderate_violence
        )
        recovery_decision = ContentClassifier(
            profile=AgeProfile.ADULT_RECOVERY
        ).evaluate(moderate_violence)

        self.assertTrue(child_decision["is_unsafe"])
        self.assertEqual(child_decision["category"], RiskCategory.VIOLENCE.value)
        self.assertFalse(teen_decision["is_unsafe"])
        self.assertFalse(recovery_decision["is_unsafe"])

    def test_invalid_profile_or_custom_threshold_raises(self) -> None:
        with self.assertRaises(ValueError):
            ContentClassifier(profile="unknown_profile")
        with self.assertRaises(ValueError):
            ContentClassifier(custom_thresholds={"violence": 1.5})

    def test_max_pooling_preserves_single_style_prompt_spike(self) -> None:
        # Category 0 (SAFE) has 2 prompts with moderate similarity (0.22);
        # Category 1 (ADULT_EXPLICIT) has 1 low real-photo prompt (0.10) and 1 strong
        # 3D/Roblox NSFW prompt (0.30). Max-pooling must let the 0.30 spike dominate.
        prompt_sims = np.array([0.22, 0.21, 0.10, 0.30], dtype=np.float32)
        probs = compute_category_probabilities(
            prompt_similarities=prompt_sims,
            category_slices=[(0, 2), (2, 4)],
            categories=(RiskCategory.SAFE, RiskCategory.ADULT_EXPLICIT),
        )
        self.assertGreater(probs[RiskCategory.ADULT_EXPLICIT.value], 0.99)
        self.assertLess(probs[RiskCategory.SAFE.value], 0.01)


class LocalAnalyzerIntegrationTests(unittest.TestCase):
    """Real local CLIP ONNX inference test in RAM under the 50 ms budget."""

    def test_local_clip_onnx_inference_under_latency_budget(self) -> None:
        analyzer = LocalAnalyzer(profile=AgeProfile.CHILD_7_10)
        # Neutral desktop-like solid gray frame in RAM
        frame = np.full((360, 640, 3), 240, dtype=np.uint8)

        # Warm-up inference to initialize CoreML graph cache
        analyzer.analyze_frame(frame)

        result = analyzer.analyze_frame(frame)
        self.assertIn("safe", result["scores"])
        self.assertIn("adult", result["scores"])
        self.assertLess(
            result["inference_ms"],
            50.0,
            f"Expected < 50 ms inference, got {result['inference_ms']} ms",
        )


if __name__ == "__main__":
    unittest.main()

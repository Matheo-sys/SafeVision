"""Unit and local ONNX integration tests for SafeVision multi-model shield."""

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
    AnalysisResult,
    BaseAnalyzer,
    LocalAnalyzer,
    RegionBox,
    clamp_region,
    compute_category_probabilities,
    create_analyzer,
    generate_grid_tiles,
    list_models,
    merge_overlapping_regions,
    preprocess_rgb_frame,
    register_model,
)
from core.classifier import AgeProfile, ContentClassifier, RiskCategory  # noqa: E402
from main import AlertHysteresis, capture_resized_rgb, run_shield  # noqa: E402
from shield.overlay import build_blurred_region_patch  # noqa: E402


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
            "safe": 0.01,
            "adult_explicit": 0.14,
            "adult_suggestive": 0.85,
            "violence": 0.0,
            "gore": 0.0,
        }
        for profile in (
            AgeProfile.CHILD_7_10,
            AgeProfile.TEEN_11_14,
            AgeProfile.ADULT_RECOVERY,
        ):
            decision = ContentClassifier(profile=profile).evaluate(scores)
            self.assertTrue(decision["is_unsafe"], f"Expected unsafe for {profile}")
            self.assertEqual(decision["category"], RiskCategory.ADULT_SUGGESTIVE.value)

    def test_combined_adult_rule_catches_split_probability(self) -> None:
        classifier = ContentClassifier(profile=AgeProfile.TEEN_11_14)
        decision = classifier.evaluate(
            {
                "safe": 0.06,
                "adult_explicit": 0.45,
                "adult_suggestive": 0.46,
                "violence": 0.02,
                "gore": 0.01,
            }
        )
        self.assertTrue(decision["is_unsafe"])
        self.assertEqual(decision["category"], "adult")
        self.assertEqual(decision["scores"]["adult"], 0.91)

    def test_age_profile_differentiates_violence_sensitivity(self) -> None:
        moderate_violence = {
            "safe": 0.25,
            "adult_explicit": 0.01,
            "adult_suggestive": 0.01,
            "violence": 0.70,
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

    def test_alert_hysteresis_confirms_and_debounces_release(self) -> None:
        h = AlertHysteresis(confirm_frames=2, clear_frames=2, instant_score=0.90)
        safe_res = {"is_unsafe": False, "alerts": []}
        mod_unsafe = {"is_unsafe": True, "alerts": [{"score": 0.72}]}
        high_unsafe = {"is_unsafe": True, "alerts": [{"score": 0.95}]}

        # Single moderate frame should NOT flicker on immediately
        self.assertFalse(h.update(mod_unsafe))  # type: ignore[arg-type]
        self.assertFalse(h.update(safe_res))  # type: ignore[arg-type]
        # Two consecutive moderate frames activate alert
        self.assertFalse(h.update(mod_unsafe))  # type: ignore[arg-type]
        self.assertTrue(h.update(mod_unsafe))  # type: ignore[arg-type]
        # Single safe frame keeps alert active (anti-flicker); 2nd safe frame clears it
        self.assertTrue(h.update(safe_res))  # type: ignore[arg-type]
        self.assertFalse(h.update(safe_res))  # type: ignore[arg-type]
        # Very high confidence (>= 0.90) triggers immediately on 1 frame
        self.assertTrue(h.update(high_unsafe))  # type: ignore[arg-type]

    def test_invalid_profile_or_custom_threshold_raises(self) -> None:
        with self.assertRaises(ValueError):
            ContentClassifier(profile="unknown_profile")
        with self.assertRaises(ValueError):
            ContentClassifier(custom_thresholds={"violence": 1.5})

    def test_max_pooling_preserves_single_style_prompt_spike(self) -> None:
        prompt_sims = np.array([0.22, 0.21, 0.10, 0.30], dtype=np.float32)
        probs = compute_category_probabilities(
            prompt_similarities=prompt_sims,
            category_slices=[(0, 2), (2, 4)],
            categories=(RiskCategory.SAFE, RiskCategory.ADULT_EXPLICIT),
        )
        self.assertGreater(probs[RiskCategory.ADULT_EXPLICIT.value], 0.99)
        self.assertLess(probs[RiskCategory.SAFE.value], 0.01)


class ModelRegistryAndRegionUnitTests(unittest.TestCase):
    """Verify pluggable model registry, region merging, and in-RAM blur patches."""

    def test_builtin_models_are_registered(self) -> None:
        models = list_models()
        self.assertEqual(models, ["clip", "siglip2"])

    def test_select_probe_decision_catches_small_window_in_focus_view(self) -> None:
        from core.base import select_probe_decision

        full_safe = {
            "is_unsafe": False,
            "category": "safe",
            "alerts": [],
            "scores": {"safe": 0.88, "adult": 0.12, "violence": 0.0, "gore": 0.0},
        }
        focus_unsafe = {
            "is_unsafe": True,
            "category": "adult_explicit",
            "alerts": [{"category": "adult_explicit", "score": 0.97, "threshold": 0.4}],
            "scores": {"safe": 0.02, "adult": 0.97, "violence": 0.0, "gore": 0.0},
        }
        chosen = select_probe_decision([full_safe, focus_unsafe])
        self.assertTrue(chosen["is_unsafe"])
        self.assertEqual(chosen["category"], "adult_explicit")
        self.assertFalse(select_probe_decision([full_safe, full_safe])["is_unsafe"])

    def test_quadtree_level3_zooms_to_12_5_percent_square(self) -> None:
        from core.base import localize_quadtree_tight

        # Simulated hotspot located around (0.18, 0.30)
        target_x, target_y = 0.18, 0.30

        def fake_eval(boxes):
            out = []
            for b in boxes:
                bx, by, bw, bh = b
                contains = bx <= target_x <= bx + bw and by <= target_y <= by + bh
                if contains:
                    out.append(
                        (
                            b,
                            {
                                "is_unsafe": True,
                                "category": "adult_explicit",
                                "alerts": [{"category": "adult_explicit", "score": 0.9, "threshold": 0.4}],
                                "scores": {"safe": 0.05, "adult": 0.9, "violence": 0.0, "gore": 0.0},
                            },
                        )
                    )
                else:
                    out.append(
                        (
                            b,
                            {
                                "is_unsafe": False,
                                "category": "safe",
                                "alerts": [],
                                "scores": {"safe": 0.98, "adult": 0.01, "violence": 0.0, "gore": 0.0},
                            },
                        )
                    )
            return out

        regions = localize_quadtree_tight(fake_eval, max_depth=3)
        self.assertEqual(len(regions), 1)
        self.assertAlmostEqual(regions[0]["w"], 0.125, places=3)
        self.assertAlmostEqual(regions[0]["h"], 0.125, places=3)
        self.assertLessEqual(regions[0]["x"], target_x)
        self.assertGreaterEqual(regions[0]["x"] + regions[0]["w"], target_x)

    def test_quadtree_multi_zone_detects_two_opposite_hotspots_separately(self) -> None:
        from core.base import localize_quadtree_tight

        hotspots = [(0.10, 0.10), (0.85, 0.85)]

        def fake_eval(boxes):
            out = []
            for b in boxes:
                bx, by, bw, bh = b
                hit = any(bx <= hx <= bx + bw and by <= hy <= by + bh for hx, hy in hotspots)
                if hit:
                    out.append(
                        (
                            b,
                            {
                                "is_unsafe": True,
                                "category": "adult_suggestive",
                                "alerts": [{"category": "adult_suggestive", "score": 0.85, "threshold": 0.45}],
                                "scores": {"safe": 0.10, "adult": 0.85, "violence": 0.0, "gore": 0.0},
                            },
                        )
                    )
                else:
                    out.append(
                        (
                            b,
                            {
                                "is_unsafe": False,
                                "category": "safe",
                                "alerts": [],
                                "scores": {"safe": 0.98, "adult": 0.01, "violence": 0.0, "gore": 0.0},
                            },
                        )
                    )
            return out

        regions = localize_quadtree_tight(fake_eval, max_depth=3)
        self.assertEqual(len(regions), 2)
        for hx, hy in hotspots:
            self.assertTrue(
                any(
                    r["x"] <= hx <= r["x"] + r["w"] and r["y"] <= hy <= r["y"] + r["h"]
                    for r in regions
                ),
                f"Expected hotspot {(hx, hy)} to be covered by {regions}",
            )

    def test_unknown_model_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            create_analyzer("non_existent_model")

    def test_custom_model_plugin_can_be_registered_and_instantiated(self) -> None:
        @register_model("_test_dummy")
        class _DummyAnalyzer(BaseAnalyzer):
            def __init__(self, profile: AgeProfile | str = AgeProfile.CHILD_7_10) -> None:
                self.profile = profile

            @property
            def active_providers(self) -> list[str]:
                return ["CPUExecutionProvider"]

            def analyze_frame(self, img_rgb: np.ndarray) -> AnalysisResult:
                return {
                    "is_unsafe": False,
                    "category": "safe",
                    "alerts": [],
                    "regions": [],
                    "scores": {"safe": 1.0},
                    "inference_ms": 0.1,
                    "model_name": self.model_name,
                }

        instance = create_analyzer("_test_dummy", profile=AgeProfile.TEEN_11_14)
        self.assertEqual(instance.model_name, "_test_dummy")
        out = instance.analyze_frame(np.zeros((10, 10, 3), dtype=np.uint8))
        self.assertFalse(out["is_unsafe"])
        self.assertEqual(out["regions"], [])

    def test_merge_overlapping_regions_merges_adjacent_and_keeps_disjoint(self) -> None:
        r1: RegionBox = clamp_region(0.0, 0.0, 0.35, 0.5, "adult_explicit", 0.8)
        r2: RegionBox = clamp_region(0.32, 0.0, 0.35, 0.5, "adult_suggestive", 0.9)
        r3: RegionBox = clamp_region(0.8, 0.6, 0.18, 0.35, "violence", 0.7)

        merged = merge_overlapping_regions([r1, r2, r3], gap=0.02)
        self.assertEqual(len(merged), 2)
        self.assertAlmostEqual(merged[0]["x"], 0.0, places=3)
        self.assertAlmostEqual(merged[0]["w"], 0.67, places=3)
        self.assertEqual(merged[0]["category"], "adult_suggestive")
        self.assertEqual(merged[1]["category"], "violence")

    def test_generate_grid_tiles_count_and_bounds(self) -> None:
        tiles = generate_grid_tiles(cols=3, rows=2)
        self.assertEqual(len(tiles), 6)
        for x, y, w, h in tiles:
            self.assertGreaterEqual(x, 0.0)
            self.assertGreaterEqual(y, 0.0)
            self.assertLessEqual(x + w, 1.0001)
            self.assertLessEqual(y + h, 1.0001)

    def test_build_blurred_region_patch_smooths_only_target_region(self) -> None:
        # High-contrast checkerboard frame in RAM
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        frame[::2, ::2] = 255
        region = clamp_region(0.1, 0.2, 0.4, 0.5, "adult_explicit", 0.9)

        patch = build_blurred_region_patch(frame, region, blur_radius=12.0)
        self.assertEqual(patch.blurred_rgb.shape, (100, 120, 3))
        # Blurring a checkerboard dramatically collapses standard deviation
        self.assertLess(float(patch.blurred_rgb.std()), float(frame.std()) * 0.25)


class LocalAnalyzerIntegrationTests(unittest.TestCase):
    """Real local CLIP ONNX inference test in RAM under the 50 ms budget."""

    def test_local_clip_onnx_inference_under_latency_budget(self) -> None:
        analyzer = LocalAnalyzer(profile=AgeProfile.CHILD_7_10, multi_view=False)
        frame = np.full((360, 640, 3), 240, dtype=np.uint8)

        analyzer.analyze_frame(frame)  # Warm-up CoreML cache
        result = analyzer.analyze_frame(frame)

        self.assertEqual(result["model_name"], "clip")
        self.assertIn("safe", result["scores"])
        self.assertIn("adult", result["scores"])
        self.assertIsInstance(result["regions"], list)
        self.assertLess(
            result["inference_ms"],
            50.0,
            f"Expected < 50 ms inference, got {result['inference_ms']} ms",
        )


if __name__ == "__main__":
    unittest.main()

"""Unit and local ONNX integration tests for SafeVision multi-model shield."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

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
from shield.overlay import (  # noqa: E402
    build_blurred_region_patch,
    build_window_blur_payload,
    format_category_label_fr,
)
from shield.power_monitor import (  # noqa: E402
    EcoSleepController,
    PowerMode,
    PowerState,
)
from shield.window_tracker import (  # noqa: E402
    ActiveWindow,
    MonitorSnapshot,
    capture_window_rgb,
    clamp_window_to_bounds,
    compute_frame_diff,
    compute_occluding_rects,
    crop_window_from_monitors,
    estimate_visible_ratio,
    filter_occluded_windows,
    has_frame_changed,
)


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


class ActiveWindowTrackerUnitTests(unittest.TestCase):
    """Verify active-window clamping, in-RAM frame-diff skipping, and window blur payloads."""

    def test_compute_frame_diff_zero_for_identical_and_high_for_changed(self) -> None:
        frame_a = np.full((180, 240, 3), 40, dtype=np.uint8)
        frame_b = frame_a.copy()
        frame_c = np.full((180, 240, 3), 210, dtype=np.uint8)

        self.assertEqual(compute_frame_diff(frame_a, frame_b), 0.0)
        self.assertGreater(compute_frame_diff(frame_a, frame_c), 150.0)

    def test_has_frame_changed_skips_static_noise_and_detects_real_change(self) -> None:
        base = np.full((180, 240, 3), 100, dtype=np.uint8)
        tiny_noise = base.copy()
        tiny_noise[:4, :4] = 120  # Small cursor blink -> MAD << 2.5
        changed = base.copy()
        changed[:, :120] = 220  # Real visual switch

        self.assertTrue(has_frame_changed(None, base))
        self.assertFalse(has_frame_changed(base, tiny_noise, threshold=2.5))
        self.assertTrue(has_frame_changed(base, changed, threshold=2.5))

    def test_clamp_window_to_bounds_handles_multimonitor_and_offscreen(self) -> None:
        virtual = {"left": -1512, "top": 0, "width": 4072, "height": 1440}
        # Window partially off the left edge of a secondary display
        win = ActiveWindow("Preview", pid=42, x=-1600, y=100, width=500, height=400, window_id=7)
        clamped = clamp_window_to_bounds(win, virtual)
        self.assertEqual(clamped, {"left": -1512, "top": 100, "width": 412, "height": 400})

        # Completely off-screen window returns None
        off = ActiveWindow("Preview", pid=42, x=9000, y=9000, width=300, height=300)
        self.assertIsNone(clamp_window_to_bounds(off, virtual))

    def test_capture_window_rgb_uses_clamped_bounds_and_preserves_rgb(self) -> None:
        win = ActiveWindow("Preview", pid=10, x=200, y=100, width=800, height=600, window_id=9)
        fake_grab = MagicMock()
        fake_grab.size = (800, 600)
        fake_grab.bgra = bytes([255, 0, 0, 255]) * (800 * 600)  # Pure blue in BGRA

        fake_sct = MagicMock()
        fake_sct.monitors = [{"left": 0, "top": 0, "width": 2560, "height": 1440}]
        fake_sct.grab.return_value = fake_grab

        frame = capture_window_rgb(fake_sct, win, max_width=400)
        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertEqual(frame.shape, (300, 400, 3))
        self.assertEqual(tuple(frame[0, 0].tolist()), (0, 0, 255))
        fake_sct.grab.assert_called_once_with(
            {"left": 200, "top": 100, "width": 800, "height": 600}
        )

    def test_build_window_blur_payload_smooths_full_window_in_ram(self) -> None:
        checker = np.zeros((240, 320, 3), dtype=np.uint8)
        checker[::2, ::2] = 255
        payload = build_window_blur_payload(
            frame_rgb=checker,
            geometry=(100, 200, 640, 480),
            category="adult_explicit",
            score=0.97,
            app_name="Preview",
        )
        self.assertEqual((payload.x, payload.y, payload.width, payload.height), (100, 200, 640, 480))
        self.assertEqual(payload.app_name, "Preview")
        self.assertLess(float(payload.blurred_rgb.std()), float(checker.std()) * 0.20)
        self.assertEqual(format_category_label_fr("gore"), "Image choquante")

    def test_alert_hysteresis_pending_and_reset_on_window_switch(self) -> None:
        h = AlertHysteresis(confirm_frames=2, clear_frames=1, instant_score=0.80)
        mod_unsafe = {"is_unsafe": True, "alerts": [{"score": 0.70}]}
        safe_res = {"is_unsafe": False, "alerts": []}

        self.assertFalse(h.is_pending)
        self.assertFalse(h.update(mod_unsafe))  # type: ignore[arg-type]
        self.assertTrue(h.is_pending)
        self.assertTrue(h.update(mod_unsafe))  # type: ignore[arg-type]
        self.assertFalse(h.is_pending)
        # Immediate release on 1 safe frame in active-window mode
        self.assertFalse(h.update(safe_res))  # type: ignore[arg-type]
        # Reset cleanly clears pending/active state on window switch
        h.update(mod_unsafe)  # type: ignore[arg-type]
        self.assertTrue(h.is_pending)
        h.reset()
        self.assertFalse(h.is_pending)
        self.assertFalse(h.active)

    def test_filter_occluded_windows_and_local_occluding_rects(self) -> None:
        left_game = ActiveWindow("Roblox", pid=1, x=0, y=0, width=600, height=800, window_id=1)
        right_yt = ActiveWindow("Chrome", pid=2, x=600, y=0, width=600, height=800, window_id=2)
        hidden_bg = ActiveWindow("Finder", pid=3, x=100, y=100, width=900, height=600, window_id=3)
        peeking_bg = ActiveWindow("Preview", pid=4, x=500, y=600, width=800, height=400, window_id=4)

        visible = filter_occluded_windows([left_game, right_yt, hidden_bg, peeking_bg])
        # hidden_bg is 100% covered by left_game + right_yt; peeking_bg sticks out below y=800
        self.assertEqual([w.app_name for w in visible], ["Roblox", "Chrome", "Preview"])

        occluders = compute_occluding_rects(peeking_bg, [left_game, right_yt])
        self.assertEqual(occluders, ((0, 0, 100, 200), (100, 0, 600, 200)))
        self.assertGreater(estimate_visible_ratio(peeking_bg, occluders), 0.45)

    def test_crop_window_from_monitors_handles_retina_2x_and_secondary_display(self) -> None:
        # Primary Retina 2x display (logical 1000x500 -> physical 2000x1000)
        bgra_primary = np.zeros((1000, 2000, 4), dtype=np.uint8)
        # Paint logical region x=[200..400], y=[100..200] -> physical x=[400..800], y=[200..400] red
        bgra_primary[200:400, 400:800] = [0, 0, 255, 255]  # BGRA red
        mon1 = MonitorSnapshot(left=0, top=0, width=1000, height=500, bgra=bgra_primary)

        # Secondary 1x ultrawide display at x=1000
        bgra_sec = np.zeros((1080, 2560, 4), dtype=np.uint8)
        bgra_sec[100:400, 200:600] = [255, 0, 0, 255]  # BGRA blue
        mon2 = MonitorSnapshot(left=1000, top=0, width=2560, height=1080, bgra=bgra_sec)

        win_retina = ActiveWindow("Preview", pid=1, x=200, y=100, width=200, height=100)
        crop1 = crop_window_from_monitors(win_retina, [mon1, mon2], max_width=640)
        self.assertIsNotNone(crop1)
        assert crop1 is not None
        self.assertEqual(crop1.shape, (200, 400, 3))
        self.assertEqual(tuple(crop1[10, 10].tolist()), (255, 0, 0))  # RGB red

        win_ext = ActiveWindow("Chrome", pid=2, x=1200, y=100, width=400, height=300)
        crop2 = crop_window_from_monitors(win_ext, [mon1, mon2], max_width=640)
        self.assertIsNotNone(crop2)
        assert crop2 is not None
        self.assertEqual(crop2.shape, (300, 400, 3))
        self.assertEqual(tuple(crop2[10, 10].tolist()), (0, 0, 255))  # RGB blue


class EcoSleepUnitTests(unittest.TestCase):
    """Verify US 1.4 OS sleep/lock suspension and anti-bypass idle throttling."""

    def test_power_state_suspends_on_display_sleep_lock_or_inactive_session(self) -> None:
        self.assertFalse(PowerState().should_suspend)
        self.assertTrue(PowerState(display_asleep=True).should_suspend)
        self.assertTrue(PowerState(screen_locked=True).should_suspend)
        self.assertTrue(PowerState(session_active=False).should_suspend)
        self.assertIn("veille", PowerState(display_asleep=True).suspend_reason)
        self.assertIn("verrouillé", PowerState(screen_locked=True).suspend_reason)

    def test_eco_controller_suspends_immediately_and_resumes_on_wake(self) -> None:
        state = PowerState(display_asleep=False, screen_locked=False, idle_seconds=0.0)
        ctrl = EcoSleepController(
            base_interval=0.5,
            idle_timeout=60.0,
            suspended_poll_interval=1.0,
            state_provider=lambda: state,
        )

        d1 = ctrl.evaluate()
        self.assertEqual(d1.mode, PowerMode.ACTIVE)
        self.assertFalse(d1.transitioned)

        # OS reports screen lock -> immediate suspension at 0% CPU
        state = PowerState(screen_locked=True)
        d2 = ctrl.evaluate()
        self.assertEqual(d2.mode, PowerMode.SUSPENDED)
        self.assertTrue(d2.transitioned)
        self.assertEqual(d2.wait_seconds, 1.0)

        # Staying locked does not re-emit transition log
        d3 = ctrl.evaluate()
        self.assertEqual(d3.mode, PowerMode.SUSPENDED)
        self.assertFalse(d3.transitioned)

        # Unlock -> immediate wake back to 2 FPS
        state = PowerState(screen_locked=False, idle_seconds=0.0)
        d4 = ctrl.evaluate()
        self.assertEqual(d4.mode, PowerMode.ACTIVE)
        self.assertTrue(d4.transitioned)
        self.assertEqual(d4.wait_seconds, 0.5)

    def test_eco_controller_keeps_full_fps_when_video_plays_during_inactivity(self) -> None:
        # User hasn't touched mouse for 5 minutes, but a video is actively playing
        ctrl = EcoSleepController(
            base_interval=0.5,
            idle_timeout=60.0,
            eco_idle_interval=2.0,
            state_provider=lambda: PowerState(idle_seconds=300.0),
        )
        ctrl.observe_frame_change(True)
        d1 = ctrl.evaluate()
        self.assertEqual(d1.mode, PowerMode.ACTIVE)
        self.assertEqual(d1.wait_seconds, 0.5)

    def test_eco_controller_enters_eco_idle_when_static_and_idle_then_snaps_back(self) -> None:
        state = PowerState(idle_seconds=90.0)
        ctrl = EcoSleepController(
            base_interval=0.5,
            idle_timeout=60.0,
            eco_idle_interval=2.0,
            state_provider=lambda: state,
        )
        # Needs 2 consecutive static frames before throttling down
        ctrl.observe_frame_change(False)
        self.assertEqual(ctrl.evaluate().mode, PowerMode.ACTIVE)

        ctrl.observe_frame_change(False)
        d_eco = ctrl.evaluate()
        self.assertEqual(d_eco.mode, PowerMode.ECO_IDLE)
        self.assertTrue(d_eco.transitioned)
        self.assertEqual(d_eco.wait_seconds, 2.0)

        # Any visual change (e.g. video starts) immediately wakes back to 2 FPS
        ctrl.observe_frame_change(True)
        d_wake = ctrl.evaluate()
        self.assertEqual(d_wake.mode, PowerMode.ACTIVE)
        self.assertTrue(d_wake.transitioned)
        self.assertEqual(d_wake.wait_seconds, 0.5)

    def test_eco_controller_validates_bounds(self) -> None:
        with self.assertRaises(ValueError):
            EcoSleepController(base_interval=0.0)
        with self.assertRaises(ValueError):
            EcoSleepController(base_interval=0.5, idle_timeout=-5.0)
        with self.assertRaises(ValueError):
            EcoSleepController(base_interval=0.5, eco_idle_interval=0.2)

    def test_run_shield_skips_capture_and_inference_when_display_is_asleep(self) -> None:
        fake_analyzer = MagicMock()
        fake_analyzer.model_name = "siglip2"
        fake_analyzer.active_providers = ["CPUExecutionProvider"]

        fake_sct = MagicMock()
        fake_sct.monitors = [{}, {"left": 0, "top": 0, "width": 1280, "height": 720}]
        fake_sct_cm = MagicMock()
        fake_sct_cm.__enter__.return_value = fake_sct

        with (
            patch("main.create_analyzer", return_value=fake_analyzer),
            patch("main.mss.MSS", return_value=fake_sct_cm),
            patch("main.time.sleep"),
        ):
            out = run_shield(
                max_iterations=2,
                power_state_provider=lambda: PowerState(display_asleep=True),
            )

        self.assertEqual(out, [])
        fake_sct.grab.assert_not_called()
        fake_analyzer.analyze_frame.assert_not_called()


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

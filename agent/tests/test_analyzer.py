"""Unit and local ONNX smoke tests for SafeVision LocalAnalyzer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from core.analyzer import UNSAFE_CLASSES, LocalAnalyzer  # noqa: E402
from main import capture_resized_rgb, run_shield  # noqa: E402


class CapturePipelineUnitTests(unittest.TestCase):
    """Verify in-RAM capture preserves aspect ratio and RGB channel order."""

    def test_capture_resized_rgb_preserves_aspect_ratio_and_rgb_channels(self) -> None:
        width, height = 1512, 982
        # BGRA buffer representing pure red pixels (B=0, G=0, R=255, X=255)
        bgra = bytes([0, 0, 255, 255]) * (width * height)

        fake_grab = MagicMock()
        fake_grab.size = (width, height)
        fake_grab.bgra = bgra

        fake_sct = MagicMock()
        fake_sct.grab.return_value = fake_grab

        frame = capture_resized_rgb(fake_sct, {"left": 0, "top": 0}, max_width=960)
        self.assertEqual(frame.shape, (623, 960, 3))
        self.assertEqual(frame.dtype, np.uint8)
        # Pixel must remain RGB=(255, 0, 0) without BGR channel swap
        self.assertEqual(tuple(frame[0, 0].tolist()), (255, 0, 0))


class LocalAnalyzerUnitTests(unittest.TestCase):
    """Fast unit tests validating threshold filtering and input validation."""

    def test_invalid_threshold_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            LocalAnalyzer(threshold=-0.1)
        with self.assertRaises(ValueError):
            LocalAnalyzer(threshold=1.5)

    def test_invalid_fps_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            run_shield(fps=60, max_iterations=1)
        with self.assertRaises(ValueError):
            run_shield(fps=1, max_iterations=1)

    @patch("core.analyzer.NudeDetector")
    def test_filters_unsafe_classes_above_threshold(
        self, mock_detector_cls: MagicMock
    ) -> None:
        mock_detector = mock_detector_cls.return_value
        mock_detector.onnx_session.get_providers.return_value = [
            "CPUExecutionProvider"
        ]
        mock_detector.detect.return_value = [
            {"class": "FACE_FEMALE", "score": 0.95, "box": [0, 0, 10, 10]},
            {
                "class": "FEMALE_BREAST_EXPOSED",
                "score": 0.59,
                "box": [10, 10, 20, 20],
            },
            {
                "class": "BUTTOCKS_EXPOSED",
                "score": 0.72,
                "box": [20, 20, 30, 30],
            },
        ]

        analyzer = LocalAnalyzer(threshold=0.6, providers=["CPUExecutionProvider"])
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        result = analyzer.analyze_frame(frame)

        self.assertTrue(result["is_unsafe"])
        self.assertEqual(len(result["alerts"]), 1)
        self.assertEqual(result["alerts"][0]["class"], "BUTTOCKS_EXPOSED")
        self.assertIn(result["alerts"][0]["class"], UNSAFE_CLASSES)
        self.assertGreaterEqual(result["inference_ms"], 0.0)

    @patch("core.analyzer.NudeDetector")
    def test_invalid_frame_shape_raises_value_error(
        self, mock_detector_cls: MagicMock
    ) -> None:
        mock_detector = mock_detector_cls.return_value
        mock_detector.onnx_session.get_providers.return_value = [
            "CPUExecutionProvider"
        ]
        analyzer = LocalAnalyzer(threshold=0.6, providers=["CPUExecutionProvider"])

        with self.assertRaises(ValueError):
            analyzer.analyze_frame(np.zeros((360, 640), dtype=np.uint8))


class LocalAnalyzerIntegrationTests(unittest.TestCase):
    """Real local ONNX inference test on an in-RAM synthetic frame."""

    def test_local_onnx_inference_in_ram_under_latency_budget(self) -> None:
        analyzer = LocalAnalyzer(threshold=0.6)
        frame = np.zeros((360, 640, 3), dtype=np.uint8)

        # Warm-up call (initializes CoreML/ONNX graph execution cache)
        analyzer.analyze_frame(frame)

        result = analyzer.analyze_frame(frame)
        self.assertFalse(result["is_unsafe"])
        self.assertEqual(result["alerts"], [])
        self.assertLess(
            result["inference_ms"],
            50.0,
            f"Expected < 50 ms inference, got {result['inference_ms']} ms",
        )


if __name__ == "__main__":
    unittest.main()

"""Local ONNX visual frame analyzer (100% in-RAM, zero disk/network I/O)."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from typing import TypedDict

import nudenet
import numpy as np
import onnxruntime as ort
from nudenet import NudeDetector
from numpy.typing import NDArray

UNSAFE_CLASSES: frozenset[str] = frozenset(
    {
        "FEMALE_GENITALIA_EXPOSED",
        "MALE_GENITALIA_EXPOSED",
        "FEMALE_BREAST_EXPOSED",
        "ANUS_EXPOSED",
        "BUTTOCKS_EXPOSED",
    }
)

DEFAULT_PROVIDERS: tuple[str, ...] = (
    "CoreMLExecutionProvider",
    "CPUExecutionProvider",
)

Detection = TypedDict(
    "Detection",
    {
        "class": str,
        "score": float,
        "box": list[int],
    },
)


class AnalysisResult(TypedDict):
    """Structured local inference output containing anonymized metadata only."""

    is_unsafe: bool
    alerts: list[Detection]
    inference_ms: float


class LocalAnalyzer:
    """Loads the local ONNX detector once in RAM and analyzes frames in-memory."""

    def __init__(
        self,
        threshold: float = 0.6,
        providers: Sequence[str] | None = None,
        model_path: str | None = None,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be between 0.0 and 1.0, got {threshold}")

        self.threshold: float = threshold
        self.last_detections: list[Detection] = []
        requested_providers = (
            list(providers) if providers is not None else list(DEFAULT_PROVIDERS)
        )
        available = set(ort.get_available_providers())
        selected_providers = [p for p in requested_providers if p in available] or [
            "CPUExecutionProvider"
        ]

        self.detector = NudeDetector(model_path=model_path, providers=selected_providers)

        # nudenet 3.4.2 ignores the providers parameter internally; rebind the
        # ONNX session when an accelerated provider (e.g. CoreML) is available.
        active = self.detector.onnx_session.get_providers()
        if (
            selected_providers[0] != "CPUExecutionProvider"
            and selected_providers[0] not in active
        ):
            resolved_model = model_path or os.path.join(
                os.path.dirname(nudenet.__file__),
                "320n.onnx",
            )
            try:
                self.detector.onnx_session = ort.InferenceSession(
                    resolved_model,
                    providers=selected_providers,
                )
            except Exception:
                # Fall back silently to the CPU session already loaded by NudeDetector.
                pass

    @property
    def active_providers(self) -> list[str]:
        """Return the active ONNX Runtime execution providers."""
        return list(self.detector.onnx_session.get_providers())

    def analyze_frame(self, img_rgb: NDArray[np.uint8]) -> AnalysisResult:
        """Run local ONNX inference on an in-memory RGB frame (no disk/network I/O).

        nudenet 3.4.2 applies COLOR_RGBA2BGR then blobFromImage(swapRB=True),
        so passing an RGB array ensures YOLOv8 receives true RGB channels.
        """
        if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
            raise ValueError(
                f"Expected a 3-channel RGB image array (H, W, 3), got shape {img_rgb.shape}"
            )

        start = time.perf_counter()
        detections: list[Detection] = self.detector.detect(img_rgb)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self.last_detections = detections

        alerts = [
            detection
            for detection in detections
            if detection["class"] in UNSAFE_CLASSES
            and float(detection["score"]) >= self.threshold
        ]

        return {
            "is_unsafe": len(alerts) > 0,
            "alerts": alerts,
            "inference_ms": round(elapsed_ms, 2),
        }

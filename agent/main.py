"""SafeVision Core Shield — local 2 FPS screen capture & ONNX inference loop."""

from __future__ import annotations

import time
from typing import Any

import mss
import numpy as np
from core.analyzer import AnalysisResult, LocalAnalyzer
from numpy.typing import NDArray
from PIL import Image

FPS: int = 2
INTERVAL: float = 1.0 / FPS
CAPTURE_SIZE: tuple[int, int] = (640, 360)


def capture_resized_bgr(
    sct: Any,
    monitor: dict[str, int],
    target_size: tuple[int, int] = CAPTURE_SIZE,
) -> NDArray[np.uint8]:
    """Capture the screen in RAM, downscale Retina resolution, and convert to BGR."""
    sct_img = sct.grab(monitor)
    img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
    # Downscaling avoids wasting CPU/memory bandwidth on 4K/Retina displays.
    img = img.resize(target_size)
    return np.ascontiguousarray(np.array(img, dtype=np.uint8)[:, :, ::-1])


def run_shield(
    threshold: float = 0.6,
    fps: int = FPS,
    max_iterations: int | None = None,
) -> list[AnalysisResult]:
    """Run the local capture and inference loop within the eco-design FPS budget."""
    if not 2 <= fps <= 4:
        raise ValueError(f"fps must stay within eco-design bounds [2, 4], got {fps}")

    interval = 1.0 / fps
    print("Initialisation de SafeVision Core Shield (ONNX/CoreML)...")
    analyzer = LocalAnalyzer(threshold=threshold)
    providers = ", ".join(analyzer.active_providers)
    print(f"Bouclier actif ({providers}, {fps} FPS). Appuie sur Ctrl+C pour arrêter.\n")

    results: list[AnalysisResult] = []
    iteration = 0

    with mss.mss() as sct:
        monitor = sct.monitors[1]  # Primary display

        try:
            while max_iterations is None or iteration < max_iterations:
                loop_start = time.perf_counter()

                frame_bgr = capture_resized_bgr(sct, monitor)
                result = analyzer.analyze_frame(frame_bgr)
                results.append(result)
                iteration += 1

                if result["is_unsafe"]:
                    print(
                        f"[ALERTE] Contenu détecté ({result['inference_ms']} ms) "
                        f"-> {result['alerts']}"
                    )
                else:
                    print(f"[OK] Écran sain ({result['inference_ms']} ms)")

                if max_iterations is not None and iteration >= max_iterations:
                    break

                elapsed = time.perf_counter() - loop_start
                time.sleep(max(0.0, interval - elapsed))

        except KeyboardInterrupt:
            print("\nArrêt de SafeVision.")

    return results


def main() -> None:
    """CLI entry point for local SafeVision Core Shield testing."""
    run_shield()


if __name__ == "__main__":
    main()

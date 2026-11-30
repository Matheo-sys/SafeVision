"""SafeVision Core Shield — local 2 FPS screen capture & ONNX inference loop."""

from __future__ import annotations

import argparse
import time
from typing import Any

import mss
import numpy as np
from core.analyzer import AnalysisResult, LocalAnalyzer
from numpy.typing import NDArray
from PIL import Image

FPS: int = 2
INTERVAL: float = 1.0 / FPS
MAX_CAPTURE_WIDTH: int = 960


def capture_resized_rgb(
    sct: Any,
    monitor: dict[str, int],
    max_width: int = MAX_CAPTURE_WIDTH,
) -> NDArray[np.uint8]:
    """Capture the screen in RAM and downscale proportionally to RGB.

    Preserving the monitor aspect ratio prevents distorting 16:10 Retina displays,
    and keeping RGB avoids the double R/B swap inside nudenet 3.4.2.
    """
    sct_img = sct.grab(monitor)
    img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")

    width, height = img.size
    if width > max_width:
        target_height = max(1, round(height * (max_width / width)))
        img = img.resize((max_width, target_height), Image.Resampling.BILINEAR)

    return np.ascontiguousarray(np.array(img, dtype=np.uint8))


def run_shield(
    threshold: float = 0.6,
    fps: int = FPS,
    max_iterations: int | None = None,
    debug: bool = False,
) -> list[AnalysisResult]:
    """Run the local capture and inference loop within the eco-design FPS budget."""
    if not 2 <= fps <= 4:
        raise ValueError(f"fps must stay within eco-design bounds [2, 4], got {fps}")

    interval = 1.0 / fps
    print("Initialisation de SafeVision Core Shield (ONNX/CoreML)...")
    analyzer = LocalAnalyzer(threshold=threshold)
    providers = ", ".join(analyzer.active_providers)
    print(
        f"Bouclier actif ({providers}, {fps} FPS, seuil={threshold}). "
        "Appuie sur Ctrl+C pour arrêter.\n"
    )

    results: list[AnalysisResult] = []
    iteration = 0

    with mss.MSS() as sct:
        monitor = sct.monitors[1]  # Primary display

        try:
            while max_iterations is None or iteration < max_iterations:
                loop_start = time.perf_counter()

                frame_rgb = capture_resized_rgb(sct, monitor)
                result = analyzer.analyze_frame(frame_rgb)
                results.append(result)
                iteration += 1

                if result["is_unsafe"]:
                    print(
                        f"[ALERTE] Contenu détecté ({result['inference_ms']} ms) "
                        f"-> {result['alerts']}"
                    )
                elif debug:
                    raw = [
                        (d["class"], round(float(d["score"]), 2))
                        for d in analyzer.last_detections
                    ]
                    print(f"[OK] Écran sain ({result['inference_ms']} ms) | brut={raw}")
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
    parser = argparse.ArgumentParser(description="SafeVision Core Shield (local ONNX)")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        help="Seuil de confiance de détection (défaut: 0.6)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Afficher les métadonnées de détections brutes (zéro image)",
    )
    args = parser.parse_args()
    run_shield(threshold=args.threshold, debug=args.debug)


if __name__ == "__main__":
    main()

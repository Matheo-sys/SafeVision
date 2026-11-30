"""SafeVision Core Shield — local 2 FPS screen capture & ONNX categorization loop."""

from __future__ import annotations

import argparse
import time
from typing import Any

import mss
import numpy as np
from core.analyzer import AnalysisResult, LocalAnalyzer
from core.classifier import AgeProfile
from numpy.typing import NDArray
from PIL import Image

FPS: int = 2
INTERVAL: float = 1.0 / FPS
MAX_CAPTURE_WIDTH: int = 640


def capture_resized_rgb(
    sct: Any,
    monitor: dict[str, int],
    max_width: int = MAX_CAPTURE_WIDTH,
) -> NDArray[np.uint8]:
    """Capture the screen in RAM and downscale proportionally to RGB."""
    sct_img = sct.grab(monitor)
    img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")

    width, height = img.size
    if width > max_width:
        target_height = max(1, round(height * (max_width / width)))
        img = img.resize((max_width, target_height), Image.Resampling.BILINEAR)

    return np.ascontiguousarray(np.array(img, dtype=np.uint8))


def run_shield(
    profile: AgeProfile | str = AgeProfile.CHILD_7_10,
    fps: int = FPS,
    max_iterations: int | None = None,
    debug: bool = False,
) -> list[AnalysisResult]:
    """Run the local capture and multi-category inference loop at 2-4 FPS."""
    if not 2 <= fps <= 4:
        raise ValueError(f"fps must stay within eco-design bounds [2, 4], got {fps}")

    interval = 1.0 / fps
    print("Initialisation de SafeVision Core Shield (CLIP ONNX/CoreML)...")
    analyzer = LocalAnalyzer(profile=profile)
    providers = ", ".join(analyzer.active_providers)
    print(
        f"Bouclier actif ({providers}, {fps} FPS, profil={analyzer.classifier.profile.value}). "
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
                        f"[ALERTE] Catégorie '{result['category']}' détectée "
                        f"({result['inference_ms']} ms) -> {result['alerts']}"
                    )
                elif debug:
                    print(
                        f"[OK] Écran sain ({result['inference_ms']} ms) "
                        f"| scores={result['scores']}"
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
    parser = argparse.ArgumentParser(
        description="SafeVision Core Shield (détection locale ONNX multi-catégories)"
    )
    parser.add_argument(
        "--profile",
        type=str,
        choices=[p.value for p in AgeProfile],
        default=AgeProfile.CHILD_7_10.value,
        help="Profil d'âge / sensibilité (défaut: child_7_10)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Afficher les scores par catégorie (métadonnées texte uniquement)",
    )
    args = parser.parse_args()
    run_shield(profile=args.profile, debug=args.debug)


if __name__ == "__main__":
    main()

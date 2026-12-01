"""SafeVision Core Shield — pluggable local ONNX capture & localized blur loop."""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
import traceback
from typing import Any

import mss
import numpy as np
from core.base import AnalysisResult
from core.classifier import AgeProfile
from core.registry import create_analyzer, list_models
from numpy.typing import NDArray
from PIL import Image
from shield.overlay import BlurPatch, LocalizedBlurOverlay, build_blurred_region_patch

FPS: int = 2
INTERVAL: float = 1.0 / FPS
MAX_CAPTURE_WIDTH: int = 960


class AlertHysteresis:
    """Confirm alerts before blurring and debounce release to eliminate flicker (ADR-010/012)."""

    def __init__(
        self,
        confirm_frames: int = 2,
        clear_frames: int = 2,
        instant_score: float = 0.90,
    ) -> None:
        self.confirm_frames = confirm_frames
        self.clear_frames = clear_frames
        self.instant_score = instant_score
        self.active: bool = False
        self._unsafe_streak: int = 0
        self._safe_streak: int = 0

    def update(self, result: AnalysisResult) -> bool:
        """Return True when the alert state should be active on screen."""
        if result["is_unsafe"]:
            self._safe_streak = 0
            self._unsafe_streak += 1
            top_score = float(result["alerts"][0]["score"]) if result["alerts"] else 0.0
            if self._unsafe_streak >= self.confirm_frames or top_score >= self.instant_score:
                self.active = True
        else:
            self._unsafe_streak = 0
            if self.active:
                self._safe_streak += 1
                if self._safe_streak >= self.clear_frames:
                    self.active = False
                    self._safe_streak = 0
        return self.active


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


def _format_log_line(result: AnalysisResult, debug: bool) -> str:
    """Format console status strictly with anonymized metadata (no visual data)."""
    if result["is_unsafe"]:
        region_count = len(result["regions"])
        return (
            f"[ALERTE:{result['model_name']}] Catégorie '{result['category']}' "
            f"({result['inference_ms']} ms, {region_count} zone(s)) -> {result['alerts']}"
        )
    if debug:
        return (
            f"[OK:{result['model_name']}] Écran sain ({result['inference_ms']} ms) "
            f"| scores={result['scores']}"
        )
    return f"[OK:{result['model_name']}] Écran sain ({result['inference_ms']} ms)"


def run_shield(
    model_name: str = "siglip2",
    profile: AgeProfile | str = AgeProfile.CHILD_7_10,
    fps: int = FPS,
    max_iterations: int | None = None,
    debug: bool = False,
) -> list[AnalysisResult]:
    """Run headless console monitoring loop at 2-4 FPS (no blur overlay)."""
    if not 2 <= fps <= 4:
        raise ValueError(f"fps must stay within eco-design bounds [2, 4], got {fps}")

    interval = 1.0 / fps
    print(f"Initialisation de SafeVision Core Shield (modèle={model_name})...")
    analyzer = create_analyzer(model_name=model_name, profile=profile)
    providers = ", ".join(analyzer.active_providers)
    profile_value = profile.value if isinstance(profile, AgeProfile) else str(profile)
    print(
        f"Bouclier actif (modèle={analyzer.model_name}, {providers}, {fps} FPS, "
        f"profil={profile_value}). Appuie sur Ctrl+C pour arrêter.\n"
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

                print(_format_log_line(result, debug=debug))

                if max_iterations is not None and iteration >= max_iterations:
                    break

                elapsed = time.perf_counter() - loop_start
                time.sleep(max(0.0, interval - elapsed))

        except KeyboardInterrupt:
            print("\nArrêt de SafeVision.")

    return results


def run_shield_with_blur(
    model_name: str = "siglip2",
    profile: AgeProfile | str = AgeProfile.CHILD_7_10,
    fps: int = FPS,
    debug: bool = False,
    box_only: bool = False,
    zones: bool = False,
) -> None:
    """Run the 2-4 FPS analyzer in a worker thread with localized PySide6 blur."""
    if not 2 <= fps <= 4:
        raise ValueError(f"fps must stay within eco-design bounds [2, 4], got {fps}")

    from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    overlay = LocalizedBlurOverlay(show_labels=True, box_only=box_only)
    mode_label = "cadre seul" if box_only else "floutage ciblé"

    print(f"Initialisation de SafeVision Core Shield (modèle={model_name}, {mode_label})...")
    analyzer = create_analyzer(model_name=model_name, profile=profile, localize=zones)
    providers = ", ".join(analyzer.active_providers)
    profile_value = profile.value if isinstance(profile, AgeProfile) else str(profile)
    print(
        f"Bouclier actif (modèle={analyzer.model_name}, {providers}, {fps} FPS, "
        f"profil={profile_value}, overlay={mode_label}). Appuie sur Ctrl+C pour arrêter.\n"
    )

    # Probe capture exclusion support once before starting the capture loop.
    overlay.widget.show()
    excluded = overlay.ensure_capture_exclusion()
    overlay.widget.hide()

    class _ShieldWorker(QObject):
        patches_ready = Signal(object)
        request_hide = Signal(object)
        request_restore = Signal()

        def __init__(self) -> None:
            super().__init__()
            self._stop_event = threading.Event()
            self._sync_event = threading.Event()

        def stop(self) -> None:
            self._stop_event.set()
            self._sync_event.set()

        def ack_ui(self) -> None:
            self._sync_event.set()

        def run(self) -> None:
            interval = 1.0 / fps
            hysteresis = AlertHysteresis(confirm_frames=2, clear_frames=2, instant_score=0.90)
            last_patches: list[BlurPatch] = []
            with mss.MSS() as sct:
                monitor = sct.monitors[1]
                while not self._stop_event.is_set():
                    loop_start = time.perf_counter()

                    # On Linux (no native capture exclusion), briefly hide overlay before grab.
                    if not excluded:
                        self._sync_event.clear()
                        self.request_hide.emit(self.ack_ui)
                        self._sync_event.wait(timeout=0.1)

                    frame_rgb = capture_resized_rgb(sct, monitor)

                    if not excluded:
                        self.request_restore.emit()

                    try:
                        result = analyzer.analyze_frame(frame_rgb)
                    except Exception:
                        traceback.print_exc()
                        self._stop_event.wait(interval)
                        continue

                    should_blur = hysteresis.update(result)
                    print(_format_log_line(result, debug=debug), flush=True)

                    if should_blur:
                        if result["is_unsafe"] and result["regions"]:
                            last_patches = [
                                build_blurred_region_patch(frame_rgb, region)
                                for region in result["regions"]
                            ]
                        self.patches_ready.emit(last_patches)
                    else:
                        last_patches = []
                        self.patches_ready.emit([])

                    elapsed = time.perf_counter() - loop_start
                    self._stop_event.wait(max(0.0, interval - elapsed))

    worker_thread = QThread()
    worker = _ShieldWorker()
    worker.moveToThread(worker_thread)

    # QueuedConnection guarantees all QWidget/AppKit updates execute on the main GUI thread.
    worker.patches_ready.connect(
        overlay.widget.apply_patches,
        Qt.ConnectionType.QueuedConnection,
    )
    worker.request_hide.connect(
        overlay.widget.hide_for_capture,
        Qt.ConnectionType.QueuedConnection,
    )
    worker.request_restore.connect(
        overlay.widget.restore_after_capture,
        Qt.ConnectionType.QueuedConnection,
    )
    worker_thread.started.connect(worker.run)

    # Allow Ctrl+C (SIGINT) to terminate the Qt event loop cleanly on all OSes.
    def _handle_sigint(*_args: object) -> None:
        print("\nArrêt de SafeVision.")
        worker.stop()
        overlay.clear()
        app.quit()

    signal.signal(signal.SIGINT, _handle_sigint)
    sigint_timer = QTimer()
    sigint_timer.start(200)
    sigint_timer.timeout.connect(lambda: None)

    worker_thread.start()
    try:
        app.exec()
    finally:
        worker.stop()
        worker_thread.quit()
        worker_thread.wait(2000)
        overlay.clear()


def main() -> None:
    """CLI entry point for SafeVision Core Shield."""
    available_models = list_models()
    parser = argparse.ArgumentParser(
        description="SafeVision Core Shield — banc de test multi-modèles + floutage ciblé"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=available_models,
        default="siglip2" if "siglip2" in available_models else available_models[0],
        help=f"Modèle IA local à utiliser ({', '.join(available_models)} ; défaut: siglip2)",
    )
    parser.add_argument(
        "--profile",
        type=str,
        choices=[p.value for p in AgeProfile],
        default=AgeProfile.CHILD_7_10.value,
        help="Profil d'âge / sensibilité (défaut: child_7_10)",
    )
    parser.add_argument(
        "--blur",
        action="store_true",
        help="Activer le floutage ciblé (PySide6) uniquement sur les zones en alerte",
    )
    parser.add_argument(
        "--box-only",
        action="store_true",
        help="Afficher uniquement un petit cadre coloré (sans flou) autour de la zone détectée",
    )
    parser.add_argument(
        "--zones",
        action="store_true",
        help="Activer le Quadtree détaillé multi-zones sur alerte (diagnostic lent, désactivé par défaut)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Afficher les scores par catégorie (métadonnées texte uniquement)",
    )
    args = parser.parse_args()

    if args.blur or args.box_only:
        run_shield_with_blur(
            model_name=args.model,
            profile=args.profile,
            debug=args.debug,
            box_only=args.box_only and not args.blur,
            zones=args.zones,
        )
    else:
        run_shield(
            model_name=args.model,
            profile=args.profile,
            debug=args.debug,
        )


if __name__ == "__main__":
    main()

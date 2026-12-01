"""Google SigLIP 2 (base-patch16-224) pure ONNX analyzer with tight 3-level quadtree."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from numpy.typing import NDArray
from PIL import Image
from tokenizers import Tokenizer

from ..base import (
    FOCUS_PROBE_VIEWS,
    AnalysisResult,
    BaseAnalyzer,
    RegionBox,
    clamp_region,
    localize_quadtree_tight,
    select_probe_decision,
)
from ..classifier import (
    CATEGORY_PROMPTS,
    AgeProfile,
    ContentClassifier,
    RiskCategory,
)
from ..registry import register_model
from .clip_onnx import compute_category_probabilities

DEFAULT_MODEL_REPO: str = "onnx-community/siglip2-base-patch16-224-ONNX"
DEFAULT_MODEL_DIR: Path = (
    Path(__file__).resolve().parents[2] / "models" / "siglip2-base-patch16-224"
)
VISION_MODEL_FILE: str = "onnx/vision_model_fp16.onnx"
TEXT_MODEL_FILE: str = "onnx/text_model_int8.onnx"
TOKENIZER_FILE: str = "tokenizer.json"

DEFAULT_PROVIDERS: tuple[str, ...] = (
    "CoreMLExecutionProvider",
    "CPUExecutionProvider",
)

# Google SigLIP 2 ViT-B/16 (224x224) preprocessing specification
SIGLIP2_IMAGE_SIZE: int = 224
SIGLIP2_LOGIT_SCALE: float = 100.0


def ensure_siglip2_files(
    model_dir: Path = DEFAULT_MODEL_DIR,
    repo_id: str = DEFAULT_MODEL_REPO,
) -> tuple[Path, Path, Path]:
    """Return local SigLIP 2 ONNX/tokenizer paths, downloading once if missing."""
    required = (VISION_MODEL_FILE, TEXT_MODEL_FILE, TOKENIZER_FILE)
    resolved: list[Path] = []
    for rel_path in required:
        local_path = model_dir / rel_path
        if not local_path.exists():
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=rel_path,
                local_dir=str(model_dir),
            )
            local_path = Path(downloaded)
        resolved.append(local_path)
    return resolved[0], resolved[1], resolved[2]


def preprocess_siglip2_rgb(img_rgb: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Convert an in-RAM RGB frame (H, W, 3) into a SigLIP 2 NCHW float32 tensor."""
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError(
            f"Expected a 3-channel RGB image array (H, W, 3), got shape {img_rgb.shape}"
        )

    pil_img = Image.fromarray(img_rgb, mode="RGB").resize(
        (SIGLIP2_IMAGE_SIZE, SIGLIP2_IMAGE_SIZE),
        Image.Resampling.BILINEAR,
    )
    arr = (np.asarray(pil_img, dtype=np.float32) / 255.0 - 0.5) / 0.5
    tensor = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]
    return np.ascontiguousarray(tensor, dtype=np.float32)


@register_model("siglip2")
class Siglip2OnnxAnalyzer(BaseAnalyzer):
    """Google SigLIP 2 ONNX analyzer (patch16-224) with tight 8x8 quadtree zoom."""

    model_name = "siglip2"

    def __init__(
        self,
        profile: AgeProfile | str = AgeProfile.CHILD_7_10,
        providers: Sequence[str] | None = None,
        model_dir: Path | str | None = None,
        custom_thresholds: Mapping[str, float] | None = None,
        localize: bool = False,
        max_quadtree_depth: int = 3,
        multi_view: bool = True,
    ) -> None:
        self.classifier = ContentClassifier(
            profile=profile,
            custom_thresholds=custom_thresholds,
        )
        self.categories: tuple[RiskCategory, ...] = tuple(CATEGORY_PROMPTS.keys())
        self.localize: bool = localize
        self.max_quadtree_depth: int = max_quadtree_depth
        self.multi_view: bool = multi_view
        self._probe_index: int = 0

        requested = (
            list(providers) if providers is not None else list(DEFAULT_PROVIDERS)
        )
        available = set(ort.get_available_providers())
        selected_providers = [p for p in requested if p in available] or [
            "CPUExecutionProvider"
        ]

        resolved_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
        vision_path, text_path, tokenizer_path = ensure_siglip2_files(resolved_dir)

        # Encode lowercase prompts once at startup, then free the text model from RAM.
        self._prompt_embeddings, self._category_slices = self._encode_category_prompts(
            text_path=text_path,
            tokenizer_path=tokenizer_path,
        )

        self._vision_session = ort.InferenceSession(
            str(vision_path),
            providers=selected_providers,
        )
        self._vision_input_name: str = self._vision_session.get_inputs()[0].name

    @property
    def active_providers(self) -> list[str]:
        return list(self._vision_session.get_providers())

    def _encode_category_prompts(
        self,
        text_path: Path,
        tokenizer_path: Path,
    ) -> tuple[NDArray[np.float32], list[tuple[int, int]]]:
        """Compute L2-normalized SigLIP 2 text embeddings for every individual prompt."""
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

        all_prompts: list[str] = []
        slices: list[tuple[int, int]] = []
        cursor = 0
        for category in self.categories:
            # SigLIP 2 tokenizer was trained with lowercased text (do_lower_case=True).
            prompts = [p.lower() for p in CATEGORY_PROMPTS[category]]
            all_prompts.extend(prompts)
            slices.append((cursor, cursor + len(prompts)))
            cursor += len(prompts)

        encodings = tokenizer.encode_batch(all_prompts)
        input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)

        text_session = ort.InferenceSession(
            str(text_path),
            providers=["CPUExecutionProvider"],
        )
        text_input_name = text_session.get_inputs()[0].name
        raw_embeds: NDArray[np.float32] = text_session.run(
            ["pooler_output"], {text_input_name: input_ids}
        )[0].astype(np.float32)

        norms = np.linalg.norm(raw_embeds, axis=-1, keepdims=True)
        unit_embeds = np.ascontiguousarray(
            raw_embeds / np.maximum(norms, 1e-12),
            dtype=np.float32,
        )
        return unit_embeds, slices

    def _score_batch(self, pixel_batch: NDArray[np.float32]) -> list[dict[str, float]]:
        """Run fixed batch_size=1 ONNX vision passes to avoid CoreML recompilation stalls."""
        embed_rows: list[NDArray[np.float32]] = []
        for idx in range(pixel_batch.shape[0]):
            single = np.ascontiguousarray(pixel_batch[idx : idx + 1], dtype=np.float32)
            emb: NDArray[np.float32] = self._vision_session.run(
                ["pooler_output"], {self._vision_input_name: single}
            )[0].astype(np.float32)
            embed_rows.append(emb)

        image_embeds = np.concatenate(embed_rows, axis=0)
        norms = np.linalg.norm(image_embeds, axis=-1, keepdims=True)
        image_units = image_embeds / np.maximum(norms, 1e-12)
        all_sims = image_units @ self._prompt_embeddings.T

        return [
            compute_category_probabilities(
                prompt_similarities=all_sims[idx],
                category_slices=self._category_slices,
                categories=self.categories,
                logit_scale=SIGLIP2_LOGIT_SCALE,
            )
            for idx in range(all_sims.shape[0])
        ]

    def _evaluate_boxes(
        self,
        img_rgb: NDArray[np.uint8],
        boxes: Sequence[tuple[float, float, float, float]],
    ) -> list[tuple[tuple[float, float, float, float], Mapping[str, object]]]:
        """Crop and score a batch of normalized boxes in one SigLIP 2 vision pass."""
        height, width = img_rgb.shape[:2]
        tensors: list[NDArray[np.float32]] = []
        for tx, ty, tw, th in boxes:
            x1 = int(round(tx * width))
            y1 = int(round(ty * height))
            x2 = max(x1 + 1, int(round((tx + tw) * width)))
            y2 = max(y1 + 1, int(round((ty + th) * height)))
            tensors.append(preprocess_siglip2_rgb(img_rgb[y1:y2, x1:x2]))

        batch = np.concatenate(tensors, axis=0)
        scores_list = self._score_batch(batch)
        return [
            (box, dict(self.classifier.evaluate(raw_scores)))
            for box, raw_scores in zip(boxes, scores_list)
        ]

    def localize_regions(self, img_rgb: NDArray[np.uint8]) -> list[RegionBox]:
        """Locate the tightest unsafe square(s) via a 3-level 2x2 -> 4x4 -> 8x8 quadtree."""
        return localize_quadtree_tight(
            evaluate_boxes=lambda boxes: self._evaluate_boxes(img_rgb, boxes),
            max_depth=self.max_quadtree_depth,
        )

    def analyze_frame(self, img_rgb: NDArray[np.uint8]) -> AnalysisResult:
        """Analyze an in-memory RGB frame using full + rotating focus view probe."""
        start = time.perf_counter()
        trigger_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
        if self.multi_view:
            focus_box = FOCUS_PROBE_VIEWS[self._probe_index]
            evaluated = self._evaluate_boxes(img_rgb, [(0.0, 0.0, 1.0, 1.0), focus_box])
            decision = select_probe_decision([dec for _, dec in evaluated])
            if bool(decision["is_unsafe"]):
                # Reuse the triggering view directly (0 ms overhead vs quadtree).
                trigger_box = focus_box if bool(evaluated[1][1]["is_unsafe"]) else (0.0, 0.0, 1.0, 1.0)
            else:
                # Sticky focus: advance rotation only when the current view is safe.
                self._probe_index = (self._probe_index + 1) % len(FOCUS_PROBE_VIEWS)
        else:
            pixel_values = preprocess_siglip2_rgb(img_rgb)
            raw_scores = self._score_batch(pixel_values)[0]
            decision = self.classifier.evaluate(raw_scores)

        regions: list[RegionBox] = []
        if bool(decision["is_unsafe"]):
            if self.localize:
                regions = self.localize_regions(img_rgb)
            else:
                alerts_list = decision["alerts"]
                top_score = float(alerts_list[0]["score"]) if isinstance(alerts_list, list) and alerts_list else 0.0
                regions = [
                    clamp_region(
                        trigger_box[0],
                        trigger_box[1],
                        trigger_box[2],
                        trigger_box[3],
                        category=str(decision["category"]),
                        score=top_score,
                    )
                ]

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return {
            "is_unsafe": bool(decision["is_unsafe"]),
            "category": str(decision["category"]),
            "alerts": list(decision["alerts"]),  # type: ignore[arg-type]
            "regions": regions,
            "scores": dict(decision["scores"]),  # type: ignore[arg-type]
            "inference_ms": round(elapsed_ms, 2),
            "model_name": self.model_name,
        }

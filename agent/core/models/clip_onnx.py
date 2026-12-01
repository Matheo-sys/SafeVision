"""Local CLIP ViT-B/32 ONNX analyzer with on-alert localized tile detection."""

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

DEFAULT_MODEL_REPO: str = "Xenova/clip-vit-base-patch32"
DEFAULT_MODEL_DIR: Path = (
    Path(__file__).resolve().parents[2] / "models" / "clip-vit-base-patch32"
)
VISION_MODEL_FILE: str = "onnx/vision_model_fp16.onnx"
TEXT_MODEL_FILE: str = "onnx/text_model_int8.onnx"
TOKENIZER_FILE: str = "tokenizer.json"

DEFAULT_PROVIDERS: tuple[str, ...] = (
    "CoreMLExecutionProvider",
    "CPUExecutionProvider",
)

# OpenAI CLIP ViT-B/32 input specification
CLIP_IMAGE_SIZE: int = 224
CLIP_MAX_TOKENS: int = 77
CLIP_PAD_TOKEN_ID: int = 49407
CLIP_LOGIT_SCALE: float = 100.0
CLIP_MEAN: NDArray[np.float32] = np.array(
    [0.48145466, 0.4578275, 0.40821073], dtype=np.float32
).reshape(1, 3, 1, 1)
CLIP_STD: NDArray[np.float32] = np.array(
    [0.26862954, 0.26130258, 0.27577711], dtype=np.float32
).reshape(1, 3, 1, 1)


def ensure_model_files(
    model_dir: Path = DEFAULT_MODEL_DIR,
    repo_id: str = DEFAULT_MODEL_REPO,
) -> tuple[Path, Path, Path]:
    """Return local ONNX/tokenizer paths, downloading once if missing."""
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


def preprocess_rgb_frame(img_rgb: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Convert an in-RAM RGB frame (H, W, 3) into a CLIP NCHW float32 tensor."""
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError(
            f"Expected a 3-channel RGB image array (H, W, 3), got shape {img_rgb.shape}"
        )

    pil_img = Image.fromarray(img_rgb, mode="RGB").resize(
        (CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE),
        Image.Resampling.BICUBIC,
    )
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]
    return np.ascontiguousarray((tensor - CLIP_MEAN) / CLIP_STD, dtype=np.float32)


def compute_category_probabilities(
    prompt_similarities: NDArray[np.float32],
    category_slices: Sequence[tuple[int, int]],
    categories: Sequence[RiskCategory],
    logit_scale: float = CLIP_LOGIT_SCALE,
) -> dict[str, float]:
    """Max-pool cosine similarities per category, then normalize via softmax.

    Max-pooling preserves sharp matches across distinct visual styles (e.g. real
    photos vs 3D Roblox avatars) instead of diluting them through averaging.
    """
    cat_logits = (
        np.array(
            [
                float(np.max(prompt_similarities[start:end]))
                for start, end in category_slices
            ],
            dtype=np.float32,
        )
        * logit_scale
    )
    shifted = cat_logits - float(np.max(cat_logits))
    exp_logits = np.exp(shifted)
    probs = exp_logits / float(np.sum(exp_logits))
    return {
        category.value: float(probs[idx])
        for idx, category in enumerate(categories)
    }


def generate_grid_tiles(
    cols: int = 3,
    rows: int = 2,
    overlap: float = 0.06,
) -> list[tuple[float, float, float, float]]:
    """Build normalized overlapping (x, y, w, h) grid tiles for localized alerts."""
    tile_w = 1.0 / cols
    tile_h = 1.0 / rows
    tiles: list[tuple[float, float, float, float]] = []
    for r in range(rows):
        for c in range(cols):
            x1 = max(0.0, c * tile_w - overlap * tile_w)
            y1 = max(0.0, r * tile_h - overlap * tile_h)
            x2 = min(1.0, (c + 1) * tile_w + overlap * tile_w)
            y2 = min(1.0, (r + 1) * tile_h + overlap * tile_h)
            tiles.append((x1, y1, x2 - x1, y2 - y1))
    return tiles


@register_model("clip")
class ClipOnnxAnalyzer(BaseAnalyzer):
    """CLIP ViT-B/32 ONNX analyzer with multi-view probing and localized quadtree."""

    model_name = "clip"

    def __init__(
        self,
        profile: AgeProfile | str = AgeProfile.CHILD_7_10,
        providers: Sequence[str] | None = None,
        model_dir: Path | str | None = None,
        custom_thresholds: Mapping[str, float] | None = None,
        localize: bool = False,
        multi_view: bool = True,
    ) -> None:
        self.classifier = ContentClassifier(
            profile=profile,
            custom_thresholds=custom_thresholds,
        )
        self.categories: tuple[RiskCategory, ...] = tuple(CATEGORY_PROMPTS.keys())
        self.localize: bool = localize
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
        vision_path, text_path, tokenizer_path = ensure_model_files(resolved_dir)

        # Encode category prompts once at startup, then release the text model from RAM.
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
        """Return active ONNX Runtime execution providers for the vision encoder."""
        return list(self._vision_session.get_providers())

    def _encode_category_prompts(
        self,
        text_path: Path,
        tokenizer_path: Path,
    ) -> tuple[NDArray[np.float32], list[tuple[int, int]]]:
        """Compute L2-normalized text embeddings for every individual prompt."""
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        tokenizer.enable_padding(pad_id=CLIP_PAD_TOKEN_ID, length=CLIP_MAX_TOKENS)
        tokenizer.enable_truncation(max_length=CLIP_MAX_TOKENS)

        all_prompts: list[str] = []
        slices: list[tuple[int, int]] = []
        cursor = 0
        for category in self.categories:
            prompts = CATEGORY_PROMPTS[category]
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
            None, {text_input_name: input_ids}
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
                None, {self._vision_input_name: single}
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
            )
            for idx in range(all_sims.shape[0])
        ]

    def _evaluate_boxes(
        self,
        img_rgb: NDArray[np.uint8],
        boxes: Sequence[tuple[float, float, float, float]],
    ) -> list[tuple[tuple[float, float, float, float], dict[str, object]]]:
        """Crop and score a batch of normalized boxes in one ONNX vision pass."""
        height, width = img_rgb.shape[:2]
        tensors: list[NDArray[np.float32]] = []
        for tx, ty, tw, th in boxes:
            x1 = int(round(tx * width))
            y1 = int(round(ty * height))
            x2 = max(x1 + 1, int(round((tx + tw) * width)))
            y2 = max(y1 + 1, int(round((ty + th) * height)))
            tensors.append(preprocess_rgb_frame(img_rgb[y1:y2, x1:x2]))

        batch = np.concatenate(tensors, axis=0)
        scores_list = self._score_batch(batch)
        return [
            (box, dict(self.classifier.evaluate(raw_scores)))
            for box, raw_scores in zip(boxes, scores_list)
        ]

    @staticmethod
    def _max_risk_score(decision: Mapping[str, object]) -> float:
        scores = decision["scores"]
        assert isinstance(scores, Mapping)
        return max(
            float(scores.get("adult", 0.0)),
            float(scores.get("violence", 0.0)),
            float(scores.get("gore", 0.0)),
        )

    def localize_regions(self, img_rgb: NDArray[np.uint8]) -> list[RegionBox]:
        """Locate the tightest unsafe square(s) via a 3-level 2x2 -> 4x4 -> 8x8 quadtree."""
        return localize_quadtree_tight(
            evaluate_boxes=lambda boxes: self._evaluate_boxes(img_rgb, boxes),
            max_depth=3,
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
                trigger_box = focus_box if bool(evaluated[1][1]["is_unsafe"]) else (0.0, 0.0, 1.0, 1.0)
            else:
                self._probe_index = (self._probe_index + 1) % len(FOCUS_PROBE_VIEWS)
        else:
            pixel_values = preprocess_rgb_frame(img_rgb)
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

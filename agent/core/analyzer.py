"""Local ONNX CLIP visual analyzer (100% in-RAM inference, zero disk/network I/O)."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from numpy.typing import NDArray
from PIL import Image
from tokenizers import Tokenizer

from .classifier import (
    CATEGORY_PROMPTS,
    AgeProfile,
    CategoryAlert,
    ContentClassifier,
    RiskCategory,
)

DEFAULT_MODEL_REPO: str = "Xenova/clip-vit-base-patch32"
DEFAULT_MODEL_DIR: Path = Path(__file__).resolve().parents[1] / "models" / "clip-vit-base-patch32"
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


class AnalysisResult(TypedDict):
    """Structured local inference output containing anonymized metadata only."""

    is_unsafe: bool
    category: str
    alerts: list[CategoryAlert]
    scores: dict[str, float]
    inference_ms: float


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
            [float(np.max(prompt_similarities[start:end])) for start, end in category_slices],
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


class LocalAnalyzer:
    """Runs local ONNX CLIP image encoding and age-calibrated risk categorization."""

    def __init__(
        self,
        profile: AgeProfile | str = AgeProfile.CHILD_7_10,
        providers: Sequence[str] | None = None,
        model_dir: Path | str | None = None,
        custom_thresholds: Mapping[str, float] | None = None,
    ) -> None:
        self.classifier = ContentClassifier(
            profile=profile,
            custom_thresholds=custom_thresholds,
        )
        self.categories: tuple[RiskCategory, ...] = tuple(CATEGORY_PROMPTS.keys())

        requested = list(providers) if providers is not None else list(DEFAULT_PROVIDERS)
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
        """Return the active ONNX Runtime execution providers for the vision encoder."""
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

    def analyze_frame(self, img_rgb: NDArray[np.uint8]) -> AnalysisResult:
        """Analyze an in-memory RGB frame and return anonymized risk metadata."""
        start = time.perf_counter()
        pixel_values = preprocess_rgb_frame(img_rgb)

        image_embed: NDArray[np.float32] = self._vision_session.run(
            None, {self._vision_input_name: pixel_values}
        )[0].astype(np.float32)

        norm = np.linalg.norm(image_embed, axis=-1, keepdims=True)
        image_unit = image_embed / np.maximum(norm, 1e-12)

        prompt_sims: NDArray[np.float32] = (image_unit @ self._prompt_embeddings.T)[0]
        raw_scores = compute_category_probabilities(
            prompt_similarities=prompt_sims,
            category_slices=self._category_slices,
            categories=self.categories,
        )
        decision = self.classifier.evaluate(raw_scores)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return {
            "is_unsafe": decision["is_unsafe"],
            "category": decision["category"],
            "alerts": decision["alerts"],
            "scores": decision["scores"],
            "inference_ms": round(elapsed_ms, 2),
        }

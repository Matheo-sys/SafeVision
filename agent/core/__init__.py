"""Core local AI analysis, categorization, and model registry for SafeVision."""

from .analyzer import (
    AnalysisResult,
    BaseAnalyzer,
    ClipOnnxAnalyzer,
    LocalAnalyzer,
    RegionBox,
    compute_category_probabilities,
    create_analyzer,
    list_models,
    preprocess_rgb_frame,
    register_model,
)
from .classifier import (
    CATEGORY_PROMPTS,
    PROFILE_THRESHOLDS,
    AgeProfile,
    CategoryAlert,
    ClassificationDecision,
    ContentClassifier,
    RiskCategory,
)

__all__ = [
    "AgeProfile",
    "AnalysisResult",
    "BaseAnalyzer",
    "CATEGORY_PROMPTS",
    "CategoryAlert",
    "ClassificationDecision",
    "ClipOnnxAnalyzer",
    "ContentClassifier",
    "LocalAnalyzer",
    "PROFILE_THRESHOLDS",
    "RegionBox",
    "RiskCategory",
    "compute_category_probabilities",
    "create_analyzer",
    "list_models",
    "preprocess_rgb_frame",
    "register_model",
]

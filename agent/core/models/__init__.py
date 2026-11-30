"""Built-in local AI analyzer plugins registered automatically on import."""

from .clip_onnx import ClipOnnxAnalyzer
from .hybrid_onnx import HybridOnnxAnalyzer
from .nudenet_onnx import NudeNetOnnxAnalyzer

__all__ = [
    "ClipOnnxAnalyzer",
    "HybridOnnxAnalyzer",
    "NudeNetOnnxAnalyzer",
]

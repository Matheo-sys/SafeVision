"""Built-in local ONNX AI analyzer plugins registered automatically on import."""

from .clip_onnx import ClipOnnxAnalyzer
from .siglip2_onnx import Siglip2OnnxAnalyzer

__all__ = [
    "ClipOnnxAnalyzer",
    "Siglip2OnnxAnalyzer",
]

"""Model registry enabling one-flag switching between local AI analyzers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .base import BaseAnalyzer
from .classifier import AgeProfile

_REGISTRY: dict[str, type[BaseAnalyzer]] = {}


def register_model(name: str) -> Callable[[type[BaseAnalyzer]], type[BaseAnalyzer]]:
    """Register a BaseAnalyzer subclass under a unique lowercase model name."""
    key = name.strip().lower()

    def decorator(cls: type[BaseAnalyzer]) -> type[BaseAnalyzer]:
        _REGISTRY[key] = cls
        cls.model_name = key
        return cls

    return decorator


def list_models() -> list[str]:
    """Return sorted names of all registered local analyzer models."""
    _ensure_builtin_models_loaded()
    return sorted(_REGISTRY.keys())


def create_analyzer(
    model_name: str = "siglip2",
    profile: AgeProfile | str = AgeProfile.CHILD_7_10,
    **kwargs: Any,
) -> BaseAnalyzer:
    """Instantiate a registered local analyzer by name without touching callers."""
    _ensure_builtin_models_loaded()
    key = model_name.strip().lower()
    if key not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys()))
        raise ValueError(
            f"Unknown model '{model_name}'. Available models: {available}"
        )
    analyzer_cls = _REGISTRY[key]
    return analyzer_cls(profile=profile, **kwargs)


def _ensure_builtin_models_loaded() -> None:
    """Import built-in model modules once so their @register_model decorators run."""
    from . import models  # noqa: F401

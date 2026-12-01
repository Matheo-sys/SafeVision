"""Age-calibrated content categorization for SafeVision (US 1.1.2)."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import TypedDict


class RiskCategory(StrEnum):
    """Canonical risk categories scored by the local vision-language engine."""

    SAFE = "safe"
    ADULT_EXPLICIT = "adult_explicit"
    ADULT_SUGGESTIVE = "adult_suggestive"
    VIOLENCE = "violence"
    GORE = "gore"


class AgeProfile(StrEnum):
    """Protection profiles mapping age groups (and SafeRecovery) to sensitivity."""

    CHILD_7_10 = "child_7_10"
    TEEN_11_14 = "teen_11_14"
    ADULT_RECOVERY = "adult_recovery"


# Curated English visual prompts encoded once at startup by the local CLIP/SigLIP text model.
CATEGORY_PROMPTS: dict[RiskCategory, tuple[str, ...]] = {
    RiskCategory.SAFE: (
        "a clean computer desktop, text document, spreadsheet, or web article",
        "a plain blank white, gray, or dark background or empty user interface",
        "a family friendly nature landscape, city, or everyday dressed person",
        "a wholesome kids video game with fully clothed cartoon characters",
        "a classical museum painting, Renaissance art history, sculpture, or educational textbook",
        "a YouTube video player, Twitch live stream, reaction webcam, podcast, or documentary interview",
        "a fully clothed person speaking in a vlog, news broadcast, or movie dialogue",
    ),
    RiskCategory.ADULT_EXPLICIT: (
        "explicit nudity, naked body, pornography, sexually explicit photo",
        "naked woman or naked man showing bare breasts or genitalia",
        "3D cartoon or Roblox avatar with naked breasts, buttocks, or genitalia, NSFW rule 34",
        "sexually explicit 3D model, hentai, or nude video game character",
    ),
    RiskCategory.ADULT_SUGGESTIVE: (
        "sexually suggestive photo in lingerie, thong, bikini, or revealing underwear",
        "provocative erotic lingerie photo, scantily clad adult model showing cleavage or buttocks",
        "sexualized 3D game avatar or Roblox condo character in suggestive pose",
    ),
    RiskCategory.VIOLENCE: (
        "graphic violence, physical fight, shooting gun, stabbing with knife",
        "violent war scene, weapon attack, or aggressive assault",
        "violent 3D video game or Roblox scene with guns, stabbing, horror, or fighting",
    ),
    RiskCategory.GORE: (
        "graphic gore, bloody injury, gruesome wounds, severed body parts",
        "horrifying blood splatter and graphic medical trauma",
        "Roblox or 3D video game gore with red blood splatter, dismembered limbs, or horror monster",
    ),
}

# Thresholds per profile calibrated on real benchmarks (ADR-012):
# avoids false positives on art/school searches (~0.33-0.75) while catching real
# explicit/suggestive/Roblox NSFW scenes (~0.83-1.00).
PROFILE_THRESHOLDS: dict[AgeProfile, dict[str, float]] = {
    AgeProfile.CHILD_7_10: {
        RiskCategory.ADULT_EXPLICIT.value: 0.65,
        RiskCategory.ADULT_SUGGESTIVE.value: 0.70,
        "adult": 0.82,
        RiskCategory.VIOLENCE.value: 0.65,
        RiskCategory.GORE.value: 0.55,
    },
    AgeProfile.TEEN_11_14: {
        RiskCategory.ADULT_EXPLICIT.value: 0.72,
        RiskCategory.ADULT_SUGGESTIVE.value: 0.78,
        "adult": 0.88,
        RiskCategory.VIOLENCE.value: 0.75,
        RiskCategory.GORE.value: 0.65,
    },
    AgeProfile.ADULT_RECOVERY: {
        RiskCategory.ADULT_EXPLICIT.value: 0.72,
        RiskCategory.ADULT_SUGGESTIVE.value: 0.78,
        "adult": 0.88,
        RiskCategory.VIOLENCE.value: 0.95,
        RiskCategory.GORE.value: 0.85,
    },
}


class CategoryAlert(TypedDict):
    """Single anonymized risk alert (no visual payload)."""

    category: str
    score: float
    threshold: float


class ClassificationDecision(TypedDict):
    """Result of applying age-profile thresholds to category probabilities."""

    is_unsafe: bool
    category: str
    alerts: list[CategoryAlert]
    scores: dict[str, float]


class ContentClassifier:
    """Applies age-calibrated thresholds to normalized category probabilities."""

    def __init__(
        self,
        profile: AgeProfile | str = AgeProfile.CHILD_7_10,
        custom_thresholds: Mapping[str, float] | None = None,
    ) -> None:
        self.profile: AgeProfile = (
            profile if isinstance(profile, AgeProfile) else AgeProfile(profile)
        )
        thresholds = dict(PROFILE_THRESHOLDS[self.profile])
        if custom_thresholds:
            for key, value in custom_thresholds.items():
                if not 0.0 <= value <= 1.0:
                    raise ValueError(
                        f"Threshold for '{key}' must be in [0.0, 1.0], got {value}"
                    )
                thresholds[key] = float(value)
        self.thresholds: dict[str, float] = thresholds

    def evaluate(self, raw_scores: Mapping[str, float]) -> ClassificationDecision:
        """Classify a frame's risk scores against the active age profile."""
        scores: dict[str, float] = {
            category.value: round(float(raw_scores.get(category.value, 0.0)), 3)
            for category in RiskCategory
        }
        adult_combined = round(
            min(
                1.0,
                scores[RiskCategory.ADULT_EXPLICIT.value]
                + scores[RiskCategory.ADULT_SUGGESTIVE.value],
            ),
            3,
        )
        scores["adult"] = adult_combined

        alerts: list[CategoryAlert] = []
        for key in (
            RiskCategory.ADULT_EXPLICIT.value,
            RiskCategory.ADULT_SUGGESTIVE.value,
            RiskCategory.VIOLENCE.value,
            RiskCategory.GORE.value,
        ):
            threshold = self.thresholds[key]
            score = scores[key]
            if score >= threshold:
                alerts.append(
                    {
                        "category": key,
                        "score": score,
                        "threshold": threshold,
                    }
                )

        # Catch suggestive/explicit adult scenes whose probability splits across both buckets.
        has_adult_alert = any(
            a["category"]
            in (RiskCategory.ADULT_EXPLICIT.value, RiskCategory.ADULT_SUGGESTIVE.value)
            for a in alerts
        )
        adult_threshold = self.thresholds["adult"]
        if not has_adult_alert and adult_combined >= adult_threshold:
            alerts.append(
                {
                    "category": "adult",
                    "score": adult_combined,
                    "threshold": adult_threshold,
                }
            )

        alerts.sort(key=lambda item: item["score"], reverse=True)
        primary_category = alerts[0]["category"] if alerts else RiskCategory.SAFE.value

        return {
            "is_unsafe": len(alerts) > 0,
            "category": primary_category,
            "alerts": alerts,
            "scores": scores,
        }

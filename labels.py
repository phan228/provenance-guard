"""Transparency labels — the plain-language text a reader sees.

Three variants, keyed off the attribution from ``pipeline``. The exact wording is
fixed here (and mirrored verbatim in planning.md / README.md); only the confidence
percentage is interpolated at runtime.
"""

from __future__ import annotations

from pipeline import AI, HUMAN, UNCERTAIN

_VARIANTS = {
    AI: {
        "variant": "ai",
        "headline": "Likely AI-generated",
        "body": (
            "Our analysis indicates this content was most likely produced with AI "
            "({pct}% confidence). Two independent checks — its writing-style statistics "
            "and a language-model review — both point to automated generation. Please "
            "weigh any authorship claims accordingly."
        ),
    },
    HUMAN: {
        "variant": "human",
        "headline": "Likely human-written",
        "body": (
            "Our analysis indicates this content was most likely written by a person "
            "({pct}% confidence). Two independent checks — its writing-style statistics "
            "and a language-model review — both align with human authorship."
        ),
    },
    UNCERTAIN: {
        "variant": "uncertain",
        "headline": "Attribution uncertain",
        "body": (
            "We could not confidently determine whether this content is human-written "
            "or AI-generated ({pct}% confidence). Our signals were inconclusive or "
            "disagreed with each other, so we are not making an attribution. Please do "
            "not treat this as either a human or AI label."
        ),
    },
}


def build(attribution: str, confidence: float) -> dict:
    """Return the typed transparency label for an attribution + confidence."""
    spec = _VARIANTS[attribution]
    pct = round(confidence * 100)
    return {
        "variant": spec["variant"],
        "headline": spec["headline"],
        "body": spec["body"].format(pct=pct),
        "confidence_pct": pct,
    }

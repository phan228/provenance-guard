"""Detection pipeline — fuse the two signals into one attribution + confidence.

The fusion math is the heart of the "confidence with uncertainty" requirement:

    p_ai       = W_LLM * p_llm + W_STYLE * p_style    # fused probability the text is AI
    p_chosen   = max(p_ai, 1 - p_ai)                  # prob. of the predicted class, 0.5..1
    agreement  = 1 - |p_llm - p_style|                # how much the signals concur, 0..1
    confidence = 0.5 + (p_chosen - 0.5) * agreement   # class prob., pulled toward 0.5
                                                      # when the signals disagree

Confidence is therefore read as "the probability of the predicted label": ~0.5 means
a coin flip (→ UNCERTAIN), ~0.95 means near-certain. A near-coin-flip fused
probability OR strong disagreement between the two signals both pull confidence down
toward the UNCERTAIN band, so the score reflects genuine uncertainty rather than one
model's (over)confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from signals import llm_classifier, stylometry

# --- Tunable constants ---------------------------------------------------------
W_LLM = 0.6          # weight on the semantic signal (higher, but never sole)
W_STYLE = 0.4        # weight on the structural signal
CONFIDENCE_THRESHOLD = 0.70   # at/above ⇒ assert a verdict; below ⇒ UNCERTAIN

# Attribution labels
AI = "LIKELY_AI"
HUMAN = "LIKELY_HUMAN"
UNCERTAIN = "UNCERTAIN"


@dataclass
class Classification:
    attribution: str
    confidence: float
    p_ai: float
    signals: dict = field(default_factory=dict)


def _confidence(p_ai: float, p_llm: float, p_style: float) -> float:
    p_chosen = max(p_ai, 1 - p_ai)            # probability of the predicted class, 0.5..1
    agreement = 1 - abs(p_llm - p_style)      # 1 = concur, 0 = fully opposed
    return round(0.5 + (p_chosen - 0.5) * agreement, 4)


def combine(style: stylometry.StylometryResult,
            llm: llm_classifier.LLMResult) -> Classification:
    """Fuse two signal results into a single classification."""
    p_style = style.p_ai
    p_llm = llm.p_ai
    p_ai = round(W_LLM * p_llm + W_STYLE * p_style, 4)
    confidence = _confidence(p_ai, p_llm, p_style)

    if confidence < CONFIDENCE_THRESHOLD:
        attribution = UNCERTAIN
    elif p_ai > 0.5:
        attribution = AI
    else:
        attribution = HUMAN

    return Classification(
        attribution=attribution,
        confidence=confidence,
        p_ai=p_ai,
        signals={
            "stylometry": {"p_ai": p_style, "features": style.features},
            "llm": {
                "p_ai": p_llm,
                "reasoning": llm.reasoning,
                "available": llm.available,
                "model": llm.model,
            },
            "fusion": {"w_llm": W_LLM, "w_style": W_STYLE,
                       "agreement": round(1 - abs(p_llm - p_style), 4)},
        },
    )


def classify(text: str) -> Classification:
    """Run both signals over ``text`` and return the fused classification."""
    style = stylometry.score(text)
    llm = llm_classifier.score(text)
    return combine(style, llm)

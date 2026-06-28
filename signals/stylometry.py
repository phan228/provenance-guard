"""Signal A — Stylometric heuristics (structural, pure Python, deterministic).

Measures statistical properties of the writing and maps them to an "AI-likeness"
probability in [0, 1]. The premise: AI prose tends to be *uniform* (even sentence
lengths, moderate vocabulary diversity, even punctuation) while human writing is
*bursty and variable*.

This signal looks only at the *form* of the text, never its meaning — that is what
makes it genuinely independent from the LLM signal in ``llm_classifier``.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field


@dataclass
class StylometryResult:
    p_ai: float                       # fused AI-likeness in [0, 1]
    features: dict = field(default_factory=dict)   # raw + sub-scores, for the audit log


# Sentence splitter: break on ., !, ? (optionally repeated) followed by whitespace.
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+|\S[^.!?]*$")
_WORD_RE = re.compile(r"[A-Za-z']+")
_PUNCT = set(".,;:!?-—–\"'()[]{}…")


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _lerp_to_score(value: float, ai_end: float, human_end: float) -> float:
    """Map a raw feature to an AI-likeness sub-score in [0, 1].

    ``ai_end`` is the feature value that reads as fully AI (score 1.0) and
    ``human_end`` the value that reads as fully human (score 0.0). Linear in
    between, clamped outside. Works whether ai_end < human_end or vice-versa.
    """
    if ai_end == human_end:
        return 0.5
    return _clamp01((value - human_end) / (ai_end - human_end))


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.findall(text) if s.strip()]


def score(text: str) -> StylometryResult:
    """Return the structural AI-likeness of ``text`` plus its raw features."""
    words = _WORD_RE.findall(text.lower())
    sentences = _split_sentences(text)
    n_words = len(words)
    n_sentences = len(sentences)

    # Degenerate input: not enough to measure → maximally uncertain. Below ~20 words
    # the statistics are dominated by noise, so we decline to guess.
    if n_words < 20 or n_sentences == 0:
        return StylometryResult(
            p_ai=0.5,
            features={"note": "too short for reliable stylometry", "n_words": n_words},
        )

    sent_lengths = [len(_WORD_RE.findall(s)) for s in sentences]
    sent_lengths = [n for n in sent_lengths if n > 0] or [n_words]

    # --- Feature 1: sentence-length burstiness (coefficient of variation) ---
    mean_len = statistics.mean(sent_lengths)
    stdev_len = statistics.pstdev(sent_lengths) if len(sent_lengths) > 1 else 0.0
    cv = stdev_len / mean_len if mean_len else 0.0
    # Needs >=3 sentences to be meaningful; otherwise stay neutral.
    if n_sentences >= 3:
        # Low CV (uniform) ⇒ AI. CV<=0.25 fully AI, CV>=0.65 fully human.
        burstiness_ai = _lerp_to_score(cv, ai_end=0.25, human_end=0.65)
    else:
        burstiness_ai = 0.5

    # --- Feature 2: type-token ratio (vocabulary diversity) ---
    # Normalize over a fixed window so TTR isn't penalized purely by length.
    window = words[:200]
    ttr = len(set(window)) / len(window)
    # Very high TTR ⇒ human (rich vocab); mid/low ⇒ AI-uniform.
    # TTR<=0.45 fully AI, TTR>=0.75 fully human.
    ttr_ai = _lerp_to_score(ttr, ai_end=0.45, human_end=0.75)

    # --- Feature 3: punctuation density & diversity ---
    punct_chars = [c for c in text if c in _PUNCT]
    punct_density = len(punct_chars) / n_words
    distinct_punct = len(set(punct_chars))
    # Humans use a wider variety of marks (dashes, semicolons, ellipses...).
    # <=2 distinct marks ⇒ AI-like, >=6 ⇒ human-like.
    punct_diversity_ai = _lerp_to_score(distinct_punct, ai_end=2, human_end=6)
    # Density both too-low and too-even reads as AI; we use diversity as the
    # primary punctuation cue and fold density in lightly.
    punct_ai = _clamp01(0.7 * punct_diversity_ai + 0.3 * _lerp_to_score(
        punct_density, ai_end=0.08, human_end=0.20))

    # --- Feature 4: average sentence complexity consistency ---
    # Humans mix very short and very long sentences; measure the spread of
    # word-lengths as a complementary uniformity cue.
    word_lengths = [len(w) for w in words]
    wl_cv = (statistics.pstdev(word_lengths) / statistics.mean(word_lengths)
             if len(word_lengths) > 1 and statistics.mean(word_lengths) else 0.0)
    # Low word-length variation ⇒ AI. CV<=0.30 AI, CV>=0.55 human.
    complexity_ai = _lerp_to_score(wl_cv, ai_end=0.30, human_end=0.55)

    sub_scores = {
        "burstiness_ai": round(burstiness_ai, 3),
        "ttr_ai": round(ttr_ai, 3),
        "punctuation_ai": round(punct_ai, 3),
        "complexity_ai": round(complexity_ai, 3),
    }
    # Weighted, not flat-averaged: sentence-length burstiness and punctuation
    # diversity are the most robust AI/human discriminators, while TTR and
    # word-length variation are noisier (especially on short texts), so they get
    # less say. Weights chosen against the labeled corpus in validate_scores.py.
    weights = {"burstiness_ai": 0.40, "punctuation_ai": 0.35,
               "ttr_ai": 0.15, "complexity_ai": 0.10}
    p_ai = _clamp01(sum(sub_scores[k] * w for k, w in weights.items()))

    features = {
        "raw": {
            "n_words": n_words,
            "n_sentences": n_sentences,
            "mean_sentence_len": round(mean_len, 2),
            "sentence_len_cv": round(cv, 3),
            "type_token_ratio": round(ttr, 3),
            "punct_density": round(punct_density, 3),
            "distinct_punct": distinct_punct,
            "word_len_cv": round(wl_cv, 3),
        },
        "sub_scores": sub_scores,
    }
    return StylometryResult(p_ai=round(p_ai, 4), features=features)

"""Confidence-based human-in-the-loop routing.

Threshold chosen empirically from the classical classifier's predict_proba
distribution on the held-out test set (see docs/decisions.md ADR-005):
at 0.40, ~15% of tickets are auto-routed at 78% accuracy in that group,
vs. 34% accuracy for tickets below the threshold — a meaningful split
between "trust the classifier" and "needs a human."
"""

CONFIDENCE_THRESHOLD = 0.40


def needs_human_review(confidence: float) -> bool:
    return confidence < CONFIDENCE_THRESHOLD

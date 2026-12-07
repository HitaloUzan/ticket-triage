"""Confidence-based human-in-the-loop routing.

The threshold is calibrated at training time on out-of-fold probabilities, never
on the test set (docs/decisions.md ADR-011): it is the lowest confidence at which
auto-routed tickets keep a 95% lower bound of 75% accuracy. It is read from
models/routing.json; the fallback matches the last calibrated value.
"""

import json
from pathlib import Path

ROUTING_PATH = Path(__file__).resolve().parents[2] / "models" / "routing.json"
DEFAULT_ROUTING = {"confidence_threshold": 0.39, "conformal_qhat": 0.896, "conformal_alpha": 0.2}


def load_routing(path: Path = ROUTING_PATH) -> dict:
    if path.exists():
        with open(path) as f:
            return {**DEFAULT_ROUTING, **json.load(f)}
    return dict(DEFAULT_ROUTING)


ROUTING = load_routing()
CONFIDENCE_THRESHOLD = ROUTING["confidence_threshold"]


def needs_human_review(confidence: float) -> bool:
    return confidence < CONFIDENCE_THRESHOLD

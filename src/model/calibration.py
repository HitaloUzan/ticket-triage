"""Calibrates the human-in-the-loop routing without looking at the test set.

Two pieces, both fitted on 5-fold out-of-fold probabilities from the training
split (docs/decisions.md ADR-011):

- Risk-controlled threshold: the lowest confidence threshold whose auto-routed
  tickets have a one-sided 95% Clopper-Pearson lower bound on accuracy of at
  least `target_accuracy`. Replaces the old 0.40 that was read off the test set.
- Split-conformal prediction sets (LAC score): for tickets sent to review, the
  set of queues that contains the true one with probability ~(1 - alpha), so a
  human picks from a shortlist instead of all ten queues.
"""

import numpy as np
from scipy.stats import beta
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

MIN_SELECTED = 30


def out_of_fold_proba(pipeline, X, y, n_splits: int = 5, random_state: int = 42) -> np.ndarray:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return cross_val_predict(clone(pipeline), X, y, cv=cv, method="predict_proba")


def clopper_pearson_lower(successes: int, n: int, delta: float = 0.05) -> float:
    if successes == 0:
        return 0.0
    return float(beta.ppf(delta, successes, n - successes + 1))


def risk_controlled_threshold(confidence, correct, target_accuracy: float, delta: float = 0.05) -> float:
    """Scans thresholds from high to low (fixed sequence testing) and keeps the
    lowest one whose accuracy lower bound still clears the target."""
    confidence = np.asarray(confidence)
    correct = np.asarray(correct, dtype=bool)
    chosen = None
    for t in np.round(np.arange(0.95, 0.09, -0.01), 2):
        selected = confidence >= t
        n = int(selected.sum())
        if n < MIN_SELECTED:
            continue
        if clopper_pearson_lower(int(correct[selected].sum()), n, delta) >= target_accuracy:
            chosen = float(t)
        else:
            break
    if chosen is None:
        raise ValueError(f"no threshold reaches {target_accuracy:.0%} accuracy with 95% confidence")
    return chosen


def conformal_quantile(proba, y_idx, alpha: float) -> float:
    proba = np.asarray(proba)
    n = len(y_idx)
    scores = 1.0 - proba[np.arange(n), y_idx]
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def prediction_set(proba_row, classes, qhat: float) -> list[str]:
    proba_row = np.asarray(proba_row)
    order = np.argsort(-proba_row)
    return [str(classes[i]) for i in order if 1.0 - proba_row[i] <= qhat]


def fit_routing(pipeline, X, y, target_accuracy: float = 0.75, alpha: float = 0.2) -> dict:
    classes = list(pipeline.classes_)
    proba = out_of_fold_proba(pipeline, X, y)
    y_idx = np.array([classes.index(v) for v in y])
    correct = proba.argmax(1) == y_idx
    return {
        "confidence_threshold": risk_controlled_threshold(proba.max(1), correct, target_accuracy),
        "target_accuracy": target_accuracy,
        "conformal_alpha": alpha,
        "conformal_qhat": conformal_quantile(proba, y_idx, alpha),
        "calibration": "5-fold out-of-fold probabilities on the training split",
    }


def evaluate_routing(pipeline, X_test, y_test, routing: dict) -> dict:
    classes = list(pipeline.classes_)
    proba = pipeline.predict_proba(X_test)
    y_idx = np.array([classes.index(v) for v in y_test])
    correct = proba.argmax(1) == y_idx
    auto = proba.max(1) >= routing["confidence_threshold"]
    sets = (1.0 - proba) <= routing["conformal_qhat"]
    sizes = sets.sum(1)
    return {
        "auto_routed_share": float(auto.mean()),
        "auto_routed_accuracy": float(correct[auto].mean()),
        "review_accuracy_if_auto_routed": float(correct[~auto].mean()),
        "set_coverage": float(sets[np.arange(len(y_idx)), y_idx].mean()),
        "set_coverage_review": float(sets[np.arange(len(y_idx)), y_idx][~auto].mean()),
        "mean_set_size": float(sizes.mean()),
        "mean_set_size_review": float(sizes[~auto].mean()),
    }

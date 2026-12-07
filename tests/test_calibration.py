import numpy as np
import pytest

from model.calibration import (
    clopper_pearson_lower,
    conformal_quantile,
    prediction_set,
    risk_controlled_threshold,
)


def test_clopper_pearson_lower_bound_is_below_observed_rate():
    assert clopper_pearson_lower(80, 100) < 0.80
    assert clopper_pearson_lower(0, 10) == 0.0


def test_risk_controlled_threshold_picks_lowest_safe_threshold():
    rng = np.random.default_rng(0)
    confidence = rng.uniform(0.1, 0.95, 5000)
    correct = rng.uniform(size=5000) < confidence  # accuracy grows with confidence
    t = risk_controlled_threshold(confidence, correct, target_accuracy=0.75)
    selected = confidence >= t
    assert correct[selected].mean() >= 0.75
    assert 0.5 < t < 0.75


def test_risk_controlled_threshold_raises_when_target_unreachable():
    confidence = np.linspace(0.1, 0.9, 500)
    correct = np.zeros(500, dtype=bool)
    with pytest.raises(ValueError):
        risk_controlled_threshold(confidence, correct, target_accuracy=0.75)


def test_conformal_set_contains_true_class_at_target_rate():
    rng = np.random.default_rng(1)
    n, k = 4000, 5
    logits = rng.normal(size=(n, k))
    proba = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(k, p=p) for p in proba])
    qhat = conformal_quantile(proba[:2000], y[:2000], alpha=0.2)
    sets = (1 - proba[2000:]) <= qhat
    coverage = sets[np.arange(2000), y[2000:]].mean()
    assert 0.76 <= coverage <= 0.84


def test_prediction_set_is_sorted_by_probability():
    classes = np.array(["a", "b", "c"])
    assert prediction_set([0.2, 0.5, 0.3], classes, qhat=0.85) == ["b", "c", "a"]
    assert prediction_set([0.2, 0.5, 0.3], classes, qhat=0.5) == ["b"]

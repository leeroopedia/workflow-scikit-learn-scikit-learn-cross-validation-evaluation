"""Tests for the cross-validation evaluation workflow."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from src.evaluation.cross_validator import CrossValidator
from src.scoring.metrics import build_scoring, list_available_metrics
from src.splitting.strategies import create_splitter, list_strategies


# ── Splitting tests ──


def test_create_splitter_kfold():
    splitter = create_splitter("kfold", n_splits=3, shuffle=False)
    assert splitter.get_n_splits() == 3


def test_create_splitter_stratified():
    splitter = create_splitter("stratified_kfold", n_splits=5, shuffle=True)
    assert splitter.get_n_splits() == 5


def test_create_splitter_invalid():
    with pytest.raises(ValueError, match="Unknown splitting strategy"):
        create_splitter("invalid_strategy")


def test_list_strategies():
    strategies = list_strategies()
    assert "kfold" in strategies
    assert "stratified_kfold" in strategies


# ── Scoring tests ──


def test_build_scoring_single():
    result = build_scoring("accuracy")
    assert result == "accuracy"


def test_build_scoring_multiple():
    result = build_scoring(["accuracy", "f1_weighted"])
    assert result == ["accuracy", "f1_weighted"]


def test_build_scoring_invalid():
    with pytest.raises(ValueError, match="Unknown metric"):
        build_scoring("not_a_real_metric")


def test_list_available_metrics():
    metrics = list_available_metrics()
    assert "accuracy" in metrics
    assert len(metrics) > 10


# ── CrossValidator tests ──


@pytest.fixture
def sample_data():
    X, y = make_classification(
        n_samples=100, n_features=10, n_classes=2, random_state=42
    )
    return X, y


@pytest.fixture
def validator(sample_data):
    X, y = sample_data
    splitter = create_splitter("stratified_kfold", n_splits=3, shuffle=True)
    return CrossValidator(
        estimator=LogisticRegression(random_state=42),
        cv=splitter,
        scoring="accuracy",
        n_jobs=1,
    )


def test_run_cross_validation(validator, sample_data):
    X, y = sample_data
    results = validator.run_cross_validation(X, y, return_train_score=True)
    assert "test_score" in results
    assert "train_score" in results
    assert len(results["test_score"]) == 3


def test_analyze_scores(validator, sample_data):
    X, y = sample_data
    validator.run_cross_validation(X, y)
    summary = validator.analyze_scores()
    assert "test_score" in summary
    stats = summary["test_score"]
    assert "mean" in stats
    assert "std" in stats
    assert 0 <= stats["mean"] <= 1


def test_analyze_scores_before_cv(validator):
    with pytest.raises(RuntimeError, match="No cross-validation results"):
        validator.analyze_scores()


def test_generate_predictions(validator, sample_data):
    X, y = sample_data
    predictions = validator.generate_predictions(X, y)
    assert predictions.shape == y.shape


def test_compute_learning_curve(validator, sample_data):
    X, y = sample_data
    sizes, train_s, test_s = validator.compute_learning_curve(
        X, y, train_sizes=[0.5, 1.0]
    )
    assert len(sizes) == 2
    assert train_s.shape[0] == 2
    assert test_s.shape[0] == 2


def test_multimetric_cross_validation(sample_data):
    X, y = sample_data
    splitter = create_splitter("stratified_kfold", n_splits=3)
    scoring = build_scoring(["accuracy", "f1"])
    validator = CrossValidator(
        estimator=LogisticRegression(random_state=42),
        cv=splitter,
        scoring=scoring,
        n_jobs=1,
    )
    results = validator.run_cross_validation(X, y)
    assert "test_accuracy" in results
    assert "test_f1" in results

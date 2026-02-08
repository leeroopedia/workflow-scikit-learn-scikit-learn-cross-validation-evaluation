"""
Core cross-validation evaluation engine.

Orchestrates the full cross-validation workflow: running cross_validate
for multi-metric scoring, analyzing score distributions, generating
out-of-fold predictions, and computing learning curves.
"""

import logging
from typing import Any, Optional, Union

import numpy as np
from sklearn.model_selection import (
    cross_val_predict,
    cross_val_score,
    cross_validate,
    learning_curve,
)

logger = logging.getLogger(__name__)


class CrossValidator:
    """Orchestrates cross-validation evaluation for a given estimator.

    Wraps scikit-learn's cross-validation functions into a single
    cohesive interface that runs evaluation, collects results, and
    computes summary statistics.

    Args:
        estimator: A scikit-learn compatible estimator (must implement
            fit and predict).
        cv: A cross-validation splitter object (e.g., StratifiedKFold).
        scoring: Scoring metric(s) - a string, list of strings, or dict
            mapping names to scorer callables.
        n_jobs: Number of parallel jobs (-1 for all CPUs).
        verbose: Verbosity level for cross-validation.

    Examples:
        >>> from sklearn.linear_model import LogisticRegression
        >>> from sklearn.model_selection import StratifiedKFold
        >>> cv = StratifiedKFold(n_splits=5)
        >>> validator = CrossValidator(
        ...     LogisticRegression(), cv=cv, scoring="accuracy"
        ... )
    """

    def __init__(
        self,
        estimator: Any,
        cv: Any,
        scoring: Union[str, list[str], dict[str, Any]],
        n_jobs: int = -1,
        verbose: int = 0,
    ) -> None:
        self.estimator = estimator
        self.cv = cv
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.verbose = verbose

        self._cv_results: Optional[dict] = None
        self._predictions: Optional[np.ndarray] = None
        self._learning_curve_data: Optional[tuple] = None

    def run_cross_validation(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: Optional[np.ndarray] = None,
        return_train_score: bool = True,
        return_estimator: bool = False,
    ) -> dict[str, np.ndarray]:
        """Run cross-validation and return per-fold results.

        Executes ``cross_validate`` with the configured estimator,
        splitter, and scoring metrics.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: Target array of shape (n_samples,).
            groups: Group labels for GroupKFold, or None.
            return_train_score: Whether to include training scores.
            return_estimator: Whether to include fitted estimators.

        Returns:
            Dictionary with keys like 'test_accuracy', 'fit_time', etc.
            Each value is an array of shape (n_splits,).
        """
        logger.info(
            "Running cross-validation with %s on %d samples...",
            type(self.estimator).__name__,
            X.shape[0],
        )

        self._cv_results = cross_validate(
            self.estimator,
            X,
            y,
            groups=groups,
            scoring=self.scoring,
            cv=self.cv,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            return_train_score=return_train_score,
            return_estimator=return_estimator,
        )

        logger.info("Cross-validation completed for %d folds.", self._get_n_folds())
        return self._cv_results

    def analyze_scores(self) -> dict[str, dict[str, float]]:
        """Compute summary statistics for cross-validation scores.

        Calculates mean, standard deviation, min, max, and 95%
        confidence interval for each metric across folds.

        Returns:
            Nested dict mapping metric names to their statistics.
            Example: {'test_accuracy': {'mean': 0.95, 'std': 0.02, ...}}

        Raises:
            RuntimeError: If ``run_cross_validation`` has not been called.
        """
        if self._cv_results is None:
            raise RuntimeError(
                "No cross-validation results available. "
                "Call run_cross_validation() first."
            )

        summary = {}
        for key, values in self._cv_results.items():
            if not isinstance(values, np.ndarray):
                continue
            stats = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "ci_95_lower": float(np.mean(values) - 1.96 * np.std(values)),
                "ci_95_upper": float(np.mean(values) + 1.96 * np.std(values)),
            }
            summary[key] = stats
            if key.startswith("test_"):
                logger.info(
                    "  %s: %.4f (+/- %.4f)",
                    key,
                    stats["mean"],
                    stats["std"] * 2,
                )

        return summary

    def generate_predictions(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: Optional[np.ndarray] = None,
        method: str = "predict",
    ) -> np.ndarray:
        """Generate out-of-fold predictions using cross_val_predict.

        Each sample's prediction is made by a model that was trained
        without that sample, providing unbiased predictions.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: Target array of shape (n_samples,).
            groups: Group labels for GroupKFold, or None.
            method: Prediction method - 'predict', 'predict_proba',
                or 'decision_function'.

        Returns:
            Array of predictions with shape depending on method:
            (n_samples,) for 'predict', (n_samples, n_classes) for
            'predict_proba'.
        """
        logger.info(
            "Generating cross-validated predictions (method=%s)...",
            method,
        )

        self._predictions = cross_val_predict(
            self.estimator,
            X,
            y,
            groups=groups,
            cv=self.cv,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            method=method,
        )

        logger.info(
            "Generated predictions with shape %s.",
            self._predictions.shape,
        )
        return self._predictions

    def compute_learning_curve(
        self,
        X: np.ndarray,
        y: np.ndarray,
        train_sizes: Optional[list[float]] = None,
        scoring: Optional[str] = None,
        groups: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute learning curves for bias-variance diagnosis.

        Evaluates training and validation scores across increasing
        training set sizes to diagnose underfitting/overfitting.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: Target array of shape (n_samples,).
            train_sizes: Relative or absolute sizes of training sets.
                Defaults to [0.1, 0.25, 0.5, 0.75, 1.0].
            scoring: Scoring metric name. If None, uses the primary
                metric from the constructor.
            groups: Group labels for GroupKFold, or None.

        Returns:
            Tuple of (train_sizes_abs, train_scores, test_scores),
            each as numpy arrays.
        """
        if train_sizes is None:
            train_sizes = [0.1, 0.25, 0.5, 0.75, 1.0]

        if scoring is None:
            scoring = self.scoring if isinstance(self.scoring, str) else "accuracy"

        logger.info(
            "Computing learning curve with %d training sizes...",
            len(train_sizes),
        )

        train_sizes_abs, train_scores, test_scores = learning_curve(
            self.estimator,
            X,
            y,
            groups=groups,
            train_sizes=train_sizes,
            cv=self.cv,
            scoring=scoring,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
        )

        self._learning_curve_data = (train_sizes_abs, train_scores, test_scores)

        logger.info(
            "Learning curve computed for sizes: %s",
            train_sizes_abs.tolist(),
        )
        return train_sizes_abs, train_scores, test_scores

    @property
    def cv_results(self) -> Optional[dict]:
        """The raw cross-validation results dictionary."""
        return self._cv_results

    @property
    def predictions(self) -> Optional[np.ndarray]:
        """The most recent cross-validated predictions."""
        return self._predictions

    @property
    def learning_curve_data(self) -> Optional[tuple]:
        """The most recent learning curve data (sizes, train, test)."""
        return self._learning_curve_data

    def _get_n_folds(self) -> int:
        """Return the number of folds from the results."""
        if self._cv_results is None:
            return 0
        for v in self._cv_results.values():
            if isinstance(v, np.ndarray):
                return len(v)
        return 0

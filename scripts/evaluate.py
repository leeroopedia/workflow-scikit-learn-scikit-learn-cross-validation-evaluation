#!/usr/bin/env python3
"""
Run a full cross-validation evaluation workflow.

Loads data, selects a splitting strategy, runs cross-validation with
multiple metrics, analyzes score distributions, generates out-of-fold
predictions, and computes learning curves.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --config config/default.yaml
    python scripts/evaluate.py --estimator random_forest --dataset digits
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.cross_validator import CrossValidator
from src.scoring.metrics import build_scoring
from src.splitting.strategies import create_splitter
from src.visualization.plots import plot_learning_curve, plot_score_distribution

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_dataset(
    name: str = "iris", **synthetic_params
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load a dataset by name.

    Args:
        name: Dataset name - 'iris', 'digits', 'wine',
            'breast_cancer', or 'synthetic'.
        **synthetic_params: Parameters for make_classification
            when name='synthetic'.

    Returns:
        Tuple of (X, y, target_names).
    """
    if name == "synthetic":
        from sklearn.datasets import make_classification

        params = {
            "n_samples": 1000,
            "n_features": 20,
            "n_informative": 10,
            "n_classes": 3,
            "random_state": 42,
        }
        params.update(synthetic_params)
        X, y = make_classification(**params)
        target_names = [f"class_{i}" for i in range(params["n_classes"])]
        return X, y, target_names

    loaders = {
        "iris": "load_iris",
        "digits": "load_digits",
        "wine": "load_wine",
        "breast_cancer": "load_breast_cancer",
    }

    if name not in loaders:
        raise ValueError(
            f"Unknown dataset '{name}'. "
            f"Available: {list(loaders.keys()) + ['synthetic']}"
        )

    import sklearn.datasets

    loader = getattr(sklearn.datasets, loaders[name])
    data = loader()
    return data.data, data.target, list(data.target_names)


def create_estimator(estimator_type: str = "logistic_regression", **params):
    """Create a scikit-learn estimator by name.

    Args:
        estimator_type: One of 'logistic_regression', 'random_forest',
            'svc', 'gradient_boosting'.
        **params: Additional parameters for the estimator constructor.

    Returns:
        An unfitted scikit-learn estimator.
    """
    if estimator_type == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        defaults = {"max_iter": 200, "random_state": 42}
        defaults.update(params)
        return LogisticRegression(**defaults)
    elif estimator_type == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        defaults = {"n_estimators": 100, "random_state": 42}
        defaults.update(params)
        return RandomForestClassifier(**defaults)
    elif estimator_type == "svc":
        from sklearn.svm import SVC

        defaults = {"kernel": "rbf", "random_state": 42}
        defaults.update(params)
        return SVC(**defaults)
    elif estimator_type == "gradient_boosting":
        from sklearn.ensemble import GradientBoostingClassifier

        defaults = {"n_estimators": 100, "random_state": 42}
        defaults.update(params)
        return GradientBoostingClassifier(**defaults)
    else:
        raise ValueError(
            f"Unknown estimator '{estimator_type}'. "
            "Available: logistic_regression, random_forest, svc, gradient_boosting"
        )


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Configuration dictionary.
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset name: iris, digits, wine, breast_cancer, synthetic",
    )
    parser.add_argument(
        "--estimator",
        type=str,
        default=None,
        help="Estimator type: logistic_regression, random_forest, svc, gradient_boosting",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default=None,
        help="CV splitting strategy: kfold, stratified_kfold, group_kfold, etc.",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=None,
        help="Number of cross-validation folds",
    )
    parser.add_argument(
        "--metrics",
        type=str,
        nargs="+",
        default=None,
        help="Scoring metrics (e.g., accuracy f1_weighted)",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Directory to save results and plots",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating plots",
    )
    args = parser.parse_args()

    # Load base configuration
    config_path = args.config
    if config_path is None:
        default_path = Path(__file__).resolve().parent.parent / "config" / "default.yaml"
        if default_path.exists():
            config_path = str(default_path)

    if config_path:
        logger.info("Loading configuration from %s", config_path)
        config = load_config(config_path)
    else:
        config = {}

    # Override config with CLI arguments
    dataset_name = args.dataset or config.get("dataset", {}).get("name", "iris")
    estimator_type = args.estimator or config.get("estimator", {}).get("type", "logistic_regression")
    strategy = args.strategy or config.get("splitting", {}).get("strategy", "stratified_kfold")
    n_splits = args.n_splits or config.get("splitting", {}).get("n_splits", 5)
    metrics = args.metrics or config.get("scoring", {}).get("metrics", ["accuracy"])
    results_dir = args.results_dir or config.get("output", {}).get("results_dir", "results")
    save_plots = not args.no_plots and config.get("output", {}).get("save_plots", True)

    splitting_cfg = config.get("splitting", {})
    shuffle = splitting_cfg.get("shuffle", True)
    random_state = splitting_cfg.get("random_state", 42)
    n_repeats = splitting_cfg.get("n_repeats", 3)

    estimator_params = config.get("estimator", {}).get("params", {})
    lc_cfg = config.get("learning_curve", {})
    lc_train_sizes = lc_cfg.get("train_sizes", [0.1, 0.25, 0.5, 0.75, 1.0])
    lc_scoring = lc_cfg.get("scoring", "accuracy")
    plot_format = config.get("output", {}).get("plot_format", "png")
    plot_dpi = config.get("output", {}).get("plot_dpi", 150)

    # ── Step 1: Load dataset ──
    logger.info("=" * 60)
    logger.info("Cross-Validation Evaluation Workflow")
    logger.info("=" * 60)
    logger.info("Step 1: Loading dataset '%s'...", dataset_name)
    synthetic_params = config.get("dataset", {}).get("synthetic", {})
    X, y, target_names = load_dataset(dataset_name, **synthetic_params)
    logger.info(
        "  Dataset: %s | Samples: %d | Features: %d | Classes: %d",
        dataset_name,
        X.shape[0],
        X.shape[1],
        len(np.unique(y)),
    )

    # ── Step 2: Create estimator ──
    logger.info("Step 2: Creating estimator '%s'...", estimator_type)
    estimator = create_estimator(estimator_type, **estimator_params)
    logger.info("  Estimator: %s", estimator)

    # ── Step 3: Select splitting strategy ──
    logger.info("Step 3: Selecting splitting strategy '%s'...", strategy)
    splitter = create_splitter(
        strategy=strategy,
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state,
        n_repeats=n_repeats,
    )
    logger.info("  Splitter: %s", splitter)

    # ── Step 4: Build scoring metrics ──
    logger.info("Step 4: Building scoring metrics...")
    scoring = build_scoring(metrics)
    logger.info("  Scoring: %s", scoring)

    # ── Step 5: Run cross-validation ──
    logger.info("Step 5: Running cross-validation...")
    validator = CrossValidator(
        estimator=estimator,
        cv=splitter,
        scoring=scoring,
        n_jobs=config.get("cross_validation", {}).get("n_jobs", -1),
        verbose=config.get("cross_validation", {}).get("verbose", 0),
    )

    return_train = config.get("cross_validation", {}).get("return_train_score", True)
    cv_results = validator.run_cross_validation(
        X, y, return_train_score=return_train
    )

    # ── Step 6: Analyze score distribution ──
    logger.info("Step 6: Analyzing score distributions...")
    summary = validator.analyze_scores()
    logger.info("")
    logger.info("─" * 50)
    logger.info("CROSS-VALIDATION RESULTS SUMMARY")
    logger.info("─" * 50)
    for key, stats in summary.items():
        if key.startswith("test_"):
            metric_name = key.replace("test_", "")
            logger.info(
                "  %-25s  mean=%.4f  std=%.4f  [%.4f, %.4f]",
                metric_name,
                stats["mean"],
                stats["std"],
                stats["ci_95_lower"],
                stats["ci_95_upper"],
            )
    for key, stats in summary.items():
        if key == "fit_time":
            logger.info(
                "  %-25s  mean=%.4fs  std=%.4fs",
                "fit_time",
                stats["mean"],
                stats["std"],
            )
    logger.info("─" * 50)

    # ── Step 7: Generate cross-validated predictions ──
    logger.info("Step 7: Generating cross-validated predictions...")
    predictions = validator.generate_predictions(X, y)
    from sklearn.metrics import accuracy_score, classification_report

    pred_accuracy = accuracy_score(y, predictions)
    logger.info("  Out-of-fold accuracy: %.4f", pred_accuracy)
    logger.info("\n  Classification Report (out-of-fold):\n")
    report = classification_report(y, predictions, target_names=target_names)
    for line in report.split("\n"):
        logger.info("    %s", line)

    # ── Step 8: Compute and plot learning curves ──
    logger.info("Step 8: Computing learning curves...")
    train_sizes_abs, train_scores, test_scores = validator.compute_learning_curve(
        X, y, train_sizes=lc_train_sizes, scoring=lc_scoring
    )

    if save_plots:
        results_path = Path(results_dir)
        results_path.mkdir(parents=True, exist_ok=True)

        plot_learning_curve(
            train_sizes_abs,
            train_scores,
            test_scores,
            title=f"Learning Curve - {type(estimator).__name__} on {dataset_name}",
            scoring_name=lc_scoring.replace("_", " ").title(),
            save_path=str(results_path / f"learning_curve.{plot_format}"),
            dpi=plot_dpi,
        )

        plot_score_distribution(
            cv_results,
            title=f"CV Score Distribution - {type(estimator).__name__} on {dataset_name}",
            save_path=str(results_path / f"score_distribution.{plot_format}"),
            dpi=plot_dpi,
        )

        logger.info("Plots saved to %s/", results_dir)

    logger.info("")
    logger.info("=" * 60)
    logger.info("Workflow completed successfully!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

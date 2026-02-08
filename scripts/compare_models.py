#!/usr/bin/env python3
"""
Compare multiple models using cross-validation.

Runs the same cross-validation procedure across several estimators
and presents a side-by-side comparison of their performance.

Usage:
    python scripts/compare_models.py
    python scripts/compare_models.py --dataset digits --n-splits 10
    python scripts/compare_models.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.cross_validator import CrossValidator
from src.scoring.metrics import build_scoring
from src.splitting.strategies import create_splitter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="iris",
        help="Dataset name: iris, digits, wine, breast_cancer",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of cross-validation folds",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="accuracy",
        help="Scoring metric for comparison",
    )
    args = parser.parse_args()

    # Import here to keep startup fast
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC

    # Load dataset
    from scripts.evaluate import load_dataset

    X, y, target_names = load_dataset(args.dataset)
    logger.info(
        "Dataset: %s | Samples: %d | Features: %d | Classes: %d",
        args.dataset,
        X.shape[0],
        X.shape[1],
        len(np.unique(y)),
    )

    # Define models to compare
    models = {
        "LogisticRegression": LogisticRegression(max_iter=200, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVC": SVC(kernel="rbf", random_state=42),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100, random_state=42
        ),
    }

    # Setup CV
    splitter = create_splitter(
        strategy="stratified_kfold",
        n_splits=args.n_splits,
        shuffle=True,
        random_state=42,
    )
    scoring = build_scoring(args.metric)

    # Run comparison
    logger.info("")
    logger.info("=" * 65)
    logger.info("MODEL COMPARISON via %d-Fold Cross-Validation", args.n_splits)
    logger.info("=" * 65)

    results = {}
    for name, estimator in models.items():
        validator = CrossValidator(
            estimator=estimator,
            cv=splitter,
            scoring=scoring,
            n_jobs=-1,
        )
        cv_results = validator.run_cross_validation(X, y, return_train_score=True)
        summary = validator.analyze_scores()

        test_key = f"test_{args.metric}" if f"test_{args.metric}" in summary else "test_score"
        results[name] = summary[test_key]

    # Print comparison table
    logger.info("")
    logger.info("─" * 65)
    logger.info(
        "%-25s  %8s  %8s  %8s  %8s",
        "Model", "Mean", "Std", "Min", "Max",
    )
    logger.info("─" * 65)

    sorted_models = sorted(results.items(), key=lambda x: x[1]["mean"], reverse=True)
    for name, stats in sorted_models:
        logger.info(
            "%-25s  %8.4f  %8.4f  %8.4f  %8.4f",
            name,
            stats["mean"],
            stats["std"],
            stats["min"],
            stats["max"],
        )

    logger.info("─" * 65)
    best_name = sorted_models[0][0]
    logger.info("Best model: %s (%.4f +/- %.4f)", best_name, sorted_models[0][1]["mean"], sorted_models[0][1]["std"])
    logger.info("=" * 65)


if __name__ == "__main__":
    main()

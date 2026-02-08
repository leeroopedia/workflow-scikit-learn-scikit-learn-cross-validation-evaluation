#!/usr/bin/env python3
"""
List available options for the cross-validation workflow.

Displays available splitting strategies, scoring metrics, datasets,
and estimators to help configure the evaluation.

Usage:
    python scripts/list_options.py
    python scripts/list_options.py --metrics
    python scripts/list_options.py --strategies
    python scripts/list_options.py --help
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--metrics", action="store_true", help="List available scoring metrics"
    )
    parser.add_argument(
        "--strategies", action="store_true", help="List available splitting strategies"
    )
    parser.add_argument(
        "--all", action="store_true", help="List everything"
    )
    args = parser.parse_args()

    show_all = args.all or (not args.metrics and not args.strategies)

    if show_all or args.strategies:
        from src.splitting.strategies import list_strategies

        strategies = list_strategies()
        print("\nAvailable Splitting Strategies:")
        print("-" * 40)
        for s in strategies:
            print(f"  - {s}")

    if show_all:
        print("\nAvailable Datasets:")
        print("-" * 40)
        datasets = ["iris", "digits", "wine", "breast_cancer", "synthetic"]
        for d in datasets:
            print(f"  - {d}")

        print("\nAvailable Estimators:")
        print("-" * 40)
        estimators = [
            "logistic_regression",
            "random_forest",
            "svc",
            "gradient_boosting",
        ]
        for e in estimators:
            print(f"  - {e}")

    if show_all or args.metrics:
        from src.scoring.metrics import list_available_metrics

        metrics = list_available_metrics()
        print(f"\nAvailable Scoring Metrics ({len(metrics)} total):")
        print("-" * 40)
        for m in metrics:
            print(f"  - {m}")

    print()


if __name__ == "__main__":
    main()

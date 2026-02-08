"""
Scoring metric definitions for cross-validation.

Builds single or multi-metric scoring configurations compatible
with scikit-learn's cross_validate and cross_val_score functions.
"""

import logging
from typing import Optional, Union

from sklearn.metrics import get_scorer_names, make_scorer

logger = logging.getLogger(__name__)


def build_scoring(
    metrics: Union[str, list[str]],
) -> Union[str, dict[str, str]]:
    """Build a scoring parameter for cross_validate.

    Accepts a single metric string or a list of metric strings and
    returns the appropriate format for scikit-learn's scoring parameter.

    Args:
        metrics: A single scorer name (e.g., 'accuracy') or a list
            of scorer names (e.g., ['accuracy', 'f1_weighted']).
            Use ``list_available_metrics()`` to see all valid names.

    Returns:
        A string for single-metric evaluation, or a list of strings
        for multi-metric evaluation.

    Raises:
        ValueError: If any metric name is not recognized by scikit-learn.

    Examples:
        >>> build_scoring("accuracy")
        'accuracy'
        >>> build_scoring(["accuracy", "f1_weighted"])
        ['accuracy', 'f1_weighted']
    """
    available = set(get_scorer_names())

    if isinstance(metrics, str):
        if metrics not in available:
            raise ValueError(
                f"Unknown metric '{metrics}'. "
                f"Use list_available_metrics() to see valid options."
            )
        logger.info("Using single scoring metric: %s", metrics)
        return metrics

    invalid = [m for m in metrics if m not in available]
    if invalid:
        raise ValueError(
            f"Unknown metric(s): {invalid}. "
            f"Use list_available_metrics() to see valid options."
        )

    logger.info("Using %d scoring metrics: %s", len(metrics), metrics)
    return list(metrics)


def list_available_metrics() -> list[str]:
    """Return all available scorer names in scikit-learn.

    Returns:
        Sorted list of scorer name strings.

    Examples:
        >>> names = list_available_metrics()
        >>> 'accuracy' in names
        True
    """
    return get_scorer_names()

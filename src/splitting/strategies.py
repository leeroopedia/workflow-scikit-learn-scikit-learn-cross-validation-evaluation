"""
Cross-validation splitting strategies.

Provides a factory function to create scikit-learn CV splitter objects
based on configuration, supporting KFold, StratifiedKFold, GroupKFold,
RepeatedStratifiedKFold, and TimeSeriesSplit.
"""

import logging
from typing import Any, Optional, Union

from sklearn.model_selection import (
    GroupKFold,
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    TimeSeriesSplit,
)

logger = logging.getLogger(__name__)

# Registry of supported splitting strategies
_SPLITTER_REGISTRY = {
    "kfold": KFold,
    "stratified_kfold": StratifiedKFold,
    "group_kfold": GroupKFold,
    "repeated_kfold": RepeatedKFold,
    "repeated_stratified_kfold": RepeatedStratifiedKFold,
    "timeseries_split": TimeSeriesSplit,
}


def create_splitter(
    strategy: str = "stratified_kfold",
    n_splits: int = 5,
    shuffle: bool = True,
    random_state: Optional[int] = 42,
    n_repeats: int = 3,
) -> Any:
    """Create a cross-validation splitter from configuration.

    Args:
        strategy: Name of the splitting strategy. One of:
            'kfold', 'stratified_kfold', 'group_kfold',
            'repeated_kfold', 'repeated_stratified_kfold',
            'timeseries_split'.
        n_splits: Number of folds. Must be >= 2.
        shuffle: Whether to shuffle data before splitting.
            Not applicable to GroupKFold or TimeSeriesSplit.
        random_state: Random seed for reproducibility.
            Only used when shuffle=True.
        n_repeats: Number of repetitions for repeated strategies.

    Returns:
        A scikit-learn cross-validation splitter instance.

    Raises:
        ValueError: If the strategy name is not recognized.

    Examples:
        >>> splitter = create_splitter("stratified_kfold", n_splits=5)
        >>> splitter.get_n_splits()
        5
    """
    strategy = strategy.lower()
    if strategy not in _SPLITTER_REGISTRY:
        available = ", ".join(sorted(_SPLITTER_REGISTRY.keys()))
        raise ValueError(
            f"Unknown splitting strategy '{strategy}'. "
            f"Available strategies: {available}"
        )

    cls = _SPLITTER_REGISTRY[strategy]

    if strategy in ("repeated_kfold", "repeated_stratified_kfold"):
        splitter = cls(
            n_splits=n_splits,
            n_repeats=n_repeats,
            random_state=random_state,
        )
    elif strategy == "timeseries_split":
        splitter = cls(n_splits=n_splits)
    elif strategy == "group_kfold":
        splitter = cls(n_splits=n_splits)
    else:
        splitter = cls(
            n_splits=n_splits,
            shuffle=shuffle,
            random_state=random_state if shuffle else None,
        )

    logger.info(
        "Created %s splitter with %d splits",
        strategy,
        n_splits,
    )
    return splitter


def list_strategies() -> list[str]:
    """Return a sorted list of available splitting strategy names.

    Returns:
        List of strategy name strings.
    """
    return sorted(_SPLITTER_REGISTRY.keys())

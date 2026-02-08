"""
Visualization tools for cross-validation results.

Generates learning curve plots and score distribution charts
to help diagnose model bias/variance and evaluate stability.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def plot_learning_curve(
    train_sizes: np.ndarray,
    train_scores: np.ndarray,
    test_scores: np.ndarray,
    title: str = "Learning Curve",
    scoring_name: str = "Score",
    save_path: Optional[str] = None,
    dpi: int = 150,
) -> None:
    """Plot a learning curve showing train/test scores vs training size.

    Displays the mean score with a shaded band for +/- 1 standard
    deviation across folds, helping to diagnose bias-variance tradeoffs.

    Args:
        train_sizes: Array of training set sizes (absolute counts).
        train_scores: Array of shape (n_sizes, n_folds) with training scores.
        test_scores: Array of shape (n_sizes, n_folds) with validation scores.
        title: Plot title.
        scoring_name: Label for the y-axis.
        save_path: If provided, saves the figure to this path.
        dpi: Resolution for saved figures.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning(
            "matplotlib is not installed. Skipping learning curve plot. "
            "Install with: pip install matplotlib"
        )
        return

    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.fill_between(
        train_sizes,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.1,
        color="tab:blue",
    )
    ax.fill_between(
        train_sizes,
        test_mean - test_std,
        test_mean + test_std,
        alpha=0.1,
        color="tab:orange",
    )
    ax.plot(
        train_sizes, train_mean, "o-", color="tab:blue", label="Training score"
    )
    ax.plot(
        train_sizes, test_mean, "o-", color="tab:orange", label="Cross-validation score"
    )

    ax.set_xlabel("Training Set Size")
    ax.set_ylabel(scoring_name)
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        logger.info("Learning curve plot saved to %s", save_path)

    plt.close(fig)


def plot_score_distribution(
    cv_results: dict[str, np.ndarray],
    metric_keys: Optional[list[str]] = None,
    title: str = "Cross-Validation Score Distribution",
    save_path: Optional[str] = None,
    dpi: int = 150,
) -> None:
    """Plot box plots of cross-validation score distributions.

    Creates a box plot for each metric showing the spread of scores
    across folds.

    Args:
        cv_results: Dictionary returned by ``cross_validate``.
        metric_keys: Specific keys to plot (e.g., ['test_accuracy']).
            If None, plots all keys starting with 'test_'.
        title: Plot title.
        save_path: If provided, saves the figure to this path.
        dpi: Resolution for saved figures.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning(
            "matplotlib is not installed. Skipping score distribution plot. "
            "Install with: pip install matplotlib"
        )
        return

    if metric_keys is None:
        metric_keys = [k for k in cv_results if k.startswith("test_")]

    if not metric_keys:
        logger.warning("No test metrics found in cv_results to plot.")
        return

    data = [cv_results[k] for k in metric_keys]
    labels = [k.replace("test_", "") for k in metric_keys]

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 2), 6))

    bp = ax.boxplot(data, labels=labels, patch_artist=True)
    colors = plt.cm.Set2(np.linspace(0, 1, len(labels)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)

    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)

    # Annotate with mean values
    for i, (d, label) in enumerate(zip(data, labels)):
        mean_val = np.mean(d)
        ax.annotate(
            f"{mean_val:.4f}",
            xy=(i + 1, mean_val),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        logger.info("Score distribution plot saved to %s", save_path)

    plt.close(fig)

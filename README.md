# Cross-Validation Evaluation

> Rigorous model evaluation using scikit-learn's cross-validation framework with multiple splitting strategies, scoring metrics, and diagnostic visualizations.

## Overview

### What is this?

A structured workflow for evaluating machine learning models using cross-validation instead of a single train/test split. It partitions your data into multiple folds, trains and evaluates the model on each fold, and aggregates the results to give you a reliable estimate of how well your model generalizes to unseen data.

### Why use this?

A single train/test split can give misleading performance numbers depending on which samples end up in each set. Cross-validation solves this by averaging over multiple splits, producing more stable and trustworthy metrics. This workflow automates the entire process: choosing the right splitting strategy, running multi-metric evaluation, generating out-of-fold predictions for analysis, and plotting learning curves to diagnose bias-variance issues.

### When to use this?

Use this workflow when you need to:

- Get a reliable performance estimate before deploying a model
- Compare multiple candidate models on the same evaluation protocol
- Diagnose whether a model is underfitting or overfitting
- Generate unbiased predictions for every sample in your dataset

**Example use cases:**

- Evaluating a classifier on a small medical dataset where every sample matters
- Comparing logistic regression vs. random forest vs. gradient boosting on your task
- Checking whether your model would benefit from more training data (via learning curves)
- Producing out-of-fold predictions for stacking or calibration

---

## Quick Start

### Prerequisites

- Python 3.10+
- scikit-learn 1.3+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-scikit-learn-scikit-learn-cross-validation-evaluation.git
cd workflow-scikit-learn-scikit-learn-cross-validation-evaluation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full workflow with default settings (Iris dataset, Logistic Regression, 5-fold Stratified CV)
python scripts/evaluate.py

# Use a different dataset and estimator
python scripts/evaluate.py --dataset digits --estimator random_forest

# Compare multiple models side-by-side
python scripts/compare_models.py --dataset wine

# See all available options
python scripts/list_options.py
```

---

## Project Structure

```
workflow-scikit-learn-scikit-learn-cross-validation-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default configuration (dataset, estimator, CV params)
├── src/
│   ├── __init__.py
│   ├── splitting/
│   │   ├── __init__.py
│   │   └── strategies.py         # CV splitter factory (KFold, StratifiedKFold, etc.)
│   ├── scoring/
│   │   ├── __init__.py
│   │   └── metrics.py            # Scoring metric builder and validation
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── cross_validator.py    # Core CV engine (cross_validate, cross_val_predict, learning_curve)
│   └── visualization/
│       ├── __init__.py
│       └── plots.py              # Learning curve and score distribution plots
├── scripts/
│   ├── evaluate.py               # Full evaluation workflow entry point
│   ├── compare_models.py         # Multi-model comparison
│   └── list_options.py           # List available strategies, metrics, datasets
└── tests/
    ├── __init__.py
    └── test_workflow.py           # Unit tests for all modules
```

**Why this structure?** This is an evaluation/benchmarking workflow, so the code is organized by evaluation concern rather than by ML pipeline stage. The `splitting/` module handles how data is partitioned, `scoring/` handles what metrics are computed, `evaluation/` orchestrates the cross-validation runs, and `visualization/` produces diagnostic plots. Each module can be used independently or composed through the `scripts/` entry points.

---

## Configuration

The workflow reads from `config/default.yaml` by default. All settings can be overridden via CLI arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `dataset.name` | Built-in dataset or "synthetic" | `iris` |
| `estimator.type` | Model to evaluate | `logistic_regression` |
| `splitting.strategy` | CV splitting strategy | `stratified_kfold` |
| `splitting.n_splits` | Number of folds | `5` |
| `splitting.shuffle` | Shuffle before splitting | `true` |
| `scoring.metrics` | List of scoring metrics | `[accuracy, f1_weighted, precision_weighted, recall_weighted]` |
| `learning_curve.train_sizes` | Training set size fractions | `[0.1, 0.25, 0.5, 0.75, 1.0]` |
| `output.results_dir` | Where to save plots | `results` |

### Example: Custom Configuration

```yaml
dataset:
  name: synthetic
  synthetic:
    n_samples: 2000
    n_features: 50
    n_informative: 20
    n_classes: 5

estimator:
  type: random_forest
  params:
    n_estimators: 200
    max_depth: 10

splitting:
  strategy: repeated_stratified_kfold
  n_splits: 10
  n_repeats: 5

scoring:
  metrics:
    - accuracy
    - f1_macro
    - roc_auc_ovr
```

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six steps from the scikit-learn cross-validation evaluation pattern:

1. **Select Splitting Strategy** - Choose KFold, StratifiedKFold, GroupKFold, or a repeated variant based on your data characteristics.

2. **Define Scoring Metrics** - Specify one or more metrics (accuracy, F1, ROC AUC, etc.) for evaluation.

3. **Run Cross-Validation** - Execute `cross_validate` to get per-fold scores for all metrics, plus timing information.

4. **Analyze Score Distribution** - Compute mean, std, min, max, and 95% confidence intervals across folds.

5. **Generate Cross-Validated Predictions** - Use `cross_val_predict` to get out-of-fold predictions for every sample, enabling confusion matrices and ROC curves on the full dataset.

6. **Plot Learning Curves** - Visualize how training and validation scores change with training set size to diagnose bias/variance.

### Advanced Options

```bash
# 10-fold CV with specific metrics
python scripts/evaluate.py --n-splits 10 --metrics accuracy f1_weighted roc_auc_ovr

# Use a custom config file
python scripts/evaluate.py --config config/my_experiment.yaml

# Skip plot generation
python scripts/evaluate.py --no-plots

# Save results to a custom directory
python scripts/evaluate.py --results-dir experiments/run_01
```

### Using as a Library

```python
from src.splitting.strategies import create_splitter
from src.scoring.metrics import build_scoring
from src.evaluation.cross_validator import CrossValidator
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)

splitter = create_splitter("stratified_kfold", n_splits=5)
scoring = build_scoring(["accuracy", "f1_weighted"])
estimator = RandomForestClassifier(n_estimators=100, random_state=42)

validator = CrossValidator(estimator, cv=splitter, scoring=scoring)
results = validator.run_cross_validation(X, y)
summary = validator.analyze_scores()

predictions = validator.generate_predictions(X, y)
train_sizes, train_scores, test_scores = validator.compute_learning_curve(X, y)
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project follows standard Python conventions with type hints on all public function signatures.

---

## References

- [scikit-learn Cross-validation Guide](https://scikit-learn.org/stable/modules/cross_validation.html)
- [scikit-learn Metrics and Scoring](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [scikit-learn Source Repository](https://github.com/scikit-learn/scikit-learn)

---

## License

MIT

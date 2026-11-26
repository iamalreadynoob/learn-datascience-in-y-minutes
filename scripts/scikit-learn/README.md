# scikit-learn

## Overview

scikit-learn is the standard machine learning library for Python. It gives
classification, regression, clustering, dimensionality reduction, and
preprocessing with one common interface. Use it for machine learning on
tabular data that fits in memory.

- Install: `pip install scikit-learn`
- Import: `import sklearn`
- Documentation: https://scikit-learn.org/stable/

## Architecture

Each model is an estimator: it learns from data with `fit()`. Predictors also
have `predict()` and `score()`, and transformers also have `transform()`.
The parameters go into `__init__()`, and the learned attributes end with an
underscore, for example `coef_`. `sklearn.pipeline` chains transformers and a
model into one estimator, and `sklearn.compose` sends columns to different
transformers. `sklearn.model_selection` evaluates and tunes any estimator with
cross-validation and the scorers of `sklearn.metrics`.

```
sklearn/
├── base, utils, exceptions       # Base classes, input checks, tags, warnings
├── preprocessing, impute         # Scale, encode, and fill features
├── feature_extraction            # Features from dicts, text, and images
├── feature_selection             # Keep the useful features
├── decomposition, manifold       # Reduce the number of features
├── linear_model, svm, tree       # Supervised models
├── ensemble, neighbors           # Forests, boosting, k-nearest neighbors
├── cluster, mixture              # Unsupervised models
├── pipeline, compose             # Chain and combine estimators
├── model_selection, metrics      # Split, evaluate, and tune
├── inspection, calibration       # Explain models and calibrate probabilities
└── callback                      # Monitor fit (experimental, new in 1.9)
```

## Parts

| Part | What it does | Cheat sheet |
| ---- | ------------ | ----------- |
| `sklearn` | Sets the global configuration. | `sklearn_part.py` |
| `sklearn.base` | Gives the base classes, the mixins, and `clone()`. | `base.py` |
| `sklearn.calibration` | Calibrates the probabilities of classifiers. | `calibration.py` |
| `sklearn.callback` | Runs callbacks during `fit()` (experimental). | `callback.py` |
| `sklearn.cluster` | Groups samples into clusters. | `cluster.py` |
| `sklearn.compose` | Transforms columns and targets. | `compose.py` |
| `sklearn.covariance` | Estimates covariance matrices and finds outliers. | `covariance.py` |
| `sklearn.cross_decomposition` | Does PLS and CCA. | `cross_decomposition.py` |
| `sklearn.datasets` | Loads, makes, and downloads datasets. | `datasets.py` |
| `sklearn.decomposition` | Does PCA, NMF, ICA, and other decompositions. | `decomposition.py` |
| `sklearn.discriminant_analysis` | Does LDA and QDA. | `discriminant_analysis.py` |
| `sklearn.dummy` | Gives baseline models. | `dummy.py` |
| `sklearn.ensemble` | Combines many models (forests, boosting, stacking). | `ensemble.py` |
| `sklearn.exceptions` | Gives the warnings and errors. | `exceptions.py` |
| `sklearn.experimental` | Enables experimental estimators. | `experimental.py` |
| `sklearn.feature_extraction` | Makes features from dicts and hashes. | `feature_extraction.py` |
| `sklearn.feature_extraction.image` | Makes patches and pixel graphs from images. | `feature_extraction_image.py` |
| `sklearn.feature_extraction.text` | Makes count and TF-IDF features from text. | `feature_extraction_text.py` |
| `sklearn.feature_selection` | Selects the most useful features. | `feature_selection.py` |
| `sklearn.frozen` | Freezes a fitted estimator. | `frozen.py` |
| `sklearn.gaussian_process` | Does Gaussian process regression and classification. | `gaussian_process.py` |
| `sklearn.gaussian_process.kernels` | Gives the kernels for Gaussian processes. | `gaussian_process_kernels.py` |
| `sklearn.impute` | Fills missing values. | `impute.py` |
| `sklearn.inspection` | Explains fitted models. | `inspection.py` |
| `sklearn.isotonic` | Fits monotonic functions. | `isotonic.py` |
| `sklearn.kernel_approximation` | Approximates kernel feature maps. | `kernel_approximation.py` |
| `sklearn.kernel_ridge` | Does kernel ridge regression. | `kernel_ridge.py` |
| `sklearn.linear_model` | Gives linear models for regression and classification. | `linear_model.py` |
| `sklearn.manifold` | Finds low-dimensional embeddings. | `manifold.py` |
| `sklearn.metrics` (scoring) | Makes scorers for the scoring parameter. | `metrics_scoring.py` |
| `sklearn.metrics` (classification) | Scores classifiers and draws their curves. | `metrics_classification.py` |
| `sklearn.metrics` (regression) | Scores regressors and draws their errors. | `metrics_regression.py` |
| `sklearn.metrics.cluster` | Scores clusterings. | `metrics_cluster.py` |
| `sklearn.metrics.pairwise` | Computes distances and kernels. | `metrics_pairwise.py` |
| `sklearn.mixture` | Fits Gaussian mixture models. | `mixture.py` |
| `sklearn.model_selection` | Splits data, cross-validates, and tunes models. | `model_selection.py` |
| `sklearn.multiclass` | Gives one-vs-rest and one-vs-one strategies. | `multiclass.py` |
| `sklearn.multioutput` | Fits models with many targets. | `multioutput.py` |
| `sklearn.naive_bayes` | Gives naive Bayes classifiers. | `naive_bayes.py` |
| `sklearn.neighbors` | Gives nearest neighbors models. | `neighbors.py` |
| `sklearn.neural_network` | Gives multi-layer perceptrons and RBMs. | `neural_network.py` |
| `sklearn.pipeline` | Chains steps into one estimator. | `pipeline.py` |
| `sklearn.preprocessing` | Scales, encodes, and transforms features. | `preprocessing.py` |
| `sklearn.random_projection` | Reduces dimensions with random matrices. | `random_projection.py` |
| `sklearn.semi_supervised` | Learns from partly labeled data. | `semi_supervised.py` |
| `sklearn.svm` | Gives support vector machines. | `svm.py` |
| `sklearn.tree` | Gives decision trees. | `tree.py` |
| `sklearn.utils` | Gives helpers for checks, tags, sampling, and tests. | `utils.py` |

## Versions

| Version | Python | Released | Summary | Updates |
| ------- | ------ | -------- | ------- | ------- |
| [1.9.1](versions/1.9.1/) | >=3.11 | 2026-09-10 | First documented version. | [UPDATES.md](versions/1.9.1/UPDATES.md) |

## References

- Official documentation: https://scikit-learn.org/1.9/
- API reference: https://scikit-learn.org/1.9/api/index.html
- User guide or tutorials: https://scikit-learn.org/1.9/user_guide.html
- Release notes: https://scikit-learn.org/1.9/whats_new/v1.9.html
- Source code: https://github.com/scikit-learn/scikit-learn
- PyPI: https://pypi.org/project/scikit-learn/
- Getting started: https://scikit-learn.org/1.9/getting_started.html
- Callbacks user guide: https://scikit-learn.org/1.9/callbacks.html

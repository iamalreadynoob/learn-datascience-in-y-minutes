# imbalanced-learn

## Overview

imbalanced-learn resamples datasets in which one class has many more samples
than the other classes. It adds samples to the small classes, removes samples
from the large classes, or does both. It also gives balanced ensembles and
metrics for imbalanced classification. Use it with scikit-learn when a model
ignores a small class.

- Install: `pip install imbalanced-learn`
- Import: `import imblearn`
- Documentation: https://imbalanced-learn.org/stable/

## Architecture

Each sampler is a scikit-learn estimator with `fit_resample(X, y)`, which
returns a new `X` and a new `y`. The `sampling_strategy` parameter of each
sampler sets the classes to resample and the number of samples. The samplers
inherit from `imblearn.base.BaseSampler` through `BaseUnderSampler`,
`BaseCleaningSampler`, or `BaseOverSampler`. `imblearn.pipeline.Pipeline`
accepts samplers as steps and resamples only during `fit()`, so that
cross-validation and searches resample only the training folds. The ensembles
and the batch generators use samplers inside. `imblearn.metrics` scores the
results.

```
imblearn/
├── under_sampling       # Remove samples (random, prototypes, cleaning)
├── over_sampling        # Add samples (random, SMOTE and its variants, ADASYN)
├── combine              # Over-sample, then clean (SMOTEENN, SMOTETomek)
├── ensemble             # Ensembles that resample the data of each estimator
├── keras, tensorflow    # Balanced mini-batches for neural networks
├── base                 # FunctionSampler and the base classes of the samplers
├── pipeline             # Pipeline that accepts samplers
├── metrics              # Metrics for imbalanced classification
├── metrics.pairwise     # Value difference metric for categorical features
├── model_selection      # InstanceHardnessCV splitter
├── datasets             # make_imbalance and the benchmark datasets
├── utils                # Parameter checks and estimator checks
└── exceptions           # One helper for errors (see utils.py)
```

## Parts

| Part | What it does | Cheat sheet |
| ---- | ------------ | ----------- |
| `imblearn.under_sampling` | Removes samples from the large classes. | `under_sampling.py` |
| `imblearn.over_sampling` | Adds samples to the small classes. | `over_sampling.py` |
| `imblearn.combine` | Over-samples with SMOTE, then cleans the result. | `combine.py` |
| `imblearn.ensemble` | Trains ensembles on balanced subsets of the data. | `ensemble.py` |
| `imblearn.keras` | Makes balanced mini-batches for Keras models. | `keras_part.py` |
| `imblearn.tensorflow` | Makes balanced mini-batches for your own training loop. | `tensorflow_part.py` |
| `imblearn.base` (Miscellaneous) | Gives FunctionSampler and the base classes of the samplers. | `base.py` |
| `imblearn.pipeline` | Chains transformers, samplers, and a model. | `pipeline.py` |
| `imblearn.metrics` | Scores classifiers on imbalanced data. | `metrics.py` |
| `imblearn.metrics.pairwise` | Computes the value difference metric. | `metrics_pairwise.py` |
| `imblearn.model_selection` | Splits data by instance hardness. | `model_selection.py` |
| `imblearn.datasets` | Makes and downloads imbalanced datasets. | `datasets.py` |
| `imblearn.utils` | Checks parameters and tests samplers. | `utils.py` |

## Versions

| Version | Python | Released | Summary | Updates |
| ------- | ------ | -------- | ------- | ------- |
| [0.14.2](versions/0.14.2/) | >=3.10 | 2026-06-07 | First documented version. | [UPDATES.md](versions/0.14.2/UPDATES.md) |

## References

- Official documentation: https://imbalanced-learn.org/0.14/
- API reference: https://imbalanced-learn.org/0.14/references/index.html
- User guide or tutorials: https://imbalanced-learn.org/0.14/user_guide.html
- Release notes: https://imbalanced-learn.org/0.14/whats_new/v0.14.html
- Source code: https://github.com/scikit-learn-contrib/imbalanced-learn
- PyPI: https://pypi.org/project/imbalanced-learn/
- Getting started: https://imbalanced-learn.org/0.14/install.html
- Common pitfalls: https://imbalanced-learn.org/0.14/common_pitfalls.html

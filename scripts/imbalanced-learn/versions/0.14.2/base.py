"""Learn imblearn.base in Y minutes.

Module: imbalanced-learn 0.14.2
Part:   imblearn.base

imblearn.base has FunctionSampler and the base classes of all the samplers.
FunctionSampler makes a sampler from a function. The API reference lists it
in the "Miscellaneous" section. Use the base classes to write your own
sampler.

Install:
    pip install imbalanced-learn==0.14.2
"""

import numpy as np
from imblearn import FunctionSampler
from imblearn.base import BaseSampler, SamplerMixin, is_sampler
from imblearn.over_sampling import RandomOverSampler
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.pipeline import make_pipeline
from imblearn.under_sampling import RandomUnderSampler, TomekLinks
from imblearn.under_sampling.base import BaseCleaningSampler, BaseUnderSampler
from numpy.typing import NDArray
from sklearn.datasets import make_classification
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# A binary dataset with 80% of class 0 and 20% of class 1.
X, y = make_classification(
    n_samples=200,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    n_clusters_per_class=1,
    weights=[0.8, 0.2],
    random_state=0,
)
np.bincount(y)  # => array([159,  41])

####################################################
## 1. FunctionSampler
####################################################


# FunctionSampler calls func(X, y) in fit_resample(). The function returns
# the new X and the new y. You can also import it from imblearn.base.
def first_rows(
    X: NDArray[np.float64],
    y: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    return X[:10], y[:10]


first_ten = FunctionSampler(func=first_rows)
first_ten.fit_resample(X, y)[0].shape  # => (10, 2)

# With func=None (the default), FunctionSampler returns X and y unchanged.
FunctionSampler().fit_resample(X, y)[0].shape  # => (200, 2)


# kw_args gives more keyword arguments to func. This sampler removes the
# outliers that IsolationForest finds.
def drop_outliers(
    X: NDArray[np.float64],
    y: NDArray[np.int64],
    contamination: float = 0.1,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    forest = IsolationForest(contamination=contamination, random_state=0)
    keep = forest.fit_predict(X) == 1
    return X[keep], y[keep]


outlier_sampler = FunctionSampler(func=drop_outliers, kw_args={"contamination": 0.05})
outlier_sampler.fit_resample(X, y)[0].shape  # => (190, 2)

# A FunctionSampler is a step of an imblearn pipeline. The pipeline removes
# the outliers only during fit().
pipe = make_pipeline(FunctionSampler(func=drop_outliers), LogisticRegression())
pipe.fit(X, y).predict(X).shape  # => (200,)


# By default, FunctionSampler checks X and y. y must have classes.
# validate=False skips the checks. Then y can be continuous, and X can be
# any data, for example a list of mixed values.
def every_second_row(
    X: NDArray[np.float64],
    y: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    return X[::2], y[::2]


y_continuous = np.linspace(0, 1, num=200)
# FunctionSampler(func=every_second_row).fit_resample(X, y_continuous)
# Raises ValueError: Unknown label type: continuous. ...
no_checks = FunctionSampler(func=every_second_row, validate=False)
no_checks.fit_resample(X, y_continuous)[1].shape  # => (100,)

# accept_sparse=True (the default) accepts sparse X.
FunctionSampler(accept_sparse=False)  # => FunctionSampler(accept_sparse=False)

####################################################
## 2. is_sampler() and the base classes
####################################################

# is_sampler() tells if an object is a sampler.
is_sampler(RandomUnderSampler())  # => True
is_sampler(first_ten)  # => True
is_sampler(StandardScaler())  # => False

# All the samplers inherit from SamplerMixin and BaseSampler.
# BaseUnderSampler, BaseCleaningSampler, and BaseOverSampler set the type
# of sampling. The type sets the meaning of sampling_strategy.
isinstance(RandomUnderSampler(), BaseSampler)  # => True
isinstance(RandomUnderSampler(), SamplerMixin)  # => True
isinstance(RandomUnderSampler(), BaseUnderSampler)  # => True
isinstance(TomekLinks(), BaseCleaningSampler)  # => True
isinstance(RandomOverSampler(), BaseOverSampler)  # => True
BaseUnderSampler._sampling_type  # => 'under-sampling'
BaseCleaningSampler._sampling_type  # => 'clean-sampling'
BaseOverSampler._sampling_type  # => 'over-sampling'

# A fitted sampler has the feature names of X.
first_ten.n_features_in_  # => 2
first_ten.get_feature_names_out()  # => array(['x0', 'x1'], dtype=object)

####################################################
## 3. Write your own sampler
####################################################


# Inherit from a base class and write _fit_resample(). fit_resample() checks
# X and y, computes sampling_strategy_, then calls _fit_resample().
# sampling_strategy_ maps each class to resample to its number of samples.
# mypy sees imbalanced-learn as Any, because the package has no type hints.
class FirstRowsUnderSampler(BaseUnderSampler):  # type: ignore[misc]
    def __init__(self, *, sampling_strategy: str | float = "auto") -> None:
        super().__init__(sampling_strategy=sampling_strategy)

    def _fit_resample(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.int64],
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        rows_by_class = []
        for label in np.unique(y):
            rows = np.flatnonzero(y == label)
            if label in self.sampling_strategy_:
                rows = rows[: self.sampling_strategy_[label]]
            rows_by_class.append(rows)
        # Set sample_indices_ if the sampler keeps rows of X.
        self.sample_indices_ = np.concatenate(rows_by_class)
        return X[self.sample_indices_], y[self.sample_indices_]


first_rows_sampler = FirstRowsUnderSampler()
np.bincount(first_rows_sampler.fit_resample(X, y)[1])  # => array([41, 41])
is_sampler(first_rows_sampler)  # => True

# The base class gives the parameter checks for sampling_strategy.
binary_ratio = FirstRowsUnderSampler(sampling_strategy=0.5)
np.bincount(binary_ratio.fit_resample(X, y)[1])  # => array([82, 41])

# The new sampler works in a pipeline.
custom_pipe = make_pipeline(FirstRowsUnderSampler(), LogisticRegression())
custom_pipe.fit(X, y).score(X, y)  # => 0.91

####################################################
## 4. References
####################################################

# - API reference: https://imbalanced-learn.org/0.14/references/miscellaneous.html
# - User guide: https://imbalanced-learn.org/0.14/miscellaneous.html
# - FunctionSampler: https://imbalanced-learn.org/0.14/references/generated/imblearn.FunctionSampler.html

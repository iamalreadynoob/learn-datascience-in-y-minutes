"""Learn imblearn.utils in Y minutes.

Module: imbalanced-learn 0.14.2
Part:   imblearn.utils

imblearn.utils has the checks that the samplers use for their parameters and
targets. It also has parametrize_with_checks() to test your own sampler with
pytest. Use these helpers when you write a sampler.

Install:
    pip install imbalanced-learn==0.14.2
    pip install pytest
"""

from collections.abc import Callable

import numpy as np
from imblearn.under_sampling import RandomUnderSampler
from imblearn.utils import (
    Substitution,
    check_neighbors_object,
    check_sampling_strategy,
    check_target_type,
)
from imblearn.utils.estimator_checks import parametrize_with_checks
from sklearn.neighbors import NearestNeighbors

# Three classes with 6, 3, and 1 samples.
y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 2])

####################################################
## 1. check_sampling_strategy
####################################################

# check_sampling_strategy(sampling_strategy, y, sampling_type) changes a
# sampling_strategy into a dict. The samplers store this dict in
# sampling_strategy_. sampling_type is "over-sampling", "under-sampling",
# or "clean-sampling".

# For over-sampling, the values are the numbers of samples to add.
# "auto" is "not majority".
to_add = check_sampling_strategy("auto", y, "over-sampling")
to_add  # => OrderedDict({np.int64(1): np.int64(3), np.int64(2): np.int64(5)})

# For under-sampling, the values are the numbers of samples to keep.
# "auto" is "not minority".
to_keep = check_sampling_strategy("auto", y, "under-sampling")
to_keep  # => OrderedDict({np.int64(0): np.int64(1), np.int64(1): np.int64(1)})

# A dict gives the number of samples after resampling. For over-sampling,
# the result is the difference.
from_dict = check_sampling_strategy({1: 5, 2: 5}, y, "over-sampling")
from_dict  # => OrderedDict({1: np.int64(2), 2: np.int64(4)})

# For cleaning, a list selects the classes to clean.
from_list = check_sampling_strategy([1, 2], y, "clean-sampling")
from_list  # => OrderedDict({1: np.int64(1), 2: np.int64(1)})

# A float is the ratio minority / majority. Use it only for binary targets.
y_binary = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
over_ratio = check_sampling_strategy(0.5, y_binary, "over-sampling")
over_ratio  # => OrderedDict({np.int64(1): 2})
under_ratio = check_sampling_strategy(0.5, y_binary, "under-sampling")
under_ratio  # => OrderedDict({np.int64(0): 4})

# Some strings do not work with some sampling types.
# check_sampling_strategy("minority", y, "under-sampling")
# Raises ValueError: 'sampling_strategy'='minority' cannot be used with
# under-sampler and clean-sampler.

####################################################
## 2. check_target_type and check_neighbors_object
####################################################

# check_target_type() returns y. One-hot targets become class labels.
y_onehot = np.eye(3)[[0, 1, 2, 1]]
check_target_type(y_onehot)  # => array([0, 1, 2, 1])

# indicate_one_vs_all=True also tells if y was one-hot.
check_target_type(y_onehot, indicate_one_vs_all=True)  # => (array([0, 1, 2, 1]), True)

# check_neighbors_object() makes a NearestNeighbors from an int. It clones
# a neighbors object. additional_neighbor adds neighbors to an int.
check_neighbors_object("n_neighbors", 3)  # => NearestNeighbors(n_neighbors=3)
plus_one = check_neighbors_object("n_neighbors", 3, additional_neighbor=1)
plus_one  # => NearestNeighbors(n_neighbors=4)
neighbors = NearestNeighbors(n_neighbors=4)
check_neighbors_object("n_neighbors", neighbors) is neighbors  # => False

# imblearn.exceptions has one function: raise_isinstance_error(). It raises
# a ValueError with a standard message for a parameter of the wrong type.
# from imblearn.exceptions import raise_isinstance_error
# raise_isinstance_error("n_neighbors", [int, NearestNeighbors], "five")
# Raises ValueError: n_neighbors has to be one of [<class 'int'>, <class
# 'sklearn.neighbors._unsupervised.NearestNeighbors'>]. Got <class 'str'> instead.

####################################################
## 3. Substitution
####################################################


# Substitution fills the {name} fields of a docstring. imbalanced-learn uses
# it to share the documentation of common parameters.
# mypy sees imbalanced-learn as Any, because the package has no type hints.
@Substitution(param="sampling_strategy")  # type: ignore[untyped-decorator]
def resample() -> None:
    """Resample the data with {param}."""


resample.__doc__  # => 'Resample the data with sampling_strategy.'

####################################################
## 4. Test a sampler with parametrize_with_checks
####################################################


# parametrize_with_checks() makes a pytest decorator. pytest runs one test
# for each check and each estimator. Put the test in a file with a name
# that starts with "test_", then run pytest on that file.
# mypy sees imbalanced-learn as Any, because the package has no type hints.
@parametrize_with_checks([RandomUnderSampler()])  # type: ignore[untyped-decorator]
def test_sampler(estimator: RandomUnderSampler, check: Callable[..., None]) -> None:
    check(estimator)


# The decorator adds a pytest mark with the estimators and the checks.
mark = test_sampler.pytestmark[0]
mark.name  # => 'parametrize'
mark.args[0]  # => 'estimator, check'
len(list(mark.args[1]))  # => 17

# legacy=True (the default) also runs the legacy checks. Over time, the
# project moves these checks into other groups.
# expected_failed_checks is a callable: estimator -> {check name: reason}.
# pytest marks these checks as "xfail".

####################################################
## 5. References
####################################################

# - API reference: https://imbalanced-learn.org/0.14/references/utils.html
# - Developer utilities: https://imbalanced-learn.org/0.14/developers_utils.html

"""Learn sklearn.exceptions in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.exceptions

sklearn.exceptions has the warning and error classes of scikit-learn. Use
them to catch a specific problem, or to make a warning into an error or
hide it. Most warnings are subclasses of UserWarning.

Install:
    pip install scikit-learn==1.9.1
"""

import warnings

import numpy as np
import sklearn
from scipy import sparse
from sklearn.datasets import load_iris
from sklearn.exceptions import (
    ConvergenceWarning,
    DataConversionWarning,
    DataDimensionalityWarning,
    EfficiencyWarning,
    EstimatorCheckFailedWarning,
    FitFailedWarning,
    InconsistentVersionWarning,
    NotFittedError,
    PositiveSpectrumWarning,
    SkipTestWarning,
    UndefinedMetricWarning,
    UnsetMetadataPassedError,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import precision_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import sort_graph_by_row_values
from sklearn.pipeline import make_pipeline
from sklearn.random_projection import GaussianRandomProjection

X, y = load_iris(return_X_y=True)

####################################################
## 1. Errors
####################################################

# NotFittedError: you call predict() or transform() before fit().
# It is a subclass of ValueError and AttributeError.
try:
    LinearRegression().predict(X)
except NotFittedError as error:
    str(error).split(".")[0]  # => 'This LinearRegression instance is not fitted yet'

# UnsetMetadataPassedError: with metadata routing, you pass metadata that
# no step requested. Call set_fit_request() on the step to fix it.
with sklearn.config_context(enable_metadata_routing=True):
    pipe = make_pipeline(LogisticRegression())
    try:
        pipe.fit(X, y, sample_weight=np.ones(len(y)))
    except UnsetMetadataPassedError as error:
        type(error).__name__  # => 'UnsetMetadataPassedError'

####################################################
## 2. Catch a warning
####################################################

# ConvergenceWarning: the solver stopped before it converged.
# If you see it, increase max_iter or scale the data.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    LogisticRegression(max_iter=2).fit(X, y)
caught[0].category.__name__  # => 'ConvergenceWarning'

# Make a warning into an error with a warnings filter.
with warnings.catch_warnings():
    warnings.simplefilter("error", ConvergenceWarning)
    try:
        LogisticRegression(max_iter=2).fit(X, y)
    except ConvergenceWarning:
        "stopped"  # => 'stopped'

# Hide a warning that you know about.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", ConvergenceWarning)
    LogisticRegression(max_iter=2).fit(X, y)  # => LogisticRegression(max_iter=2)

####################################################
## 3. Other warnings
####################################################

# UndefinedMetricWarning: the metric is not defined, for example precision
# with no positive predictions. zero_division sets the value to use.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    precision_score([0, 1], [0, 0])  # => 0.0
caught[0].category is UndefinedMetricWarning  # => True
precision_score([0, 1], [0, 0], zero_division=0)  # => 0.0

# DataConversionWarning: scikit-learn changed the shape or dtype of the
# data. Here, y is a column vector, not a 1d array.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    LogisticRegression(max_iter=500).fit(X, y.reshape(-1, 1))
caught[0].category is DataConversionWarning  # => True

# DataDimensionalityWarning: n_components is larger than n_features.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    GaussianRandomProjection(n_components=10, random_state=0).fit(X)
caught[0].category is DataDimensionalityWarning  # => True

# EfficiencyWarning: the computation is slower than necessary. Here, the
# rows of the sparse distance graph are not sorted.
graph = sparse.csr_matrix(np.array([[0.0, 3.0, 1.0], [3.0, 0.0, 2.0], [1.0, 2.0, 0.0]]))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    sort_graph_by_row_values(graph, warn_when_not_sorted=True)
caught[0].category is EfficiencyWarning  # => True

# FitFailedWarning: some fits in cross-validation raised an error. Here,
# C=-1 is not valid. error_score=np.nan gives NaN for these fits.
search = GridSearchCV(LogisticRegression(), {"C": [-1.0, 1.0]}, error_score=np.nan)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    search.fit(X, y)
search.cv_results_["mean_test_score"].round(3)  # => array([  nan, 0.973])
any(item.category is FitFailedWarning for item in caught)  # => True

# InconsistentVersionWarning: you load a pickled estimator that an older
# or newer version of scikit-learn saved. Fit it again with this version.
message = InconsistentVersionWarning(
    estimator_name="LogisticRegression",
    current_sklearn_version="1.9.1",
    original_sklearn_version="1.8.0",
)
text = str(message)
text.startswith("Trying to unpickle estimator LogisticRegression")  # => True
message.original_sklearn_version  # => '1.8.0'

# The estimator checks use these warnings (see utils.py):
# EstimatorCheckFailedWarning when check_estimator(on_fail="warn") finds
# a problem, and SkipTestWarning when it skips a check.
issubclass(EstimatorCheckFailedWarning, UserWarning)  # => True
issubclass(SkipTestWarning, UserWarning)  # => True

# PositiveSpectrumWarning: a matrix that must be positive semi-definite
# has negative eigenvalues, for example a kernel matrix in KernelPCA.
issubclass(PositiveSpectrumWarning, UserWarning)  # => True

####################################################
## 4. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.exceptions.html
# - Model persistence: https://scikit-learn.org/1.9/model_persistence.html
# - Metadata routing: https://scikit-learn.org/1.9/metadata_routing.html

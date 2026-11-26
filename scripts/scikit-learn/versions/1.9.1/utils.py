"""Learn sklearn.utils in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.utils

sklearn.utils has helper functions for the input checks, the estimator
tags, sampling, sparse matrices, metadata routing, and estimator tests.
Use them when you write your own estimator, or when you need the same
checks as scikit-learn.

Install:
    pip install scikit-learn==1.9.1
"""

import warnings
from typing import Self

import numpy as np
import sklearn
from numpy.typing import NDArray
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import (
    Bunch,
    ClassifierTags,
    InputTags,
    RegressorTags,
    Tags,
    TargetTags,
    TransformerTags,
    _safe_indexing,
    as_float_array,
    assert_all_finite,
    check_array,
    check_consistent_length,
    check_random_state,
    check_scalar,
    check_X_y,
    deprecated,
    estimator_html_repr,
    gen_batches,
    gen_even_slices,
    get_tags,
    indexable,
    murmurhash3_32,
    resample,
    safe_mask,
    safe_sqr,
    shuffle,
)
from sklearn.utils.arrayfuncs import min_pos
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from sklearn.utils.discovery import all_displays, all_estimators, all_functions
from sklearn.utils.estimator_checks import (
    check_estimator,
    estimator_checks_generator,
    parametrize_with_checks,
)
from sklearn.utils.extmath import (
    density,
    fast_logdet,
    randomized_range_finder,
    randomized_svd,
    safe_sparse_dot,
    weighted_mode,
)
from sklearn.utils.graph import single_source_shortest_path_length
from sklearn.utils.metadata_routing import (
    MetadataRequest,
    MetadataRouter,
    MethodMapping,
    get_routing_for_object,
    process_routing,
)
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import is_multilabel, type_of_target, unique_labels
from sklearn.utils.parallel import Parallel, delayed
from sklearn.utils.random import sample_without_replacement
from sklearn.utils.sparsefuncs import (
    incr_mean_variance_axis,
    inplace_column_scale,
    inplace_csr_column_scale,
    inplace_row_scale,
    inplace_swap_column,
    inplace_swap_row,
    mean_variance_axis,
)
from sklearn.utils.sparsefuncs_fast import (
    inplace_csr_row_normalize_l1,
    inplace_csr_row_normalize_l2,
)
from sklearn.utils.validation import (
    check_is_fitted,
    check_memory,
    check_symmetric,
    column_or_1d,
    has_fit_parameter,
    validate_data,
)

X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
y = np.array([0, 1, 1])

####################################################
## 1. Check the input
####################################################

# check_array() converts the input to a 2D NumPy array and checks it.
check_array([[1, 2], [3, 4]])  # => array([[1, 2],
#                                          [3, 4]])
check_array([[1, 2]], dtype=np.float64)  # => array([[1., 2.]])

# By default, NaN and inf raise an error. ensure_all_finite=False allows
# them. "allow-nan" allows only NaN.
check_array([[np.nan]], ensure_all_finite="allow-nan")  # => array([[nan]])
# check_array([[np.nan]])  # Raises ValueError: Input contains NaN.

# check_X_y() checks X and y together.
X_checked, y_checked = check_X_y(X, [0, 1, 1])
y_checked  # => array([0, 1, 1])

# check_consistent_length() checks that the arrays have the same length.
# check_consistent_length(X, [0, 1])  # Raises ValueError.
check_consistent_length(X, y)

# column_or_1d() changes a column vector to a 1D array.
column_or_1d(np.array([[1], [2]]))  # => array([1, 2])

# as_float_array() gives a float array. assert_all_finite() checks NaN/inf.
as_float_array(np.array([1, 2])).dtype  # => dtype('float64')
assert_all_finite(X)

# check_scalar() checks the type and the range of one parameter.
check_scalar(5, "n_neighbors", int, min_val=1)  # => 5
# check_scalar(0, "n_neighbors", int, min_val=1)  # Raises ValueError.

# check_symmetric() makes a matrix symmetric (with a warning if it is not).
check_symmetric(np.array([[1.0, 2.0], [2.0, 1.0]]))  # => array([[1., 2.],
#                                                                [2., 1.]])

# check_random_state() gives a RandomState from None, an int, or a RandomState.
check_random_state(0).randint(10)  # => 5

# check_memory() gives a joblib.Memory object from a folder or None.
type(check_memory(None)).__name__  # => 'Memory'

# indexable() makes the arrays indexable and checks their length.
len(indexable(X, y))  # => 2

# check_is_fitted() raises NotFittedError if the estimator is not fitted.
check_is_fitted(LinearRegression().fit(X, y))
# check_is_fitted(LinearRegression())  # Raises NotFittedError.

# has_fit_parameter() tells if fit() takes a parameter.
has_fit_parameter(LinearRegression(), "sample_weight")  # => True

# validate_data() is the input check for your own estimator: it checks
# X and y and sets n_features_in_ (see base.py).
model = LinearRegression()
validate_data(model, X).shape  # => (3, 2)
model.n_features_in_  # => 2

####################################################
## 2. Labels and class weights
####################################################

# type_of_target() tells the type of a target.
type_of_target([0, 1, 1])  # => 'binary'
type_of_target([0, 1, 2])  # => 'multiclass'
type_of_target([0.5, 1.5])  # => 'continuous'
type_of_target(np.array([[1, 0], [1, 1]]))  # => 'multilabel-indicator'

# unique_labels() gives the sorted labels of one or more targets.
unique_labels([3, 1], [2, 1])  # => array([1, 2, 3])

# is_multilabel() tells if y is a multilabel indicator matrix.
is_multilabel(np.array([[1, 0], [0, 1]]))  # => True

# compute_class_weight("balanced") gives n_samples / (n_classes * count).
compute_class_weight("balanced", classes=np.array([0, 1]), y=y)  # =>
# array([1.5 , 0.75])

# compute_sample_weight() gives one weight for each sample.
compute_sample_weight("balanced", y)  # => array([1.5 , 0.75, 0.75])
compute_sample_weight({0: 2.0, 1: 1.0}, y)  # => array([2., 1., 1.])

####################################################
## 3. Estimator tags
####################################################

# get_tags() gives the tags of an estimator: what it can do and accept.
tags = get_tags(LogisticRegression())
isinstance(tags, Tags)  # => True
tags.estimator_type  # => 'classifier'
tags.requires_fit  # => True

# The tags have parts: InputTags, TargetTags, ClassifierTags,
# RegressorTags, and TransformerTags.
isinstance(tags.input_tags, InputTags), tags.input_tags.sparse  # => (True, True)
isinstance(tags.target_tags, TargetTags), tags.target_tags.required  # => (True, True)
isinstance(tags.classifier_tags, ClassifierTags)  # => True
isinstance(get_tags(LinearRegression()).regressor_tags, RegressorTags)  # => True
isinstance(get_tags(StandardScaler()).transformer_tags, TransformerTags)  # => True


# Override __sklearn_tags__() to change the tags of your estimator.
class NanClassifier(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    def __sklearn_tags__(self) -> Tags:
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags


get_tags(NanClassifier()).input_tags.allow_nan  # => True

####################################################
## 4. Sample and index the data
####################################################

# shuffle() shuffles many arrays in the same order.
shuffle(np.arange(5), random_state=0)  # => array([2, 0, 1, 3, 4])

# resample() samples with replacement (a bootstrap) by default.
# stratify keeps the class fractions. replace=False samples without it.
resample(np.arange(5), random_state=0)  # => array([4, 0, 3, 3, 3])
resample(np.arange(5), replace=False, n_samples=3, random_state=0)  # =>
# array([2, 0, 1])

# sample_without_replacement() samples integers from range(n_population).
sample_without_replacement(10, 3, random_state=0)  # => array([2, 8, 4])

# _safe_indexing() indexes arrays, lists, sparse matrices, and DataFrames.
_safe_indexing(X, [0, 2])  # => array([[1., 2.],
#                                      [5., 6.]])
_safe_indexing(X, [1], axis=1).ravel()  # => array([2., 4., 6.])

# safe_mask() makes a mask that works for sparse matrices too.
safe_mask(X, np.array([True, False, True]))  # => array([ True, False,  True])

# gen_batches() and gen_even_slices() give slices for batches.
list(gen_batches(7, 3))  # => [slice(0, 3, None), slice(3, 6, None), slice(6, 7, None)]
list(gen_even_slices(7, 2))  # => [slice(0, 4, None), slice(4, 7, None)]

####################################################
## 5. Math
####################################################

# safe_sqr() squares dense and sparse arrays. density() gives the fraction
# of non-zero values.
safe_sqr(np.array([1.0, -2.0]))  # => array([1., 4.])
density(np.array([[0.0, 1.0], [0.0, 2.0]]))  # => 0.5

# safe_sparse_dot() multiplies dense and sparse matrices.
safe_sparse_dot(sparse.csr_array(X), np.ones(2))  # => array([ 3.,  7., 11.])

# fast_logdet() gives log(det(A)). weighted_mode() is a weighted mode.
round(fast_logdet(np.array([[2.0, 0.0], [0.0, 3.0]])), 4)  # => np.float64(1.7918)
weighted_mode([1, 2, 2, 3], [1.0, 1.0, 1.0, 5.0])  # => (array([3.]), array([5.]))

# randomized_svd() is a fast truncated SVD. randomized_range_finder() gives
# an orthonormal basis for the range of A.
U, S, Vt = randomized_svd(X, n_components=1, random_state=0)
S.round(3)  # => array([9.526])
randomized_range_finder(X, size=1, n_iter=2, random_state=0).shape  # => (3, 1)

# min_pos() gives the smallest positive value.
min_pos(np.array([-1.0, 0.0, 3.0, 2.0]))  # => 2.0

# murmurhash3_32() is the hash of FeatureHasher.
murmurhash3_32("cat", seed=0, positive=True)  # => 1751422759

# single_source_shortest_path_length() gives the path lengths in a graph.
graph = sparse.csr_array(np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]))
single_source_shortest_path_length(graph, 0)  # => {0: 0, 1: 1, 2: 2}

####################################################
## 6. Sparse matrices
####################################################

# These functions work on scipy sparse matrices in place (no copy).
matrix = sparse.csr_matrix(np.array([[1.0, 0.0], [3.0, 4.0]]))
means, variances = mean_variance_axis(matrix, axis=0)
means, variances  # => (array([2., 2.]), array([1., 4.]))

# incr_mean_variance_axis() updates the mean and the variance with a batch.
means, variances, counts = incr_mean_variance_axis(
    matrix,
    axis=0,
    last_mean=means,
    last_var=variances,
    last_n=np.array([2, 2]),
)
counts  # => array([4., 4.])

inplace_column_scale(matrix, np.array([1.0, 10.0]))
matrix.toarray()  # => array([[ 1.,  0.],
#                             [ 3., 40.]])
inplace_row_scale(matrix, np.array([2.0, 1.0]))
matrix.toarray()  # => array([[ 2.,  0.],
#                             [ 3., 40.]])
inplace_csr_column_scale(matrix, np.array([0.5, 0.1]))
matrix.toarray()  # => array([[1. , 0. ],
#                             [1.5, 4. ]])
inplace_swap_row(matrix, 0, 1)
inplace_swap_column(matrix, 0, 1)
matrix.toarray()  # => array([[4. , 1.5],
#                             [0. , 1. ]])

# The fast row normalizations need a float CSR matrix.
inplace_csr_row_normalize_l1(matrix)
matrix.toarray().round(3)  # => array([[0.727, 0.273],
#                                      [0.   , 1.   ]])
inplace_csr_row_normalize_l2(matrix)
matrix.toarray().round(3)  # => array([[0.936, 0.351],
#                                      [0.   , 1.   ]])

####################################################
## 7. Metadata routing
####################################################

# Metadata routing sends metadata (for example sample_weight) to the steps
# that request it. Turn it on with set_config(enable_metadata_routing=True).
with sklearn.config_context(enable_metadata_routing=True):
    scaler = StandardScaler().set_fit_request(sample_weight=True)
    logreg = LogisticRegression().set_fit_request(sample_weight=False)
    pipe = make_pipeline(scaler, logreg)
    pipe.fit(X, y, sample_weight=np.array([1.0, 2.0, 1.0]))

    # get_routing_for_object() gives the routing of an estimator.
    routing = get_routing_for_object(pipe)
    type(routing).__name__  # => 'MetadataRouter'
    isinstance(get_routing_for_object(scaler), MetadataRequest)  # => True

    # A meta-estimator builds a MetadataRouter with MethodMapping. Then
    # process_routing() gives the parameters of each child.
    router = MetadataRouter(owner="meta").add(
        estimator=scaler,
        method_mapping=MethodMapping().add(caller="fit", callee="fit"),
    )
    router.consumes("fit", ["sample_weight"])  # => {'sample_weight'}

    class Meta(BaseEstimator):  # type: ignore[misc]
        def __init__(self, estimator: BaseEstimator = None) -> None:
            self.estimator = estimator

        def get_metadata_routing(self) -> MetadataRouter:
            return MetadataRouter(owner=self).add(
                estimator=self.estimator,
                method_mapping=MethodMapping().add(caller="fit", callee="fit"),
            )

        def fit(
            self,
            X: NDArray[np.float64],
            y: NDArray[np.int64],
            **fit_params: NDArray[np.float64],
        ) -> Self:
            routed = process_routing(self, "fit", **fit_params)
            self.fit_params_ = routed.estimator.fit
            self.estimator_ = self.estimator.fit(X, y, **routed.estimator.fit)
            return self

    meta = Meta(scaler).fit(X, y, sample_weight=np.ones(3))
    sorted(meta.fit_params_)  # => ['sample_weight']

####################################################
## 8. Decorators and parallel jobs
####################################################


# available_if() makes a method exist only if a check is True.
def estimator_has_proba(wrapper: "Wrapper") -> bool:
    return hasattr(wrapper.estimator, "predict_proba")


class Wrapper(BaseEstimator):  # type: ignore[misc]
    def __init__(self, estimator: BaseEstimator = None) -> None:
        self.estimator = estimator

    @available_if(estimator_has_proba)  # type: ignore[untyped-decorator]
    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(self.estimator.predict_proba(X), dtype=np.float64)


hasattr(Wrapper(LogisticRegression()), "predict_proba")  # => True
hasattr(Wrapper(LinearRegression()), "predict_proba")  # => False


# deprecated() marks a function or a class as deprecated. A call gives a
# FutureWarning.
@deprecated("Use new_function() instead.")  # type: ignore[untyped-decorator]
def old_function() -> int:
    return 1


with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    old_function()  # => 1
str(caught[0].message)  # =>
# 'Function old_function is deprecated; Use new_function() instead.'

# Parallel and delayed are joblib versions that keep the scikit-learn
# configuration in the workers.
Parallel(n_jobs=2)(delayed(abs)(value) for value in [-1, -2, 3])  # => [1, 2, 3]

# Bunch is a dict that also gives attribute access.
bunch = Bunch(a=1, b=2)
bunch.a, bunch["b"]  # => (1, 2)

# estimator_html_repr() gives the HTML diagram of an estimator (for Jupyter).
estimator_html_repr(pipe).startswith("<style>")  # => True

####################################################
## 9. Discovery and estimator checks
####################################################

# all_estimators() lists the estimators. type_filter selects a type.
len(all_estimators(type_filter="classifier")) > 30  # => True
all_estimators(type_filter="regressor")[0][0]  # => 'ARDRegression'
all_displays()[0][0]  # => 'CalibrationDisplay'
len(all_functions()) > 100  # => True

# check_estimator() runs the common tests on an estimator. Use it to test
# your own estimator. on_fail="warn" gives warnings, not errors.
# on_skip=None hides the warnings for skipped tests.
results = check_estimator(DummyClassifier(), on_skip=None, on_fail="warn")
len(results) > 10  # => True
results[0]["status"]  # => 'passed'

# estimator_checks_generator() gives the checks one at a time.
checks = list(estimator_checks_generator(DummyClassifier(), mark=None))
len(checks) == len(results)  # => True

# parametrize_with_checks() is a pytest decorator that makes one test for
# each check:
# @parametrize_with_checks([DummyClassifier()])
# def test_sklearn_compatible(estimator, check):
#     check(estimator)
callable(parametrize_with_checks)  # => True

####################################################
## 10. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.utils.html
# - Utilities for developers: https://scikit-learn.org/1.9/developers/utilities.html
# - Metadata routing: https://scikit-learn.org/1.9/metadata_routing.html
# - Develop estimators: https://scikit-learn.org/1.9/developers/develop.html

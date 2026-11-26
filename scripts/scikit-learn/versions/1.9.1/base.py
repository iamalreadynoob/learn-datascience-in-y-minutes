"""Learn sklearn.base in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.base

sklearn.base has the base classes and the mixins of all the estimators. Use
them to write your own estimator that works with pipelines, search, and
cross-validation. It also has clone() and functions that tell the estimator
type.

Install:
    pip install scikit-learn==1.9.1
"""

from typing import Self

import numpy as np
from numpy.typing import NDArray
from sklearn.base import (
    BaseEstimator,
    BiclusterMixin,
    ClassifierMixin,
    ClassNamePrefixFeaturesOutMixin,
    ClusterMixin,
    DensityMixin,
    MetaEstimatorMixin,
    OneToOneFeatureMixin,
    OutlierMixin,
    RegressorMixin,
    TransformerMixin,
    clone,
    is_classifier,
    is_clusterer,
    is_outlier_detector,
    is_regressor,
)
from sklearn.cluster import KMeans, SpectralCoclustering
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV
from sklearn.utils.validation import check_is_fitted, validate_data

X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.5], [4.0, 8.0]])
y = np.array([3.0, 6.0, 9.5, 12.0])

####################################################
## 1. Parameters of an estimator
####################################################

# Each estimator subclasses BaseEstimator. get_params() returns the
# parameters of __init__().
model = LogisticRegression(C=0.5)
model.get_params()["C"]  # => 0.5

# set_params() changes parameters and returns the estimator.
model.set_params(C=2.0, max_iter=500)  # => LogisticRegression(C=2.0, max_iter=500)

# Use "<step>__<parameter>" for the parameters of a nested estimator.
search = GridSearchCV(LogisticRegression(), {"C": [1, 10]})
search.set_params(estimator__C=3.0).estimator  # => LogisticRegression(C=3.0)

####################################################
## 2. clone()
####################################################

# clone() makes a new, unfitted estimator with the same parameters.
fitted = LinearRegression().fit(X, y)
copy = clone(fitted)
copy  # => LinearRegression()
hasattr(copy, "coef_")  # => False

# safe=False also copies objects that are not estimators (with deepcopy).
clone([1, 2], safe=False)  # => [1, 2]

####################################################
## 3. Estimator type checks
####################################################

is_classifier(LogisticRegression())  # => True
is_regressor(LinearRegression())  # => True
is_clusterer(KMeans())  # => True
is_outlier_detector(IsolationForest())  # => True

####################################################
## 4. Write a regressor
####################################################


# Put BaseEstimator last. The mixins add default methods, for example score().
# An __init__() only stores the parameters, with the same names.
# mypy sees scikit-learn as Any, because the package has no type hints.
class MeanRegressor(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    def __init__(self, shift: float = 0.0) -> None:
        self.shift = shift

    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64]) -> Self:
        # validate_data() checks X and y and sets n_features_in_.
        X, y = validate_data(self, X, y)
        self.mean_ = float(np.mean(y)) + self.shift
        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return np.full(X.shape[0], self.mean_)


regressor = MeanRegressor(shift=1.0).fit(X, y)
regressor  # => MeanRegressor(shift=1.0)
regressor.n_features_in_  # => 2
regressor.predict(X[:2])  # => array([8.625, 8.625])

# RegressorMixin gives score(), which is the R^2.
regressor.score(X, y)  # => -0.08567603748326635

# The estimator works with the other tools, for example clone().
clone(regressor).get_params()  # => {'shift': 1.0}

####################################################
## 5. Write a classifier
####################################################


# ClassifierMixin gives score(), which is the accuracy.
class MajorityClassifier(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    def fit(self, X: NDArray[np.float64], y: NDArray[np.int64]) -> Self:
        X, y = validate_data(self, X, y)
        self.classes_, counts = np.unique(y, return_counts=True)
        self.majority_ = self.classes_[np.argmax(counts)]
        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        X = validate_data(self, X, reset=False)
        return np.full(X.shape[0], self.majority_)


labels = np.array([0, 1, 1, 1])
MajorityClassifier().fit(X, labels).score(X, labels)  # => 0.75
is_classifier(MajorityClassifier())  # => True

####################################################
## 6. Write a transformer
####################################################


# TransformerMixin gives fit_transform(). OneToOneFeatureMixin gives
# get_feature_names_out() for a transformer that keeps the columns.
# fit() takes y for API consistency, but does not use it.
class CenterTransformer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):  # type: ignore[misc]
    def fit(self, X: NDArray[np.float64], y: None = None) -> Self:  # noqa: ARG002
        X = validate_data(self, X)
        self.mean_ = X.mean(axis=0)
        return self

    def transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        X = validate_data(self, X, reset=False)
        return np.asarray(X - self.mean_, dtype=np.float64)


CenterTransformer().fit_transform(X)  # => array([[-1.5  , -3.125],
#                                                 [-0.5  , -1.125],
#                                                 [ 0.5  ,  1.375],
#                                                 [ 1.5  ,  2.875]])
centerer = CenterTransformer().fit(X)
centerer.get_feature_names_out()  # => array(['x0', 'x1'], dtype=object)


# ClassNamePrefixFeaturesOutMixin names the new columns with the class name.
# Use it when the transformer makes new columns. Set _n_features_out.
# fit() takes y for API consistency, but does not use it.
class SumTransformer(ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator):  # type: ignore[misc]
    def fit(self, X: NDArray[np.float64], y: None = None) -> Self:  # noqa: ARG002
        validate_data(self, X)
        self._n_features_out = 1
        return self

    def transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        X = validate_data(self, X, reset=False)
        return np.asarray(X.sum(axis=1, keepdims=True), dtype=np.float64)


summer = SumTransformer().fit(X)
summer.get_feature_names_out()  # => array(['sumtransformer0'], dtype=object)

####################################################
## 7. Other mixins
####################################################


# The built-in estimators use the other mixins.
# ClusterMixin gives fit_predict(), which returns the cluster labels.
kmeans = KMeans(n_clusters=2, random_state=0)
isinstance(kmeans, ClusterMixin)  # => True
kmeans.fit_predict(X)  # => array([1, 1, 0, 0], dtype=int32)

# OutlierMixin gives fit_predict(). The labels are 1 (inlier) or -1 (outlier).
forest = IsolationForest(random_state=0)
isinstance(forest, OutlierMixin)  # => True
forest.fit_predict(X)  # => array([1, 1, 1, 1])

# DensityMixin is for density estimators. score() gives the log-likelihood.
# GaussianMixture is an example.
density = GaussianMixture(random_state=0).fit(X)
isinstance(density, DensityMixin)  # => True
round(density.score(X), 3)  # => -1.385


# MetaEstimatorMixin is for estimators that hold an "estimator" parameter.
class Wrapper(MetaEstimatorMixin, BaseEstimator):  # type: ignore[misc]
    def __init__(self, estimator: object = None) -> None:
        self.estimator = estimator


Wrapper(estimator=LinearRegression())  # => Wrapper(estimator=LinearRegression())

# BiclusterMixin gives get_indices(), get_shape(), and get_submatrix() to
# the bicluster estimators.
data = np.array([[9.0, 9.0, 1.0], [9.0, 9.0, 1.0], [1.0, 1.0, 9.0]])
cocluster = SpectralCoclustering(n_clusters=2, random_state=0).fit(data)
isinstance(cocluster, BiclusterMixin)  # => True
cocluster.get_shape(0)  # => (2, 2)
cocluster.get_indices(0)  # => (array([0, 1]), array([0, 1]))
cocluster.get_submatrix(0, data)  # => array([[9., 9.],
#                                             [9., 9.]])

####################################################
## 8. Estimator tags
####################################################

# __sklearn_tags__() tells what an estimator can do. Use the function
# sklearn.utils.get_tags() to read the tags (see utils.py).
tags = LogisticRegression().__sklearn_tags__()
tags.estimator_type  # => 'classifier'
tags.input_tags.allow_nan  # => False
tags.classifier_tags.multi_class  # => True

####################################################
## 9. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.base.html
# - Develop estimators: https://scikit-learn.org/1.9/developers/develop.html
# - Glossary: https://scikit-learn.org/1.9/glossary.html

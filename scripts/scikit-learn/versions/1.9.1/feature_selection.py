"""Learn sklearn.feature_selection in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.feature_selection

sklearn.feature_selection keeps the most useful features and removes the
others. Use it to make models faster and simpler, and sometimes better.
Select features with statistical tests, with the weights of a model, or
with a search.

Install:
    pip install scikit-learn==1.9.1
"""

from typing import Self

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator
from sklearn.datasets import load_iris, make_regression
from sklearn.feature_selection import (
    RFE,
    RFECV,
    GenericUnivariateSelect,
    SelectFdr,
    SelectFpr,
    SelectFromModel,
    SelectFwe,
    SelectKBest,
    SelectorMixin,
    SelectPercentile,
    SequentialFeatureSelector,
    VarianceThreshold,
    chi2,
    f_classif,
    f_oneway,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
    r_regression,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier

X, y = load_iris(return_X_y=True)
# Add 2 noise features (columns 4 and 5) to the 4 iris features.
rng = np.random.default_rng(0)
X_noise = np.hstack([X, rng.normal(size=(150, 2))])

####################################################
## 1. Remove features with low variance
####################################################

# VarianceThreshold removes the features with a variance below threshold.
# The default threshold=0.0 removes the constant features.
data = np.array([[0, 2, 0], [0, 1, 4], [0, 1, 1]])
selector = VarianceThreshold()
selector.fit_transform(data)  # => array([[2, 0],
#                                         [1, 4],
#                                         [1, 1]])
selector.variances_.round(2)  # => array([0.  , 0.22, 2.89])

# get_support() gives a mask of the selected features.
selector.get_support()  # => array([False,  True,  True])
selector.get_support(indices=True)  # => array([1, 2])
VarianceThreshold(threshold=0.5).fit(data).get_support()  # =>
# array([False, False,  True])

####################################################
## 2. Univariate selection
####################################################

# SelectKBest keeps the k features with the best scores.
# score_func: f_classif (default), chi2, or mutual_info_classif for
# classification. f_regression or mutual_info_regression for regression.
best = SelectKBest(score_func=f_classif, k=2)
best.fit_transform(X_noise, y).shape  # => (150, 2)
best.get_support(indices=True)  # => array([2, 3])
best.scores_.astype(int)  # => array([ 119,   49, 1180,  960,    1,    0])
best.pvalues_[4:].round(2)  # => array([0.24, 0.76])

# get_feature_names_out() and inverse_transform() work on the selection.
best.get_feature_names_out()  # => array(['x2', 'x3'], dtype=object)
best.inverse_transform(best.transform(X_noise[:1])).round(1)  # =>
# array([[0. , 0. , 1.4, 0.2, 0. , 0. ]])

# SelectPercentile keeps a percentage of the features.
half = SelectPercentile(f_classif, percentile=50).fit(X_noise, y)
half.get_support(indices=True)  # => array([0, 2, 3])

# These selectors control a false positive rate with the p-values:
# SelectFpr (false positive rate), SelectFdr (false discovery rate),
# and SelectFwe (family-wise error).
SelectFpr(f_classif, alpha=0.01).fit(X_noise, y).get_support(indices=True)  # =>
# array([0, 1, 2, 3])
SelectFdr(f_classif, alpha=0.01).fit(X_noise, y).get_support(indices=True)  # =>
# array([0, 1, 2, 3])
SelectFwe(f_classif, alpha=0.01).fit(X_noise, y).get_support(indices=True)  # =>
# array([0, 1, 2, 3])

# GenericUnivariateSelect selects the mode with a parameter.
# mode: "percentile", "k_best", "fpr", "fdr", or "fwe".
generic = GenericUnivariateSelect(f_classif, mode="k_best", param=3)
generic.fit(X_noise, y).get_support(indices=True)  # => array([0, 2, 3])

####################################################
## 3. Score functions
####################################################

# The score functions return the scores and the p-values.
f_values, p_values = f_classif(X_noise, y)
f_values.astype(int)  # => array([ 119,   49, 1180,  960,    1,    0])

# chi2 needs non-negative features, for example counts.
chi_values, p_values = chi2(X, y)
chi_values.round(1)  # => array([ 10.8,   3.7, 116.3,  67. ])

# f_oneway() is the ANOVA F-test for groups of samples. It gives one F for
# each feature. f_classif() uses it.
f_value, p_value = f_oneway(X[y == 0], X[y == 1], X[y == 2])
f_value.round(1)  # => array([ 119.3,   49.2, 1180.2,  960. ])

# For regression: r_regression() gives Pearson's r.
# f_regression() gives the F-statistic of r.
X_reg, y_reg = make_regression(
    n_samples=100,
    n_features=4,
    n_informative=2,
    noise=1.0,
    random_state=0,
)
r_regression(X_reg, y_reg).round(2)  # => array([0.26, 0.09, 0.82, 0.51])
f_regression(X_reg, y_reg)[0].round(1)  # => array([  7.1,   0.8, 199.6,  34.5])

# The mutual information also finds non-linear dependencies.
mutual_info_classif(X_noise, y, random_state=0).round(2)  # =>
# array([0.49, 0.25, 0.99, 0.98, 0.  , 0.  ])
mutual_info_regression(X_reg, y_reg, random_state=0).round(2)  # =>
# array([0.  , 0.  , 0.51, 0.17])

####################################################
## 4. Select with a model
####################################################

# SelectFromModel uses coef_ or feature_importances_ of an estimator.
# threshold: a float, "mean", or "median". The default is "mean", but 1e-5
# for models with an L1 penalty, for example Lasso.
from_model = SelectFromModel(Lasso(alpha=1.0))
from_model.fit(X_reg, y_reg).get_support(indices=True)  # => array([2, 3])
from_model.threshold_  # => 1e-05

# max_features sets the maximum number of features. threshold=-np.inf
# keeps exactly max_features features.
top_two = SelectFromModel(
    DecisionTreeClassifier(random_state=0),
    threshold=-np.inf,
    max_features=2,
)
top_two.fit(X_noise, y).get_support(indices=True)  # => array([2, 3])

# prefit=True uses an estimator that is already fitted.
fitted = LogisticRegression(max_iter=500).fit(X_noise, y)
SelectFromModel(fitted, prefit=True).transform(X_noise).shape  # => (150, 2)

# partial_fit() fits the estimator on batches, if the estimator supports it.
# importance_getter gives the name of the attribute to use, or a callable.

####################################################
## 5. Recursive feature elimination
####################################################

# RFE fits the model, removes the weakest features, and repeats.
# step is the number of features (int) or the fraction (float) to remove.
rfe = RFE(LogisticRegression(max_iter=500), n_features_to_select=2, step=1)
rfe.fit(X_noise, y)  # =>
# RFE(estimator=LogisticRegression(max_iter=500), n_features_to_select=2)
rfe.support_  # => array([False, False,  True,  True, False, False])
rfe.ranking_  # => array([3, 2, 1, 1, 4, 5])

# RFE also gives the methods of the final model.
rfe.predict(X_noise[:3])  # => array([0, 0, 0])
rfe.predict_proba(X_noise[:1]).round(3)  # => array([[0.98, 0.02, 0.  ]])
rfe.predict_log_proba(X_noise[:1]).round(1)  # => array([[ -0. ,  -3.9, -17.3]])
rfe.decision_function(X_noise[:1]).round(1)  # => array([[  7. ,   3.2, -10.2]])
round(rfe.score(X_noise, y), 3)  # => 0.967

# RFECV selects the number of features with cross-validation.
rfecv = RFECV(LogisticRegression(max_iter=500), cv=5, scoring="accuracy")
rfecv.fit(X_noise, y).n_features_  # => np.int64(4)
rfecv.cv_results_["mean_test_score"].round(3)  # =>
# array([0.953, 0.96 , 0.967, 0.973, 0.967, 0.967])

####################################################
## 6. Sequential feature selection
####################################################

# SequentialFeatureSelector adds (forward) or removes (backward) one feature
# at a time. It uses the cross-validated score. It is slow for many features.
sfs = SequentialFeatureSelector(
    LinearRegression(),
    n_features_to_select=2,
    direction="forward",
    cv=3,
)
sfs.fit(X_reg, y_reg).get_support(indices=True)  # => array([2, 3])

# n_features_to_select="auto" with tol stops when the score gain is below tol.
auto = SequentialFeatureSelector(
    LinearRegression(),
    n_features_to_select="auto",
    tol=0.01,
)
auto.fit(X_reg, y_reg).n_features_to_select_  # => np.int64(2)

####################################################
## 7. Write a selector
####################################################


# SelectorMixin gives transform(), get_support(), and inverse_transform().
# Define _get_support_mask(). fit() takes y for API consistency, but does
# not use it.
class FirstColumns(SelectorMixin, BaseEstimator):  # type: ignore[misc]
    def __init__(self, n_columns: int = 2) -> None:
        self.n_columns = n_columns

    def fit(self, X: NDArray[np.float64], y: None = None) -> Self:  # noqa: ARG002
        self.n_features_in_ = X.shape[1]
        return self

    def _get_support_mask(self) -> NDArray[np.bool_]:
        return np.arange(self.n_features_in_) < self.n_columns


FirstColumns(n_columns=3).fit(X).transform(X[:1])  # => array([[5.1, 3.5, 1.4]])

####################################################
## 8. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.feature_selection.html
# - User guide: https://scikit-learn.org/1.9/modules/feature_selection.html

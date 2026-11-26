"""Learn sklearn.impute in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.impute

sklearn.impute fills missing values (NaN) in the data. Most estimators do
not accept NaN, so impute the data before you fit them. Fit the imputer on
the training data only, for example in a pipeline.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np

# IterativeImputer is experimental. Import the enable module first.
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import (
    IterativeImputer,
    KNNImputer,
    MissingIndicator,
    SimpleImputer,
)
from sklearn.linear_model import BayesianRidge

X = np.array(
    [
        [1.0, 2.0, np.nan],
        [3.0, np.nan, 6.0],
        [np.nan, 8.0, 9.0],
        [7.0, 8.0, 12.0],
    ],
)

####################################################
## 1. SimpleImputer
####################################################

# strategy="mean" (the default) uses the mean of each column.
imputer = SimpleImputer(strategy="mean")
imputer.fit_transform(X)  # => array([[ 1.        ,  2.        ,  9.        ],
#                                     [ 3.        ,  6.        ,  6.        ],
#                                     [ 3.66666667,  8.        ,  9.        ],
#                                     [ 7.        ,  8.        , 12.        ]])
imputer.statistics_  # => array([3.66666667, 6.        , 9.        ])

# "median" is robust to outliers. "most_frequent" also works for strings.
SimpleImputer(strategy="median").fit(X).statistics_  # => array([3., 8., 9.])
SimpleImputer(strategy="most_frequent").fit(X).statistics_  # => array([1., 8., 6.])

# "constant" uses fill_value.
SimpleImputer(strategy="constant", fill_value=0.0).fit_transform(X)[0]  # =>
# array([1., 2., 0.])

# strategy can also be a callable that takes a column and returns a value.
SimpleImputer(strategy=np.nanmax).fit(X).statistics_  # => array([ 7.,  8., 12.])

# missing_values sets the marker of the missing values, for example -1.
codes = np.array([[1, -1], [2, 3], [-1, 3]])
frequent = SimpleImputer(missing_values=-1, strategy="most_frequent")
frequent.fit_transform(codes)  # => array([[1, 3],
#                                          [2, 3],
#                                          [1, 3]])

# Strings work with "most_frequent" or "constant".
colors = np.array([["red"], [""], ["red"], ["blue"]], dtype=object)
string_imputer = SimpleImputer(missing_values="", strategy="most_frequent")
string_imputer.fit_transform(colors).ravel()  # =>
# array(['red', 'red', 'red', 'blue'], dtype=object)

# add_indicator=True adds a 0/1 column for each column with missing values.
SimpleImputer(add_indicator=True).fit_transform(X).shape  # => (4, 6)

# By default, a column with only NaN is dropped, with a UserWarning.
# keep_empty_features=True keeps it and fills it with 0.
empty = np.array([[1.0, np.nan], [2.0, np.nan]])

SimpleImputer(keep_empty_features=True).fit_transform(empty)  # => array([[1., 0.],
#                                                                         [2., 0.]])

# inverse_transform() puts NaN back. It needs add_indicator=True.
with_flags = SimpleImputer(add_indicator=True).fit(X)
with_flags.inverse_transform(with_flags.transform(X))[0]  # => array([ 1.,  2., nan])
with_flags.get_feature_names_out()  # =>
# array(['x0', 'x1', 'x2', 'missingindicator_x0', 'missingindicator_x1',
#        'missingindicator_x2'], dtype=object)

####################################################
## 2. KNNImputer
####################################################

# KNNImputer uses the mean of the n_neighbors nearest samples.
# The distance ignores the missing values (metric="nan_euclidean").
knn = KNNImputer(n_neighbors=2)
knn.fit_transform(X)  # => array([[ 1. ,  2. ,  7.5],
#                                 [ 3. ,  5. ,  6. ],
#                                 [ 5. ,  8. ,  9. ],
#                                 [ 7. ,  8. , 12. ]])

# weights="distance" gives more weight to the nearer neighbors.
weighted_knn = KNNImputer(n_neighbors=2, weights="distance")
weighted_knn.fit_transform(X)[0].round(2)  # => array([1.  , 2.  , 6.75])

####################################################
## 3. IterativeImputer
####################################################

# IterativeImputer models each column with missing values from the other
# columns, in a loop of max_iter rounds. The default estimator is BayesianRidge.
iterative = IterativeImputer(max_iter=10, random_state=0)
iterative.fit_transform(X).round(2)  # => array([[ 1. ,  2. ,  9. ],
#                                                [ 3. ,  6. ,  6. ],
#                                                [ 5.8,  8. ,  9. ],
#                                                [ 7. ,  8. , 12. ]])
iterative.n_iter_  # => 2

# initial_strategy is the strategy of the first fill. imputation_order sets
# the order of the columns ("ascending" is the default).
# sample_posterior=True draws from the posterior. Use it for many
# imputations. It needs an estimator with return_std in predict().
posterior = IterativeImputer(
    estimator=BayesianRidge(),
    initial_strategy="median",
    imputation_order="random",
    sample_posterior=True,
    random_state=0,
)
posterior.fit_transform(X).round(2)[0]  # => array([1.  , 2.  , 3.02])

####################################################
## 4. MissingIndicator
####################################################

# MissingIndicator gives a bool mask of the missing values.
# features="missing-only" (the default) keeps only the columns with NaN.
indicator = MissingIndicator()
indicator.fit_transform(X)  # => array([[False, False,  True],
#                                       [False,  True, False],
#                                       [ True, False, False],
#                                       [False, False, False]])
indicator.features_  # => array([0, 1, 2])

# features="all" keeps all the columns.
MissingIndicator(features="all").fit_transform(X[:1])  # =>
# array([[False, False,  True]])

# error_on_new=True (default) raises an error if transform() finds NaN in
# a column that had no NaN in fit(). error_on_new=False ignores these
# columns. Here, fit() saw no NaN, so the output has no columns.
# sparse="auto" gives a sparse output for a sparse input.
MissingIndicator(error_on_new=False).fit(X[3:]).transform(X).shape  # => (4, 0)
indicator.get_feature_names_out()  # =>
# array(['missingindicator_x0', 'missingindicator_x1',
#        'missingindicator_x2'], dtype=object)

####################################################
## 5. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.impute.html
# - User guide: https://scikit-learn.org/1.9/modules/impute.html

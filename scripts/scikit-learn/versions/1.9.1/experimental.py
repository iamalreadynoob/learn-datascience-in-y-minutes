"""Learn sklearn.experimental in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.experimental

sklearn.experimental enables estimators whose API can change with no
deprecation cycle. Import an enable_* module one time, before you import the
estimator from its normal module. The import itself does the work.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.datasets import load_iris

# Import an enable_* module before you import the estimator. Without it, the
# import of the estimator fails with ImportError. ruff sees the enable_*
# imports as unused (F401), because only the import itself does the work.
from sklearn.experimental import (
    enable_halving_search_cv,  # noqa: F401
    enable_iterative_imputer,  # noqa: F401
)
from sklearn.impute import IterativeImputer
from sklearn.model_selection import HalvingGridSearchCV, HalvingRandomSearchCV
from sklearn.tree import DecisionTreeClassifier

####################################################
## 1. Enable IterativeImputer
####################################################

# from sklearn.impute import IterativeImputer needs enable_iterative_imputer.
# IterativeImputer models each feature with missing values from the others.
# See impute.py for more.
X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, np.nan], [4.0, 8.0]])
IterativeImputer(random_state=0).fit_transform(X).round(2)  # => array([[1., 2.],
#                                                                       [2., 4.],
#                                                                       [3., 6.],
#                                                                       [4., 8.]])

####################################################
## 2. Enable successive halving search
####################################################

# HalvingGridSearchCV and HalvingRandomSearchCV need enable_halving_search_cv.
# Successive halving fits all the candidates on a small part of the data,
# then gives more data to the best candidates (see model_selection.py).
X_iris, y_iris = load_iris(return_X_y=True)
search = HalvingGridSearchCV(
    DecisionTreeClassifier(random_state=0),
    {"max_depth": [1, 2, 3, 4]},
    factor=2,
    random_state=0,
)
search.fit(X_iris, y_iris).best_params_  # => {'max_depth': 3}
search.n_iterations_  # => 3

random_search = HalvingRandomSearchCV(
    DecisionTreeClassifier(random_state=0),
    {"max_depth": [1, 2, 3, 4], "min_samples_leaf": [1, 5, 10]},
    random_state=0,
)
random_search.fit(X_iris, y_iris).n_candidates_  # => [5, 2]

####################################################
## 3. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.experimental.html
# - Successive halving: https://scikit-learn.org/1.9/modules/grid_search.html#successive-halving-user-guide
# - Iterative imputer: https://scikit-learn.org/1.9/modules/impute.html#iterative-imputer

"""Learn imblearn.metrics.pairwise in Y minutes.

Module: imbalanced-learn 0.14.2
Part:   imblearn.metrics.pairwise

imblearn.metrics.pairwise has ValueDifferenceMetric (VDM), a distance for
categorical features. Two categories are near if they give about the same
class probabilities. SMOTEN uses this distance to find the neighbors.

Install:
    pip install imbalanced-learn==0.14.2
"""

import numpy as np
from imblearn.metrics.pairwise import ValueDifferenceMetric
from sklearn.preprocessing import OrdinalEncoder

# One categorical feature with 3 colors and 10 samples of each color.
X = np.array(["green"] * 10 + ["red"] * 10 + ["blue"] * 10).reshape(-1, 1)
y = np.array([1] * 8 + [0] * 5 + [1] * 7 + [0] * 9 + [1])

####################################################
## 1. Encode the categories
####################################################

# VDM needs integer codes 0, 1, 2, ... Use OrdinalEncoder first.
encoder = OrdinalEncoder(dtype=np.int32)
X_encoded = encoder.fit_transform(X)
encoder.categories_  # => [array(['blue', 'green', 'red'], dtype='<U5')]

# Strings raise an error.
# ValueDifferenceMetric().fit(X, y)
# Raises ValueError: invalid literal for int() with base 10: np.str_('green')

####################################################
## 2. Fit the metric and compute distances
####################################################

# fit() learns the class probabilities of each category.
vdm = ValueDifferenceMetric().fit(X_encoded, y)
vdm.n_features_in_  # => 1

# n_categories="auto" (the default) counts the categories in X.
# Give a list (one number for each feature) if X does not have all of them.
vdm.n_categories_  # => array([3], dtype=int32)

# proba_per_class_ has one array for each feature. Each row is a category:
# blue, green, red. Each column is a class: 0, 1.
vdm.proba_per_class_  # => [array([[0.9, 0.1],
#                                  [0.2, 0.8],
#                                  [0.3, 0.7]])]

# pairwise(X) gives the distance between each pair of rows of X.
# Green and red give about the same class probabilities. Thus they are near.
samples = encoder.transform(np.array([["green"], ["red"], ["blue"]]))
vdm.pairwise(samples)  # => array([[0.  , 0.04, 1.96],
#                                  [0.04, 0.  , 1.44],
#                                  [1.96, 1.44, 0.  ]])

# pairwise(X, Y) gives the distance between the rows of X and the rows of Y.
vdm.pairwise(samples[:1], samples)  # => array([[0.  , 0.04, 1.96]])

####################################################
## 3. The exponents k and r
####################################################

# For each feature, k (default 1) is the order of the Minkowski distance
# between the class probabilities. r (default 2) is the power of this
# distance. pairwise() adds the results of all the features.
vdm_k2 = ValueDifferenceMetric(k=2, r=1).fit(X_encoded, y)
vdm_k2.pairwise(samples).round(3)  # => array([[0.   , 0.141, 0.99 ],
#                                             [0.141, 0.   , 0.849],
#                                             [0.99 , 0.849, 0.   ]])

# n_categories sets the number of categories of each feature.
vdm_fixed = ValueDifferenceMetric(n_categories=[3]).fit(X_encoded, y)
vdm_fixed.n_categories_  # => array([3])

####################################################
## 4. References
####################################################

# - API reference: https://imbalanced-learn.org/0.14/references/metrics.html
# - ValueDifferenceMetric: https://imbalanced-learn.org/0.14/references/generated/imblearn.metrics.pairwise.ValueDifferenceMetric.html
# - User guide: https://imbalanced-learn.org/0.14/metrics.html

"""Learn sklearn.isotonic in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.isotonic

sklearn.isotonic fits a free-form line that only goes up (or only goes down).
Use it when you know that y increases with x, but you do not know the shape.
It is also a calibration method for classifiers.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.isotonic import IsotonicRegression, check_increasing, isotonic_regression

x = np.arange(8.0)
y = np.array([1.0, 3.0, 2.0, 4.0, 3.5, 6.0, 5.0, 8.0])

####################################################
## 1. IsotonicRegression
####################################################

# fit() takes a 1d x (or a 2d x with one column).
iso = IsotonicRegression()
iso.fit(x, y)  # => IsotonicRegression()

# The fitted values never go down. Neighbor points with a violation get
# their mean.
iso.predict(x)  # => array([1.  , 2.5 , 2.5 , 3.75, 3.75, 5.5 , 5.5 , 8.  ])

# predict() interpolates between the training points.
iso.predict([2.5, 6.5])  # => array([3.125, 6.75 ])

# out_of_bounds="nan" (default) gives NaN outside the training range.
# "clip" uses the nearest end value. "raise" raises an error.
iso.predict([-1.0, 10.0])  # => array([nan, nan])
clipped = IsotonicRegression(out_of_bounds="clip").fit(x, y)
clipped.predict([-1.0, 10.0])  # => array([1., 8.])

# increasing=False fits a line that only goes down. "auto" selects the
# direction from the data.
decreasing = IsotonicRegression(increasing=False).fit(x, -y)
decreasing.predict(x[:3])  # => array([-1. , -2.5, -2.5])
IsotonicRegression(increasing="auto").fit(x, -y).increasing_  # => np.False_

# y_min and y_max clip the fitted values.
bounded = IsotonicRegression(y_min=2.0, y_max=6.0).fit(x, y)
bounded.predict(x)  # => array([2.  , 2.5 , 2.5 , 3.75, 3.75, 5.5 , 5.5 , 6.  ])

# sample_weight gives more weight to some points.
weights = np.array([1.0, 1.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0])
weighted = IsotonicRegression().fit(x, y, sample_weight=weights)
weighted.predict(x[:3]).round(3)  # => array([1.   , 2.091, 2.091])

# X_thresholds_ and y_thresholds_ are the points of the fitted line.
iso.X_thresholds_  # => array([0., 1., 2., 3., 4., 5., 6., 7.])
iso.y_thresholds_  # => array([1.  , 2.5 , 2.5 , 3.75, 3.75, 5.5 , 5.5 , 8.  ])

# transform() is the same as predict(). score() gives R^2.
iso.transform([3.0])  # => array([3.75])
round(iso.score(x, y), 3)  # => 0.968
iso.get_feature_names_out()  # => array(['isotonicregression0'], dtype=object)

####################################################
## 2. Functions
####################################################

# isotonic_regression() fits y in the given order (x is 0, 1, 2, ...).
isotonic_regression(y)  # => array([1.  , 2.5 , 2.5 , 3.75, 3.75, 5.5 , 5.5 , 8.  ])
isotonic_regression(y, y_min=2.0, increasing=True)[:3]  # => array([2. , 2.5, 2.5])

# check_increasing() tests if y increases with x (Spearman correlation).
check_increasing(x, y)  # => np.True_
check_increasing(x, -y)  # => np.False_

####################################################
## 3. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.isotonic.html
# - User guide: https://scikit-learn.org/1.9/modules/isotonic.html

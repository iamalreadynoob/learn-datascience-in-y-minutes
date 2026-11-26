"""Learn sklearn.dummy in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.dummy

sklearn.dummy has baseline models that ignore the features. Use them to get
the score that a real model must beat. If a model is not better than the
dummy model, it did not learn from the features.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.dummy import DummyClassifier, DummyRegressor

X = np.zeros((6, 1))
y_class = np.array([0, 0, 0, 0, 1, 1])
y_reg = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 20.0])

####################################################
## 1. DummyClassifier
####################################################

# strategy="prior" (the default) predicts the most frequent class. Its
# predict_proba() gives the class frequencies.
prior = DummyClassifier().fit(X, y_class)
prior.predict(X[:2])  # => array([0, 0])
prior.predict_proba(X[:1]).round(3)  # => array([[0.667, 0.333]])
prior.predict_log_proba(X[:1]).round(3)  # => array([[-0.405, -1.099]])
round(prior.score(X, y_class), 3)  # => 0.667
prior.class_prior_.round(3)  # => array([0.667, 0.333])

# "most_frequent" also predicts the most frequent class, but predict_proba()
# gives 1 for that class.
frequent = DummyClassifier(strategy="most_frequent").fit(X, y_class)
frequent.predict_proba(X[:1])  # => array([[1., 0.]])

# "stratified" samples from the class frequencies. "uniform" samples
# each class with the same probability. Set random_state.
stratified = DummyClassifier(strategy="stratified", random_state=0)
stratified.fit(X, y_class).predict(X)  # => array([0, 1, 0, 0, 0, 0])
uniform = DummyClassifier(strategy="uniform", random_state=0)
uniform.fit(X, y_class).predict(X)  # => array([0, 1, 1, 0, 1, 1])

# "constant" always predicts the constant label.
constant = DummyClassifier(strategy="constant", constant=1)
constant.fit(X, y_class).predict(X[:3])  # => array([1, 1, 1])

####################################################
## 2. DummyRegressor
####################################################

# strategy="mean" (the default) predicts the mean of y.
mean = DummyRegressor().fit(X, y_reg)
mean.predict(X[:2])  # => array([5.83333333, 5.83333333])
mean.constant_  # => array([[5.83333333]])

# score() is R^2. It is 0 for the mean strategy on the training data.
mean.score(X, y_reg)  # => 0.0

# "median" is robust to outliers.
DummyRegressor(strategy="median").fit(X, y_reg).predict(X[:1])  # => array([3.5])

# "quantile" predicts a quantile of y. Set quantile between 0 and 1.
quantile = DummyRegressor(strategy="quantile", quantile=0.25).fit(X, y_reg)
quantile.predict(X[:1])  # => array([2.25])

# "constant" predicts a value that you give.
fixed = DummyRegressor(strategy="constant", constant=10.0).fit(X, y_reg)
fixed.predict(X[:1])  # => array([10.])

####################################################
## 3. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.dummy.html
# - User guide: https://scikit-learn.org/1.9/modules/model_evaluation.html#dummy-estimators

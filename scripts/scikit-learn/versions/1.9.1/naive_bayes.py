"""Learn sklearn.naive_bayes in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.naive_bayes

sklearn.naive_bayes has fast classifiers that assume that the features are
independent for each class. Use GaussianNB for continuous features,
MultinomialNB or ComplementNB for counts (for example word counts),
BernoulliNB for binary features, and CategoricalNB for categories.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.naive_bayes import (
    BernoulliNB,
    CategoricalNB,
    ComplementNB,
    GaussianNB,
    MultinomialNB,
)

X, y = load_iris(return_X_y=True)
counts = np.array([[3, 0, 1], [2, 0, 0], [0, 4, 2], [0, 3, 3]])
labels = np.array([0, 0, 1, 1])

####################################################
## 1. GaussianNB
####################################################

# GaussianNB models each feature with a normal distribution for each class.
gnb = GaussianNB()
gnb.fit(X, y)  # => GaussianNB()
gnb.predict(X[[0, 50, 100]])  # => array([0, 1, 2])
gnb.predict_proba(X[[70]]).round(3)  # => array([[0.   , 0.154, 0.846]])
gnb.predict_log_proba(X[[70]]).round(1)  # =>
# array([[-2.984e+02, -1.900e+00, -2.000e-01]])
round(gnb.score(X, y), 3)  # => 0.96

# The fitted mean and variance of each feature for each class.
gnb.theta_.shape, gnb.var_.shape  # => ((3, 4), (3, 4))
gnb.class_prior_.round(3)  # => array([0.333, 0.333, 0.333])

# predict_joint_log_proba() gives log P(x, class), not normalized.
gnb.predict_joint_log_proba(X[:1]).round(1)  # => array([[  1.1, -40.1, -56.8]])

# priors sets the class probabilities. var_smoothing adds to the variances.
with_priors = GaussianNB(priors=[0.1, 0.1, 0.8], var_smoothing=1e-6).fit(X, y)
with_priors.class_prior_  # => array([0.1, 0.1, 0.8])

# partial_fit() learns from batches. Give all the classes in the first call.
online = GaussianNB()
online.partial_fit(X[::2], y[::2], classes=[0, 1, 2]).partial_fit(X[1::2], y[1::2])
round(online.score(X, y), 3)  # => 0.96

####################################################
## 2. Naive Bayes for counts
####################################################

# MultinomialNB is for counts, for example word counts.
# alpha is the smoothing. alpha=1 is Laplace smoothing.
mnb = MultinomialNB(alpha=1.0)
mnb.fit(counts, labels).predict([[1, 0, 0], [0, 2, 1]])  # => array([0, 1])
np.exp(mnb.feature_log_prob_).round(3)  # => array([[0.667, 0.111, 0.222],
#                                                   [0.067, 0.533, 0.4  ]])

# fit_prior=False uses uniform class probabilities. class_prior sets them.
uniform = MultinomialNB(fit_prior=False).fit(counts, labels)
uniform.class_log_prior_.round(3)  # => array([-0.693, -0.693])

# ComplementNB is often better for imbalanced text classes.
# norm=True normalizes the weights.
ComplementNB(norm=True).fit(counts, labels).predict([[1, 1, 0]])  # => array([0])

# A smaller alpha gives less smoothing. With force_alpha=False (not the
# default), an alpha below 1e-10 becomes 1e-10.
small_alpha = MultinomialNB(alpha=0.01).fit(counts, labels)
np.exp(small_alpha.feature_log_prob_).round(3)  # => array([[0.831, 0.002, 0.167],
#                                                           [0.001, 0.583, 0.416]])

####################################################
## 3. Naive Bayes for binary features and categories
####################################################

# BernoulliNB is for binary features. binarize sets the threshold that
# changes the values to 0 or 1 (None if the data is already binary).
bnb = BernoulliNB(binarize=0.5)
bnb.fit(counts, labels).predict([[1, 0, 0]])  # => array([0])
bnb.predict_proba([[1, 0, 0]]).round(3)  # => array([[0.947, 0.053]])

# CategoricalNB is for categories coded as 0, 1, 2, ...
# min_categories sets the number of categories of each feature.
categories = np.array([[0, 1], [0, 2], [1, 0], [2, 0]])
cnb = CategoricalNB(min_categories=3).fit(categories, labels)
cnb.predict([[0, 2], [2, 0]])  # => array([0, 1])
len(cnb.category_count_)  # => 2

####################################################
## 4. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.naive_bayes.html
# - User guide: https://scikit-learn.org/1.9/modules/naive_bayes.html

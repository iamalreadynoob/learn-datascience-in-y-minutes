"""Learn sklearn.semi_supervised in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.semi_supervised

sklearn.semi_supervised learns from data where only some samples have a
label. Mark the unlabeled samples with the label -1. Label propagation
spreads the labels through a similarity graph. Self-training adds the most
confident predictions as new labels.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import (
    LabelPropagation,
    LabelSpreading,
    SelfTrainingClassifier,
)

X, y = load_iris(return_X_y=True)
rng = np.random.default_rng(0)

# Keep only about 10% of the labels. -1 marks an unlabeled sample.
y_partial = y.copy()
y_partial[rng.random(len(y)) > 0.1] = -1
int((y_partial != -1).sum())  # => 16

####################################################
## 1. Label propagation
####################################################

# LabelPropagation spreads the labels over a graph of the samples.
# kernel: "rbf" (default, with gamma) or "knn" (with n_neighbors).
propagation = LabelPropagation(kernel="knn", n_neighbors=7, max_iter=1000)
propagation.fit(X, y_partial)  # => LabelPropagation(kernel='knn')

# transduction_ gives the label of each training sample.
round(float((propagation.transduction_ == y).mean()), 3)  # => 0.867
propagation.predict(X[[0, 50, 100]])  # => array([0, 2, 2])
propagation.predict_proba(X[[70]]).round(3)  # => array([[0.   , 0.295, 0.705]])
round(propagation.score(X, y), 3)  # => 0.867
propagation.label_distributions_.shape  # => (150, 3)

# LabelSpreading is more robust to noise. alpha is the fraction of the
# information that comes from the neighbors (0 keeps the given labels).
spreading = LabelSpreading(kernel="rbf", gamma=20, alpha=0.2, max_iter=30)
spreading.fit(X, y_partial)  # => LabelSpreading()
round(spreading.score(X, y), 3)  # => 0.86
spreading.n_iter_ <= 30  # => True

####################################################
## 2. Self-training
####################################################

# SelfTrainingClassifier fits the estimator, then adds the predictions with
# a probability above threshold as new labels, and fits again.
# The estimator needs predict_proba().
self_training = SelfTrainingClassifier(LogisticRegression(max_iter=500), threshold=0.75)
self_training.fit(X, y_partial)  # =>
# SelfTrainingClassifier(estimator=LogisticRegression(max_iter=500))
self_training.n_iter_  # => 7
self_training.termination_condition_  # => 'no_change'

# labeled_iter_ gives the round in which each sample got its label.
# 0 means a given label. -1 means no label.
np.bincount(self_training.labeled_iter_ + 1)  # =>
# array([10, 16, 87, 20,  7,  4,  4,  2])

# It has the methods of the estimator.
self_training.predict(X[[0, 50, 100]])  # => array([0, 2, 2])
self_training.predict_proba(X[[70]]).round(3)  # => array([[0.001, 0.014, 0.985]])
self_training.predict_log_proba(X[[0]]).round(1)  # => array([[-0. , -4.9, -6.8]])
self_training.decision_function(X[[0]]).round(2)  # => array([[ 3.92, -1.01, -2.91]])
round(self_training.score(X, y), 3)  # => 0.687

# criterion="k_best" adds the k_best most confident samples in each round.
# max_iter limits the number of rounds (None means no limit).
k_best = SelfTrainingClassifier(
    LogisticRegression(max_iter=500),
    criterion="k_best",
    k_best=20,
    max_iter=3,
)
k_best.fit(X, y_partial).n_iter_  # => 3

####################################################
## 3. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.semi_supervised.html
# - User guide: https://scikit-learn.org/1.9/modules/semi_supervised.html

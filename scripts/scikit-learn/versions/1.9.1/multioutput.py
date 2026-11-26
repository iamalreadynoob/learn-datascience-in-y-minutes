"""Learn sklearn.multioutput in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.multioutput

sklearn.multioutput fits models with more than one target. The
MultiOutput estimators fit one model for each target. The chain models use
the predictions of the earlier targets as features for the next targets.
Use chains when the targets depend on each other.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.datasets import make_multilabel_classification, make_regression
from sklearn.linear_model import LogisticRegression, Ridge, SGDRegressor
from sklearn.multioutput import (
    ClassifierChain,
    MultiOutputClassifier,
    MultiOutputRegressor,
    RegressorChain,
)
from sklearn.svm import LinearSVR

X, Y = make_regression(n_samples=50, n_features=4, n_targets=3, random_state=0)
X_clf, Y_clf = make_multilabel_classification(
    n_samples=100,
    n_features=6,
    n_classes=3,
    random_state=0,
)

####################################################
## 1. One model for each target
####################################################

# MultiOutputRegressor fits one regressor for each column of Y.
# Use it for regressors with only one target, for example LinearSVR.
regressor = MultiOutputRegressor(LinearSVR(max_iter=10000, random_state=0))
regressor.fit(X, Y)  # =>
# MultiOutputRegressor(estimator=LinearSVR(max_iter=10000, random_state=0))
len(regressor.estimators_)  # => 3
regressor.predict(X[:1]).shape  # => (1, 3)
round(regressor.score(X, Y), 3)  # => 0.673

# partial_fit() learns from batches, if the base model has it.
online = MultiOutputRegressor(SGDRegressor(random_state=0))
online.partial_fit(X[:25], Y[:25])
online.partial_fit(X[25:], Y[25:])
online.predict(X[:1]).shape  # => (1, 3)

# MultiOutputClassifier fits one classifier for each label.
classifier = MultiOutputClassifier(LogisticRegression(max_iter=500))
classifier.fit(X_clf, Y_clf).predict(X_clf[:2])  # => array([[1, 1, 0],
#                                                            [1, 1, 0]])

# predict_proba() gives a list with one array for each label.
len(classifier.predict_proba(X_clf[:2]))  # => 3
classifier.predict_proba(X_clf[:2])[0].round(2)  # => array([[0.34, 0.66],
#                                                            [0.17, 0.83]])

# score() is the subset accuracy: all the labels of a sample must be right.
round(classifier.score(X_clf, Y_clf), 3)  # => np.float64(0.49)

####################################################
## 2. Chains
####################################################

# ClassifierChain adds the earlier labels as features for the next label.
# order sets the order of the labels. order="random" uses random_state.
chain = ClassifierChain(LogisticRegression(max_iter=500), order=[2, 0, 1])
chain.fit(X_clf, Y_clf).predict(X_clf[:2])  # => array([[0., 1., 0.],
#                                                       [1., 1., 0.]])
chain.predict_proba(X_clf[:1]).round(2)  # => array([[0.47, 0.53, 0.44]])
chain.predict_log_proba(X_clf[:1]).round(2)  # => array([[-0.74, -0.64, -0.82]])
chain.decision_function(X_clf[:1]).round(2)  # => array([[-0.1 ,  0.11, -0.23]])
round(chain.score(X_clf, Y_clf), 3)  # => 0.56

# cv uses cross-validated predictions of the earlier labels during fit().
# chain_method selects the method that gives these features:
# "predict" (default), "predict_proba", "predict_log_proba", or
# "decision_function".
proba_chain = ClassifierChain(
    LogisticRegression(max_iter=500),
    cv=3,
    chain_method="predict_proba",
    random_state=0,
)
proba_chain.fit(X_clf, Y_clf).estimators_[1].n_features_in_  # => 7

# RegressorChain does the same for regression.
reg_chain = RegressorChain(Ridge(), order="random", random_state=0)
reg_chain.fit(X, Y).order_  # => array([2, 1, 0])
np.round(reg_chain.score(X, Y), 3)  # => np.float64(1.0)

####################################################
## 3. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.multioutput.html
# - User guide: https://scikit-learn.org/1.9/modules/multiclass.html

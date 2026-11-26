"""Learn sklearn.multiclass in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.multiclass

sklearn.multiclass changes a multiclass problem into many binary problems.
Most scikit-learn classifiers already support many classes. Use these
meta-estimators to select the strategy, or to use a binary-only classifier
for many classes.

Install:
    pip install scikit-learn==1.9.1
"""

from sklearn.datasets import load_iris
from sklearn.linear_model import SGDClassifier
from sklearn.multiclass import (
    OneVsOneClassifier,
    OneVsRestClassifier,
    OutputCodeClassifier,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

X, y = load_iris(return_X_y=True)
X = StandardScaler().fit_transform(X)

####################################################
## 1. One-vs-rest
####################################################

# OneVsRestClassifier fits one classifier for each class (that class
# against all the others). n_classes classifiers.
ovr = OneVsRestClassifier(LinearSVC(random_state=0))
ovr.fit(X, y)  # => OneVsRestClassifier(estimator=LinearSVC(random_state=0))
len(ovr.estimators_)  # => 3
ovr.classes_  # => array([0, 1, 2])
ovr.predict(X[[0, 50, 100]])  # => array([0, 1, 2])
ovr.decision_function(X[:1]).round(2)  # => array([[ 1.67, -0.86, -6.63]])
round(ovr.score(X, y), 3)  # => 0.947

# predict_proba() is there if the base classifier has it.
ovr_proba = OneVsRestClassifier(SGDClassifier(loss="log_loss", random_state=0))
ovr_proba.fit(X, y).predict_proba(X[:1]).round(3)  # => array([[1., 0., 0.]])

# A 2D y (a label indicator matrix) gives multilabel classification.
Y = [[1, 0], [0, 1], [1, 1]] * 50
multilabel = OneVsRestClassifier(LinearSVC(random_state=0)).fit(X, Y)
multilabel.predict(X[:2])  # => array([[1, 1],
#                                      [1, 1]])

# partial_fit() learns from batches. Give all the classes in the first call.
online = OneVsRestClassifier(SGDClassifier(random_state=0))
online.partial_fit(X[:75], y[:75], classes=[0, 1, 2]).partial_fit(X[75:], y[75:])
online.predict(X[[0, 50, 100]])  # => array([0, 1, 2])

####################################################
## 2. One-vs-one
####################################################

# OneVsOneClassifier fits one classifier for each pair of classes.
# n_classes * (n_classes - 1) / 2 classifiers. Each one uses less data.
ovo = OneVsOneClassifier(LinearSVC(random_state=0))
ovo.fit(X, y)  # => OneVsOneClassifier(estimator=LinearSVC(random_state=0))
len(ovo.estimators_)  # => 3
ovo.predict(X[[0, 50, 100]])  # => array([0, 1, 2])
ovo.decision_function(X[:1]).round(2)  # => array([[ 2.25,  1.28, -0.3 ]])
round(ovo.score(X, y), 3)  # => 0.98

# partial_fit() also works. n_jobs fits the classifiers in parallel.
ovo_online = OneVsOneClassifier(SGDClassifier(random_state=0), n_jobs=1)
ovo_online.partial_fit(X, y, classes=[0, 1, 2]).predict(X[:1])  # => array([0])

####################################################
## 3. Error-correcting output codes
####################################################

# OutputCodeClassifier gives each class a binary code. It fits one
# classifier for each bit. code_size is the number of bits per class.
ecoc = OutputCodeClassifier(LinearSVC(random_state=0), code_size=2, random_state=0)
ecoc.fit(X, y)  # =>
# OutputCodeClassifier(code_size=2, estimator=LinearSVC(random_state=0),
#                      random_state=0)
ecoc.code_book_.shape  # => (3, 6)
ecoc.predict(X[[0, 50, 100]])  # => array([0, 1, 2])
round(ecoc.score(X, y), 3)  # => 0.94

####################################################
## 4. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.multiclass.html
# - User guide: https://scikit-learn.org/1.9/modules/multiclass.html

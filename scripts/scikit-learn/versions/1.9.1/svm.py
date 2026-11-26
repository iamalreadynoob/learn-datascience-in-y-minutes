"""Learn sklearn.svm in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.svm

sklearn.svm has support vector machines for classification, regression,
and outlier detection. SVC and SVR use kernels and work well for small and
medium data. LinearSVC and LinearSVR are much faster for large data. Scale
the features before you use an SVM.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_diabetes, load_iris
from sklearn.metrics.pairwise import linear_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import (
    SVC,
    SVR,
    LinearSVC,
    LinearSVR,
    NuSVC,
    NuSVR,
    OneClassSVM,
    l1_min_c,
)

X, y = load_iris(return_X_y=True)
X = StandardScaler().fit_transform(X)

####################################################
## 1. SVC
####################################################

# kernel: "rbf" (default), "linear", "poly", "sigmoid", or "precomputed".
# C is the inverse of the regularization. gamma is the width of "rbf".
svc = SVC(kernel="rbf", C=1.0, gamma="scale")
svc.fit(X, y)  # => SVC()
svc.predict(X[[0, 50, 100]])  # => array([0, 1, 2])
round(svc.score(X, y), 3)  # => 0.973

# The support vectors define the decision boundary.
svc.n_support_  # => array([ 8, 22, 21], dtype=int32)
svc.support_vectors_.shape  # => (51, 4)
svc.support_[:5]  # => array([ 8, 13, 15, 20, 22], dtype=int32)

# decision_function_shape="ovr" (default) gives one score for each class.
# "ovo" gives one score for each pair of classes.
svc.decision_function(X[:1]).round(2)  # => array([[ 2.23,  0.88, -0.21]])
ovo = SVC(decision_function_shape="ovo").fit(X, y)
ovo.decision_function(X[:1]).round(2)  # => array([[1.19, 1.09, 0.66]])

# kernel="poly" uses degree and coef0. class_weight="balanced" gives more
# weight to rare classes. break_ties=True uses the decision values for ties.
poly = SVC(kernel="poly", degree=3, coef0=1.0, class_weight="balanced", break_ties=True)
round(poly.fit(X, y).score(X, y), 3)  # => 0.973

# kernel="linear" gives coef_. A kernel can also be a callable that gives
# the kernel matrix, for example a kernel from sklearn.metrics.pairwise.
linear = SVC(kernel="linear").fit(X, y)
linear.coef_.shape  # => (3, 4)
round(SVC(kernel=linear_kernel).fit(X, y).score(X, y), 3)  # => 0.967

# Deprecated in 1.9: probability=True (and probA_, probB_). It is not
# thread-safe. For probabilities, use CalibratedClassifierCV with
# ensemble=False.
calibrated = CalibratedClassifierCV(SVC(), ensemble=False).fit(X, y)
calibrated.predict_proba(X[[70]]).round(3)  # => array([[0.008, 0.85 , 0.143]])

####################################################
## 2. NuSVC and LinearSVC
####################################################

# NuSVC uses nu in place of C. nu is an upper bound on the fraction of
# training errors and a lower bound on the fraction of support vectors.
nu_svc = NuSVC(nu=0.1).fit(X, y)
round(nu_svc.score(X, y), 3)  # => 0.987
nu_svc.n_support_.sum()  # => np.int64(38)

# LinearSVC is fast for large data. It has no kernel.
# penalty="l1" gives sparse coefficients. dual="auto" selects the solver.
linear_svc = LinearSVC(C=1.0, random_state=0).fit(X, y)
linear_svc.coef_.shape  # => (3, 4)
round(linear_svc.score(X, y), 3)  # => 0.947
sparse_svc = LinearSVC(penalty="l1", C=0.1, random_state=0).fit(X, y)
int((sparse_svc.coef_ == 0).sum())  # => 6

# multi_class="crammer_singer" fits one joint model.
crammer = LinearSVC(multi_class="crammer_singer", max_iter=10000, random_state=0)
crammer.fit(X, y).coef_.shape  # => (3, 4)

# l1_min_c() gives the smallest C that gives a model that is not empty.
round(float(l1_min_c(X, y == 0, loss="squared_hinge")), 4)  # => 0.0038

####################################################
## 3. Regression
####################################################

X_reg, y_reg = load_diabetes(return_X_y=True)
X_reg = StandardScaler().fit_transform(X_reg)

# SVR ignores the errors smaller than epsilon.
svr = SVR(kernel="rbf", C=100.0, epsilon=10.0).fit(X_reg, y_reg)
round(svr.score(X_reg, y_reg), 3)  # => 0.666
svr.predict(X_reg[:2]).round(1)  # => array([229.3,  76.1])

# NuSVR uses nu to control the number of support vectors.
nu_svr = NuSVR(nu=0.5, C=100.0).fit(X_reg, y_reg)
round(nu_svr.score(X_reg, y_reg), 3)  # => 0.657

# LinearSVR is fast. loss="epsilon_insensitive" (default) or
# "squared_epsilon_insensitive".
linear_svr = LinearSVR(C=1.0, epsilon=0.0, max_iter=10000, random_state=0)
round(linear_svr.fit(X_reg, y_reg).score(X_reg, y_reg), 3)  # => 0.398

####################################################
## 4. OneClassSVM
####################################################

# OneClassSVM learns the region of the normal data. nu is about the
# fraction of outliers. predict() gives 1 (inlier) or -1 (outlier).
rng = np.random.default_rng(0)
normal = rng.normal(size=(100, 2))
detector = OneClassSVM(nu=0.05, gamma=0.1).fit(normal)
detector.predict([[0.0, 0.0], [4.0, 4.0]])  # => array([ 1, -1])
detector.decision_function([[0.0, 0.0], [4.0, 4.0]]).round(3)  # =>
# array([ 0.53 , -1.707])
detector.score_samples([[0.0, 0.0]]).round(3)  # => array([2.734])
(detector.fit_predict(normal) == -1).mean()  # => np.float64(0.06)

####################################################
## 5. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.svm.html
# - User guide: https://scikit-learn.org/1.9/modules/svm.html

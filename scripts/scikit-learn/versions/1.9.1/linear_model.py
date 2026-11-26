"""Learn sklearn.linear_model in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.linear_model

sklearn.linear_model has models that use a linear combination of the
features. Use LinearRegression, Ridge, and Lasso for regression, and
LogisticRegression for classification. Other models are robust to outliers,
use the SGD solver for large data, or fit counts and positive targets.

Install:
    pip install scikit-learn==1.9.1
"""

import warnings

import numpy as np
from sklearn.datasets import load_diabetes, load_iris, make_regression
from sklearn.linear_model import (
    ARDRegression,
    BayesianRidge,
    ElasticNet,
    ElasticNetCV,
    GammaRegressor,
    HuberRegressor,
    Lars,
    LarsCV,
    Lasso,
    LassoCV,
    LassoLars,
    LassoLarsCV,
    LassoLarsIC,
    LinearRegression,
    LogisticRegression,
    LogisticRegressionCV,
    MultiTaskElasticNet,
    MultiTaskElasticNetCV,
    MultiTaskLasso,
    MultiTaskLassoCV,
    OrthogonalMatchingPursuit,
    OrthogonalMatchingPursuitCV,
    PassiveAggressiveClassifier,
    Perceptron,
    PoissonRegressor,
    QuantileRegressor,
    RANSACRegressor,
    Ridge,
    RidgeClassifier,
    RidgeClassifierCV,
    RidgeCV,
    SGDClassifier,
    SGDOneClassSVM,
    SGDRegressor,
    TheilSenRegressor,
    TweedieRegressor,
    enet_path,
    lars_path,
    lars_path_gram,
    lasso_path,
    orthogonal_mp,
    orthogonal_mp_gram,
    ridge_regression,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True)
X_iris, y_iris = load_iris(return_X_y=True)
X_scaled = StandardScaler().fit_transform(X)

####################################################
## 1. Ordinary least squares
####################################################

# LinearRegression minimizes the sum of squared errors.
ols = LinearRegression()
ols.fit(X, y)  # => LinearRegression()
ols.coef_.shape  # => (10,)
round(ols.intercept_, 2)  # => np.float64(152.13)
ols.predict(X[:2]).round(1)  # => array([206.1,  68.1])

# score() gives R^2 for all the regressors.
round(ols.score(X, y), 3)  # => 0.518

# fit_intercept=False fits a line through the origin.
# positive=True forces all the coefficients to be >= 0.
(LinearRegression(positive=True).fit(X, y).coef_ >= 0).all()  # => np.True_

# sample_weight gives more weight to some samples.
weights = np.ones(len(y))
weights[:10] = 5.0
LinearRegression().fit(X, y, sample_weight=weights).coef_[:2].round(1)  # =>
# array([ -86.8, -275.5])

####################################################
## 2. Regularized regression
####################################################

# Ridge adds an L2 penalty. alpha is its strength. It makes the
# coefficients smaller and more stable.
ridge = Ridge(alpha=1.0).fit(X, y)
ridge.coef_[:3].round(1)  # => array([ 29.5, -83.2, 306.4])

# solver: "auto" (default), "svd", "cholesky", "lsqr", "sparse_cg", "sag",
# "saga", or "lbfgs" (needed with positive=True).
positive = Ridge(alpha=1.0, solver="lbfgs", positive=True).fit(X, y)
bool(positive.coef_.min() >= 0)  # => True

# RidgeCV selects alpha with efficient leave-one-out cross-validation.
ridge_cv = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0]).fit(X, y)
ridge_cv.alpha_  # => 0.01

# Lasso adds an L1 penalty. It sets some coefficients to exactly 0.
lasso = Lasso(alpha=1.0).fit(X, y)
lasso.coef_.round(1)  # =>
# array([  0. ,  -0. , 367.7,   6.3,   0. ,   0. ,  -0. ,   0. , 307.6,
#          0. ])
int((lasso.coef_ == 0).sum())  # => 7

# LassoCV selects alpha with cross-validation. alphas=100 tries 100 values.
lasso_cv = LassoCV(cv=5, random_state=0).fit(X, y)
round(lasso_cv.alpha_, 4)  # => np.float64(0.0038)
lasso_cv.alphas_.shape  # => (100,)

# ElasticNet mixes L1 and L2. l1_ratio=1 is Lasso, l1_ratio=0 is Ridge.
enet = ElasticNet(alpha=0.01, l1_ratio=0.5).fit(X, y)
round(enet.score(X, y), 3)  # => 0.379
enet_cv = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=5, random_state=0).fit(X, y)
enet_cv.l1_ratio_  # => np.float64(0.9)

# warm_start=True starts from the last solution. selection="random" can be
# faster than "cyclic" (the default) for many features.
warm = Lasso(alpha=0.5, warm_start=True, selection="random", random_state=0)
warm.fit(X, y).set_params(alpha=0.1).fit(X, y).n_iter_  # => 34

####################################################
## 3. Least angle regression and matching pursuit
####################################################

# LARS adds one feature at a time. n_nonzero_coefs limits the features.
lars = Lars(n_nonzero_coefs=3).fit(X, y)
np.flatnonzero(lars.coef_)  # => array([2, 3, 8])
LarsCV(cv=5).fit(X, y).alpha_ > 0  # => np.True_

# LassoLars solves the Lasso with the LARS algorithm.
LassoLars(alpha=0.5).fit(X, y).coef_.round(1)  # =>
# array([  0. ,   0. , 471. , 136.5,   0. ,   0. , -58.3,   0. , 408. ,
#          0. ])
round(LassoLarsCV(cv=5).fit(X, y).alpha_, 4)  # => np.float64(0.0039)

# LassoLarsIC selects alpha with the AIC or the BIC criterion.
round(LassoLarsIC(criterion="bic").fit(X, y).alpha_, 4)  # => np.float64(0.0452)

# OrthogonalMatchingPursuit selects n_nonzero_coefs features.
omp = OrthogonalMatchingPursuit(n_nonzero_coefs=2).fit(X, y)
np.flatnonzero(omp.coef_)  # => array([2, 8])
OrthogonalMatchingPursuitCV(cv=5).fit(X, y).n_nonzero_coefs_  # => np.int64(5)

####################################################
## 4. Bayesian regression
####################################################

# BayesianRidge learns the regularization from the data.
# return_std=True gives the standard deviation of each prediction.
bayes = BayesianRidge().fit(X, y)
mean, std = bayes.predict(X[:2], return_std=True)
mean.round(1), std.round(1)  # => (array([202.6,  71.1]), array([54.5, 54.6]))
round(bayes.alpha_, 5), round(bayes.lambda_, 5)  # =>
# (np.float64(0.00034), np.float64(1e-05))

# ARDRegression gives each coefficient its own regularization.
# It makes sparse models.
ard = ARDRegression().fit(X, y)
ard.coef_.round(1)  # =>
# array([  -0. , -206.1,  536.7,  311.3, -108. ,   -0. , -229.3,    0. ,
#         537.4,   14.4])

####################################################
## 5. Multi-task models
####################################################

# The multi-task models fit many targets with the same selected features.
# New in 1.9: they accept sparse X and sample_weight.
Y = np.c_[y, 2 * y]
multi_lasso = MultiTaskLasso(alpha=1.0).fit(X, Y)
multi_lasso.coef_.shape  # => (2, 10)
(multi_lasso.coef_ == 0).all(axis=0)  # =>
# array([ True,  True, False, False,  True,  True, False,  True, False,
#         True])
MultiTaskElasticNet(alpha=1.0, l1_ratio=0.5).fit(X, Y).coef_.shape  # => (2, 10)
MultiTaskLassoCV(cv=3).fit(X, Y).alpha_ > 0  # => np.True_
MultiTaskElasticNetCV(cv=3, l1_ratio=[0.5, 0.9]).fit(X, Y).l1_ratio_  # =>
# np.float64(0.9)

####################################################
## 6. Robust regression
####################################################

# Add outliers to the target.
X_line = np.arange(20.0).reshape(-1, 1)
y_line = 2.0 * X_line.ravel() + 1.0
y_line[-3:] = [100.0, 110.0, 120.0]
LinearRegression().fit(X_line, y_line).coef_.round(2)  # => array([4.82])

# HuberRegressor gives less weight to large errors. epsilon sets the limit.
huber = HuberRegressor(epsilon=1.35).fit(X_line, y_line)
huber.coef_.round(2)  # => array([2.])
huber.outliers_[-3:]  # => array([ True,  True,  True])

# RANSACRegressor fits on random subsets and keeps the inliers.
ransac = RANSACRegressor(random_state=0).fit(X_line, y_line)
ransac.estimator_.coef_.round(2)  # => array([2.])
ransac.inlier_mask_[-3:]  # => array([False, False, False])

# TheilSenRegressor uses the median of the slopes of many subsets.
TheilSenRegressor(random_state=0).fit(X_line, y_line).coef_.round(2)  # => array([2.])

# QuantileRegressor predicts a quantile. alpha is an L1 penalty.
median = QuantileRegressor(quantile=0.5, alpha=0.0).fit(X_line, y_line)
median.coef_.round(2)  # => array([2.])

####################################################
## 7. Generalized linear models
####################################################

# PoissonRegressor is for counts. GammaRegressor is for positive targets.
# They use a log link, so the prediction is always positive.
rng = np.random.default_rng(0)
X_counts = rng.uniform(size=(50, 2))
counts = rng.poisson(np.exp(1.0 + X_counts @ [1.0, -0.5]))
poisson = PoissonRegressor(alpha=0.0).fit(X_counts, counts)
poisson.coef_.round(2)  # => array([ 1.39, -0.54])
round(poisson.score(X_counts, counts), 3)  # => 0.378
gamma = GammaRegressor(alpha=0.0).fit(X_counts, counts + 1.0)
gamma.predict(X_counts[:2]).round(2)  # => array([6.17, 3.48])

# TweedieRegressor: power=0 is normal, 1 is Poisson, 2 is gamma.
# A power between 1 and 2 is for targets with many zeros.
tweedie = TweedieRegressor(power=1.5, alpha=0.0, link="log").fit(X_counts, counts)
tweedie.coef_.round(2)  # => array([ 1.49, -0.63])

####################################################
## 8. Logistic regression
####################################################

# LogisticRegression is a classifier. C is the inverse of the penalty
# strength (smaller C, stronger penalty). The default solver is "lbfgs".
logreg = LogisticRegression(C=1.0, max_iter=200).fit(X_iris, y_iris)
logreg.predict(X_iris[[0, 50, 100]])  # => array([0, 1, 2])
logreg.predict_proba(X_iris[[70]]).round(3)  # => array([[0.002, 0.44 , 0.557]])
logreg.predict_log_proba(X_iris[[0]]).round(1)  # => array([[ -0. ,  -4. , -18.1]])
logreg.decision_function(X_iris[[0]]).round(2)  # => array([[  7.34,   3.36, -10.7 ]])
logreg.coef_.shape  # => (3, 4)
round(logreg.score(X_iris, y_iris), 3)  # => 0.973

# Deprecated in 1.8: penalty. Use l1_ratio (and C) instead.
# l1_ratio=0 (default) is L2, l1_ratio=1 is L1, and a value between mixes
# them. For no penalty, use C=np.inf. L1 needs solver="liblinear" or "saga".
scaled = StandardScaler().fit_transform(X_iris)
l1 = LogisticRegression(l1_ratio=1.0, C=0.1, solver="saga", max_iter=2000)
l1.fit(scaled, y_iris).coef_.round(2)  # => array([[ 0.  ,  0.1 , -2.07,  0.  ],
#                                                  [ 0.  , -0.17,  0.  ,  0.  ],
#                                                  [ 0.  ,  0.  ,  0.  ,  1.87]])
no_penalty = LogisticRegression(C=np.inf, max_iter=1000).fit(scaled, y_iris)
round(no_penalty.score(scaled, y_iris), 3)  # => 0.987

# class_weight="balanced" gives more weight to rare classes.
# sparsify() stores coef_ as a sparse matrix. densify() reverses it.
balanced = LogisticRegression(class_weight="balanced", max_iter=200).fit(X_iris, y_iris)
type(balanced.sparsify().coef_).__name__  # => 'csr_matrix'
type(balanced.densify().coef_).__name__  # => 'ndarray'

# LogisticRegressionCV selects C with cross-validation.
# In 1.9, set l1_ratios, scoring, and use_legacy_attributes. Their defaults
# change in 1.10 and 1.11. Until then, the defaults give a FutureWarning.
logreg_cv = LogisticRegressionCV(
    Cs=[0.1, 1.0, 10.0],
    l1_ratios=(0.0,),
    scoring="neg_log_loss",
    use_legacy_attributes=False,
    cv=5,
    max_iter=500,
)
logreg_cv.fit(X_iris, y_iris).C_  # => 10.0
round(logreg_cv.score(X_iris, y_iris), 3)  # => -0.057

####################################################
## 9. Other linear classifiers
####################################################

# RidgeClassifier uses Ridge on targets of -1 and 1. It is fast.
ridge_clf = RidgeClassifier(alpha=1.0).fit(X_iris, y_iris)
round(ridge_clf.score(X_iris, y_iris), 3)  # => 0.853
RidgeClassifierCV(alphas=[0.1, 1.0, 10.0]).fit(X_iris, y_iris).alpha_  # => 1.0

# Perceptron is the simplest linear classifier.
perceptron = Perceptron(random_state=0).fit(scaled, y_iris)
round(perceptron.score(scaled, y_iris), 3)  # => 0.92

# Deprecated in 1.8 (removed in 1.10): PassiveAggressiveClassifier and
# PassiveAggressiveRegressor. Use SGDClassifier or SGDRegressor with
# learning_rate="pa1" or "pa2". eta0 is the aggressiveness (C).
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    PassiveAggressiveClassifier(random_state=0).fit(scaled, y_iris)
caught[0].category.__name__  # => 'FutureWarning'
passive = SGDClassifier(learning_rate="pa1", eta0=1.0, penalty=None, random_state=0)
round(passive.fit(scaled, y_iris).score(scaled, y_iris), 3)  # => 0.94

# The same for regression. PassiveAggressiveRegressor also gives a FutureWarning.
# The "pa1" and "pa2" learning rates need loss="epsilon_insensitive".
passive_reg = SGDRegressor(
    loss="epsilon_insensitive",
    learning_rate="pa1",
    eta0=1.0,
    penalty=None,
    random_state=0,
)
round(passive_reg.fit(X_scaled, y).score(X_scaled, y), 3)  # => 0.465

####################################################
## 10. Stochastic gradient descent
####################################################

# SGD updates the model with one sample at a time. Use it for large data.
# Scale the features first. loss sets the model: "hinge" (a linear SVM,
# the default), "log_loss" (logistic regression), "modified_huber", ...
sgd = make_pipeline(
    StandardScaler(),
    SGDClassifier(loss="log_loss", alpha=1e-4, random_state=0),
)
round(sgd.fit(X_iris, y_iris).score(X_iris, y_iris), 3)  # => 0.953

# partial_fit() learns from one batch at a time. Give all the classes in
# the first call.
online = SGDClassifier(random_state=0)
for batch in np.array_split(np.random.default_rng(0).permutation(150), 3):
    online.partial_fit(scaled[batch], y_iris[batch], classes=[0, 1, 2])
round(online.score(scaled, y_iris), 3)  # => 0.9

# penalty: "l2" (default), "l1", "elasticnet" (with l1_ratio), or None.
# early_stopping=True keeps validation_fraction of the data to stop early.
# average=True averages the weights of all the updates.
sgd_reg = SGDRegressor(
    penalty="elasticnet",
    l1_ratio=0.15,
    early_stopping=True,
    average=True,
    random_state=0,
)
round(sgd_reg.fit(X_scaled, y).score(X_scaled, y), 3)  # => 0.495

# SGDOneClassSVM detects outliers. nu is the fraction of outliers.
# Changed in 1.9: it uses alpha = nu (not nu / 2).
one_class = SGDOneClassSVM(nu=0.1, random_state=0).fit(scaled)
one_class.predict(scaled[:5])  # => array([1, 1, 1, 1, 1], dtype=int32)
one_class.decision_function(scaled[:2]).round(2)  # => array([0.03, 0.02])
one_class.score_samples(scaled[:2]).round(2)  # => array([0.01, 0.01])

####################################################
## 11. Functions
####################################################

# ridge_regression() returns the Ridge coefficients.
ridge_regression(X, y, alpha=1.0)[:3].round(1)  # => array([ 29.5, -83.2, 306.4])

# lasso_path() and enet_path() give the coefficients for many alphas.
# Deprecated in 1.9: n_alphas. Give alphas as an int or an array.
alphas, coefs, dual_gaps = lasso_path(X, y, alphas=5)
coefs.shape  # => (10, 5)
alphas, coefs, dual_gaps = enet_path(X, y, l1_ratio=0.5, alphas=[1.0, 0.1])
coefs.shape  # => (10, 2)

# lars_path() gives the full LARS or Lasso path.
alphas, active, coefs = lars_path(X, y, method="lasso")
active[:3]  # => [np.int64(2), np.int64(8), np.int64(3)]

# lars_path_gram() uses X.T @ y and X.T @ X in place of X and y.
alphas, active, coefs = lars_path_gram(X.T @ y, X.T @ X, n_samples=len(y))
active[:3]  # => [np.int64(2), np.int64(8), np.int64(3)]

# orthogonal_mp() and orthogonal_mp_gram() solve the OMP problem.
X_sparse, y_sparse = make_regression(
    n_samples=30,
    n_features=6,
    n_informative=2,
    noise=0.0,
    random_state=0,
)
np.flatnonzero(orthogonal_mp(X_sparse, y_sparse, n_nonzero_coefs=2))  # => array([1, 2])
gram_coef = orthogonal_mp_gram(
    X_sparse.T @ X_sparse,
    X_sparse.T @ y_sparse,
    n_nonzero_coefs=2,
)
np.flatnonzero(gram_coef)  # => array([1, 2])

####################################################
## 12. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.linear_model.html
# - User guide: https://scikit-learn.org/1.9/modules/linear_model.html
# - SGD: https://scikit-learn.org/1.9/modules/sgd.html

"""Learn sklearn.covariance in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.covariance

sklearn.covariance estimates the covariance matrix of the features. Use a
shrinkage estimator when you have few samples, a sparse estimator to find
the dependencies, and a robust estimator when the data has outliers.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.covariance import (
    OAS,
    EllipticEnvelope,
    EmpiricalCovariance,
    GraphicalLasso,
    GraphicalLassoCV,
    LedoitWolf,
    MinCovDet,
    ShrunkCovariance,
    empirical_covariance,
    fast_mcd,
    graphical_lasso,
    ledoit_wolf,
    ledoit_wolf_shrinkage,
    log_likelihood,
    oas,
    shrunk_covariance,
)

rng = np.random.default_rng(0)
true_cov = np.array([[1.0, 0.8], [0.8, 1.0]])
X = rng.multivariate_normal(mean=[0.0, 0.0], cov=true_cov, size=50)

####################################################
## 1. EmpiricalCovariance
####################################################

# EmpiricalCovariance is the maximum likelihood estimate.
emp = EmpiricalCovariance()
emp.fit(X)  # => EmpiricalCovariance()
emp.covariance_.round(3)  # => array([[0.965, 0.676],
#                                     [0.676, 0.777]])
emp.location_.round(3)  # => array([-0.043,  0.068])

# get_precision() gives the inverse of the covariance matrix.
emp.get_precision().round(3)  # => array([[ 2.655, -2.312],
#                                         [-2.312,  3.3  ]])

# mahalanobis() gives the squared Mahalanobis distance of each sample.
emp.mahalanobis([[0.0, 0.0], [2.0, -2.0]]).round(1)  # => array([ 0. , 44.7])

# score() gives the mean log-likelihood of new data under the Gaussian model.
round(emp.score(X), 3)  # => np.float64(-2.223)

# error_norm() compares the estimate with another covariance matrix.
round(emp.error_norm(true_cov), 3)  # => np.float64(0.041)

# assume_centered=True uses a mean of zero. store_precision=False does not
# store precision_.
EmpiricalCovariance(assume_centered=True).fit(X).location_  # => array([0., 0.])

####################################################
## 2. Shrinkage
####################################################

# Shrinkage moves the estimate toward a scaled identity matrix.
# It gives a better estimate when there are few samples.
ShrunkCovariance(shrinkage=0.5).fit(X).covariance_.round(3)  # => array([[0.918, 0.338],
#                                                                       [0.338, 0.824]])

# LedoitWolf finds the shrinkage from the data.
lw = LedoitWolf().fit(X)
round(lw.shrinkage_, 3)  # => np.float64(0.1)

# OAS (Oracle Approximating Shrinkage) is better for Gaussian data.
round(OAS().fit(X).shrinkage_, 3)  # => np.float64(0.115)

####################################################
## 3. Sparse inverse covariance
####################################################

# GraphicalLasso puts an L1 penalty on the precision matrix.
# A larger alpha gives more zeros in precision_.
glasso = GraphicalLasso(alpha=0.05).fit(X)
glasso.precision_.round(2)  # => array([[ 2.17, -1.75],
#                                       [-1.75,  2.7 ]])
glasso.n_iter_  # => 2

# GraphicalLassoCV selects alpha with cross-validation.
glasso_cv = GraphicalLassoCV(alphas=4, cv=3).fit(X)
round(glasso_cv.alpha_, 4)  # => np.float64(0.0936)

####################################################
## 4. Robust covariance and outliers
####################################################

# Add two outliers.
X_out = np.vstack([X, [[4.0, -4.0], [-4.0, 4.0]]])

# MinCovDet (Minimum Covariance Determinant) ignores the outliers.
mcd = MinCovDet(random_state=0).fit(X_out)
mcd.covariance_.round(2)  # => array([[0.92, 0.55],
#                                     [0.55, 0.61]])
EmpiricalCovariance().fit(X_out).covariance_.round(2)  # => array([[1.54, 0.03],
#                                                                  [0.03, 1.36]])

# support_ marks the samples that MinCovDet used.
mcd.support_[-2:]  # => array([False, False])

# reweight_covariance() and correct_covariance() are the steps of fit().
mcd.correct_covariance(X_out).round(2)  # => array([[0.43, 0.18],
#                                                   [0.18, 0.22]])
location, covariance, support = mcd.reweight_covariance(X_out)
support.sum()  # => np.int64(50)

# EllipticEnvelope detects outliers with a robust covariance.
# contamination is the expected fraction of outliers.
envelope = EllipticEnvelope(contamination=0.05, random_state=0)
envelope.fit_predict(X_out)[-3:]  # => array([ 1, -1, -1])
new_points = np.array([[0.0, 0.0], [4.0, -4.0]])
envelope.decision_function(new_points).round(2)  # => array([   8.62, -160.25])
envelope.score_samples(new_points).round(1)  # => array([-1.000e-01, -1.689e+02])
envelope.predict(new_points)  # => array([ 1, -1])

####################################################
## 5. Functions
####################################################

# The functions return arrays. They take X or a covariance matrix.
cov = empirical_covariance(X)
cov.round(3)  # => array([[0.965, 0.676],
#                         [0.676, 0.777]])
shrunk_covariance(cov, shrinkage=0.5).round(3)  # => array([[0.918, 0.338],
#                                                           [0.338, 0.824]])

shrunk, shrinkage = ledoit_wolf(X)
round(float(shrinkage), 3)  # => 0.1
round(float(ledoit_wolf_shrinkage(X)), 3)  # => 0.1

shrunk, shrinkage = oas(X)
round(float(shrinkage), 3)  # => 0.115

covariance, precision = graphical_lasso(cov, alpha=0.05)
precision.round(2)  # => array([[ 2.17, -1.75],
#                               [-1.75,  2.7 ]])

# log_likelihood() gives the log-likelihood of a precision matrix.
round(float(log_likelihood(cov, np.linalg.inv(cov))), 3)  # => -2.223

# fast_mcd() returns location, covariance, support, and distances.
location, covariance, support, distances = fast_mcd(X_out, random_state=0)
support[-2:]  # => array([False, False])

####################################################
## 6. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.covariance.html
# - User guide: https://scikit-learn.org/1.9/modules/covariance.html
# - Outlier detection: https://scikit-learn.org/1.9/modules/outlier_detection.html

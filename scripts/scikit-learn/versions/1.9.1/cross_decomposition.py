"""Learn sklearn.cross_decomposition in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.cross_decomposition

sklearn.cross_decomposition finds the directions in X and Y that have the
most covariance (PLS) or correlation (CCA). Use PLSRegression when there are
many correlated features and few samples.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.cross_decomposition import CCA, PLSSVD, PLSCanonical, PLSRegression

rng = np.random.default_rng(0)
latent = rng.normal(size=(20, 1))
X = np.hstack([latent, 2 * latent, rng.normal(size=(20, 1))])
X += 0.1 * rng.normal(size=X.shape)
Y = np.hstack([3 * latent, -latent]) + 0.1 * rng.normal(size=(20, 2))

####################################################
## 1. PLSRegression
####################################################

# PLSRegression projects X to n_components and predicts Y.
# scale=True (default) scales X and Y to unit variance.
pls = PLSRegression(n_components=1)
pls.fit(X, Y)  # => PLSRegression(n_components=1)
pls.predict(X[:2]).round(2)  # => array([[ 0.23, -0.06],
#                                        [-0.35,  0.13]])
Y[:2].round(2)  # => array([[ 0.43, -0.03],
#                           [-0.41,  0.02]])

# score() gives the R^2 of the prediction.
round(pls.score(X, Y), 3)  # => 0.991

# transform() gives the X scores. With Y, it also gives the Y scores.
pls.transform(X[:2]).round(3)  # => array([[0.426],
#                                          [0.113]])
x_scores, y_scores = pls.transform(X[:2], Y[:2])
y_scores.round(3)  # => array([[0.454],
#                              [0.185]])

# The weights, loadings, and coefficients are attributes.
pls.x_weights_.round(3)  # => array([[ 0.705],
#                                    [ 0.71 ],
#                                    [-0.004]])
pls.coef_.shape  # => (2, 3)

# inverse_transform() goes back from the scores to X.
pls.inverse_transform(pls.transform(X[:1])).round(2)  # => array([[0.09, 0.21, 0.05]])
X[:1].round(2)  # => array([[-0.  ,  0.4 ,  0.01]])

# get_feature_names_out() names the components.
pls.get_feature_names_out()  # => array(['plsregression0'], dtype=object)

####################################################
## 2. Other models
####################################################

# PLSCanonical is symmetric in X and Y.
# algorithm can be "nipals" (default) or "svd".
canonical = PLSCanonical(n_components=1, algorithm="svd").fit(X, Y)
canonical.transform(X[:2]).round(3)  # => array([[0.426],
#                                                [0.113]])

# CCA (Canonical Correlation Analysis) maximizes the correlation.
cca = CCA(n_components=1, max_iter=500).fit(X, Y)
x_c, y_c = cca.transform(X, Y)
round(float(np.corrcoef(x_c[:, 0], y_c[:, 0])[0, 1]), 3)  # => 0.999

# PLSSVD uses one SVD of the cross-covariance matrix. It has no predict().
svd = PLSSVD(n_components=1).fit(X, Y)
svd.x_weights_.round(3)  # => array([[ 0.705],
#                                    [ 0.71 ],
#                                    [-0.004]])
svd.fit_transform(X, Y)[0].shape  # => (20, 1)

####################################################
## 3. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.cross_decomposition.html
# - User guide: https://scikit-learn.org/1.9/modules/cross_decomposition.html

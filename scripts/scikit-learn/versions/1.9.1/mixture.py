"""Learn sklearn.mixture in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.mixture

sklearn.mixture models the data as a mix of Gaussian distributions. Use it
for soft clustering (a probability for each cluster), for density
estimation, and to make new samples. The Bayesian version can find the
number of components.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture

X, y = make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=0)

####################################################
## 1. GaussianMixture
####################################################

# GaussianMixture fits n_components Gaussians with the EM algorithm.
gmm = GaussianMixture(n_components=3, random_state=0)
gmm.fit(X)  # => GaussianMixture(n_components=3, random_state=0)
gmm.converged_, gmm.n_iter_  # => (True, 3)
gmm.weights_.round(3)  # => array([0.31 , 0.325, 0.365])
gmm.means_.round(2)  # => array([[-1.71,  2.78],
#                                [ 1.94,  0.77],
#                                [ 0.85,  4.3 ]])
gmm.covariances_.shape  # => (3, 2, 2)

# predict() gives the most probable component. predict_proba() gives soft
# assignments.
gmm.predict(X[:5])  # => array([2, 1, 2, 0, 0])
gmm.predict_proba(X[:1]).round(3)  # => array([[0.001, 0.   , 0.999]])
gmm.fit_predict(X)[:5]  # => array([2, 1, 2, 0, 0])

# score() is the mean log-likelihood. score_samples() is for each sample.
round(gmm.score(X), 3)  # => -3.399
gmm.score_samples(X[:2]).round(3)  # => array([-3.385, -3.536])

# sample() makes new samples and gives their components.
samples, components = gmm.sample(n_samples=4)
samples.shape, components  # => ((4, 2), array([0, 1, 1, 2]))

####################################################
## 2. Select the model
####################################################

# covariance_type: "full" (default), "tied", "diag", or "spherical".
diagonal = GaussianMixture(n_components=3, covariance_type="diag").fit(X)
diagonal.covariances_.shape  # => (3, 2)
spherical = GaussianMixture(n_components=3, covariance_type="spherical").fit(X)
spherical.covariances_.shape  # => (3,)

# bic() and aic() select the number of components. Smaller is better.
bics = [
    GaussianMixture(n_components=k, random_state=0).fit(X).bic(X) for k in range(1, 6)
]
int(np.argmin(bics)) + 1  # => 3
round(gmm.aic(X), 1)  # => 2073.6

# init_params: "kmeans" (default), "k-means++", "random", or
# "random_from_data". n_init runs more initializations and keeps the best.
# reg_covar adds a small value to the diagonal of each covariance.
robust = GaussianMixture(
    n_components=3,
    init_params="k-means++",
    n_init=3,
    reg_covar=1e-4,
    random_state=0,
)
round(robust.fit(X).lower_bound_, 3)  # => np.float64(-3.4)

# weights_init, means_init, and precisions_init give start values.
start = GaussianMixture(
    n_components=3,
    means_init=[[0, 4], [2, 1], [-1, 3]],
    random_state=0,
)
start.fit(X).means_.round(1)  # => array([[ 0.8,  4.3],
#                                         [ 1.9,  0.8],
#                                         [-1.7,  2.8]])

# warm_start=True starts the next fit() from the last solution.
# max_iter and tol control the stop of EM.

####################################################
## 3. BayesianGaussianMixture
####################################################

# BayesianGaussianMixture can switch off the components that it does not
# need. Give more components than you expect.
bgm = BayesianGaussianMixture(n_components=8, max_iter=500, random_state=0).fit(X)
(bgm.weights_ > 0.01).sum()  # => np.int64(3)
bgm.predict(X[:5])  # => array([2, 1, 2, 3, 3])
bgm.predict_proba(X[:1]).round(2).max()  # => np.float64(1.0)

# weight_concentration_prior_type: "dirichlet_process" (default) or
# "dirichlet_distribution". A small weight_concentration_prior gives
# fewer components.
sparse_bgm = BayesianGaussianMixture(
    n_components=8,
    weight_concentration_prior_type="dirichlet_distribution",
    weight_concentration_prior=0.001,
    max_iter=500,
    random_state=0,
)
(sparse_bgm.fit(X).weights_ > 0.01).sum()  # => np.int64(3)

# It has the same methods as GaussianMixture.
round(bgm.score(X), 3)  # => -3.435
bgm.score_samples(X[:1]).round(3)  # => array([-3.423])
bgm.sample(2)[0].shape  # => (2, 2)
bgm.fit_predict(X)[:5]  # => array([2, 1, 2, 3, 3])

####################################################
## 4. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.mixture.html
# - User guide: https://scikit-learn.org/1.9/modules/mixture.html

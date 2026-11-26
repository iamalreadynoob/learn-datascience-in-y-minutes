"""Learn sklearn.gaussian_process in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.gaussian_process

sklearn.gaussian_process has Gaussian process (GP) models. A GP gives a
prediction and its uncertainty. The kernel tells how similar two samples
are. Use GPs for small datasets, when you need the uncertainty.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.gaussian_process import (
    GaussianProcessClassifier,
    GaussianProcessRegressor,
)
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

X = np.linspace(0, 5, 8).reshape(-1, 1)
y = np.sin(X).ravel()

####################################################
## 1. GaussianProcessRegressor
####################################################

# The default kernel is ConstantKernel(1.0) * RBF(1.0). fit() optimizes the
# kernel parameters (the hyperparameters) with the log-marginal-likelihood.
gpr = GaussianProcessRegressor(random_state=0)
gpr.fit(X, y)  # => GaussianProcessRegressor(random_state=0)
gpr.kernel_  # => 1.64**2 * RBF(length_scale=2.46)

# return_std=True also gives the standard deviation of each prediction.
# Far from the training data, the uncertainty is larger.
mean, std = gpr.predict([[2.5], [8.0]], return_std=True)
mean.round(3)  # => array([0.598, 1.3  ])
std.round(3)  # => array([0.   , 0.441])

# return_cov=True gives the full covariance matrix of the predictions.
mean, cov = gpr.predict([[2.5], [3.0]], return_cov=True)
cov.shape  # => (2, 2)

# score() gives R^2. log_marginal_likelihood() gives the fit of the kernel.
round(gpr.score(X, y), 3)  # => 1.0
round(float(gpr.log_marginal_likelihood()), 3)  # => 8.245
round(float(gpr.log_marginal_likelihood_value_), 3)  # => 8.245

# sample_y() draws functions from the posterior. Set random_state.
gpr.sample_y([[1.0], [2.0]], n_samples=3, random_state=0).shape  # => (2, 3)

####################################################
## 2. Kernels and noise
####################################################

# Give a kernel. WhiteKernel learns the noise level of the data.
rng = np.random.default_rng(0)
X_noisy = np.linspace(0, 5, 20).reshape(-1, 1)
y_noisy = np.sin(X_noisy).ravel() + 0.1 * rng.normal(size=20)
kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)
noisy = GaussianProcessRegressor(kernel=kernel, random_state=0).fit(X_noisy, y_noisy)
noisy.kernel_.k2  # => WhiteKernel(noise_level=0.00512)

# alpha adds a fixed value to the diagonal. It is the noise variance.
GaussianProcessRegressor(alpha=0.01).fit(X_noisy, y_noisy).alpha  # => 0.01

# normalize_y=True centers and scales y. Use it if the mean of y is not 0.
offset = GaussianProcessRegressor(normalize_y=True).fit(X, y + 10.0)
offset.predict([[2.5]]).round(3)  # => array([10.598])

# optimizer=None keeps the kernel parameters as they are.
# n_restarts_optimizer runs the optimizer more times from random starts.
fixed = GaussianProcessRegressor(kernel=RBF(0.5), optimizer=None).fit(X, y)
fixed.kernel_  # => RBF(length_scale=0.5)
restarted = GaussianProcessRegressor(n_restarts_optimizer=3, random_state=0)
restarted.fit(X, y).kernel_  # => 1.64**2 * RBF(length_scale=2.46)

# Before fit(), sample_y() draws from the prior. n_targets sets the number of
# targets of the prior.
GaussianProcessRegressor().sample_y([[1.0], [2.0]], n_samples=4).shape  # => (2, 4)

# y can have more than one target.
GaussianProcessRegressor().fit(X, np.c_[y, -y]).predict([[1.0]]).shape  # => (1, 2)

####################################################
## 3. GaussianProcessClassifier
####################################################

# GaussianProcessClassifier uses a Laplace approximation.
# multi_class="one_vs_rest" (default) or "one_vs_one".
X_iris, y_iris = load_iris(return_X_y=True)
gpc = GaussianProcessClassifier(kernel=1.0 * RBF(1.0), random_state=0)
gpc.fit(X_iris, y_iris)  # =>
# GaussianProcessClassifier(kernel=1**2 * RBF(length_scale=1), random_state=0)
gpc.predict(X_iris[[0, 50, 100]])  # => array([0, 1, 2])
gpc.predict_proba(X_iris[[70]]).round(3)  # => array([[0.193, 0.41 , 0.397]])
round(gpc.score(X_iris, y_iris), 3)  # => 0.987

# For binary problems, latent_mean_and_variance() gives the mean and the
# variance of the latent function.
binary = GaussianProcessClassifier(random_state=0).fit(X_iris[:100], y_iris[:100])
latent_mean, latent_variance = binary.latent_mean_and_variance(X_iris[[0, 99]])
latent_mean.round(2)  # => array([-2.9 ,  2.85])
latent_variance.round(3)  # => array([0.315, 0.371])
round(float(binary.log_marginal_likelihood()), 3)  # => -19.918

####################################################
## 4. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.gaussian_process.html
# - User guide: https://scikit-learn.org/1.9/modules/gaussian_process.html

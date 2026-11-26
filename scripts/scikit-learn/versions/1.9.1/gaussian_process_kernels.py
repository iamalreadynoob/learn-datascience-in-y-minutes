"""Learn sklearn.gaussian_process.kernels in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.gaussian_process.kernels

sklearn.gaussian_process.kernels has the kernels (covariance functions) for
Gaussian processes. A kernel gives the similarity of two samples. Combine
kernels with +, *, and ** to model trends, periods, and noise.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    CompoundKernel,
    ConstantKernel,
    DotProduct,
    Exponentiation,
    ExpSineSquared,
    Hyperparameter,
    Kernel,
    Matern,
    PairwiseKernel,
    Product,
    RationalQuadratic,
    Sum,
    WhiteKernel,
)

X = np.array([[0.0], [1.0], [2.0]])

####################################################
## 1. Use a kernel
####################################################

# A kernel is a callable. k(X) gives the kernel matrix of X with itself.
# k(X, Y) gives the matrix between X and Y.
rbf = RBF(length_scale=1.0)
rbf(X).round(3)  # => array([[1.   , 0.607, 0.135],
#                            [0.607, 1.   , 0.607],
#                            [0.135, 0.607, 1.   ]])
rbf(X, [[0.5]]).round(3)  # => array([[0.882],
#                                     [0.882],
#                                     [0.325]])

# diag() gives the diagonal of k(X). It is faster than k(X).
rbf.diag(X)  # => array([1., 1., 1.])

# is_stationary() is True if the kernel depends only on X - Y.
rbf.is_stationary()  # => True
DotProduct().is_stationary()  # => False

# eval_gradient=True also gives the gradient for the hyperparameters.
K, gradient = rbf(X, eval_gradient=True)
gradient.shape  # => (3, 3, 1)

####################################################
## 2. Hyperparameters
####################################################

# Each kernel has hyperparameters with bounds. fit() of the GP tunes them.
[hyperparameter.name for hyperparameter in rbf.hyperparameters]  # => ['length_scale']
length_scale = rbf.hyperparameter_length_scale
length_scale.bounds  # => array([[1.e-05, 1.e+05]])
length_scale.fixed  # => False

# get_params() and set_params() work as for estimators.
rbf.get_params()  # => {'length_scale': 1.0, 'length_scale_bounds': (1e-05, 100000.0)}

# theta is the log of the hyperparameters that are not fixed.
rbf.theta  # => array([0.])
rbf.bounds.round(3)  # => array([[-11.513,  11.513]])

# clone_with_theta() gives a copy with new (log) hyperparameters.
rbf.clone_with_theta(np.log([2.0]))  # => RBF(length_scale=2)

# bounds="fixed" keeps a hyperparameter fixed during fit().
RBF(length_scale=1.0, length_scale_bounds="fixed").n_dims  # => 0

# A Hyperparameter is a namedtuple: name, value_type, bounds,
# n_elements, and fixed.
scale = Hyperparameter("scale", "numeric", (1e-5, 1e5))
scale.name, scale.value_type, scale.n_elements  # => ('scale', 'numeric', 1)

# An array length_scale gives one length scale for each feature
# (an anisotropic kernel).
RBF(length_scale=[1.0, 10.0]).anisotropic  # => True

####################################################
## 3. The basic kernels
####################################################

# ConstantKernel gives the same value for all pairs. Use it to scale.
ConstantKernel(constant_value=2.0)(X[:2])  # => array([[2., 2.],
#                                                      [2., 2.]])

# WhiteKernel models the noise. It is not zero only on the diagonal.
WhiteKernel(noise_level=0.5)(X[:2])  # => array([[0.5, 0. ],
#                                                [0. , 0.5]])

# Matern is a less smooth RBF. nu=0.5, 1.5 (default), 2.5, or np.inf.
# nu=np.inf gives RBF. Smaller nu gives a rougher function.
Matern(length_scale=1.0, nu=0.5)(X[:2]).round(3)  # => array([[1.   , 0.368],
#                                                             [0.368, 1.   ]])

# RationalQuadratic is a mix of RBF kernels with different length scales.
RationalQuadratic(length_scale=1.0, alpha=0.5)(X[:2]).round(3)  # =>
# array([[1.   , 0.707],
#        [0.707, 1.   ]])

# ExpSineSquared models periodic functions.
ExpSineSquared(length_scale=1.0, periodicity=2.0)(X).round(3)  # =>
# array([[1.   , 0.135, 1.   ],
#        [0.135, 1.   , 0.135],
#        [1.   , 0.135, 1.   ]])

# DotProduct gives a linear model: sigma_0 ** 2 + x . y.
DotProduct(sigma_0=1.0)(X).round(3)  # => array([[1., 1., 1.],
#                                                [1., 2., 3.],
#                                                [1., 3., 5.]])

# PairwiseKernel uses a kernel from sklearn.metrics.pairwise.
PairwiseKernel(metric="laplacian", gamma=1.0)(X[:2]).round(3)  # =>
# array([[1.   , 0.368],
#        [0.368, 1.   ]])

####################################################
## 4. Combine kernels
####################################################

# + gives Sum, * gives Product, and ** gives Exponentiation.
combined = ConstantKernel(2.0) * RBF(1.0) + WhiteKernel(0.1)
type(combined).__name__  # => 'Sum'
combined  # => 1.41**2 * RBF(length_scale=1) + WhiteKernel(noise_level=0.1)

# k1 and k2 are the two parts of a Sum or a Product.
type(combined.k1).__name__  # => 'Product'

# You can also make them with the classes.
Sum(RBF(1.0), WhiteKernel(0.1))  # => RBF(length_scale=1) + WhiteKernel(noise_level=0.1)
Product(ConstantKernel(2.0), RBF(1.0))  # => 1.41**2 * RBF(length_scale=1)
Exponentiation(RBF(1.0), exponent=2)  # => RBF(length_scale=1) ** 2

# The hyperparameters of the parts have the names "k1__", "k2__".
sorted(combined.get_params())[:3]  # => ['k1', 'k1__k1', 'k1__k1__constant_value']

# CompoundKernel holds many kernels. It gives one matrix for each kernel.
compound = CompoundKernel([RBF(1.0), WhiteKernel(0.1)])
compound(X[:2]).shape  # => (2, 2, 2)

# A periodic trend with noise. The GP learns all the hyperparameters.
X_time = np.linspace(0, 10, 40).reshape(-1, 1)
rng = np.random.default_rng(0)
y_time = np.sin(np.pi * X_time).ravel() + 0.1 * rng.normal(size=40)
seasonal = ExpSineSquared(periodicity=2.0) + WhiteKernel(0.01)
gp = GaussianProcessRegressor(kernel=seasonal, random_state=0).fit(X_time, y_time)
round(gp.kernel_.k1.periodicity, 2)  # => np.float64(2.0)

####################################################
## 5. Write a kernel
####################################################

# Kernel is the base class. A new kernel defines __call__(), diag(), and
# is_stationary(). Most users combine the existing kernels instead.
issubclass(RBF, Kernel)  # => True

####################################################
## 6. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.gaussian_process.html
# - Kernels: https://scikit-learn.org/1.9/modules/gaussian_process.html#kernels-for-gaussian-processes

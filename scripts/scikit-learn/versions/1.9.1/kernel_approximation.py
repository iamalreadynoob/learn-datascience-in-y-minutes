"""Learn sklearn.kernel_approximation in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.kernel_approximation

sklearn.kernel_approximation maps the data to new features where a linear
model acts like a kernel model. Use it to get the power of a kernel SVM on
large data: a linear model on these features is much faster.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.datasets import make_circles
from sklearn.kernel_approximation import (
    AdditiveChi2Sampler,
    Nystroem,
    PolynomialCountSketch,
    RBFSampler,
    SkewedChi2Sampler,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.pipeline import make_pipeline

# Two circles: a linear model cannot separate them.
X, y = make_circles(n_samples=200, factor=0.5, noise=0.05, random_state=0)
LogisticRegression().fit(X, y).score(X, y)  # => 0.5

####################################################
## 1. Nystroem
####################################################

# Nystroem uses n_components samples to approximate any kernel.
# kernel: "rbf" (default), "poly", "sigmoid", "laplacian", a callable, ...
nystroem = Nystroem(kernel="rbf", gamma=2.0, n_components=50, random_state=0)
features = nystroem.fit_transform(X)
features.shape  # => (200, 50)

# The dot products of the new features are near the true kernel values.
approx = features[:3] @ features[:3].T
approx.round(2)  # => array([[1.  , 0.01, 0.4 ],
#                            [0.01, 1.  , 0.17],
#                            [0.4 , 0.17, 1.  ]])
rbf_kernel(X[:3], gamma=2.0).round(2)  # => array([[1.  , 0.01, 0.4 ],
#                                                  [0.01, 1.  , 0.17],
#                                                  [0.4 , 0.17, 1.  ]])

# A linear model on the new features separates the circles.
model = make_pipeline(Nystroem(gamma=2.0, random_state=0), LogisticRegression())
model.fit(X, y).score(X, y)  # => 1.0

# degree, coef0, and kernel_params are for the other kernels.
poly = Nystroem(kernel="poly", degree=2, coef0=1, n_components=20).fit(X)
poly.components_.shape  # => (20, 2)
list(nystroem.get_feature_names_out()[:2])  # => ['nystroem0', 'nystroem1']

####################################################
## 2. Random features
####################################################

# RBFSampler uses random Fourier features for the RBF kernel.
sampler = RBFSampler(gamma=2.0, n_components=100, random_state=0)
sampler.fit_transform(X).shape  # => (200, 100)
make_pipeline(sampler, LogisticRegression()).fit(X, y).score(X, y)  # => 1.0

# PolynomialCountSketch approximates the polynomial kernel
# (gamma * x . y + coef0) ** degree.
sketch = PolynomialCountSketch(
    degree=2,
    gamma=1.0,
    coef0=1.0,
    n_components=30,
    random_state=0,
)
make_pipeline(sketch, LogisticRegression()).fit(X, y).score(X, y)  # => 1.0

####################################################
## 3. Kernels for histograms
####################################################

# These samplers need non-negative data, for example histograms.
histograms = np.array([[0.2, 0.3, 0.5], [0.6, 0.1, 0.3]])

# AdditiveChi2Sampler is deterministic. sample_steps sets the size of the output.
chi2 = AdditiveChi2Sampler(sample_steps=2)
chi2.fit_transform(histograms).shape  # => (2, 9)
chi2.get_feature_names_out()[0]  # => 'additivechi2sampler_x0_sqrt'

# SkewedChi2Sampler is random. skewedness controls the kernel.
skewed = SkewedChi2Sampler(skewedness=0.5, n_components=10, random_state=0)
skewed.fit_transform(histograms).shape  # => (2, 10)

####################################################
## 4. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.kernel_approximation.html
# - User guide: https://scikit-learn.org/1.9/modules/kernel_approximation.html

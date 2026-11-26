"""Learn sklearn.random_projection in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.random_projection

sklearn.random_projection reduces the number of features with a random
matrix. It keeps the distances between samples almost the same
(Johnson-Lindenstrauss lemma). It is very fast. Use it for data with very
many features.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.metrics import euclidean_distances
from sklearn.random_projection import (
    GaussianRandomProjection,
    SparseRandomProjection,
    johnson_lindenstrauss_min_dim,
)

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 5000))

####################################################
## 1. The minimum number of components
####################################################

# johnson_lindenstrauss_min_dim() gives the number of components that keeps
# the distances within a factor of (1 +/- eps).
johnson_lindenstrauss_min_dim(n_samples=100, eps=0.1)  # => np.int64(3947)
johnson_lindenstrauss_min_dim(n_samples=100, eps=0.5)  # => np.int64(221)
johnson_lindenstrauss_min_dim(n_samples=[100, 10000], eps=0.5)  # => array([221, 442])

####################################################
## 2. GaussianRandomProjection
####################################################

# n_components="auto" (default) uses johnson_lindenstrauss_min_dim() with eps.
gaussian = GaussianRandomProjection(eps=0.5, random_state=0)
X_small = gaussian.fit_transform(X)
X_small.shape  # => (100, 221)
gaussian.n_components_  # => np.int64(221)

# The distances change only a little.
ratio = euclidean_distances(X_small[:5])[0, 1:] / euclidean_distances(X[:5])[0, 1:]
ratio.round(2)  # => array([0.97, 0.96, 1.05, 1.01])

# A fixed n_components also works.
fixed = GaussianRandomProjection(n_components=10, random_state=0)
fixed.fit_transform(X).shape  # => (100, 10)

# compute_inverse_components=True stores the pseudo-inverse.
# inverse_transform() goes back to the original space (with loss).
inverse = GaussianRandomProjection(
    n_components=50,
    compute_inverse_components=True,
    random_state=0,
).fit(X[:, :60])
inverse.inverse_transform(inverse.transform(X[:1, :60])).shape  # => (1, 60)
list(inverse.get_feature_names_out()[:2])  # =>
# ['gaussianrandomprojection0', 'gaussianrandomprojection1']

####################################################
## 3. SparseRandomProjection
####################################################

# SparseRandomProjection uses a sparse random matrix. It is faster and uses
# less memory. density="auto" uses 1 / sqrt(n_features).
sparse_rp = SparseRandomProjection(eps=0.5, random_state=0)
sparse_rp.fit(X)  # => SparseRandomProjection(eps=0.5, random_state=0)
round(sparse_rp.density_, 4)  # => np.float64(0.0141)
type(sparse_rp.components_).__name__  # => 'csr_matrix'

# dense_output=False (default) keeps the output sparse for a sparse input.
type(sparse_rp.transform(X[:2])).__name__  # => 'ndarray'
denser = SparseRandomProjection(n_components=20, density=0.1, random_state=0)
denser.fit_transform(X).shape  # => (100, 20)

####################################################
## 4. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.random_projection.html
# - User guide: https://scikit-learn.org/1.9/modules/random_projection.html

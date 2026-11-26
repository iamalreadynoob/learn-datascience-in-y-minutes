"""Learn sklearn.manifold in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.manifold

sklearn.manifold finds a low-dimensional embedding of the data that keeps
its structure. Use it to see high-dimensional data in 2D. t-SNE shows local
clusters. Isomap, LLE, and spectral embedding unroll curved surfaces. MDS
keeps the distances.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.datasets import load_digits, make_s_curve
from sklearn.manifold import (
    MDS,
    TSNE,
    ClassicalMDS,
    Isomap,
    LocallyLinearEmbedding,
    SpectralEmbedding,
    locally_linear_embedding,
    smacof,
    spectral_embedding,
    trustworthiness,
)
from sklearn.metrics import euclidean_distances
from sklearn.neighbors import kneighbors_graph

# 3D points on a curved 2D surface.
X, t = make_s_curve(n_samples=200, random_state=0)
digits, digit_labels = load_digits(return_X_y=True)
digits, digit_labels = digits[:300], digit_labels[:300]

####################################################
## 1. t-SNE
####################################################

# TSNE keeps the near neighbors near. Use it only to see the data, not as
# features for a model: it has no transform() for new data.
# perplexity is about the number of near neighbors (5 to 50).
tsne = TSNE(n_components=2, perplexity=30.0, init="pca", random_state=0)
embedded = tsne.fit_transform(digits)
embedded.shape  # => (300, 2)
round(tsne.kl_divergence_, 2)  # => 0.32

# trustworthiness() tells how well the embedding keeps the neighbors (1 is best).
round(trustworthiness(digits, embedded, n_neighbors=5), 3)  # => np.float64(0.992)

# method="exact" is slow but exact. "barnes_hut" (default) is fast.
# learning_rate="auto" and max_iter control the optimization.
exact = TSNE(method="exact", max_iter=250, random_state=0)
exact.fit_transform(digits[:50]).shape  # => (50, 2)

####################################################
## 2. Unroll a surface
####################################################

# Isomap keeps the geodesic distances along the surface.
isomap = Isomap(n_neighbors=10, n_components=2)
X_iso = isomap.fit_transform(X)
X_iso.shape  # => (200, 2)

# The first component follows the position t on the curve.
round(abs(float(np.corrcoef(X_iso[:, 0], t)[0, 1])), 3)  # => 1.0

# Isomap has transform() for new points and reconstruction_error().
isomap.transform(X[:2]).shape  # => (2, 2)
round(isomap.reconstruction_error(), 3)  # => np.float64(0.251)

# LocallyLinearEmbedding keeps the local linear structure.
# method: "standard" (default), "hessian", "modified", or "ltsa".
lle = LocallyLinearEmbedding(
    n_neighbors=10,
    n_components=2,
    method="modified",
    random_state=0,
)
lle.fit_transform(X).shape  # => (200, 2)
lle.transform(X[:2]).shape  # => (2, 2)
round(lle.reconstruction_error_, 6)  # => np.float64(9.7e-05)

# SpectralEmbedding uses the eigenvectors of the graph Laplacian.
# affinity: "nearest_neighbors" (default), "rbf", or "precomputed".
spectral = SpectralEmbedding(n_components=2, n_neighbors=10, random_state=0)
spectral.fit_transform(X).shape  # => (200, 2)

####################################################
## 3. Multidimensional scaling
####################################################

# ClassicalMDS uses an eigendecomposition of the distance matrix. New in 1.8.
classical = ClassicalMDS(n_components=2)
classical.fit_transform(X).shape  # => (200, 2)
classical.eigenvalues_.round(1)  # => array([368.7, 101.9])

# MDS keeps the distances with the SMACOF algorithm.
# Set init explicitly: its default changes from "random" to "classical_mds"
# in 1.10. Changed in 1.9: the default n_init is 1 (it was 4).
mds = MDS(n_components=2, init="classical_mds", random_state=0)
X_mds = mds.fit_transform(X[:50])
round(mds.stress_, 3)  # => np.float64(67.571)

# metric="precomputed" takes a distance matrix. Deprecated in 1.8:
# dissimilarity="precomputed", use metric="precomputed".
# metric_mds=False does non-metric MDS: it keeps only the order of distances.
distances = euclidean_distances(X[:50])
nonmetric = MDS(metric="precomputed", metric_mds=False, init="random", random_state=0)
nonmetric.fit_transform(distances).shape  # => (50, 2)

####################################################
## 4. Functions
####################################################

# smacof() is the function version of MDS.
positions, stress = smacof(distances, n_components=2, random_state=0)
positions.shape  # => (50, 2)

# locally_linear_embedding() returns the embedding and the error.
embedding, error = locally_linear_embedding(
    X,
    n_neighbors=10,
    n_components=2,
    random_state=0,
)
embedding.shape  # => (200, 2)

# spectral_embedding() takes an affinity matrix, for example a k-NN graph.
graph = kneighbors_graph(X, n_neighbors=10, include_self=True)
affinity = 0.5 * (graph + graph.T)
spectral_embedding(affinity, n_components=2, random_state=0).shape  # => (200, 2)

####################################################
## 5. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.manifold.html
# - User guide: https://scikit-learn.org/1.9/modules/manifold.html

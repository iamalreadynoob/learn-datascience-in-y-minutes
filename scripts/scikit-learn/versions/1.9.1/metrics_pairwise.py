"""Learn sklearn.metrics.pairwise in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.metrics.pairwise

sklearn.metrics.pairwise computes distances and kernels (similarities)
between the rows of two arrays. Use it for nearest neighbors, clustering,
and kernel methods. pairwise_distances() and pairwise_kernels() give one
interface to all the metrics.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.metrics import (
    DistanceMetric,
    pairwise_distances,
    pairwise_distances_argmin,
    pairwise_distances_argmin_min,
    pairwise_distances_chunked,
)
from sklearn.metrics.pairwise import (
    additive_chi2_kernel,
    chi2_kernel,
    cosine_distances,
    cosine_similarity,
    distance_metrics,
    euclidean_distances,
    haversine_distances,
    kernel_metrics,
    laplacian_kernel,
    linear_kernel,
    manhattan_distances,
    nan_euclidean_distances,
    paired_cosine_distances,
    paired_distances,
    paired_euclidean_distances,
    paired_manhattan_distances,
    pairwise_kernels,
    polynomial_kernel,
    rbf_kernel,
    sigmoid_kernel,
)

X = np.array([[0.0, 0.0], [3.0, 4.0], [1.0, 1.0]])
Y = np.array([[0.0, 1.0], [3.0, 3.0]])

####################################################
## 1. Distances
####################################################

# The result has one row for each row of X and one column for each row of Y.
# With no Y, the functions use Y = X.
euclidean_distances(X, Y).round(3)  # => array([[1.   , 4.243],
#                                               [4.243, 1.   ],
#                                               [1.   , 2.828]])
euclidean_distances(X)  # => array([[0.        , 5.        , 1.41421356],
#                                   [5.        , 0.        , 3.60555128],
#                                   [1.41421356, 3.60555128, 0.        ]])

# squared=True gives the squared distances (faster).
euclidean_distances(X[:2], squared=True)  # => array([[ 0., 25.],
#                                                     [25.,  0.]])

manhattan_distances(X, Y)  # => array([[1., 6.],
#                                      [6., 1.],
#                                      [1., 4.]])
cosine_distances(X[1:], Y).round(3)  # => array([[0.2  , 0.01 ],
#                                                [0.293, 0.   ]])

# nan_euclidean_distances() ignores the missing values.
nan_euclidean_distances([[1.0, np.nan], [0.0, 0.0]], [[2.0, 3.0]]).round(3)  # =>
# array([[1.414],
#        [3.606]])

# haversine_distances() takes [latitude, longitude] in radians. It gives the
# distance on a sphere of radius 1. Multiply by 6371 for kilometers.
paris = np.radians([48.8566, 2.3522])
rome = np.radians([41.9028, 12.4964])
round(float(haversine_distances([paris, rome])[0, 1] * 6371), 1)  # => 1105.3

####################################################
## 2. pairwise_distances()
####################################################

# metric can be a scikit-learn metric, a scipy metric, or a callable.
pairwise_distances(X, Y, metric="cityblock")  # => array([[1., 6.],
#                                                         [6., 1.],
#                                                         [1., 4.]])
pairwise_distances(X, Y, metric="chebyshev")  # => array([[1., 3.],
#                                                         [3., 1.],
#                                                         [1., 2.]])
pairwise_distances(X, Y, metric="minkowski", p=3).round(3)  # => array([[1.  , 3.78],
#                                                                       [3.78, 1.  ],
#                                                                       [1.  , 2.52]])

# distance_metrics() gives the names of the scikit-learn metrics.
sorted(distance_metrics())[:4]  # => ['cityblock', 'cosine', 'euclidean', 'haversine']

# n_jobs runs the computation in parallel. Boolean metrics such as
# "jaccard" need bool data.
pairwise_distances(X > 0, metric="jaccard", n_jobs=1).round(3)  # =>
# array([[0., 1., 1.],
#        [1., 0., 0.],
#        [1., 0., 0.]])

# pairwise_distances_argmin() gives the nearest row of Y for each row of X.
pairwise_distances_argmin(X, Y)  # => array([0, 1, 0])
indices, distances = pairwise_distances_argmin_min(X, Y)
distances.round(3)  # => array([1., 1., 1.])

# pairwise_distances_chunked() gives the matrix in chunks of rows. Use it
# when the full matrix does not fit in memory. reduce_func reduces each chunk.
chunks = pairwise_distances_chunked(X, Y, working_memory=1)
[chunk.shape for chunk in chunks]  # => [(3, 2)]

####################################################
## 3. Paired distances
####################################################

# The paired functions compare row i of A with row i of B only.
A = np.array([[0.0, 0.0], [1.0, 1.0]])
B = np.array([[3.0, 4.0], [1.0, 2.0]])
paired_euclidean_distances(A, B)  # => array([5., 1.])
paired_manhattan_distances(A, B)  # => array([7., 1.])
paired_cosine_distances(A[1:], B[1:]).round(3)  # => array([0.051])
paired_distances(A, B, metric="manhattan")  # => array([7., 1.])

####################################################
## 4. Kernels
####################################################

# A kernel is a similarity: greater means more similar.
linear_kernel(X, Y)  # => array([[ 0.,  0.],
#                                [ 4., 21.],
#                                [ 1.,  6.]])
cosine_similarity(X[1:], Y).round(3)  # => array([[0.8  , 0.99 ],
#                                                 [0.707, 1.   ]])
polynomial_kernel(X, Y, degree=2, gamma=1.0, coef0=1).round(1)  # =>
# array([[  1.,   1.],
#        [ 25., 484.],
#        [  4.,  49.]])
rbf_kernel(X, Y, gamma=0.5).round(3)  # => array([[0.607, 0.   ],
#                                                 [0.   , 0.607],
#                                                 [0.607, 0.018]])
laplacian_kernel(X, Y, gamma=0.5).round(3)  # => array([[0.607, 0.05 ],
#                                                       [0.05 , 0.607],
#                                                       [0.607, 0.135]])
sigmoid_kernel(X, Y, gamma=0.1, coef0=0).round(3)  # => array([[0.   , 0.   ],
#                                                              [0.38 , 0.97 ],
#                                                              [0.1  , 0.537]])

# The chi2 kernels are for histograms (non-negative data).
H = np.array([[0.2, 0.8], [0.5, 0.5]])
chi2_kernel(H, gamma=1.0).round(3)  # => array([[1.   , 0.821],
#                                               [0.821, 1.   ]])
additive_chi2_kernel(H).round(3)  # => array([[-0.   , -0.198],
#                                             [-0.198, -0.   ]])

# pairwise_kernels() gives one interface. kernel_metrics() gives the names.
pairwise_kernels(X, Y, metric="rbf", gamma=0.5).round(3)  # => array([[0.607, 0.   ],
#                                                                     [0.   , 0.607],
#                                                                     [0.607, 0.018]])
sorted(kernel_metrics())[:4]  # => ['additive_chi2', 'chi2', 'cosine', 'laplacian']

####################################################
## 5. DistanceMetric
####################################################

# DistanceMetric.get_metric() gives a fast distance object.
metric = DistanceMetric.get_metric("minkowski", p=1)
metric.pairwise(X, Y)  # => array([[1., 6.],
#                                  [6., 1.],
#                                  [1., 4.]])

# rdist is a faster distance with the same order, for example the squared
# Euclidean distance.
euclid = DistanceMetric.get_metric("euclidean")
euclid.dist_to_rdist(np.array([5.0]))  # => array([25.])

####################################################
## 6. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.metrics.html#module-sklearn.metrics.pairwise
# - User guide: https://scikit-learn.org/1.9/modules/metrics.html

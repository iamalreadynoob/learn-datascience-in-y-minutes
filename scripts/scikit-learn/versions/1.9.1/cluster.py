"""Learn sklearn.cluster in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.cluster

sklearn.cluster puts samples into groups (clusters) without labels. Use KMeans
for round clusters of the same size, DBSCAN or HDBSCAN for clusters of any
shape with noise, and the bicluster estimators for rows and columns together.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.cluster import (
    DBSCAN,
    HDBSCAN,
    OPTICS,
    AffinityPropagation,
    AgglomerativeClustering,
    Birch,
    BisectingKMeans,
    FeatureAgglomeration,
    KMeans,
    MeanShift,
    MiniBatchKMeans,
    SpectralBiclustering,
    SpectralClustering,
    SpectralCoclustering,
    affinity_propagation,
    cluster_optics_dbscan,
    cluster_optics_xi,
    compute_optics_graph,
    dbscan,
    estimate_bandwidth,
    k_means,
    kmeans_plusplus,
    mean_shift,
    spectral_clustering,
    ward_tree,
)
from sklearn.datasets import make_biclusters, make_blobs
from sklearn.metrics.pairwise import rbf_kernel

# 12 points in 3 groups.
X, y_true = make_blobs(n_samples=12, centers=3, cluster_std=0.5, random_state=0)
y_true  # => array([1, 0, 2, 0, 0, 1, 1, 2, 0, 2, 2, 1])

####################################################
## 1. KMeans
####################################################

# KMeans finds n_clusters centers. Set random_state for the same result.
# init="k-means++" (the default) selects good start centers.
# n_init="auto" runs 1 time with "k-means++" and 10 times with "random".
kmeans = KMeans(n_clusters=3, random_state=0)
kmeans.fit(X)  # => KMeans(n_clusters=3, random_state=0)
kmeans.labels_  # => array([0, 1, 2, 1, 1, 0, 0, 2, 1, 2, 2, 0], dtype=int32)
kmeans.cluster_centers_.round(2)  # => array([[ 2.02,  0.89],
#                                             [ 1.2 ,  4.53],
#                                             [-0.94,  2.8 ]])

# inertia_ is the sum of squared distances to the nearest center.
round(kmeans.inertia_, 3)  # => 4.976
kmeans.n_iter_  # => 2

# predict() gives the nearest center for new points.
kmeans.predict([[0.0, 4.0], [2.0, 1.0]])  # => array([1, 0], dtype=int32)

# transform() gives the distance to each center. score() is -inertia.
kmeans.transform(X[:1]).round(2)  # => array([[0.79, 4.07, 4.25]])
round(kmeans.score(X), 3)  # => -4.976

# fit_predict() does fit() and returns labels_.
labels = KMeans(n_clusters=3, random_state=0).fit_predict(X)
labels  # => array([0, 1, 2, 1, 1, 0, 0, 2, 1, 2, 2, 0], dtype=int32)

# algorithm="elkan" can be faster on well-separated clusters.
KMeans(n_clusters=3, algorithm="elkan", random_state=0).fit(X).n_iter_  # => 2

# MiniBatchKMeans uses small batches. Use it for large data.
mini = MiniBatchKMeans(n_clusters=3, batch_size=6, random_state=0)
mini.fit(X).labels_  # => array([2, 1, 0, 1, 1, 2, 2, 0, 1, 0, 0, 2], dtype=int32)

# partial_fit() learns from one batch at a time.
mini = MiniBatchKMeans(n_clusters=3, random_state=0)
mini.partial_fit(X[:6]).partial_fit(X[6:]).cluster_centers_.shape  # => (3, 2)

# BisectingKMeans splits one cluster in two at each step.
# bisecting_strategy can be "biggest_inertia" (default) or "largest_cluster".
bisect = BisectingKMeans(n_clusters=3, random_state=0)
bisect.fit_predict(X)  # => array([0, 2, 2, 2, 2, 0, 0, 1, 2, 1, 1, 0], dtype=int32)

####################################################
## 2. Density-based clustering
####################################################

# DBSCAN: a core point has min_samples points within eps. Noise gets -1.
db = DBSCAN(eps=1.0, min_samples=3)
db.fit_predict(X)  # => array([ 0,  1, -1,  1,  1,  0, -1,  2,  1,  2,  2,  0])
db.core_sample_indices_[:5]  # => array([0, 1, 3, 4, 5])

# A smaller eps gives more noise.
labels = DBSCAN(eps=0.3, min_samples=3).fit_predict(X)
labels  # => array([-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1])

# HDBSCAN does not need eps. min_cluster_size is the smallest cluster.
# Set copy explicitly: its default changes from False to True in 1.10.
hdb = HDBSCAN(min_cluster_size=3, copy=True)
hdb.fit_predict(X)  # => array([1, 0, 2, 0, 0, 1, 1, 2, 0, 2, 2, 1])
hdb.probabilities_.round(2)[:4]  # => array([1.  , 1.  , 1.  , 0.81])

# store_centers="centroid" or "medoid" stores one center for each cluster.
hdb_centers = HDBSCAN(min_cluster_size=3, store_centers="centroid", copy=True)
hdb_centers.fit(X).centroids_.shape  # => (3, 2)

# dbscan_clustering() gives a DBSCAN result from a fitted HDBSCAN.
labels = hdb.dbscan_clustering(cut_distance=1.0, min_cluster_size=3)
labels  # => array([ 0,  1, -1,  1,  1,  0, -1, -1,  1, -1, -1,  0])

# OPTICS orders the points by reachability. cluster_method="xi" (default)
# or "dbscan" (then set eps).
optics = OPTICS(min_samples=3)
optics.fit_predict(X)  # => array([ 0,  2,  1,  2,  2,  0, -1,  1,  2,  1,  1,  0])
optics.ordering_[:6]  # => array([ 0,  5, 11,  6, 10,  7])
labels = OPTICS(min_samples=3, cluster_method="dbscan", eps=1.0).fit_predict(X)
labels  # => array([ 0,  2, -1,  2,  2,  0, -1, -1,  2,  1, -1,  0])

####################################################
## 3. Hierarchical clustering
####################################################

# AgglomerativeClustering merges the nearest clusters, from the bottom up.
# linkage can be "ward" (default), "complete", "average", or "single".
agglo = AgglomerativeClustering(n_clusters=3)
agglo.fit_predict(X)  # => array([0, 2, 1, 2, 2, 0, 0, 1, 2, 1, 1, 0])
labels = AgglomerativeClustering(n_clusters=3, linkage="single").fit_predict(X)
labels  # => array([0, 1, 2, 1, 1, 0, 0, 2, 1, 2, 2, 0])

# distance_threshold stops the merges at a distance. Set n_clusters=None.
tree = AgglomerativeClustering(n_clusters=None, distance_threshold=3.0)
tree.fit(X).n_clusters_  # => np.int64(3)

# compute_distances=True stores the merge distances in distances_.
agglo = AgglomerativeClustering(n_clusters=3, compute_distances=True).fit(X)
agglo.children_[:2]  # => array([[1, 4],
#                                [7, 9]])
agglo.distances_[:2].round(3)  # => array([0.166, 0.495])

# Birch builds a tree of subclusters. Use it for large data.
birch = Birch(n_clusters=3, threshold=0.5)
birch.fit_predict(X)  # => array([0, 2, 1, 2, 2, 0, 0, 1, 2, 1, 1, 0])

# FeatureAgglomeration groups similar features (columns), not samples.
features = np.c_[X, X[:, 0] + 0.01, X[:, 1] * 2]
merger = FeatureAgglomeration(n_clusters=2)
merger.fit(features).labels_  # => array([1, 0, 1, 0])
merger.transform(features).shape  # => (12, 2)

####################################################
## 4. Other clustering estimators
####################################################

# MeanShift finds the modes of the density. It finds the number of clusters.
# estimate_bandwidth() gives a good bandwidth from the data.
bandwidth = estimate_bandwidth(X, quantile=0.3)
round(float(bandwidth), 3)  # => 0.843
shift = MeanShift(bandwidth=bandwidth)
shift.fit_predict(X)  # => array([1, 0, 4, 0, 0, 1, 3, 2, 0, 2, 2, 1])

# AffinityPropagation selects exemplars from the samples.
# preference controls the number of clusters (smaller gives fewer).
propagation = AffinityPropagation(random_state=0)
propagation.fit_predict(X)  # => array([2, 0, 1, 0, 0, 2, 2, 1, 0, 1, 1, 2])
propagation.cluster_centers_indices_  # => array([ 4,  9, 11])

# SpectralClustering uses the eigenvectors of an affinity matrix.
# Use it for clusters that are not convex. affinity="nearest_neighbors" or "rbf".
spectral = SpectralClustering(n_clusters=3, random_state=0)
spectral.fit_predict(X)  # => array([0, 1, 2, 1, 1, 0, 0, 2, 1, 2, 2, 0], dtype=int32)

####################################################
## 5. Biclustering
####################################################

# Biclustering finds groups of rows and columns together.
data, rows, columns = make_biclusters((6, 6), n_clusters=2, noise=0.1, random_state=0)
cocluster = SpectralCoclustering(n_clusters=2, random_state=0).fit(data)
cocluster.row_labels_  # => array([1, 0, 0, 1, 0, 1], dtype=int32)
cocluster.column_labels_  # => array([0, 1, 1, 0, 0, 1], dtype=int32)
cocluster.biclusters_[0].shape  # => (2, 6)

# SpectralBiclustering finds a checkerboard structure.
# n_clusters can be one int or a tuple (n_row_clusters, n_column_clusters).
bicluster = SpectralBiclustering(n_clusters=(2, 2), random_state=0).fit(data)
bicluster.row_labels_  # => array([0, 1, 1, 0, 1, 0], dtype=int32)

####################################################
## 6. Functions
####################################################

# Most estimators have a function version that returns arrays.
centers, labels, inertia = k_means(X, n_clusters=3, random_state=0)
labels  # => array([0, 1, 2, 1, 1, 0, 0, 2, 1, 2, 2, 0], dtype=int32)

# kmeans_plusplus() gives only the start centers and their indices.
start_centers, indices = kmeans_plusplus(X, n_clusters=3, random_state=0)
indices  # => array([6, 4, 7])

core_samples, labels = dbscan(X, eps=1.0, min_samples=3)
labels  # => array([ 0,  1, -1,  1,  1,  0, -1,  2,  1,  2,  2,  0])

cluster_centers, labels = mean_shift(X, bandwidth=bandwidth)
labels  # => array([1, 0, 4, 0, 0, 1, 3, 2, 0, 2, 2, 1])

# affinity_propagation() takes a similarity matrix, not X.
similarity = -np.square(X[:, None] - X[None, :]).sum(axis=2)
centers_indices, labels = affinity_propagation(similarity, random_state=0)
centers_indices  # => array([ 4,  9, 11])

# spectral_clustering() takes an affinity matrix.
labels = spectral_clustering(rbf_kernel(X), n_clusters=3, random_state=0)
labels  # => array([0, 1, 2, 1, 1, 0, 0, 2, 1, 2, 2, 0], dtype=int32)

# ward_tree() returns the merge tree of Ward clustering.
children, n_connected_components, n_leaves, parents = ward_tree(X)
children[:2]  # => array([[1, 4],
#                         [7, 9]])
n_leaves  # => 12

# The OPTICS steps as functions.
ordering, core_distances, reachability, predecessor = compute_optics_graph(
    X,
    min_samples=3,
    max_eps=np.inf,
    metric="minkowski",
    p=2,
    metric_params=None,
    algorithm="auto",
    leaf_size=30,
    n_jobs=None,
)
cluster_optics_dbscan(
    reachability=reachability,
    core_distances=core_distances,
    ordering=ordering,
    eps=1.0,
)  # => array([ 0,  2, -1,  2,  2,  0, -1, -1,  2,  1, -1,  0])
labels, clusters = cluster_optics_xi(
    reachability=reachability,
    predecessor=predecessor,
    ordering=ordering,
    min_samples=3,
)
labels  # => array([ 0,  2,  1,  2,  2,  0, -1,  1,  2,  1,  1,  0])

####################################################
## 7. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.cluster.html
# - User guide: https://scikit-learn.org/1.9/modules/clustering.html
# - Biclustering: https://scikit-learn.org/1.9/modules/biclustering.html

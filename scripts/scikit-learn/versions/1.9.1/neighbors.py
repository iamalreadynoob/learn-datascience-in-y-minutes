"""Learn sklearn.neighbors in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.neighbors

sklearn.neighbors finds the nearest samples of a point. Use it for k-nearest
neighbors classification and regression, for density estimation, and for
outlier detection. The tree structures (KD tree, ball tree) make the search
fast.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.neighbors import (
    VALID_METRICS,
    BallTree,
    KDTree,
    KernelDensity,
    KNeighborsClassifier,
    KNeighborsRegressor,
    KNeighborsTransformer,
    LocalOutlierFactor,
    NearestCentroid,
    NearestNeighbors,
    NeighborhoodComponentsAnalysis,
    RadiusNeighborsClassifier,
    RadiusNeighborsRegressor,
    RadiusNeighborsTransformer,
    kneighbors_graph,
    radius_neighbors_graph,
    sort_graph_by_row_values,
)

X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [5.0, 5.0], [6.0, 5.0]])
y = np.array([0, 0, 0, 1, 1])
X_iris, y_iris = load_iris(return_X_y=True)

####################################################
## 1. Find the nearest neighbors
####################################################

# NearestNeighbors finds the neighbors. It does not predict.
nn = NearestNeighbors(n_neighbors=2).fit(X)
distances, indices = nn.kneighbors([[0.2, 0.1]])
indices  # => array([[0, 1]])
distances.round(3)  # => array([[0.224, 0.806]])

# With no X, kneighbors() uses the training points, without the point itself.
nn.kneighbors(n_neighbors=1, return_distance=False).ravel()  # => array([1, 0, 0, 4, 3])

# radius_neighbors() finds all the neighbors within radius.
distances, indices = nn.radius_neighbors([[0.0, 0.0]], radius=1.0)
sorted(indices[0].tolist())  # => [0, 1, 2]

# The graph methods give a sparse matrix. mode="distance" stores distances.
nn.kneighbors_graph(X[:2], n_neighbors=2).toarray()  # => array([[1., 1., 0., 0., 0.],
#                                                                [1., 1., 0., 0., 0.]])
nn.radius_neighbors_graph(X[:1], radius=1.0, mode="distance").toarray()  # =>
# array([[0., 1., 1., 0., 0.]])

# algorithm: "auto" (default), "ball_tree", "kd_tree", or "brute".
# metric: "minkowski" (default, with p=2 it is Euclidean), "manhattan", ...
NearestNeighbors(algorithm="brute", metric="cosine").fit(X[1:]).n_samples_fit_  # => 4
"haversine" in VALID_METRICS["ball_tree"]  # => True

####################################################
## 2. Classification and regression
####################################################

# KNeighborsClassifier uses the vote of the k nearest neighbors.
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_iris, y_iris)  # => KNeighborsClassifier(n_neighbors=3)
knn.predict(X_iris[[0, 50, 100]])  # => array([0, 1, 2])
knn.predict_proba(X_iris[[70]])  # => array([[0.        , 0.33333333, 0.66666667]])
round(knn.score(X_iris, y_iris), 3)  # => 0.96
knn.kneighbors(X_iris[:1], return_distance=False)  # => array([[ 0, 17,  4]])
knn.kneighbors_graph(X_iris[:1]).nnz  # => 3

# weights="distance" gives more weight to nearer neighbors.
weighted = KNeighborsClassifier(n_neighbors=10, weights="distance").fit(X_iris, y_iris)
weighted.predict_proba(X_iris[[70]]).round(3)  # => array([[0., 1., 0.]])

# KNeighborsRegressor uses the mean of the neighbors.
reg = KNeighborsRegressor(n_neighbors=2).fit(X, [1.0, 2.0, 3.0, 10.0, 12.0])
reg.predict([[0.5, 0.0], [5.5, 5.0]])  # => array([ 1.5, 11. ])
round(reg.score(X, [1.0, 2.0, 3.0, 10.0, 12.0]), 3)  # => 0.965

# The radius versions use all the neighbors within radius.
# outlier_label gives the label for points with no neighbors, for example
# "most_frequent". A label that is not a class gives a UserWarning.
radius_clf = RadiusNeighborsClassifier(radius=2.0, outlier_label="most_frequent").fit(
    X,
    y,
)
radius_clf.predict([[0.5, 0.5], [20.0, 20.0]])  # => array([0, 0])
radius_clf.predict_proba([[0.5, 0.5]])  # => array([[1., 0.]])
round(radius_clf.score(X, y), 3)  # => 1.0
radius_reg = RadiusNeighborsRegressor(radius=2.0).fit(X, [1.0, 2.0, 3.0, 10.0, 12.0])
radius_reg.predict([[0.0, 0.0]])  # => array([2.])
round(radius_reg.score(X, [1.0, 2.0, 3.0, 10.0, 12.0]), 3)  # => 0.96

# NearestCentroid uses the nearest class mean. shrink_threshold shrinks
# the centroids. priors="uniform" (default) or "empirical".
centroid = NearestCentroid().fit(X_iris, y_iris)
centroid.centroids_.round(1)  # => array([[5. , 3.4, 1.5, 0.2],
#                                         [5.9, 2.8, 4.3, 1.3],
#                                         [6.6, 3. , 5.6, 2. ]])
centroid.predict(X_iris[[0, 50, 100]])  # => array([0, 2, 2])
centroid.decision_function(X_iris[:1]).round(1)  # => array([[  -2.3,  -83.9, -185.7]])
centroid.predict_proba(X_iris[:1]).round(3)  # => array([[1., 0., 0.]])
centroid.predict_log_proba(X_iris[:1]).round(1)  # => array([[   0. ,  -81.5, -183.3]])
round(centroid.score(X_iris, y_iris), 3)  # => 0.927

####################################################
## 3. Learn a distance: NCA
####################################################

# NeighborhoodComponentsAnalysis learns a linear transform that makes
# k-nearest neighbors better. n_components can also reduce the dimension.
nca = NeighborhoodComponentsAnalysis(n_components=2, random_state=0)
nca.fit_transform(X_iris, y_iris).shape  # => (150, 2)
nca.transform(X_iris[:1]).shape  # => (1, 2)
nca.components_.shape  # => (2, 4)
nca.get_feature_names_out()  # => array(['neighborhoodcomponentsanalysis0',
#                                      'neighborhoodcomponentsanalysis1'], dtype=object)

####################################################
## 4. Density and outliers
####################################################

# KernelDensity estimates the density. score_samples() gives the log density.
# kernel: "gaussian" (default), "tophat", "epanechnikov", "exponential", ...
kde = KernelDensity(kernel="gaussian", bandwidth=0.5).fit(X)
np.exp(kde.score_samples([[0.0, 0.0], [3.0, 3.0]])).round(4)  # =>
# array([0.1618, 0.    ])
round(kde.score(X), 3)  # => np.float64(-9.526)

# bandwidth can also be "scott" or "silverman".
round(KernelDensity(bandwidth="scott").fit(X).bandwidth_, 3)  # => 0.765

# sample() draws new points from the density.
kde.sample(3, random_state=0).shape  # => (3, 2)

# LocalOutlierFactor compares the local density of a point with its
# neighbors. fit_predict() gives -1 for outliers.
X_out = np.vstack([X_iris[:50, :2], [[8.0, 1.0]]])
lof = LocalOutlierFactor(n_neighbors=10)
lof.fit_predict(X_out)[-3:]  # => array([ 1,  1, -1])
lof.negative_outlier_factor_[-1].round(2)  # => np.float64(-12.33)

# novelty=True fits on clean data and predicts on new data.
novelty = LocalOutlierFactor(n_neighbors=10, novelty=True).fit(X_iris[:50, :2])
novelty.predict([[5.0, 3.4], [8.0, 1.0]])  # => array([ 1, -1])
novelty.decision_function([[8.0, 1.0]]).round(2)  # => array([-10.83])
novelty.score_samples([[8.0, 1.0]]).round(2)  # => array([-12.33])
novelty.kneighbors([[8.0, 1.0]], n_neighbors=1)[1]  # => array([[36]])
novelty.kneighbors_graph([[8.0, 1.0]], n_neighbors=1).shape  # => (1, 50)

####################################################
## 5. Trees
####################################################

# KDTree and BallTree find neighbors fast. KDTree is good for few
# dimensions. BallTree is good for more dimensions and more metrics.
tree = KDTree(X, leaf_size=2)
distances, indices = tree.query([[0.1, 0.1]], k=2)
indices  # => array([[0, 2]])

# query_radius() gives the neighbors within r. count_only=True counts them.
tree.query_radius([[0.0, 0.0]], r=1.0, count_only=True)  # => array([3])

ball = BallTree(X, metric="manhattan")
ball.query([[5.0, 4.0]], k=1, return_distance=False)  # => array([[3]])

# kernel_density() and two_point_correlation() are fast tree methods.
ball.kernel_density([[0.0, 0.0]], h=1.0).round(3)  # => array([0.352])
ball.two_point_correlation([[0.0, 0.0]], r=[1.0, 10.0])  # => array([3, 4])

# get_arrays() gives the data and the tree. get_tree_stats() gives counts.
tree.get_arrays()[0].shape  # => (5, 2)
tree.get_tree_stats()  # => (0, 2, 1)

# get_n_calls() counts the distance calls. reset_n_calls() sets it to 0.
tree.reset_n_calls()
tree.query([[0.0, 0.0]], k=1)
tree.get_n_calls() > 0  # => True

####################################################
## 6. Neighbor graphs
####################################################

# kneighbors_graph() and radius_neighbors_graph() are function versions.
kneighbors_graph(X, n_neighbors=1, include_self=False).toarray()[0]  # =>
# array([0., 1., 0., 0., 0.])
radius_neighbors_graph(X, radius=1.5, mode="distance").toarray()[0]  # =>
# array([0., 1., 1., 0., 0.])

# The transformers give precomputed graphs for a pipeline, for example with
# metric="precomputed" in the next step.
KNeighborsTransformer(n_neighbors=2, mode="distance").fit_transform(X).shape  # =>
# (5, 5)
RadiusNeighborsTransformer(radius=1.5).fit_transform(X).nnz  # => 13

# sort_graph_by_row_values() sorts each row of a sparse distance graph.
graph = kneighbors_graph(X, n_neighbors=2, mode="distance")
sort_graph_by_row_values(graph, warn_when_not_sorted=False).shape  # => (5, 5)

####################################################
## 7. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.neighbors.html
# - User guide: https://scikit-learn.org/1.9/modules/neighbors.html
# - Density estimation: https://scikit-learn.org/1.9/modules/density.html

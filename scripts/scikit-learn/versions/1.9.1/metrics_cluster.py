"""Learn sklearn.metrics.cluster in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.metrics.cluster

The clustering metrics of sklearn.metrics score the result of a clustering.
If you know the true groups, compare the labels with ARI, NMI, or the
V-measure. If you do not know them, use the silhouette, Calinski-Harabasz,
or Davies-Bouldin score. All the functions are also in sklearn.metrics.

Install:
    pip install scikit-learn==1.9.1
"""

import warnings

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    completeness_score,
    consensus_score,
    davies_bouldin_score,
    fowlkes_mallows_score,
    homogeneity_completeness_v_measure,
    homogeneity_score,
    mutual_info_score,
    normalized_mutual_info_score,
    rand_score,
    silhouette_samples,
    silhouette_score,
    v_measure_score,
)
from sklearn.metrics.cluster import contingency_matrix, entropy, pair_confusion_matrix

labels_true = [0, 0, 0, 1, 1, 1]
labels_pred = [1, 1, 0, 0, 2, 2]

####################################################
## 1. Compare with the true labels
####################################################

# The names of the clusters do not matter, only the groups.
adjusted_rand_score([0, 0, 1, 1], [1, 1, 0, 0])  # => 1.0

# rand_score() is the fraction of sample pairs with the same decision.
# adjusted_rand_score() (ARI) corrects it for chance: 0 is random, 1 is best.
round(rand_score(labels_true, labels_pred), 3)  # => 0.667
round(adjusted_rand_score(labels_true, labels_pred), 3)  # => 0.242

# The mutual information scores. AMI corrects for chance.
# average_method: "arithmetic" (default), "min", "geometric", or "max".
round(mutual_info_score(labels_true, labels_pred), 3)  # => 0.462
round(normalized_mutual_info_score(labels_true, labels_pred), 3)  # => 0.516
round(adjusted_mutual_info_score(labels_true, labels_pred), 3)  # => 0.299

# Homogeneity: each cluster has only one class.
# Completeness: each class is in only one cluster.
# The V-measure is their harmonic mean. beta gives more weight to one.
round(homogeneity_score(labels_true, labels_pred), 3)  # => 0.667
round(completeness_score(labels_true, labels_pred), 3)  # => 0.421
round(v_measure_score(labels_true, labels_pred), 3)  # => 0.516
np.round(homogeneity_completeness_v_measure(labels_true, labels_pred), 3)  # =>
# array([0.667, 0.421, 0.516])

# fowlkes_mallows_score() is the geometric mean of the pairwise precision
# and recall.
round(fowlkes_mallows_score(labels_true, labels_pred), 3)  # => 0.471

####################################################
## 2. Contingency tables
####################################################

# contingency_matrix(): rows are the true classes, columns are the clusters.
contingency_matrix(labels_true, labels_pred)  # => array([[1, 2, 0],
#                                                         [1, 0, 2]])

# sparse=True gives a sparse matrix. Use it for many clusters.
type(contingency_matrix(labels_true, labels_pred, sparse=True)).__name__  # =>
# 'csr_matrix'

# pair_confusion_matrix() counts the sample pairs: [[TN, FP], [FN, TP]].
pair_confusion_matrix(labels_true, labels_pred)  # => array([[16,  2],
#                                                            [ 8,  4]])

# Deprecated in 1.8 (removed in 1.10): entropy(). It gives a FutureWarning.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    round(float(entropy(labels_true)), 3)  # => 0.693
caught[0].category.__name__  # => 'FutureWarning'

####################################################
## 3. Scores with no true labels
####################################################

X, _ = make_blobs(n_samples=60, centers=3, cluster_std=0.8, random_state=0)
labels = KMeans(n_clusters=3, random_state=0).fit_predict(X)

# silhouette_score() is between -1 and 1. Greater is better.
# metric can be any distance. sample_size uses a random subset (faster).
round(silhouette_score(X, labels), 3)  # => 0.55
round(silhouette_score(X, labels, metric="manhattan"), 3)  # => 0.531
round(silhouette_score(X, labels, sample_size=30, random_state=0), 3)  # => 0.564

# silhouette_samples() gives the silhouette of each sample.
silhouette_samples(X, labels)[:3].round(3)  # => array([0.526, 0.574, 0.643])

# calinski_harabasz_score(): greater is better.
# davies_bouldin_score(): smaller is better (0 is best).
round(calinski_harabasz_score(X, labels), 1)  # => 109.0
round(davies_bouldin_score(X, labels), 3)  # => 0.616

# Use them to select the number of clusters.
scores = {
    k: silhouette_score(X, KMeans(n_clusters=k, random_state=0).fit_predict(X))
    for k in range(2, 6)
}
max(scores, key=lambda k: scores[k])  # => 3

####################################################
## 4. Biclustering
####################################################

# consensus_score() compares two sets of biclusters. A bicluster is a pair
# (rows, columns) of bool masks. 1 means the same biclusters.
rows = np.array([[True, True, False], [False, False, True]])
columns = np.array([[True, False], [False, True]])
consensus_score((rows, columns), (rows[::-1], columns[::-1]))  # => 1.0

####################################################
## 5. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.metrics.html
# - Clustering metrics: https://scikit-learn.org/1.9/modules/clustering.html#clustering-performance-evaluation
# - Biclustering metrics: https://scikit-learn.org/1.9/modules/biclustering.html#biclustering-evaluation

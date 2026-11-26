"""Learn imblearn.under_sampling in Y minutes.

Module: imbalanced-learn 0.14.2
Part:   imblearn.under_sampling

imblearn.under_sampling removes samples from the large classes. Some samplers
select samples at random or with rules. Other samplers remove noisy samples
near the class border. Use under-sampling when you have many samples.

Install:
    pip install imbalanced-learn==0.14.2
"""

import numpy as np
from imblearn.under_sampling import (
    AllKNN,
    ClusterCentroids,
    CondensedNearestNeighbour,
    EditedNearestNeighbours,
    InstanceHardnessThreshold,
    NearMiss,
    NeighbourhoodCleaningRule,
    OneSidedSelection,
    RandomUnderSampler,
    RepeatedEditedNearestNeighbours,
    TomekLinks,
)
from sklearn.cluster import MiniBatchKMeans
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

# Three classes with 10%, 30%, and 60% of the samples.
X, y = make_classification(
    n_samples=300,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    n_classes=3,
    n_clusters_per_class=1,
    weights=[0.1, 0.3, 0.6],
    class_sep=0.8,
    random_state=0,
)
np.bincount(y)  # => array([ 30,  90, 180])

####################################################
## 1. RandomUnderSampler and the sampler API
####################################################

# fit_resample(X, y) returns the resampled X and y. By default, each class
# gets the number of samples of the smallest class.
rus = RandomUnderSampler(random_state=0)
X_res, y_res = rus.fit_resample(X, y)
X_res.shape  # => (90, 2)
np.bincount(y_res)  # => array([30, 30, 30])

# sampling_strategy_ gives the number of samples to keep in each class.
rus.sampling_strategy_  # => OrderedDict({np.int64(1): np.int64(30),
#                                     np.int64(2): np.int64(30)})

# sample_indices_ gives the rows of X that the sampler kept.
rus.sample_indices_[:5]  # => array([14, 27, 37, 40, 52])

# replacement=True draws the samples with replacement. Thus some rows repeat.
with_replacement = RandomUnderSampler(replacement=True, random_state=0)
with_replacement.fit_resample(X, y)
np.unique(with_replacement.sample_indices_).size  # => 82

# A sampler keeps the feature names. It does not change the columns.
rus.n_features_in_  # => 2
rus.get_feature_names_out()  # => array(['x0', 'x1'], dtype=object)

# fit() only checks the data and computes sampling_strategy_. Use
# fit_resample() in all cases.
rus.fit(X, y)  # => RandomUnderSampler(random_state=0)

####################################################
## 2. The sampling_strategy parameter
####################################################

# A string selects the classes to resample:
# "majority", "not minority", "not majority", "all", or "auto".
# "auto" (the default) is "not minority" for under-sampling.
majority = RandomUnderSampler(sampling_strategy="majority", random_state=0)
np.bincount(majority.fit_resample(X, y)[1])  # => array([30, 90, 30])

# A dict gives the number of samples to keep for each class.
by_class = RandomUnderSampler(sampling_strategy={1: 50, 2: 60}, random_state=0)
np.bincount(by_class.fit_resample(X, y)[1])  # => array([30, 50, 60])

# A dict value cannot be more than the number of samples in the class.
# RandomUnderSampler(sampling_strategy={0: 31}).fit_resample(X, y)
# Raises ValueError: With under-sampling methods, the number of samples in a
# class should be less or equal to the original number of samples. ...


# A callable gets y and returns a dict.
def keep_half(target: np.ndarray) -> dict[int, int]:
    counts = np.bincount(target)
    return {1: int(counts[1] // 2), 2: int(counts[2] // 2)}


half = RandomUnderSampler(sampling_strategy=keep_half, random_state=0)
np.bincount(half.fit_resample(X, y)[1])  # => array([30, 45, 90])

# A float is the ratio minority / majority after resampling. Use a float
# only for binary targets. For more classes, use a dict.
y_binary = (y == 0).astype(int)
np.bincount(y_binary)  # => array([270,  30])
ratio = RandomUnderSampler(sampling_strategy=0.5, random_state=0)
np.bincount(ratio.fit_resample(X, y_binary)[1])  # => array([60, 30])

####################################################
## 3. Prototype generation: ClusterCentroids
####################################################

# ClusterCentroids replaces the samples of a class with KMeans centroids.
# Thus the new samples are not rows of X.
centroids = ClusterCentroids(random_state=0)
np.bincount(centroids.fit_resample(X, y)[1])  # => array([30, 30, 30])
centroids.estimator_  # => KMeans(n_clusters=np.int64(30), random_state=0)

# voting="auto" (the default) is "soft" for dense data: keep the centroids.
# voting="hard" keeps the real sample that is nearest to each centroid.
# Set estimator to use a different clustering model.
hard = ClusterCentroids(
    estimator=MiniBatchKMeans(n_init=1, random_state=0),
    voting="hard",
    random_state=0,
)
np.bincount(hard.fit_resample(X, y)[1])  # => array([30, 30, 30])
hard.voting_  # => 'hard'

####################################################
## 4. Controlled selection: NearMiss, InstanceHardnessThreshold
####################################################

# NearMiss keeps the samples of the large class that are near the small class.
# version=1 uses the mean distance to the nearest samples of the small class.
# version=2 uses the mean distance to the farthest samples of the small class.
# version=3 first keeps the n_neighbors_ver3 neighbors of each small-class
# sample. It can keep fewer samples than you ask for. Then it shows a
# UserWarning.
np.bincount(NearMiss(version=1).fit_resample(X, y)[1])  # => array([30, 30, 30])
np.bincount(NearMiss(version=2).fit_resample(X, y)[1])  # => array([30, 30, 30])
np.bincount(NearMiss(version=3).fit_resample(X, y)[1])  # => array([30, 29, 23])

# n_neighbors (default 3) sets the number of neighbors for the distances.
near_miss = NearMiss(n_neighbors=3).fit(X, y)
near_miss.fit_resample(X, y)[0].shape  # => (90, 2)
near_miss.nn_  # => NearestNeighbors(n_neighbors=3)

# InstanceHardnessThreshold removes the samples that a classifier predicts
# with a low probability. The default estimator is a random forest. cv sets
# the number of folds (default 5).
hardness = InstanceHardnessThreshold(
    estimator=LogisticRegression(),
    cv=5,
    random_state=0,
)
np.bincount(hardness.fit_resample(X, y)[1])  # => array([30, 30, 30])
hardness.estimator_  # => LogisticRegression(random_state=209652396)

####################################################
## 5. Cleaning: Tomek links and edited nearest neighbors
####################################################

# Cleaning samplers remove noisy samples. You cannot set the number of
# samples. sampling_strategy only selects the classes to clean.
# "auto" (the default) is "not minority".

# A Tomek link is a pair of nearest neighbors from two different classes.
# TomekLinks removes the sample of the link that is not in the minority.
tomek = TomekLinks()
np.bincount(tomek.fit_resample(X, y)[1])  # => array([ 30,  73, 164])

# sampling_strategy="all" also removes the minority samples of each link.
tomek_all = TomekLinks(sampling_strategy="all")
np.bincount(tomek_all.fit_resample(X, y)[1])  # => array([ 25,  73, 164])

# is_tomek() is a static method. It marks the samples of class_type that
# are in a Tomek link.
nearest = NearestNeighbors(n_neighbors=2).fit(X)
neighbor_index = nearest.kneighbors(X, return_distance=False)[:, 1]
TomekLinks.is_tomek(y, neighbor_index, class_type=[1, 2]).sum()  # => np.int64(33)

# EditedNearestNeighbours removes the samples that do not agree with their
# n_neighbors (default 3) neighbors.
# kind_sel="all" (the default) removes a sample if one neighbor disagrees.
# kind_sel="mode" removes a sample only if most neighbors disagree.
enn = EditedNearestNeighbours()
np.bincount(enn.fit_resample(X, y)[1])  # => array([ 30,  40, 136])
enn.nn_  # => NearestNeighbors(n_neighbors=4)
enn_mode = EditedNearestNeighbours(kind_sel="mode")
np.bincount(enn_mode.fit_resample(X, y)[1])  # => array([ 30,  60, 158])

# RepeatedEditedNearestNeighbours repeats ENN until no sample is removed,
# or until max_iter (default 100) runs. n_iter_ gives the number of runs.
renn = RepeatedEditedNearestNeighbours()
np.bincount(renn.fit_resample(X, y)[1])  # => array([ 30,  32, 131])
renn.n_iter_  # => 5

# AllKNN runs ENN with 1, 2, ..., n_neighbors neighbors. It stops if a
# class becomes the minority, except if allow_minority=True.
all_knn = AllKNN(n_neighbors=3, allow_minority=False)
np.bincount(all_knn.fit_resample(X, y)[1])  # => array([ 30,  38, 143])
all_knn.enn_  # => EditedNearestNeighbours()

####################################################
## 6. Condensed nearest neighbors and their variants
####################################################

# CondensedNearestNeighbour keeps the samples that a 1-NN classifier
# needs to classify the data correctly. It starts with n_seeds_S
# (default 1) random samples. It is slow on large datasets.
cnn = CondensedNearestNeighbour(random_state=0)
np.bincount(cnn.fit_resample(X, y)[1])  # => array([30, 17, 17])
cnn.estimators_  # => [KNeighborsClassifier(n_neighbors=1),
#                       KNeighborsClassifier(n_neighbors=1)]
cnn_3 = CondensedNearestNeighbour(n_neighbors=3, n_seeds_S=5, random_state=0)
np.bincount(cnn_3.fit_resample(X, y)[1])  # => array([30, 18, 12])

# OneSidedSelection uses one pass of CNN, then removes the Tomek links.
one_sided = OneSidedSelection(random_state=0)
np.bincount(one_sided.fit_resample(X, y)[1])  # => array([30, 65, 71])

# NeighbourhoodCleaningRule uses ENN, then removes the neighbors of the
# small-class samples. threshold_cleaning (default 0.5) selects the classes
# that it cleans.
ncr = NeighbourhoodCleaningRule()
np.bincount(ncr.fit_resample(X, y)[1])  # => array([ 30,  52, 158])
ncr.classes_to_clean_  # => [np.int64(2), np.int64(1)]
ncr.edited_nearest_neighbours_  # => EditedNearestNeighbours(kind_sel='mode')

# Give your own ENN with edited_nearest_neighbours.
custom_ncr = NeighbourhoodCleaningRule(
    edited_nearest_neighbours=EditedNearestNeighbours(n_neighbors=5),
)
np.bincount(custom_ncr.fit_resample(X, y)[1])  # => array([ 30,  26, 121])

####################################################
## 7. References
####################################################

# - API reference: https://imbalanced-learn.org/0.14/references/under_sampling.html
# - User guide: https://imbalanced-learn.org/0.14/under_sampling.html
# - RandomUnderSampler: https://imbalanced-learn.org/0.14/references/generated/imblearn.under_sampling.RandomUnderSampler.html

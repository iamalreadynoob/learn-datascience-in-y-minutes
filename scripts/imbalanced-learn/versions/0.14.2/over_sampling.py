"""Learn imblearn.over_sampling in Y minutes.

Module: imbalanced-learn 0.14.2
Part:   imblearn.over_sampling

imblearn.over_sampling adds samples to the small classes. RandomOverSampler
copies samples. SMOTE and its variants make new synthetic samples between
neighbors. Use over-sampling when the small classes have few samples.

Install:
    pip install imbalanced-learn==0.14.2
"""

import numpy as np
from imblearn.over_sampling import (
    ADASYN,
    SMOTE,
    SMOTEN,
    SMOTENC,
    SVMSMOTE,
    BorderlineSMOTE,
    KMeansSMOTE,
    RandomOverSampler,
)
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.datasets import make_classification
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC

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
## 1. RandomOverSampler
####################################################

# By default, each class gets the number of samples of the largest class.
ros = RandomOverSampler(random_state=0)
X_res, y_res = ros.fit_resample(X, y)
X_res.shape  # => (540, 2)
np.bincount(y_res)  # => array([180, 180, 180])

# sampling_strategy_ gives the number of samples to add to each class.
ros.sampling_strategy_  # => OrderedDict({np.int64(0): np.int64(150),
#                                     np.int64(1): np.int64(90)})

# sample_indices_ gives the rows of X that the sampler copied.
ros.sample_indices_[-3:]  # => array([129, 287, 213])

# sparse input gives sparse output in the CSR format.
X_sparse = ros.fit_resample(sparse.csr_matrix(X), y)[0]
X_sparse.format, X_sparse.shape  # => ('csr', (540, 2))

# shrinkage adds small noise to the copies (a smoothed bootstrap). Thus the
# new samples are not exact copies. Give a float, or a dict for each class.
smoothed = RandomOverSampler(shrinkage=0.5, random_state=0)
X_smooth, y_smooth = smoothed.fit_resample(X, y)
smoothed.shrinkage_  # => {np.int64(0): 0.5, np.int64(1): 0.5}
bool(np.isin(X_smooth[-1], X).all())  # => False

####################################################
## 2. The sampling_strategy parameter
####################################################

# A string selects the classes to resample:
# "minority", "not minority", "not majority", "all", or "auto".
# "auto" (the default) is "not majority" for over-sampling.
minority = RandomOverSampler(sampling_strategy="minority", random_state=0)
np.bincount(minority.fit_resample(X, y)[1])  # => array([180,  90, 180])

# A dict gives the number of samples that each class has after resampling.
by_class = RandomOverSampler(sampling_strategy={0: 100, 1: 120}, random_state=0)
np.bincount(by_class.fit_resample(X, y)[1])  # => array([100, 120, 180])

# A float is the ratio minority / majority after resampling. Use a float
# only for binary targets.
y_binary = (y == 0).astype(int)
ratio = RandomOverSampler(sampling_strategy=0.5, random_state=0)
np.bincount(ratio.fit_resample(X, y_binary)[1])  # => array([270, 135])

####################################################
## 3. SMOTE and ADASYN
####################################################

# SMOTE puts each new sample on the line between a small-class sample and
# one of its k_neighbors (default 5) nearest neighbors of the same class.
smote = SMOTE(k_neighbors=5, random_state=0)
X_smote, y_smote = smote.fit_resample(X, y)
np.bincount(y_smote)  # => array([180, 180, 180])
X_smote[-1].round(3)  # => array([-0.254, -0.378])

# nn_k_ is the fitted neighbors model. It has k_neighbors + 1 neighbors,
# because the nearest neighbor of a sample is the sample itself.
smote.nn_k_  # => NearestNeighbors(n_neighbors=6)

# k_neighbors can also be a neighbors object.
custom_nn = SMOTE(k_neighbors=NearestNeighbors(n_neighbors=4), random_state=0)
custom_nn.fit_resample(X, y)
custom_nn.nn_k_  # => NearestNeighbors(n_neighbors=4)

# A class needs more than k_neighbors samples.
# SMOTE().fit_resample(X[:8], [0, 0, 0, 0, 0, 1, 1, 1])
# Raises ValueError: Expected n_neighbors <= n_samples_fit, but n_neighbors = 6,
# n_samples_fit = 3, n_samples = 3

# ADASYN makes more samples near the samples that are hard to learn.
# The number of samples is not always exact.
adasyn = ADASYN(n_neighbors=5, random_state=0)
np.bincount(adasyn.fit_resample(X, y)[1])  # => array([180, 184, 180])
adasyn.nn_  # => NearestNeighbors(n_neighbors=6)

####################################################
## 4. SMOTE variants near the class border
####################################################

# BorderlineSMOTE uses only the small-class samples near the class border.
# m_neighbors (default 10) finds these samples. kind="borderline-1" (the
# default) interpolates with the same class. "borderline-2" also uses the
# other classes.
borderline = BorderlineSMOTE(kind="borderline-2", m_neighbors=10, random_state=0)
np.bincount(borderline.fit_resample(X, y)[1])  # => array([180, 180, 180])
borderline.nn_m_  # => NearestNeighbors(n_neighbors=11)

# SVMSMOTE uses the support vectors of an SVM to find the border.
# out_step (default 0.5) sets the step to extrapolate away from the border.
svm_smote = SVMSMOTE(random_state=0)
np.bincount(svm_smote.fit_resample(X, y)[1])  # => array([180, 180, 180])
svm_smote.svm_estimator_  # => SVC(random_state=0)

# Set svm_estimator to use a different SVM.
linear_smote = SVMSMOTE(svm_estimator=SVC(kernel="linear"), out_step=0.3)
np.bincount(linear_smote.fit_resample(X, y)[1])  # => array([180, 180, 180])

####################################################
## 5. KMeansSMOTE
####################################################

# KMeansSMOTE clusters the data first. Then it uses SMOTE only in the
# clusters with many small-class samples.
X_two, y_two = make_classification(
    n_samples=500,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    n_clusters_per_class=1,
    weights=[0.9, 0.1],
    class_sep=1.0,
    random_state=0,
)
np.bincount(y_two)  # => array([448,  52])

# The default k_neighbors is 2. The default clustering is MiniBatchKMeans.
kmeans_smote = KMeansSMOTE(random_state=0)
np.bincount(kmeans_smote.fit_resample(X_two, y_two)[1])  # => array([448, 449])
kmeans_smote.kmeans_estimator_  # => MiniBatchKMeans(random_state=0)
kmeans_smote.nn_k_  # => NearestNeighbors(n_neighbors=3)

# kmeans_estimator is the number of clusters or a clustering object.
# cluster_balance_threshold selects the clusters that SMOTE uses.
# density_exponent (default "auto") weights the sparse clusters.
custom_kmeans = KMeansSMOTE(
    kmeans_estimator=MiniBatchKMeans(n_clusters=5, n_init=1, random_state=0),
    cluster_balance_threshold=0.1,
    density_exponent="auto",
    random_state=0,
)
np.bincount(custom_kmeans.fit_resample(X_two, y_two)[1])  # => array([448, 449])
custom_kmeans.cluster_balance_threshold_  # => 0.1

####################################################
## 6. Categorical features: SMOTENC and SMOTEN
####################################################

# SMOTE needs numbers only. SMOTENC handles a mix of continuous and
# categorical features. Column 2 is a category code.
rng = np.random.default_rng(0)
X_mixed = np.column_stack([X, rng.integers(0, 3, size=300)])

# categorical_features is a list of column indices, a boolean mask, or the
# column names. "auto" (the default) needs a pandas DataFrame with
# "category" columns.
smote_nc = SMOTENC(categorical_features=[2], random_state=0)
X_nc, y_nc = smote_nc.fit_resample(X_mixed, y)
np.bincount(y_nc)  # => array([180, 180, 180])

# A new sample takes the most frequent category of its neighbors.
X_nc[-1].round(3)  # => array([-0.392, -0.288,  2.   ])
smote_nc.categorical_features_  # => array([2])
smote_nc.continuous_features_  # => array([0, 1])
smote_nc.categorical_encoder_  # => OneHotEncoder(dtype=dtype('float64'),
#                                                handle_unknown='ignore')

# categorical_encoder sets the encoder of the categorical features.
custom_encoder = SMOTENC(
    categorical_features=[2],
    categorical_encoder=OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    random_state=0,
)
np.bincount(custom_encoder.fit_resample(X_mixed, y)[1])  # => array([180, 180, 180])

# The encoder must keep one column for each category.
# Changed in 0.14.2: a clear error replaces an opaque NumPy error.
# SMOTENC(
#     categorical_features=[2], categorical_encoder=OneHotEncoder(drop="first")
# ).fit_resample(X_mixed, y)
# Raises ValueError: SMOTENC requires a one-hot encoding with one column per
# category for the categorical features. ...

# SMOTEN handles data with categorical features only. It uses the value
# difference metric to find the neighbors.
X_cat = np.column_stack(
    [
        rng.choice(["red", "green", "blue"], size=40),
        rng.choice(["S", "M", "L"], size=40),
    ],
)
y_cat = np.array([0] * 30 + [1] * 10)
smote_n = SMOTEN(random_state=0)
X_n, y_n = smote_n.fit_resample(X_cat, y_cat)
np.bincount(y_n)  # => array([30, 30])
X_n[-1]  # => array(['red', 'L'], dtype='<U5')
smote_n.categorical_encoder_  # => OrdinalEncoder(dtype=<class 'numpy.int32'>)

####################################################
## 7. References
####################################################

# - API reference: https://imbalanced-learn.org/0.14/references/over_sampling.html
# - User guide: https://imbalanced-learn.org/0.14/over_sampling.html
# - Release notes 0.14: https://imbalanced-learn.org/0.14/whats_new/v0.14.html

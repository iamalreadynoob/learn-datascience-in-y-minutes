"""Learn sklearn.decomposition in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.decomposition

sklearn.decomposition writes a data matrix as a product of smaller matrices.
Use PCA to reduce the number of features, NMF and LDA to find topics or
parts, FastICA to separate signals, and dictionary learning for sparse codes.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from scipy import sparse
from sklearn.datasets import load_iris
from sklearn.decomposition import (
    NMF,
    PCA,
    DictionaryLearning,
    FactorAnalysis,
    FastICA,
    IncrementalPCA,
    KernelPCA,
    LatentDirichletAllocation,
    MiniBatchDictionaryLearning,
    MiniBatchNMF,
    MiniBatchSparsePCA,
    SparseCoder,
    SparsePCA,
    TruncatedSVD,
    dict_learning,
    dict_learning_online,
    fastica,
    non_negative_factorization,
    sparse_encode,
)

X, _ = load_iris(return_X_y=True)
rng = np.random.default_rng(0)

####################################################
## 1. PCA
####################################################

# PCA projects the data on the directions with the most variance.
# It centers the data, but does not scale it.
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X)
X_2d.shape  # => (150, 2)
pca.explained_variance_ratio_.round(3)  # => array([0.925, 0.053])
pca.components_.round(2)  # => array([[ 0.36, -0.08,  0.86,  0.36],
#                                     [ 0.66,  0.73, -0.17, -0.08]])

# A float n_components keeps enough components for that fraction of variance.
PCA(n_components=0.99).fit(X).n_components_  # => np.int64(3)

# inverse_transform() goes back to the original space (with some loss).
pca.inverse_transform(X_2d[:1]).round(2)  # => array([[5.08, 3.52, 1.4 , 0.21]])
X[:1]  # => array([[5.1, 3.5, 1.4, 0.2]])

# whiten=True gives components with unit variance.
X_white = PCA(n_components=2, whiten=True).fit_transform(X)
X_white.std(axis=0).round(2)  # => array([1., 1.])

# svd_solver: "auto" (default), "full", "covariance_eigh", "arpack", or
# "randomized". Set random_state with "randomized".
fast_pca = PCA(n_components=2, svd_solver="randomized", random_state=0).fit(X)
fast_pca.singular_values_.round(2)  # => array([25.1 ,  6.01])

# score() gives the mean log-likelihood under a probabilistic PCA model.
round(pca.score(X), 3)  # => -2.7
pca.score_samples(X[:2]).round(3)  # => array([-1.783, -2.179])
pca.get_covariance().shape  # => (4, 4)
pca.get_precision().shape  # => (4, 4)
pca.get_feature_names_out()  # => array(['pca0', 'pca1'], dtype=object)

# IncrementalPCA learns from batches. Use it when the data does not fit in
# memory. Call partial_fit() for each batch.
ipca = IncrementalPCA(n_components=2)
for batch in np.array_split(X, 3):
    ipca.partial_fit(batch)
ipca.explained_variance_ratio_.round(3)  # => array([0.924, 0.053])
ipca = IncrementalPCA(n_components=2, batch_size=50).fit(X)
ipca.n_samples_seen_  # => np.float64(150.0)

####################################################
## 2. KernelPCA and TruncatedSVD
####################################################

# KernelPCA does PCA in a kernel space. It finds non-linear structure.
# kernel: "linear" (default), "poly", "rbf", "sigmoid", "cosine".
kpca = KernelPCA(n_components=2, kernel="rbf", gamma=0.5)
kpca.fit_transform(X)[:2].round(3)  # => array([[ 0.806, -0.009],
#                                               [ 0.754, -0.012]])

# fit_inverse_transform=True learns a map back to the input space.
kpca = KernelPCA(n_components=2, kernel="rbf", fit_inverse_transform=True)
kpca.fit(X)
X_back = kpca.inverse_transform(kpca.transform(X[:1]))
X_back.round(2)  # => array([[4.9 , 3.34, 1.45, 0.24]])

# TruncatedSVD does not center the data. Use it for sparse data, for
# example TF-IDF matrices (then it is LSA).
counts = sparse.random_array((6, 5), density=0.5, rng=0)
svd = TruncatedSVD(n_components=2, random_state=0)
svd.fit_transform(counts).shape  # => (6, 2)
svd.explained_variance_ratio_.round(3)  # => array([0.382, 0.311])

####################################################
## 3. Non-negative matrix factorization
####################################################

# NMF writes X = W @ H with W >= 0 and H >= 0. X must be non-negative.
nmf = NMF(n_components=2, init="nndsvda", max_iter=500, random_state=0)
W = nmf.fit_transform(X)
H = nmf.components_
W.shape, H.shape  # => ((150, 2), (2, 4))
round(nmf.reconstruction_err_, 3)  # => np.float64(3.943)

# beta_loss="kullback-leibler" needs solver="mu".
# alpha_W, alpha_H, and l1_ratio add regularization.
kl_nmf = NMF(
    n_components=2,
    solver="mu",
    beta_loss="kullback-leibler",
    alpha_W=0.01,
    l1_ratio=0.5,
    max_iter=500,
    random_state=0,
)
kl_nmf.fit(X).n_iter_ > 0  # => True

# MiniBatchNMF learns from batches. It also has partial_fit().
# A larger tol stops it earlier.
mb_nmf = MiniBatchNMF(
    n_components=2,
    batch_size=50,
    init="nndsvda",
    tol=1e-3,
    random_state=0,
)
mb_nmf.fit_transform(X).shape  # => (150, 2)

# non_negative_factorization() is the function version.
W, H, n_iter = non_negative_factorization(
    X,
    n_components=2,
    init="nndsvda",
    max_iter=500,
    random_state=0,
)
H.shape  # => (2, 4)

####################################################
## 4. Topic models
####################################################

# LatentDirichletAllocation (LDA) finds topics in word counts.
word_counts = np.array([[5, 3, 0, 0], [4, 4, 1, 0], [0, 0, 6, 4], [0, 1, 5, 5]])
lda = LatentDirichletAllocation(n_components=2, random_state=0)
doc_topics = lda.fit_transform(word_counts)
doc_topics.round(2)  # => array([[0.94, 0.06],
#                                [0.88, 0.12],
#                                [0.05, 0.95],
#                                [0.07, 0.93]])

# components_ gives the word weights of each topic.
lda.components_.argmax(axis=1)  # => array([0, 2])

# perplexity() and score() tell how well the model fits the counts.
round(lda.perplexity(word_counts), 2)  # => np.float64(3.51)
round(lda.score(word_counts), 2)  # => np.float64(-47.68)

# learning_method="online" and partial_fit() learn from batches.
online = LatentDirichletAllocation(
    n_components=2,
    learning_method="online",
    random_state=0,
)
online.partial_fit(word_counts).components_.shape  # => (2, 4)

####################################################
## 5. Independent components and factor analysis
####################################################

# FastICA separates mixed signals into independent sources.
time = np.linspace(0, 8, 200)
sources = np.c_[np.sin(2 * time), np.sign(np.sin(3 * time))]
mixed = sources @ np.array([[1.0, 0.5], [0.5, 2.0]])
ica = FastICA(n_components=2, whiten="unit-variance", random_state=0)
recovered = ica.fit_transform(mixed)
recovered.shape  # => (200, 2)
ica.mixing_.shape  # => (2, 2)

# The correlation with the true sources is near 1 or -1.
correlation = np.corrcoef(recovered.T, sources.T)[:2, 2:]
np.abs(correlation).max(axis=1).round(2)  # => array([1., 1.])

# fastica() is the function version. It returns K, W, and the sources.
K, W_ica, S = fastica(mixed, n_components=2, random_state=0)
S.shape  # => (200, 2)

# FactorAnalysis models each feature with its own noise variance.
# rotation can be None, "varimax", or "quartimax".
fa = FactorAnalysis(n_components=2, rotation="varimax", random_state=0)
fa.fit(X).noise_variance_.round(3)  # => array([0.016, 0.098, 0.004, 0.041])
round(fa.score(X), 3)  # => np.float64(-2.607)

####################################################
## 6. Sparse components and dictionary learning
####################################################

# SparsePCA finds components with many zeros. alpha controls the sparsity.
spca = SparsePCA(n_components=2, alpha=1.0, random_state=0)
spca.fit(X).components_.round(2)  # => array([[ 0.34, -0.05,  0.87,  0.34],
#                                             [ 0.69,  0.73,  0.  ,  0.  ]])

# MiniBatchSparsePCA is faster for large data.
mb_spca = MiniBatchSparsePCA(n_components=2, batch_size=10, random_state=0)
mb_spca.fit(X).components_.shape  # => (2, 4)

# DictionaryLearning finds a dictionary and a sparse code for each sample.
signals = rng.normal(size=(20, 6))
learner = DictionaryLearning(
    n_components=4,
    transform_algorithm="lasso_lars",
    transform_alpha=0.1,
    random_state=0,
)
codes = learner.fit_transform(signals)
codes.shape, learner.components_.shape  # => ((20, 4), (4, 6))

# MiniBatchDictionaryLearning learns from batches.
mb_learner = MiniBatchDictionaryLearning(n_components=4, batch_size=5, random_state=0)
mb_learner.fit(signals).components_.shape  # => (4, 6)

# SparseCoder uses a fixed dictionary. fit() does nothing.
# transform_algorithm: "omp" (default), "lasso_lars", "lasso_cd", "lars",
# or "threshold".
dictionary = np.eye(6)[:4]
coder = SparseCoder(dictionary=dictionary, transform_n_nonzero_coefs=1)
signal = np.array([[0.0, 3.0, 0.0, 1.0, 0.0, 0.0]])
coder.transform(signal)  # => array([[0., 3., 0., 0.]])

# sparse_encode() is the function version of the sparse coding step.
sparse_encode(signal, dictionary, algorithm="omp")  # => array([[0., 3., 0., 0.]])

# dict_learning() and dict_learning_online() are the function versions.
code, dictionary_found, errors = dict_learning(
    signals,
    n_components=4,
    alpha=0.1,
    random_state=0,
)
dictionary_found.shape  # => (4, 6)
code, dictionary_found = dict_learning_online(signals, n_components=4, random_state=0)
code.shape  # => (20, 4)

####################################################
## 7. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.decomposition.html
# - User guide: https://scikit-learn.org/1.9/modules/decomposition.html

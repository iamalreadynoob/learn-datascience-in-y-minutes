"""Learn imblearn.tensorflow in Y minutes.

Module: imbalanced-learn 0.14.2
Part:   imblearn.tensorflow

imblearn.tensorflow makes balanced mini-batches for a training loop that you
write yourself. The generator gives NumPy arrays. Thus you can use it with
TensorFlow, and also with other frameworks. It does not import TensorFlow.

Install:
    pip install imbalanced-learn==0.14.2
"""

import numpy as np
from imblearn.over_sampling import RandomOverSampler
from imblearn.tensorflow import balanced_batch_generator
from scipy import sparse
from sklearn.datasets import make_classification

# A binary dataset with 10% of class 0 and 90% of class 1.
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=2,
    n_redundant=0,
    n_clusters_per_class=1,
    weights=[0.1, 0.9],
    class_sep=0.8,
    random_state=0,
)
X = X.astype(np.float32)
np.bincount(y)  # => array([105, 895])

####################################################
## 1. Make balanced mini-batches
####################################################

# balanced_batch_generator() returns a generator and the number of batches
# in an epoch. The default sampler is RandomUnderSampler. batch_size
# (default 32) sets the number of samples in each batch.
generator, steps_per_epoch = balanced_batch_generator(
    X,
    y,
    batch_size=32,
    random_state=42,
)
type(generator).__name__  # => 'generator'

# RandomUnderSampler keeps 105 samples of each class: 210 samples.
# 210 // 32 gives 6 batches in each epoch.
steps_per_epoch  # => 6

# Each batch is a tuple (X_batch, y_batch).
X_batch, y_batch = next(generator)
X_batch.shape, X_batch.dtype  # => ((32, 10), dtype('float32'))
y_batch[:8]  # => array([0, 0, 1, 1, 0, 0, 1, 0])

# The sampler runs one time. Then the generator loops over the same
# resampled rows and never stops. Call next() steps_per_epoch times for
# each epoch. The batches of an epoch have about the same number of
# samples of each class.
epoch_targets = [y_batch] + [next(generator)[1] for _ in range(steps_per_epoch - 1)]
np.bincount(np.concatenate(epoch_targets))  # => array([96, 96])

####################################################
## 2. Parameters
####################################################

# sampler sets a different sampler. The sampler must have sample_indices_.
# RandomOverSampler copies samples, thus an epoch has more batches.
over_generator, over_steps = balanced_batch_generator(
    X,
    y,
    sampler=RandomOverSampler(),
    batch_size=32,
    random_state=42,
)
over_steps  # => 55

# SMOTE makes new samples. It has no sample_indices_.
# balanced_batch_generator(X, y, sampler=SMOTE())
# Raises ValueError: 'sampler' needs to have an attribute 'sample_indices_'.

# sample_weight adds a third array to each batch.
weights = np.linspace(0.5, 1.5, num=len(y)).astype(np.float32)
weighted_generator, _ = balanced_batch_generator(
    X,
    y,
    sample_weight=weights,
    batch_size=32,
    random_state=42,
)
len(next(weighted_generator))  # => 3

# By default, sparse X gives dense batches. keep_sparse=True keeps the
# batches sparse.
X_sparse = sparse.csr_matrix(X)
dense_generator, _ = balanced_batch_generator(X_sparse, y, random_state=42)
type(next(dense_generator)[0]).__name__  # => 'ndarray'
sparse_generator, _ = balanced_batch_generator(
    X_sparse,
    y,
    keep_sparse=True,
    random_state=42,
)
type(next(sparse_generator)[0]).__name__  # => 'csr_matrix'

####################################################
## 3. Train a TensorFlow model
####################################################

# Install TensorFlow to run this loop (pip install tensorflow).
# run_optimization() is your own function: it computes the loss and the
# gradients with tf.GradientTape, then calls optimizer.apply_gradients().
#
# epochs = 10
# for epoch in range(epochs):
#     for step in range(steps_per_epoch):
#         X_batch, y_batch = next(generator)
#         run_optimization(X_batch, y_batch)

####################################################
## 4. References
####################################################

# - API reference: https://imbalanced-learn.org/0.14/references/tensorflow.html
# - User guide: https://imbalanced-learn.org/0.14/miscellaneous.html

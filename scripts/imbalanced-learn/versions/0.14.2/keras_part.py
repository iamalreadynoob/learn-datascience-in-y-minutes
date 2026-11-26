"""Learn imblearn.keras in Y minutes.

Module: imbalanced-learn 0.14.2
Part:   imblearn.keras

imblearn.keras makes balanced mini-batches for Keras models. A sampler selects
the samples of each epoch, and the generator cuts them into batches. Use it
when you train a neural network on imbalanced data.

Install:
    pip install imbalanced-learn==0.14.2
    pip install keras jax
"""

import os

# Keras 3 needs a backend: "jax", "tensorflow", or "torch". Set it before
# you import keras.
os.environ["KERAS_BACKEND"] = "jax"

import keras
import numpy as np
from imblearn.keras import BalancedBatchGenerator, balanced_batch_generator
from imblearn.under_sampling import NearMiss
from sklearn.datasets import make_classification

# Three classes with 10%, 30%, and 60% of the samples. JAX uses float32.
X, y = make_classification(
    n_samples=300,
    n_features=4,
    n_informative=2,
    n_redundant=0,
    n_classes=3,
    n_clusters_per_class=1,
    weights=[0.1, 0.3, 0.6],
    random_state=0,
)
X = X.astype(np.float32)
np.bincount(y)  # => array([ 30,  91, 179])

# The model needs one-hot targets for the categorical cross-entropy.
# to_categorical() gives float64. Change it to float32 for JAX.
y_onehot = keras.utils.to_categorical(y, 3).astype(np.float32)
y_onehot[:2]  # => array([[0., 0., 1.],
#                         [0., 1., 0.]], dtype=float32)


def make_model() -> keras.Model:
    model = keras.Sequential(
        [keras.Input(shape=(4,)), keras.layers.Dense(3, activation="softmax")],
    )
    model.compile(optimizer="sgd", loss="categorical_crossentropy")
    return model


keras.utils.set_random_seed(0)

####################################################
## 1. BalancedBatchGenerator
####################################################

# BalancedBatchGenerator is a keras PyDataset (a Sequence). Give it to fit().
# Keras shows a UserWarning, because the class does not call
# super().__init__(). You can ignore this warning.
# The default sampler is RandomUnderSampler. batch_size (default 32) sets
# the number of samples in each batch.
batches = BalancedBatchGenerator(X, y_onehot, batch_size=10, random_state=42)
isinstance(batches, keras.utils.PyDataset)  # => True

# RandomUnderSampler keeps 30 samples of each class. Thus an epoch has
# 90 samples, in 9 batches of 10.
len(batches)  # => 9
X_batch, y_batch = batches[0]
X_batch.shape, y_batch.shape  # => ((10, 4), (10, 3))

# fit() takes the generator in place of X and y.
model = make_model()
history = model.fit(batches, epochs=2, verbose=0)
len(history.history["loss"])  # => 2

# sampler sets a different sampler. The sampler must have sample_indices_,
# because the generator selects rows of X. NearMiss has sample_indices_.
near_miss_batches = BalancedBatchGenerator(
    X,
    y_onehot,
    sampler=NearMiss(),
    batch_size=10,
    random_state=42,
)
len(near_miss_batches)  # => 9

# Over-samplers that make new samples do not have sample_indices_.
# BalancedBatchGenerator(X, y_onehot, sampler=SMOTE())
# Raises ValueError: 'sampler' needs to have an attribute 'sample_indices_'.

# sample_weight gives a third array in each batch. keep_sparse=True keeps
# sparse X as sparse in the batches.
weights = np.ones(len(y), dtype=np.float32)
weighted = BalancedBatchGenerator(
    X,
    y_onehot,
    sample_weight=weights,
    keep_sparse=False,
    batch_size=10,
    random_state=42,
)
len(weighted[0])  # => 3

####################################################
## 2. balanced_batch_generator
####################################################

# balanced_batch_generator() returns a Python generator and the number of
# steps in an epoch. The generator never stops. Thus give steps_per_epoch.
generator, steps_per_epoch = balanced_batch_generator(
    X,
    y_onehot,
    sampler=NearMiss(),
    batch_size=10,
    random_state=42,
)
steps_per_epoch  # => 9
next(generator)[0].shape  # => (10, 4)

model = make_model()
# The generator gives the batches in a random order. Thus set shuffle=False.
history = model.fit(
    generator,
    steps_per_epoch=steps_per_epoch,
    epochs=2,
    shuffle=False,
    verbose=0,
)
len(history.history["loss"])  # => 2

####################################################
## 3. References
####################################################

# - API reference: https://imbalanced-learn.org/0.14/references/keras.html
# - User guide: https://imbalanced-learn.org/0.14/miscellaneous.html
# - Keras backends: https://keras.io/getting_started/

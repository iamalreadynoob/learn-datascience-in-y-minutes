"""Learn sklearn.neural_network in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.neural_network

sklearn.neural_network has multi-layer perceptrons (MLP) for classification
and regression, and a restricted Boltzmann machine for features. Use them
for small and medium tabular data. For large networks or GPUs, use a deep
learning library.

Install:
    pip install scikit-learn==1.9.1
"""

from sklearn.datasets import load_diabetes, load_digits, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import BernoulliRBM, MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

X, y = load_iris(return_X_y=True)
X = StandardScaler().fit_transform(X)

####################################################
## 1. MLPClassifier
####################################################

# hidden_layer_sizes gives the number of neurons in each hidden layer.
# The default solver is "adam". Scale the features first.
mlp = MLPClassifier(hidden_layer_sizes=(10,), max_iter=1000, random_state=0)
mlp.fit(X, y)  # =>
# MLPClassifier(hidden_layer_sizes=(10,), max_iter=1000, random_state=0)
mlp.predict(X[[0, 50, 100]])  # => array([0, 1, 2])
mlp.predict_proba(X[[70]]).round(3)  # => array([[0.024, 0.391, 0.586]])
mlp.predict_log_proba(X[[0]]).round(2)  # => array([[-0.  , -7.98, -8.25]])
round(mlp.score(X, y), 3)  # => 0.973

# The fitted weights: one matrix and one bias vector for each layer.
[weights.shape for weights in mlp.coefs_]  # => [(4, 10), (10, 3)]
[bias.shape for bias in mlp.intercepts_]  # => [(10,), (3,)]
mlp.n_layers_, mlp.n_outputs_, mlp.out_activation_  # => (3, 3, 'softmax')
mlp.n_iter_ < 1000  # => True
round(mlp.loss_, 4)  # => np.float64(0.0918)

# activation: "relu" (default), "tanh", "logistic", or "identity".
# alpha is the L2 penalty. solver="lbfgs" is good for small data.
small = MLPClassifier(
    hidden_layer_sizes=(5, 5),
    activation="tanh",
    alpha=1e-3,
    solver="lbfgs",
    max_iter=1000,
    random_state=0,
)
round(small.fit(X, y).score(X, y), 3)  # => 1.0

# solver="sgd" uses learning_rate ("constant", "invscaling", "adaptive"),
# learning_rate_init, and momentum.
sgd = MLPClassifier(
    solver="sgd",
    learning_rate="adaptive",
    learning_rate_init=0.1,
    momentum=0.9,
    max_iter=500,
    random_state=0,
)
round(sgd.fit(X, y).score(X, y), 3)  # => 0.987

# early_stopping=True keeps validation_fraction of the data and stops when
# the validation score does not improve for n_iter_no_change epochs.
stopped = MLPClassifier(
    early_stopping=True,
    validation_fraction=0.2,
    n_iter_no_change=10,
    max_iter=1000,
    random_state=0,
)
stopped.fit(X, y).best_validation_score_ > 0.5  # => True

# partial_fit() learns from batches. Give all the classes in the first call.
online = MLPClassifier(hidden_layer_sizes=(10,), random_state=0)
for _ in range(50):
    online.partial_fit(X, y, classes=[0, 1, 2])
round(online.score(X, y), 3)  # => 0.573

####################################################
## 2. MLPRegressor
####################################################

X_reg, y_reg = load_diabetes(return_X_y=True)
X_reg = StandardScaler().fit_transform(X_reg)
# A target with a small range also helps the solver to converge.
y_reg = y_reg / 100

# MLPRegressor has no activation on the output layer.
# loss: "squared_error" (default) or "poisson" (for counts).
regressor = MLPRegressor(hidden_layer_sizes=(20,), max_iter=2000, random_state=0)
round(regressor.fit(X_reg, y_reg).score(X_reg, y_reg), 3)  # => 0.599
regressor.predict(X_reg[:2]).round(1)  # => array([2.1, 0.8])

poisson = MLPRegressor(loss="poisson", max_iter=2000, random_state=0)
(poisson.fit(X_reg, y_reg).predict(X_reg[:5]) > 0).all()  # => np.True_

# warm_start=True starts the next fit() from the last weights.
regressor.set_params(warm_start=True).fit(X_reg, y_reg).n_iter_  # => 1
regressor.partial_fit(X_reg, y_reg).predict(X_reg[:1]).shape  # => (1,)

####################################################
## 3. BernoulliRBM
####################################################

# BernoulliRBM learns features from data between 0 and 1. Use it as a
# feature step before a linear classifier.
digits, digit_labels = load_digits(return_X_y=True)
digits = MinMaxScaler().fit_transform(digits[:200])
rbm = BernoulliRBM(n_components=16, learning_rate=0.05, n_iter=10, random_state=0)
features = rbm.fit_transform(digits)
features.shape  # => (200, 16)
rbm.components_.shape  # => (16, 64)

# score_samples() gives the pseudo-likelihood. gibbs() does one Gibbs step.
rbm.score_samples(digits[:2]).shape  # => (2,)
rbm.gibbs(digits[:1]).shape  # => (1, 64)

# partial_fit() learns from one batch. batch_size is used in fit().
rbm.partial_fit(digits[:10])
rbm.transform(digits[:1]).shape  # => (1, 16)
list(rbm.get_feature_names_out()[:2])  # => ['bernoullirbm0', 'bernoullirbm1']

# Use the RBM features in a pipeline with a linear classifier.
pipe = make_pipeline(
    BernoulliRBM(n_components=32, random_state=0),
    LogisticRegression(max_iter=2000),
)
pipe.fit(digits, digit_labels[:200])
round(pipe.score(digits, digit_labels[:200]), 3)  # => 0.675

####################################################
## 4. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.neural_network.html
# - Supervised MLP: https://scikit-learn.org/1.9/modules/neural_networks_supervised.html
# - RBM: https://scikit-learn.org/1.9/modules/neural_networks_unsupervised.html

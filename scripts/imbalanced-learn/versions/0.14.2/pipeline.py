"""Learn imblearn.pipeline in Y minutes.

Module: imbalanced-learn 0.14.2
Part:   imblearn.pipeline

imblearn.pipeline has a Pipeline that accepts samplers as steps. A sampler
step runs only during fit(). The steps that predict or score use all the
samples. Use it to resample the data inside cross-validation without leakage.

Install:
    pip install imbalanced-learn==0.14.2
"""

import tempfile

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline, make_pipeline
from imblearn.under_sampling import EditedNearestNeighbours, RandomUnderSampler
from sklearn.cluster import KMeans
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

# A binary dataset with 90% of class 0 and 10% of class 1.
X, y = make_classification(
    n_samples=500,
    n_features=5,
    n_informative=3,
    n_redundant=0,
    weights=[0.9, 0.1],
    random_state=0,
)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    stratify=y,
    random_state=0,
)

####################################################
## 1. Pipeline with a sampler
####################################################

# The Pipeline of scikit-learn does not accept a sampler.
# sklearn.pipeline.Pipeline([("smote", SMOTE()), ("clf", LogisticRegression())])
#     .fit(X_train, y_train)
# Raises TypeError: All intermediate steps should be transformers and
# implement fit and transform or be the string 'passthrough' ...

# The Pipeline of imblearn takes a list of (name, step) pairs. A step can be
# a transformer, a sampler, or "passthrough". The last step can be any
# estimator.
pipe = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=0)),
        ("clf", LogisticRegression()),
    ],
)
pipe.fit(X_train, y_train)
pipe.classes_  # => array([0, 1])

# fit() resamples the training data. predict() skips the sampler.
pipe.predict(X_test[:5])  # => array([1, 0, 1, 0, 1])
pipe.predict_proba(X_test[:1]).round(3)  # => array([[0.422, 0.578]])
pipe.predict_log_proba(X_test[:1]).round(3)  # => array([[-0.862, -0.549]])
pipe.decision_function(X_test[:2]).round(3)  # => array([ 0.314, -0.081])
pipe.score(X_test, y_test)  # => 0.704

# Get a step by name, by position, or with a slice.
pipe.named_steps["smote"]  # => SMOTE(random_state=0)
pipe["clf"].coef_.round(2)  # => array([[ 1.29,  0.26, -0.03, -0.85,  2.75]])
pipe[0]  # => StandardScaler()
len(pipe)  # => 3
pipe[:-1]  # => Pipeline(steps=[('scaler', StandardScaler()),
#                          ('smote', SMOTE(random_state=0))])

# transform() exists only if the last step is a transformer.
# pipe.transform(X_test)
# Raises AttributeError: This 'Pipeline' has no attribute 'transform'

# predict() on a pipeline that is not fitted raises NotFittedError.
# make_pipeline(StandardScaler(), LogisticRegression()).predict(X_test)
# Raises NotFittedError: Pipeline is not fitted yet.

####################################################
## 2. make_pipeline
####################################################

# make_pipeline() names each step with the lowercase class name.
auto_named = make_pipeline(
    StandardScaler(),
    RandomUnderSampler(random_state=0),
    LogisticRegression(),
)
[name for name, _ in auto_named.steps]  # => ['standardscaler',
#                                             'randomundersampler',
#                                             'logisticregression']

# memory caches the fitted transformers in a folder.
# verbose=True prints the time of each step.
with tempfile.TemporaryDirectory() as cache_dir:
    cached = make_pipeline(
        StandardScaler(),
        SMOTE(random_state=0),
        LogisticRegression(),
        memory=cache_dir,
        verbose=False,
    )
    cached.fit(X_train, y_train).score(X_test, y_test)  # => 0.704

# transform_input lists metadata that the steps before transform, for
# example a validation set. It needs metadata routing.

####################################################
## 3. Pipelines that end with a sampler or a transformer
####################################################

# If the last step is a sampler, the pipeline has fit_resample().
resampler = make_pipeline(SMOTE(random_state=0), EditedNearestNeighbours())
X_res, y_res = resampler.fit_resample(X_train, y_train)
np.bincount(y_train), np.bincount(y_res)  # => (array([335,  40]), array([335, 324]))

# If the last step is a transformer, the pipeline has fit_transform(),
# transform(), inverse_transform(), and get_feature_names_out().
reducer = make_pipeline(RandomUnderSampler(random_state=0), PCA(n_components=2))
reducer.fit_transform(X_train, y_train).shape  # => (80, 2)
reducer.transform(X_test).shape  # => (125, 2)
reducer.inverse_transform(reducer.transform(X_test[:1])).shape  # => (1, 5)
reducer.get_feature_names_out()  # => array(['pca0', 'pca1'], dtype=object)

# set_output(transform="pandas") makes the transformers return DataFrames.
# It needs pandas. "default" keeps NumPy arrays.
reducer.set_output(transform="default")
reducer.transform(X_test[:1]).shape  # => (1, 2)

# fit_predict() exists if the last step has it, for example a clusterer.
clusters = make_pipeline(
    StandardScaler(),
    RandomUnderSampler(random_state=0),
    KMeans(n_clusters=2, n_init=1, random_state=0),
)
clusters.fit_predict(X_train, y_train)[:5]  # => array([1, 1, 1, 0, 1], dtype=int32)

# score_samples() exists if the last step has it.
novelty = make_pipeline(StandardScaler(), LocalOutlierFactor(novelty=True))
novelty.fit(X_train).score_samples(X_test[:2]).round(3)  # => array([-1.008, -1.034])

####################################################
## 4. Tune the sampler with a search
####################################################

# Use "<step>__<parameter>" to set or search the parameters of a step.
pipe.set_params(smote__k_neighbors=3)
pipe.get_params()["smote__k_neighbors"]  # => 3

# The search resamples only the training folds. The validation folds keep
# the real class ratio.
search = GridSearchCV(
    pipe,
    {"smote__k_neighbors": [3, 5], "clf__C": [0.1, 1.0]},
    scoring="balanced_accuracy",
    cv=3,
)
search.fit(X_train, y_train)
search.best_params_  # => {'clf__C': 1.0, 'smote__k_neighbors': 5}
round(search.best_score_, 3)  # => np.float64(0.671)

# New in scikit-learn 1.9 (experimental): set_callbacks(). See the
# callback.py cheat sheet of scikit-learn.
hasattr(pipe, "set_callbacks")  # => True

####################################################
## 5. References
####################################################

# - API reference: https://imbalanced-learn.org/0.14/references/pipeline.html
# - Pipeline: https://imbalanced-learn.org/0.14/references/generated/imblearn.pipeline.Pipeline.html
# - Common pitfalls: https://imbalanced-learn.org/0.14/common_pitfalls.html

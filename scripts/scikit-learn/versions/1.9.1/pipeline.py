"""Learn sklearn.pipeline in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.pipeline

sklearn.pipeline chains transformers and a final estimator into one
estimator. A pipeline fits each step on the output of the step before.
Use it to avoid data leakage in cross-validation and to tune all the steps
together. FeatureUnion puts the outputs of many transformers side by side.

Install:
    pip install scikit-learn==1.9.1
"""

import tempfile

import numpy as np
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline, make_union
from sklearn.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True)

####################################################
## 1. Pipeline
####################################################

# Each step is a (name, estimator) tuple. All the steps but the last must
# be transformers.
pipe = Pipeline(
    [("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1000))],
)
pipe.fit(X, y)  # => Pipeline(steps=[('scale', StandardScaler()),
#                                    ('model', LogisticRegression(max_iter=1000))])

# The pipeline has the methods of the last step.
pipe.predict(X[[0, 50, 100]])  # => array([0, 1, 2])
pipe.predict_proba(X[[70]]).round(3)  # => array([[0.012, 0.44 , 0.548]])
pipe.predict_log_proba(X[[0]]).round(1)  # => array([[ -0. ,  -4.2, -16.6]])
pipe.decision_function(X[[0]]).round(2)  # => array([[ 6.91,  2.75, -9.67]])
round(pipe.score(X, y), 3)  # => 0.973

# Get a step by name or by index. named_steps also works.
pipe["scale"]  # => StandardScaler()
pipe[-1]  # => LogisticRegression(max_iter=1000)
pipe.named_steps["model"].coef_.shape  # => (3, 4)

# A slice gives a new pipeline with some of the steps.
pipe[:1].transform(X[:1]).round(2)  # => array([[-0.9 ,  1.02, -1.34, -1.32]])

# Use "<step>__<parameter>" to get and set the parameters of a step.
pipe.set_params(model__C=10.0).get_params()["model__C"]  # => 10.0

# A step can be "passthrough" (or None) to skip it.
pipe.set_params(scale="passthrough").fit(X, y)[0]  # => 'passthrough'

####################################################
## 2. make_pipeline()
####################################################

# make_pipeline() names the steps from the class names, in lowercase.
auto = make_pipeline(StandardScaler(), PCA(n_components=2), LogisticRegression())
[name for name, _ in auto.steps]  # => ['standardscaler', 'pca', 'logisticregression']

# A pipeline that ends with a transformer is a transformer.
# fit_transform() and inverse_transform() work on all the steps.
reducer = make_pipeline(StandardScaler(), PCA(n_components=2))
reducer.fit_transform(X).shape  # => (150, 2)
reducer.inverse_transform(reducer.transform(X[:1])).round(2)  # =>
# array([[5.02, 3.51, 1.47, 0.25]])
reducer.get_feature_names_out()  # => array(['pca0', 'pca1'], dtype=object)

# Tune the parameters of all the steps with a search.
grid = {"pca__n_components": [1, 2, 3], "logisticregression__C": [0.1, 1]}
search = GridSearchCV(auto, grid)
search.fit(X, y).best_params_  # => {'logisticregression__C': 1, 'pca__n_components': 3}

# fit_predict() and score_samples() are there if the last step has them.

####################################################
## 3. Options
####################################################

# memory caches the fitted transformers in a folder. It helps when a search
# fits the same transformer many times.
with tempfile.TemporaryDirectory() as cache:
    cached = make_pipeline(StandardScaler(), LogisticRegression(), memory=cache)
    round(cached.fit(X, y).score(X, y), 3)  # => 0.973

# verbose=True prints the time of each step.

# transform_input lists metadata that the steps before transform, for
# example a validation set. It needs metadata routing.

# New in 1.9 (experimental): set_callbacks() of Pipeline, see callback.py.
hasattr(pipe, "set_callbacks")  # => True

####################################################
## 4. FeatureUnion
####################################################

# FeatureUnion fits each transformer on the same input and puts the
# outputs side by side.
union = FeatureUnion([("pca", PCA(n_components=2)), ("best", SelectKBest(k=1))])
union.fit_transform(X, y).shape  # => (150, 3)
union.get_feature_names_out()  # =>
# array(['pca__pca0', 'pca__pca1', 'best__x2'], dtype=object)

# transformer_weights multiplies the output of each transformer.
weighted = FeatureUnion(
    [("pca", PCA(n_components=1)), ("best", SelectKBest(k=1))],
    transformer_weights={"pca": 10.0},
)
weighted.fit_transform(X, y)[0].round(2)  # => array([-26.84,   1.4 ])

# make_union() names the transformers from the class names. n_jobs fits
# them in parallel. verbose_feature_names_out=False removes the prefixes.
both = make_union(PCA(n_components=1), SelectKBest(k=1), n_jobs=1)
both.fit(X, y).get_feature_names_out()  # =>
# array(['pca__pca0', 'selectkbest__x2'], dtype=object)
first_column = both.transform(X)[:, 0]
np.allclose(first_column, PCA(n_components=1).fit_transform(X)[:, 0])  # => True

####################################################
## 5. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.pipeline.html
# - User guide: https://scikit-learn.org/1.9/modules/compose.html

"""Learn sklearn.ensemble in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.ensemble

sklearn.ensemble combines many models into one better model. Use random
forests or gradient boosting for tabular data. HistGradientBoosting is fast
on large data and supports missing values. Voting and stacking combine
different models.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.datasets import load_diabetes, make_classification
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
    RandomTreesEmbedding,
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(n_samples=300, n_features=8, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
X_reg, y_reg = load_diabetes(return_X_y=True)
Xr_train, Xr_test, yr_train, yr_test = train_test_split(X_reg, y_reg, random_state=0)

####################################################
## 1. Random forests
####################################################

# A random forest fits n_estimators trees on bootstrap samples.
# Each split uses a random subset of max_features features.
forest = RandomForestClassifier(n_estimators=100, random_state=0)
forest.fit(X_train, y_train)  # => RandomForestClassifier(random_state=0)
forest.score(X_test, y_test)  # => 0.9466666666666667
forest.predict_proba(X_test[:2])  # => array([[0.05, 0.95],
#                                             [0.  , 1.  ]])
forest.predict_log_proba(X_test[:1]).round(2)  # => array([[-3.  , -0.05]])

# feature_importances_ gives the mean decrease in impurity.
importances = forest.feature_importances_
importances.round(2)  # => array([0.02, 0.37, 0.02, 0.38, 0.09, 0.02, 0.02, 0.09])
len(forest.estimators_)  # => 100

# The important parameters: max_depth, min_samples_leaf, max_features,
# class_weight, and n_jobs (-1 uses all the CPU cores).
small = RandomForestClassifier(
    n_estimators=50,
    max_depth=3,
    min_samples_leaf=5,
    max_features="sqrt",
    class_weight="balanced",
    n_jobs=-1,
    random_state=0,
)
small.fit(X_train, y_train).score(X_test, y_test)  # => 0.92

# oob_score=True scores each tree on the samples that it did not see.
oob = RandomForestClassifier(oob_score=True, random_state=0).fit(X_train, y_train)
round(oob.oob_score_, 3)  # => 0.969

# Changed in 1.9: max_samples as a float is a fraction of the sum of
# sample_weight (or of the number of samples, with no weights).
half = RandomForestClassifier(max_samples=0.5, random_state=0)
half.fit(X_train, y_train).score(X_test, y_test)  # => 0.92

# apply() gives the leaf of each tree. decision_path() gives the nodes.
forest.apply(X_test[:1]).shape  # => (1, 100)
indicator, n_nodes_ptr = forest.decision_path(X_test[:1])
indicator.shape[0]  # => 1

# warm_start=True adds trees to a fitted forest.
growing = RandomForestClassifier(n_estimators=10, warm_start=True, random_state=0)
growing.fit(X_train, y_train)
growing.set_params(n_estimators=20).fit(X_train, y_train)
len(growing.estimators_)  # => 20

# RandomForestRegressor predicts the mean of the trees.
# criterion: "squared_error" (default), "absolute_error", "poisson", ...
# Deprecated in 1.9: criterion="friedman_mse", use "squared_error".
forest_reg = RandomForestRegressor(n_estimators=100, random_state=0)
round(forest_reg.fit(Xr_train, yr_train).score(Xr_test, yr_test), 3)  # => 0.219

# monotonic_cst forces an increasing (1) or decreasing (-1) effect.
mono = RandomForestRegressor(
    n_estimators=20,
    monotonic_cst=[1] + [0] * 9,
    random_state=0,
)
mono.fit(Xr_train, yr_train).predict(Xr_test[:2]).round(1)  # => array([264.8, 249.3])

# Extra trees select the split thresholds at random. They are faster.
extra = ExtraTreesClassifier(n_estimators=100, random_state=0)
extra.fit(X_train, y_train).score(X_test, y_test)  # => 0.9733333333333334
extra_reg = ExtraTreesRegressor(n_estimators=100, random_state=0)
round(extra_reg.fit(Xr_train, yr_train).score(Xr_test, yr_test), 3)  # => 0.273

####################################################
## 2. Histogram-based gradient boosting
####################################################

# HistGradientBoosting bins the features. It is fast for more than about
# 10000 samples. It supports missing values (NaN) with no imputer.
hgb = HistGradientBoostingClassifier(max_iter=100, random_state=0)
hgb.fit(X_train, y_train).score(X_test, y_test)  # => 0.9333333333333333
hgb.n_iter_  # => 100

# early_stopping="auto" stops early if there are more than 10000 samples.
# Set it to True to use validation_fraction and n_iter_no_change.
stopped = HistGradientBoostingClassifier(
    early_stopping=True,
    n_iter_no_change=5,
    validation_fraction=0.2,
    random_state=0,
)
stopped.fit(X_train, y_train).n_iter_  # => 63

# NaN values go to the best side of each split.
X_nan = X_train.copy()
X_nan[::5, 0] = np.nan
hgb.fit(X_nan, y_train).predict(X_test[:3])  # => array([1, 1, 1])

# The other important parameters.
tuned = HistGradientBoostingRegressor(
    learning_rate=0.05,
    max_iter=200,
    max_leaf_nodes=15,
    min_samples_leaf=10,
    l2_regularization=1.0,
    random_state=0,
)
round(tuned.fit(Xr_train, yr_train).score(Xr_test, yr_test), 3)  # => 0.177

# categorical_features="from_dtype" (the default) uses the pandas category
# columns. A bool mask or a list of indices also works.
X_cat = np.c_[X_train[:, :3], (X_train[:, 3] > 0).astype(int)]
cat_model = HistGradientBoostingClassifier(categorical_features=[3], random_state=0)
cat_model.fit(X_cat, y_train).is_categorical_  # => array([False, False, False,  True])

# loss="quantile" predicts a quantile. interaction_cst limits the features
# that can be in the same tree.
q90 = HistGradientBoostingRegressor(loss="quantile", quantile=0.9, random_state=0)
q90.fit(Xr_train, yr_train).predict(Xr_test[:2]).round(1)  # => array([313.5, 258. ])
constrained = HistGradientBoostingRegressor(interaction_cst=[[0, 1], [2, 3, 4]])
constrained.fit(Xr_train, yr_train).n_iter_  # => 100

# staged_predict() gives the prediction after each iteration.
len(list(hgb.staged_predict(X_test[:1])))  # => 100

####################################################
## 3. Gradient boosting
####################################################

# GradientBoosting fits each new tree on the errors of the trees before.
# Use HistGradientBoosting for large data. It is much faster.
gb = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    subsample=0.8,
    random_state=0,
)
gb.fit(X_train, y_train).score(X_test, y_test)  # => 0.9733333333333334
gb.decision_function(X_test[:2]).round(2)  # => array([8.22, 8.41])
gb.predict_proba(X_test[:1]).round(3)  # => array([[0., 1.]])
gb.predict_log_proba(X_test[:1]).round(3)  # => array([[-8.224, -0.   ]])
gb.apply(X_test[:1]).shape  # => (1, 100, 1)

# The staged_* methods give the result after each stage.
next(gb.staged_predict(X_test[:2]))  # => array([1, 1])
next(gb.staged_predict_proba(X_test[:1])).round(3)  # => array([[0.428, 0.572]])
next(gb.staged_decision_function(X_test[:1])).round(3)  # => array([[0.289]])

# Deprecated in 1.9: the criterion parameter. Do not set it.
# GradientBoostingRegressor(criterion="friedman_mse")  # Gives a FutureWarning.

# loss="huber" or "quantile" (with alpha) is robust to outliers.
gb_reg = GradientBoostingRegressor(loss="huber", alpha=0.9, random_state=0)
round(gb_reg.fit(Xr_train, yr_train).score(Xr_test, yr_test), 3)  # => 0.249
len(list(gb_reg.staged_predict(Xr_test[:1])))  # => 100

####################################################
## 4. AdaBoost and bagging
####################################################

# AdaBoost gives more weight to the samples with errors.
# The default estimator is a decision stump (max_depth=1).
ada = AdaBoostClassifier(n_estimators=50, learning_rate=1.0, random_state=0)
ada.fit(X_train, y_train).score(X_test, y_test)  # => 0.9733333333333334
ada.estimator_  # => DecisionTreeClassifier(max_depth=1)
ada.decision_function(X_test[:2]).round(3)  # => array([1.015, 1.004])
ada.predict_proba(X_test[:1]).round(3)  # => array([[0.266, 0.734]])
ada.predict_log_proba(X_test[:1]).round(3)  # => array([[-1.324, -0.309]])
next(ada.staged_score(X_test, y_test))  # => 0.8933333333333333
next(ada.staged_predict(X_test[:2]))  # => array([1, 1])
next(ada.staged_predict_proba(X_test[:1])).round(3)  # => array([[0.119, 0.881]])
next(ada.staged_decision_function(X_test[:1])).round(3)  # => array([2.])

# AdaBoostRegressor: loss can be "linear" (default), "square", or "exponential".
ada_reg = AdaBoostRegressor(loss="square", random_state=0)
round(ada_reg.fit(Xr_train, yr_train).score(Xr_test, yr_test), 3)  # => 0.31
len(list(ada_reg.staged_predict(Xr_test[:1])))  # => 50
round(next(ada_reg.staged_score(Xr_test, yr_test)), 3)  # => 0.184

# Bagging fits one estimator on each random subset of the samples.
# max_samples and max_features set the size of each subset.
bagging = BaggingClassifier(
    KNeighborsClassifier(),
    n_estimators=10,
    max_samples=0.5,
    random_state=0,
)
bagging.fit(X_train, y_train).score(X_test, y_test)  # => 0.9466666666666667
bagging.predict_proba(X_test[:1])  # => array([[0.2, 0.8]])
bagging.predict_log_proba(X_test[:1]).round(3)  # => array([[-1.609, -0.223]])

# bootstrap_features=True also samples the features with replacement.
bag_reg = BaggingRegressor(LinearRegression(), bootstrap_features=True, random_state=0)
round(bag_reg.fit(Xr_train, yr_train).score(Xr_test, yr_test), 3)  # => 0.393

# decision_function() is there if the base estimator has it.
bag_log = BaggingClassifier(LogisticRegression(), random_state=0).fit(X_train, y_train)
bag_log.decision_function(X_test[:2]).round(2)  # => array([4.19, 9.2 ])

####################################################
## 5. Voting and stacking
####################################################

models = [
    ("logreg", LogisticRegression()),
    ("tree", DecisionTreeClassifier(max_depth=3, random_state=0)),
    ("knn", KNeighborsClassifier()),
]

# voting="hard" (the default) uses the majority vote of the labels.
# voting="soft" uses the mean of the probabilities.
voting = VotingClassifier(models, voting="soft", weights=[2, 1, 1])
voting.fit(X_train, y_train).score(X_test, y_test)  # => 0.9333333333333333
voting.predict_proba(X_test[:1]).round(3)  # => array([[0.011, 0.989]])

# transform() gives the output of each model.
voting.transform(X_test[:1]).shape  # => (1, 6)
voting.named_estimators_["knn"]  # => KNeighborsClassifier()

# VotingRegressor uses the mean of the predictions.
voting_reg = VotingRegressor(
    [("linear", LinearRegression()), ("forest", RandomForestRegressor(random_state=0))],
)
round(voting_reg.fit(Xr_train, yr_train).score(Xr_test, yr_test), 3)  # => 0.314
voting_reg.transform(Xr_test[:1]).shape  # => (1, 2)

# Stacking fits final_estimator on the cross-validated predictions of the
# models. passthrough=True also gives the original features to it.
stacking = StackingClassifier(models, final_estimator=LogisticRegression(), cv=5)
stacking.fit(X_train, y_train).score(X_test, y_test)  # => 0.96
stacking.transform(X_test[:1]).round(2)  # => array([[0.98, 1.  , 1.  ]])
stacking.decision_function(X_test[:1]).round(2)  # => array([3.49])
stacking.predict_proba(X_test[:1]).round(3)  # => array([[0.03, 0.97]])
list(stacking.get_feature_names_out())  # => ['stackingclassifier_logreg',
#      'stackingclassifier_tree', 'stackingclassifier_knn']

stacking_reg = StackingRegressor(
    [("linear", LinearRegression()), ("forest", RandomForestRegressor(random_state=0))],
    final_estimator=RidgeCV(),
)
round(stacking_reg.fit(Xr_train, yr_train).score(Xr_test, yr_test), 3)  # => 0.33

####################################################
## 6. Outliers and embeddings
####################################################

# IsolationForest isolates outliers with few random splits.
# predict() gives 1 for inliers and -1 for outliers.
iso = IsolationForest(contamination=0.05, random_state=0).fit(X)
iso.predict(np.vstack([X[:2], [[8.0] * 8]]))  # => array([ 1,  1, -1])
iso.decision_function([[8.0] * 8]).round(3)  # => array([-0.193])
iso.score_samples(X[:1]).round(3)  # => array([-0.433])
IsolationForest(random_state=0).fit_predict(X[:5])  # => array([-1,  1,  1,  1,  1])

# RandomTreesEmbedding gives a sparse one-hot code of the leaves.
embedding = RandomTreesEmbedding(n_estimators=5, max_depth=2, random_state=0)
codes = embedding.fit_transform(X)
codes.shape  # => (300, 20)
embedding.transform(X[:1]).sum()  # => np.float64(5.0)
list(embedding.get_feature_names_out()[:2])  # => ['randomtreesembedding_0_2',
#      'randomtreesembedding_0_3']

####################################################
## 7. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.ensemble.html
# - User guide: https://scikit-learn.org/1.9/modules/ensemble.html
# - Outlier detection: https://scikit-learn.org/1.9/modules/outlier_detection.html

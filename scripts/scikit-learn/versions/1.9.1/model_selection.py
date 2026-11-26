"""Learn sklearn.model_selection in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.model_selection

sklearn.model_selection splits the data, evaluates models with
cross-validation, and searches for the best hyperparameters. Use it to get
a score that is not biased by the training data, and to tune a model. It
also tunes the decision threshold of a binary classifier.

Install:
    pip install scikit-learn==1.9.1
    pip install matplotlib
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import loguniform
from sklearn.datasets import load_breast_cancer, load_iris

# The successive halving search is experimental. Import the enable module.
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    FixedThresholdClassifier,
    GridSearchCV,
    GroupKFold,
    GroupShuffleSplit,
    HalvingGridSearchCV,
    HalvingRandomSearchCV,
    KFold,
    LearningCurveDisplay,
    LeaveOneGroupOut,
    LeaveOneOut,
    LeavePGroupsOut,
    LeavePOut,
    ParameterGrid,
    ParameterSampler,
    PredefinedSplit,
    RandomizedSearchCV,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    ShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
    TimeSeriesSplit,
    TunedThresholdClassifierCV,
    ValidationCurveDisplay,
    check_cv,
    cross_val_predict,
    cross_val_score,
    cross_validate,
    learning_curve,
    permutation_test_score,
    train_test_split,
    validation_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

X, y = load_iris(return_X_y=True)
model = LogisticRegression(max_iter=500)

####################################################
## 1. Split the data
####################################################

# train_test_split() keeps 25% for the test by default. It shuffles the
# rows. Set random_state to get the same split.
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
X_train.shape, X_test.shape  # => ((112, 4), (38, 4))

# test_size and train_size can be a fraction or a count.
# stratify=y keeps the class fractions in both parts.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=0,
)
np.bincount(y_test)  # => array([10, 10, 10])

# shuffle=False keeps the order. Use it for time series.
train_test_split(np.arange(6), shuffle=False, test_size=2)  # =>
# [array([0, 1, 2, 3]), array([4, 5])]

####################################################
## 2. Cross-validation splitters
####################################################

# A splitter gives (train_indices, test_indices) for each fold.
data = np.arange(12).reshape(6, 2)
labels = np.array([0, 0, 0, 1, 1, 1])
groups = np.array([1, 1, 2, 2, 3, 3])

# KFold: n_splits folds in order. shuffle=True mixes the rows first.
kfold = KFold(n_splits=3)
[test.tolist() for _, test in kfold.split(data)]  # => [[0, 1], [2, 3], [4, 5]]
kfold.get_n_splits()  # => 3
shuffled = KFold(n_splits=3, shuffle=True, random_state=0)
[test.tolist() for _, test in shuffled.split(data)]  # => [[2, 5], [1, 3], [0, 4]]

# StratifiedKFold keeps the class fractions in each fold. It is the default
# for classifiers when cv is an int.
stratified_kfold = StratifiedKFold(n_splits=3)
[test.tolist() for _, test in stratified_kfold.split(data, labels)]  # =>
# [[0, 3], [1, 4], [2, 5]]

# RepeatedKFold and RepeatedStratifiedKFold repeat with different shuffles.
RepeatedKFold(n_splits=3, n_repeats=2, random_state=0).get_n_splits()  # => 6
splitter = RepeatedStratifiedKFold(n_splits=3, n_repeats=2, random_state=0)
len(list(splitter.split(data, labels)))  # => 6

# ShuffleSplit makes random train and test sets. StratifiedShuffleSplit
# keeps the class fractions.
shuffle = ShuffleSplit(n_splits=2, test_size=2, random_state=0)
[test.tolist() for _, test in shuffle.split(data)]  # => [[5, 2], [1, 3]]
stratified = StratifiedShuffleSplit(n_splits=1, test_size=2, random_state=0)
[labels[test].tolist() for _, test in stratified.split(data, labels)]  # => [[0, 1]]

# LeaveOneOut and LeavePOut test on 1 or p samples. Use them for very
# small data only.
LeaveOneOut().get_n_splits(data)  # => 6
LeavePOut(p=2).get_n_splits(data)  # => 15

# TimeSeriesSplit trains on the past and tests on the future.
# gap skips samples between the train and the test sets.
series = TimeSeriesSplit(n_splits=3, test_size=1, gap=1)
[(train.tolist(), test.tolist()) for train, test in series.split(data)]  # =>
# [([0, 1], [3]), ([0, 1, 2], [4]), ([0, 1, 2, 3], [5])]

# PredefinedSplit uses a fold number for each sample. -1 is never a test.
predefined = PredefinedSplit(test_fold=[0, 0, 1, 1, -1, -1])
[test.tolist() for _, test in predefined.split()]  # => [[0, 1], [2, 3]]

####################################################
## 3. Splitters for groups
####################################################

# The samples of one group are always in the same set. Use them when the
# samples of one group (for example one patient) are not independent.
group_kfold = GroupKFold(n_splits=3)
[test.tolist() for _, test in group_kfold.split(data, groups=groups)]  # =>
# [[4, 5], [2, 3], [0, 1]]
leave_group = LeaveOneGroupOut()
[groups[test].tolist() for _, test in leave_group.split(data, groups=groups)]  # =>
# [[1, 1], [2, 2], [3, 3]]
LeavePGroupsOut(n_groups=2).get_n_splits(groups=groups)  # => 3
group_shuffle = GroupShuffleSplit(n_splits=1, test_size=1, random_state=0)
[groups[test].tolist() for _, test in group_shuffle.split(data, groups=groups)]  # =>
# [[3, 3]]

# StratifiedGroupKFold keeps the groups and tries to keep the class fractions.
group_strat = StratifiedGroupKFold(n_splits=3)
len(list(group_strat.split(data, labels, groups=groups)))  # => 3

# check_cv() makes a splitter from an int. classifier=True gives a
# stratified splitter.
check_cv(3, y, classifier=True)  # =>
# StratifiedKFold(n_splits=3, random_state=None, shuffle=False)

####################################################
## 4. Evaluate a model
####################################################

# cross_val_score() fits a clone on each fold and returns the test scores.
scores = cross_val_score(model, X, y, cv=5)
scores.round(3)  # => array([0.967, 1.   , 0.933, 0.967, 1.   ])
round(scores.mean(), 3), round(scores.std(), 3)  # =>
# (np.float64(0.973), np.float64(0.025))

# cv takes an int or a splitter. scoring takes a metric name.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
cross_val_score(model, X, y, cv=cv, scoring="f1_macro").round(3)  # =>
# array([0.967, 0.967, 0.967, 0.967, 0.933])

# cross_validate() gives more: times, many metrics, train scores, and the
# fitted estimators. n_jobs=-1 uses all the CPU cores.
results = cross_validate(
    model,
    X,
    y,
    cv=3,
    scoring=["accuracy", "f1_macro"],
    return_train_score=True,
    return_estimator=True,
    n_jobs=1,
)
sorted(results)  # =>
# ['estimator', 'fit_time', 'score_time', 'test_accuracy', 'test_f1_macro',
#  'train_accuracy', 'train_f1_macro']

# cross_val_predict() gives the prediction of each sample when it was in
# the test fold. method="predict_proba" gives probabilities.
cross_val_predict(model, X, y, cv=5)[::30]  # => array([0, 0, 1, 1, 2])
cross_val_predict(model, X, y, cv=5, method="predict_proba").shape  # => (150, 3)

# permutation_test_score() tests if the score is better than chance.
score, permuted_scores, p_value = permutation_test_score(
    model,
    X,
    y,
    cv=3,
    n_permutations=20,
    random_state=0,
)
round(score, 3), round(p_value, 3)  # => (np.float64(0.973), np.float64(0.048))

####################################################
## 5. Search for hyperparameters
####################################################

# GridSearchCV tries each combination of param_grid with cross-validation.
# Use "<step>__<parameter>" for the steps of a pipeline.
pipe = make_pipeline(StandardScaler(), SVC())
grid = {"svc__C": [0.1, 1, 10], "svc__kernel": ["linear", "rbf"]}
search = GridSearchCV(pipe, grid, cv=5, scoring="accuracy")
search.fit(X, y)
search.best_params_  # => {'svc__C': 10, 'svc__kernel': 'rbf'}
round(search.best_score_, 3)  # => np.float64(0.973)

# refit=True (default) fits best_estimator_ on all the data.
search.best_estimator_.predict(X[:3])  # => array([0, 0, 0])
round(search.score(X, y), 3)  # => 0.987

# cv_results_ has the details of each candidate.
search.cv_results_["mean_test_score"].round(3)  # =>
# array([0.967, 0.92 , 0.967, 0.967, 0.96 , 0.973])
search.cv_results_["rank_test_score"]  # => array([3, 6, 2, 3, 5, 1], dtype=int32)

# A list of dicts gives grids that are not combined.
grids = [{"svc__kernel": ["linear"]}, {"svc__kernel": ["rbf"], "svc__gamma": [0.1, 1]}]
len(GridSearchCV(pipe, grids, cv=3).fit(X, y).cv_results_["params"])  # => 3

# RandomizedSearchCV tries n_iter random candidates. Use distributions
# from scipy.stats for continuous parameters.
random_search = RandomizedSearchCV(
    SVC(),
    {"C": loguniform(1e-2, 1e2)},
    n_iter=5,
    cv=3,
    random_state=0,
)
random_search.fit(X, y).best_params_["C"].round(3)  # => np.float64(7.257)

# With many metrics, refit selects the metric for best_estimator_.
multi = GridSearchCV(
    SVC(),
    {"C": [0.1, 1]},
    scoring=["accuracy", "f1_macro"],
    refit="f1_macro",
    cv=3,
)
multi.fit(X, y).best_params_  # => {'C': 1}

# ParameterGrid and ParameterSampler list the candidates.
list(ParameterGrid({"a": [1, 2], "b": [True]}))  # =>
# [{'a': 1, 'b': True}, {'a': 2, 'b': True}]
sampler = ParameterSampler({"C": loguniform(1e-2, 1e2)}, n_iter=4, random_state=0)
len(list(sampler))  # => 4

####################################################
## 6. Successive halving
####################################################

# Successive halving tries all the candidates with few samples, then keeps
# the best 1/factor of them for the next round, with more samples.
halving = HalvingGridSearchCV(
    DecisionTreeClassifier(random_state=0),
    {"max_depth": [1, 2, 3, 4, 5, 6]},
    factor=2,
    random_state=0,
)
halving.fit(X, y).best_params_  # => {'max_depth': 5}
halving.n_candidates_  # => [6, 3, 2]
halving.n_resources_  # => [37, 74, 148]

# resource can be another parameter, for example "n_estimators".
halving_random = HalvingRandomSearchCV(
    DecisionTreeClassifier(random_state=0),
    {"max_depth": [1, 2, 3, 4], "min_samples_leaf": [1, 5, 10]},
    factor=3,
    random_state=0,
)
halving_random.fit(X, y).n_iterations_  # => 2

####################################################
## 7. Tune the decision threshold
####################################################

X_bin, y_bin = load_breast_cancer(return_X_y=True)
classifier = make_pipeline(StandardScaler(), LogisticRegression())

# FixedThresholdClassifier uses a threshold that you give.
fixed = FixedThresholdClassifier(
    classifier,
    threshold=0.9,
    response_method="predict_proba",
)
fixed.fit(X_bin, y_bin).predict(X_bin[:5])  # => array([0, 0, 0, 0, 0])

# TunedThresholdClassifierCV finds the threshold that maximizes a metric,
# with cross-validation. The default scoring is "balanced_accuracy".
tuned = TunedThresholdClassifierCV(
    classifier,
    scoring="f1",
    cv=5,
    store_cv_results=True,
)
tuned.fit(X_bin, y_bin)
round(tuned.best_threshold_, 3), round(tuned.best_score_, 3)  # =>
# (np.float64(0.485), np.float64(0.985))
tuned.cv_results_["thresholds"].shape  # => (100,)

####################################################
## 8. Learning and validation curves
####################################################

# learning_curve() gives the scores for more and more training samples.
sizes, train_curve, test_curve = learning_curve(
    model,
    X,
    y,
    train_sizes=[0.3, 0.6, 1.0],
    cv=5,
    shuffle=True,
    random_state=0,
)
sizes  # => array([ 36,  72, 120])
test_curve.mean(axis=1).round(3)  # => array([0.94 , 0.96 , 0.973])

# validation_curve() gives the scores for each value of one parameter.
train_scores, test_scores = validation_curve(
    model,
    X,
    y,
    param_name="C",
    param_range=[0.01, 1, 100],
    cv=5,
)
test_scores.mean(axis=1).round(3)  # => array([0.86 , 0.973, 0.98 ])

# The Display classes compute the curves and draw them.
learning = LearningCurveDisplay.from_estimator(
    model,
    X,
    y,
    cv=3,
    train_sizes=[0.5, 1.0],
)
learning.train_sizes  # => array([ 50, 100])
validation = ValidationCurveDisplay.from_estimator(
    model,
    X,
    y,
    param_name="C",
    param_range=[0.1, 1, 10],
    cv=3,
)
validation.param_range  # => array([ 0.1,  1. , 10. ])

# Make the display from the values, then call plot().
fig, ax = plt.subplots()
manual = LearningCurveDisplay(
    train_sizes=sizes,
    train_scores=train_curve,
    test_scores=test_curve,
)
manual.plot(ax=ax).ax_.get_xlabel()  # => 'Number of samples in the training set'
plt.close("all")

####################################################
## 9. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.model_selection.html
# - Cross-validation: https://scikit-learn.org/1.9/modules/cross_validation.html
# - Hyperparameter search: https://scikit-learn.org/1.9/modules/grid_search.html
# - Decision threshold: https://scikit-learn.org/1.9/modules/classification_threshold.html
# - Learning curves: https://scikit-learn.org/1.9/modules/learning_curve.html

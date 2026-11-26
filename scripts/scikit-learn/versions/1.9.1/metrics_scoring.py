"""Learn sklearn.metrics (scoring) in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.metrics (model selection interface)

The scoring interface of sklearn.metrics changes a metric into a scorer.
A scorer is a callable scorer(estimator, X, y) that returns a score, where
greater is better. Use scorers in the "scoring" parameter of
cross-validation and of the search tools.

Install:
    pip install scikit-learn==1.9.1
"""

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    check_scoring,
    fbeta_score,
    get_scorer,
    get_scorer_names,
    log_loss,
    make_scorer,
)
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True)
model = LogisticRegression(max_iter=500).fit(X, y)

####################################################
## 1. Scoring strings
####################################################

# get_scorer_names() gives all the strings for the scoring parameter.
names = get_scorer_names()
len(names)  # => 58
names[:4]  # =>
# ['accuracy', 'adjusted_mutual_info_score', 'adjusted_rand_score', 'average_precision']

# Errors and losses have a "neg_" prefix, because greater must be better.
[name for name in names if name.startswith("neg_mean")][:3]  # =>
# ['neg_mean_absolute_error', 'neg_mean_absolute_percentage_error',
#  'neg_mean_gamma_deviance']

# Use a string in cross-validation and search.
cross_val_score(model, X, y, cv=3, scoring="f1_macro").round(3)  # =>
# array([0.98 , 0.959, 0.98 ])

####################################################
## 2. get_scorer() and check_scoring()
####################################################

# get_scorer() gives the scorer object of a string.
accuracy = get_scorer("accuracy")
accuracy  # => make_scorer(accuracy_score, response_method='predict')
round(accuracy(model, X, y), 3)  # => 0.973

# A loss scorer returns the negative value.
round(get_scorer("neg_log_loss")(model, X, y), 3)  # => -0.12
round(log_loss(y, model.predict_proba(X)), 3)  # => 0.12

# check_scoring() gives the scorer for the scoring parameter of an estimator.
# scoring=None gives the score() method of the estimator.
check_scoring(model)  # => LogisticRegression.score
check_scoring(model, scoring="recall_macro")  # =>
# make_scorer(recall_score, response_method='predict', pos_label=None, average=macro)

# A list or a dict of metrics gives a multi-metric scorer.
multi = check_scoring(model, scoring=["accuracy", "f1_macro"])
{name: round(value, 3) for name, value in multi(model, X, y).items()}  # =>
# {'accuracy': 0.973, 'f1_macro': 0.973}

# allow_none=True returns None for an estimator with no score() method,
# for example a transformer.
check_scoring(StandardScaler(), allow_none=True) is None  # => True

####################################################
## 3. make_scorer()
####################################################

# make_scorer() makes a scorer from a metric function. Give the other
# parameters of the metric as keyword arguments.
f2_scorer = make_scorer(fbeta_score, beta=2, average="macro")
f2_scorer  # =>
# make_scorer(fbeta_score, response_method='predict', beta=2, average=macro)
round(f2_scorer(model, X, y), 3)  # => 0.973

# greater_is_better=False makes the sign negative, for a loss.
# response_method selects the method of the estimator: "predict" (default),
# "predict_proba", "decision_function", or a list in order of preference.
loss_scorer = make_scorer(
    log_loss,
    greater_is_better=False,
    response_method="predict_proba",
)
round(loss_scorer(model, X, y), 3)  # => -0.12

# cross_validate() takes many scorers in a dict.
results = cross_validate(
    model,
    X,
    y,
    cv=3,
    scoring={"f2": f2_scorer, "accuracy": "accuracy"},
)
sorted(results)  # => ['fit_time', 'score_time', 'test_accuracy', 'test_f2']

####################################################
## 4. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.metrics.html
# - User guide: https://scikit-learn.org/1.9/modules/model_evaluation.html#scoring-parameter

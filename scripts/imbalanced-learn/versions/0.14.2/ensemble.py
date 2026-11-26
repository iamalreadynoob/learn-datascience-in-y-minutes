"""Learn imblearn.ensemble in Y minutes.

Module: imbalanced-learn 0.14.2
Part:   imblearn.ensemble

imblearn.ensemble has classifiers that train many estimators on balanced
subsets of the data. Each estimator gets its own resampled subset. Use these
classifiers in place of the scikit-learn ensembles when the classes are
imbalanced.

Install:
    pip install imbalanced-learn==0.14.2
"""

from imblearn.ensemble import (
    BalancedBaggingClassifier,
    BalancedRandomForestClassifier,
    EasyEnsembleClassifier,
    RUSBoostClassifier,
)
from imblearn.over_sampling import SMOTE
from sklearn.base import ClassifierMixin
from sklearn.datasets import make_classification
from sklearn.ensemble import BaggingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# A binary dataset with 95% of class 0 and 5% of class 1.
X, y = make_classification(
    n_samples=1000,
    n_features=4,
    n_informative=2,
    n_redundant=0,
    weights=[0.95, 0.05],
    flip_y=0,
    class_sep=0.5,
    random_state=0,
)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    stratify=y,
    random_state=0,
)


def balanced_accuracy(model: ClassifierMixin) -> float:
    return float(balanced_accuracy_score(y_test, model.predict(X_test)))


####################################################
## 1. BalancedBaggingClassifier
####################################################

# The bagging of scikit-learn trains each tree on imbalanced data.
bagging = BaggingClassifier(random_state=0).fit(X_train, y_train)
balanced_accuracy(bagging)  # => 0.7062324929971989

# BalancedBaggingClassifier under-samples each bootstrap sample first.
# The defaults are n_estimators=10, a decision tree, and RandomUnderSampler.
balanced_bagging = BalancedBaggingClassifier(random_state=0)
balanced_bagging.fit(X_train, y_train)
balanced_accuracy(balanced_bagging)  # => 0.828781512605042

# Each fitted estimator is a pipeline: the sampler, then the classifier.
len(balanced_bagging.estimators_)  # => 10
first = balanced_bagging.estimators_[0]
first[0]  # => RandomUnderSampler(random_state=1702673635)
first[1]  # => DecisionTreeClassifier(random_state=2087557356)
balanced_bagging.sampler_  # => RandomUnderSampler()
balanced_bagging.classes_  # => array([0, 1])
balanced_bagging.predict_proba(X_test[:2])  # => array([[1., 0.],
#                                                       [1., 0.]])

# estimators_samples_ gives the rows of each bootstrap sample.
balanced_bagging.estimators_samples_[0].shape  # => (750,)

# sampler sets a different sampler, for example SMOTE. estimator sets the
# classifier. decision_function() exists if the classifier has it.
smote_bagging = BalancedBaggingClassifier(
    estimator=LogisticRegression(),
    n_estimators=5,
    sampler=SMOTE(random_state=0),
    random_state=0,
)
smote_bagging.fit(X_train, y_train)
balanced_accuracy(smote_bagging)  # => 0.8410364145658263
smote_bagging.decision_function(X_test[:2]).round(3)  # => array([-0.414, -1.86 ])

# sampling_strategy and replacement go to the default RandomUnderSampler.
# oob_score=True scores each estimator on the rows that it did not see.
oob_bagging = BalancedBaggingClassifier(
    n_estimators=20,
    sampling_strategy=0.5,
    replacement=True,
    oob_score=True,
    random_state=0,
)
oob_bagging.fit(X_train, y_train)
oob_bagging.oob_score_  # => 0.9226666666666666

# The other parameters are the parameters of BaggingClassifier: max_samples,
# max_features, bootstrap, bootstrap_features, warm_start, n_jobs, verbose.

####################################################
## 2. BalancedRandomForestClassifier
####################################################

# BalancedRandomForestClassifier under-samples the data for each tree.
# The defaults are sampling_strategy="all", replacement=True, and
# bootstrap=False.
forest = BalancedRandomForestClassifier(random_state=0)
forest.fit(X_train, y_train)
balanced_accuracy(forest)  # => 0.8203781512605042
len(forest.estimators_)  # => 100
forest.feature_importances_.round(3)  # => array([0.131, 0.194, 0.561, 0.114])
forest.predict_proba(X_test[:1])  # => array([[0.88, 0.12]])
forest.predict_log_proba(X_test[:1]).round(3)  # => array([[-0.128, -2.12 ]])

# score() gives the accuracy, not the balanced accuracy.
forest.score(X_test, y_test)  # => 0.884

# samplers_ and pipelines_ give the sampler and the pipeline of each tree.
forest.samplers_[0]  # => RandomUnderSampler(random_state=398764591, replacement=True,
#                                         sampling_strategy='all')
forest.estimators_[0]  # => DecisionTreeClassifier(max_features='sqrt',
#                                                random_state=209652396)
type(forest.pipelines_[0]).__name__  # => 'Pipeline'

# The other parameters are the parameters of RandomForestClassifier.
small_forest = BalancedRandomForestClassifier(
    n_estimators=50,
    max_depth=3,
    sampling_strategy="auto",
    replacement=False,
    bootstrap=True,
    random_state=0,
)
small_forest.fit(X_train, y_train)
balanced_accuracy(small_forest)  # => 0.8221288515406162

# apply() gives the leaf index in each tree. decision_path() gives the nodes.
small_forest.apply(X_test[:2]).shape  # => (2, 50)
small_forest.decision_path(X_test[:2])[0].shape  # => (2, 574)

####################################################
## 3. EasyEnsembleClassifier
####################################################

# EasyEnsembleClassifier trains AdaBoost on n_estimators balanced subsets.
easy = EasyEnsembleClassifier(n_estimators=10, random_state=0)
easy.fit(X_train, y_train)
balanced_accuracy(easy)  # => 0.7615546218487395
easy.estimator_  # => Pipeline(steps=[('sampler', RandomUnderSampler()),
#                                     ('classifier', AdaBoostClassifier())])

# estimator replaces AdaBoost.
easy_logistic = EasyEnsembleClassifier(
    n_estimators=5,
    estimator=LogisticRegression(),
    random_state=0,
)
easy_logistic.fit(X_train, y_train)
balanced_accuracy(easy_logistic)  # => 0.834733893557423

####################################################
## 4. RUSBoostClassifier
####################################################

# RUSBoostClassifier is AdaBoost that under-samples the data at each
# boosting step. The default estimator is a decision stump.
rusboost = RUSBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=2),
    n_estimators=20,
    learning_rate=0.5,
    random_state=0,
)
rusboost.fit(X_train, y_train)
balanced_accuracy(rusboost)  # => 0.7142857142857143

# Boosting can stop early. Thus estimators_ can have fewer estimators than
# n_estimators.
len(rusboost.estimators_)  # => 2
rusboost.estimator_weights_[:2].round(3)  # => array([0.772, 1.3  ])
rusboost.estimator_errors_[:2].round(3)  # => array([0.176, 0.069])
rusboost.samplers_[0]  # => RandomUnderSampler(random_state=398764591)
rusboost.decision_function(X_test[:1]).round(3)  # => array([-2.])

# The staged_* methods give one result after each boosting step.
staged_scores = rusboost.staged_score(X_test, y_test)
[round(score, 3) for score in staged_scores]  # => [0.848, 0.908]
next(rusboost.staged_predict(X_test[:3]))  # => array([0, 0, 0])
next(rusboost.staged_predict_proba(X_test[:1])).round(3)  # => array([[0.881, 0.119]])
next(rusboost.staged_decision_function(X_test[:1])).round(3)  # => array([-2.])

# Deprecated in 0.12: do not set algorithm. RUSBoost will always use SAMME.
# RUSBoostClassifier(algorithm="SAMME").fit(X_train, y_train)
# Shows FutureWarning: `algorithm` parameter is deprecated in 0.12 and will be
# removed in 0.14. In the future, the SAMME algorithm will always be used.

####################################################
## 5. References
####################################################

# - API reference: https://imbalanced-learn.org/0.14/references/ensemble.html
# - User guide: https://imbalanced-learn.org/0.14/ensemble.html

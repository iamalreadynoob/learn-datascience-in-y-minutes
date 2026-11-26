"""Learn imblearn.model_selection in Y minutes.

Module: imbalanced-learn 0.14.2
Part:   imblearn.model_selection

imblearn.model_selection has InstanceHardnessCV, a cross-validation splitter.
It puts the samples that are hard to classify equally in all the folds. Use
it in place of StratifiedKFold when a binary dataset has noisy samples.

Install:
    pip install imbalanced-learn==0.14.2
"""

import numpy as np
from imblearn.model_selection import InstanceHardnessCV
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, cross_validate

# A binary dataset with 10% of class 1 and 5% of noisy labels.
X, y = make_classification(
    n_samples=1000,
    n_informative=3,
    n_redundant=1,
    weights=[0.9, 0.1],
    class_sep=2,
    flip_y=0.05,
    random_state=10,
)
np.bincount(y)  # => array([877, 123])

####################################################
## 1. InstanceHardnessCV
####################################################

# New in 0.14.0.
# estimator must have predict_proba(). The splitter uses it with
# cross-validation to find the instance hardness of each sample. The
# instance hardness is high if the estimator gives a low probability to the
# true class.
classifier = LogisticRegression()
hardness_cv = InstanceHardnessCV(classifier)
hardness_cv  # => InstanceHardnessCV(estimator=LogisticRegression(), n_splits=5,
#                                    pos_label=None)

# n_splits (default 5) sets the number of folds.
hardness_cv.get_n_splits()  # => 5

# Give the splitter to cv of any cross-validation function.
results = cross_validate(classifier, X, y, cv=hardness_cv)
results["test_score"].round(3)  # => array([0.975, 0.965, 0.96 , 0.955, 0.965])

# split() gives the train and test indices. Each test fold has about the
# same number of samples of each class.
three_folds = InstanceHardnessCV(classifier, n_splits=3)
for train_index, test_index in three_folds.split(X, y):
    print(len(train_index), len(test_index), np.bincount(y[test_index]))
# prints:
# 666 334 [293  41]
# 667 333 [292  41]
# 667 333 [292  41]

# pos_label sets the class that the hardness uses. None (the default) uses
# the second class (estimator.classes_[1]).
negative_cv = InstanceHardnessCV(classifier, n_splits=3, pos_label=0)
negative_scores = cross_val_score(classifier, X, y, cv=negative_cv)
negative_scores.round(3)  # => array([0.955, 0.955, 0.964])

# The splitter supports only binary targets.
# next(hardness_cv.split(X, np.arange(1000) % 3))
# Raises ValueError: InstanceHardnessCV only supports binary classification.

# The groups parameter of split() exists for compatibility. If you give it,
# the splitter shows a UserWarning and ignores it.

####################################################
## 2. Use it with a sampler
####################################################

# Use an imblearn pipeline to resample only the training folds.
pipe = make_pipeline(SMOTE(random_state=0), LogisticRegression())
scores = cross_val_score(pipe, X, y, scoring="balanced_accuracy", cv=hardness_cv)
scores.round(3)  # => array([0.845, 0.885, 0.86 , 0.843, 0.846])

####################################################
## 3. References
####################################################

# - API reference: https://imbalanced-learn.org/0.14/references/model_selection.html
# - User guide: https://imbalanced-learn.org/0.14/model_selection.html
# - Release notes 0.14: https://imbalanced-learn.org/0.14/whats_new/v0.14.html

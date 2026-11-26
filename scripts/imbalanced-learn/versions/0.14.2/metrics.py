"""Learn imblearn.metrics in Y minutes.

Module: imbalanced-learn 0.14.2
Part:   imblearn.metrics

imblearn.metrics scores classifiers on imbalanced data. The accuracy is high
when a model ignores a small class, but these metrics are not. Use them to
compare models and as the scoring of a search.

Install:
    pip install imbalanced-learn==0.14.2
"""

import numpy as np
from imblearn.metrics import (
    classification_report_imbalanced,
    geometric_mean_score,
    macro_averaged_mean_absolute_error,
    make_index_balanced_accuracy,
    sensitivity_score,
    sensitivity_specificity_support,
    specificity_score,
)
from sklearn.metrics import make_scorer, mean_absolute_error

# Three classes. Class 0 has 6 samples. Classes 1 and 2 have 2 samples each.
y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 2, 2])
y_pred = np.array([0, 0, 0, 0, 1, 2, 1, 0, 2, 2])

# A binary target. Class 1 is the positive class.
y_true_binary = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
y_pred_binary = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 0])

####################################################
## 1. Sensitivity and specificity
####################################################

# The sensitivity is the recall: TP / (TP + FN).
# The specificity is the recall of the negative class: TN / (TN + FP).
# For a binary target, average="binary" (the default) scores pos_label.
sensitivity_score(y_true_binary, y_pred_binary)  # => np.float64(0.5)
specificity_score(y_true_binary, y_pred_binary)  # => np.float64(0.875)

# pos_label (default 1) sets the positive class.
sensitivity_score(y_true_binary, y_pred_binary, pos_label=0)  # => np.float64(0.875)

# For more classes, set average. None gives one value for each class.
sensitivity_score(y_true, y_pred, average=None)  # => array([0.66666667, 0.5       ,
#                                                         1.        ])
specificity_score(y_true, y_pred, average="macro")  # => np.float64(0.8333333333333334)

# labels selects the classes that the average uses.
sensitivity_score(y_true, y_pred, labels=[1, 2], average="macro")  # => np.float64(0.75)

# sensitivity_specificity_support() gives the three values together.
# With average=None (the default), it gives one value for each class.
per_class = sensitivity_specificity_support(y_true, y_pred)
per_class  # => (array([0.66666667, 0.5       , 1.        ]),
#                array([0.75 , 0.875, 0.875]),
#                array([6, 2, 2]))

# "macro" gives the mean of the classes. "weighted" weights each class by
# its support. "micro" counts all the samples together. Then the support
# is None.
macro = sensitivity_specificity_support(y_true, y_pred, average="macro")
macro  # => (np.float64(0.7222222222222222), np.float64(0.8333333333333334), None)
weighted = sensitivity_specificity_support(y_true, y_pred, average="weighted")
weighted  # => (np.float64(0.7), np.float64(0.8), None)
micro = sensitivity_specificity_support(y_true, y_pred, average="micro")
micro  # => (np.float64(0.7), np.float64(0.85), None)

####################################################
## 2. Geometric mean
####################################################

# geometric_mean_score() gives the geometric mean of the class recalls. It
# is 0 if the recall of one class is 0. average="multiclass" (the default)
# uses all the classes.
geometric_mean_score(y_true, y_pred)  # => np.float64(0.6933612743506347)

# Other averages give the geometric mean of the sensitivity and the
# specificity of each class.
geometric_mean_score(y_true, y_pred, average=None)  # => array([0.70710678, 0.66143783,
#                                                            0.93541435])
macro_gmean = geometric_mean_score(y_true, y_pred, average="macro")
macro_gmean  # => np.float64(0.775791113542719)
binary_gmean = geometric_mean_score(y_true_binary, y_pred_binary, average="binary")
binary_gmean  # => np.float64(0.6614378277661477)

# correction replaces a recall of 0. Thus one bad class does not make the
# score 0.
all_zero = np.zeros(10, dtype=int)
geometric_mean_score(y_true, all_zero)  # => np.float64(0.0)
corrected = geometric_mean_score(y_true, all_zero, correction=0.001)
corrected  # => np.float64(0.010000000000000004)

# sample_weight gives a weight to each sample.
weights = np.array([1, 1, 1, 1, 1, 1, 1, 1, 3, 1])
weighted_gmean = geometric_mean_score(
    y_true_binary,
    y_pred_binary,
    average="binary",
    sample_weight=weights,
)
weighted_gmean  # => np.float64(0.7905694150420949)

# Use make_scorer() to give the metric to a search or to cross_val_score().
gmean_scorer = make_scorer(geometric_mean_score)
gmean_scorer  # => make_scorer(geometric_mean_score, response_method='predict')

####################################################
## 3. Index balanced accuracy
####################################################

# make_index_balanced_accuracy() returns a decorator. The decorated metric
# adds a penalty when the class recalls are very different.
# alpha (default 0.1) weights the dominance. squared=True (the default)
# squares the metric first.
iba_gmean = make_index_balanced_accuracy(alpha=0.1, squared=True)(
    geometric_mean_score,
)
iba_gmean(y_true, y_pred)  # => np.float64(0.47540819169392345)

iba_sensitivity = make_index_balanced_accuracy(alpha=0.5, squared=False)(
    sensitivity_score,
)
iba_sensitivity(y_true, y_pred, average="macro")  # => np.float64(0.6820987654320987)

####################################################
## 4. The imbalanced classification report
####################################################

# The report gives the precision (pre), recall (rec), specificity (spe),
# f1, geometric mean (geo), index balanced accuracy (iba), and support (sup).
# target_names sets the row names. digits (default 2) sets the precision.
print(
    classification_report_imbalanced(
        y_true,
        y_pred,
        target_names=["low", "mid", "high"],
        digits=3,
    ),
)
# prints:
#                    pre       rec       spe        f1       geo       iba       sup
#
#         low      0.800     0.667     0.750     0.727     0.707     0.496         6
#         mid      0.500     0.500     0.875     0.500     0.661     0.421         2
#        high      0.667     1.000     0.875     0.800     0.935     0.886         2
#
# avg / total      0.713     0.700     0.800     0.696     0.744     0.559        10

# output_dict=True returns a dict. The keys of the classes are strings.
report = classification_report_imbalanced(y_true, y_pred, output_dict=True)
list(report)  # => ['0', '1', '2', 'avg_pre', 'avg_rec', 'avg_spe', 'avg_f1',
#                    'avg_geo', 'avg_iba', 'total_support']
round(report["0"]["rec"], 3)  # => np.float64(0.667)

# zero_division sets the value when a metric divides by zero. "warn" (the
# default) gives 0 and shows an UndefinedMetricWarning.
report_zero = classification_report_imbalanced(
    y_true,
    all_zero,
    output_dict=True,
    zero_division=0,
)
report_zero["1"]["pre"]  # => np.float64(0.0)

# alpha sets the alpha of the iba column (default 0.1).

####################################################
## 5. Ordinal classification
####################################################

# macro_averaged_mean_absolute_error() computes the MAE for each class,
# then the mean. Use it when the classes have an order (1 < 2 < 3).
y_true_ordinal = np.array([1, 1, 1, 1, 1, 1, 2, 2, 3, 3])
y_pred_ordinal = np.array([1, 1, 1, 1, 2, 3, 2, 1, 3, 3])
macro_mae = macro_averaged_mean_absolute_error(y_true_ordinal, y_pred_ordinal)
macro_mae  # => np.float64(0.3333333333333333)

# The usual MAE gives more weight to the large class.
mean_absolute_error(y_true_ordinal, y_pred_ordinal)  # => 0.4

####################################################
## 6. References
####################################################

# - API reference: https://imbalanced-learn.org/0.14/references/metrics.html
# - User guide: https://imbalanced-learn.org/0.14/metrics.html

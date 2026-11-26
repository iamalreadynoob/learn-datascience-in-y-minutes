"""Learn sklearn.metrics (classification) in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.metrics (classification and ranking metrics)

The classification metrics of sklearn.metrics compare the true labels with
the predicted labels or scores. Use accuracy, precision, recall, and F1 for
labels. Use ROC AUC, average precision, and log loss for scores and
probabilities. The Display classes draw the confusion matrix and the curves.

Install:
    pip install scikit-learn==1.9.1
    pip install matplotlib
"""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    DetCurveDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    class_likelihood_ratios,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    confusion_matrix_at_thresholds,
    coverage_error,
    d2_brier_score,
    d2_log_loss_score,
    dcg_score,
    det_curve,
    f1_score,
    fbeta_score,
    hamming_loss,
    hinge_loss,
    jaccard_score,
    label_ranking_average_precision_score,
    label_ranking_loss,
    log_loss,
    matthews_corrcoef,
    metric_at_thresholds,
    multilabel_confusion_matrix,
    ndcg_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    top_k_accuracy_score,
    zero_one_loss,
)
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
y_pred = np.array([0, 0, 1, 0, 1, 1, 0, 1, 1, 1])
y_score = np.array([0.1, 0.3, 0.6, 0.2, 0.9, 0.7, 0.4, 0.8, 0.65, 0.95])

####################################################
## 1. Metrics for labels
####################################################

# accuracy_score() is the fraction of correct labels.
# normalize=False gives the count.
accuracy_score(y_true, y_pred)  # => 0.8
accuracy_score(y_true, y_pred, normalize=False)  # => 8.0

# confusion_matrix(): rows are the true classes, columns are the predicted
# classes. For binary: [[TN, FP], [FN, TP]].
confusion_matrix(y_true, y_pred)  # => array([[3, 1],
#                                             [1, 5]])

# normalize="true" divides each row by its sum ("pred", "all" also work).
confusion_matrix(y_true, y_pred, normalize="true")  # =>
# array([[0.75      , 0.25      ],
#        [0.16666667, 0.83333333]])

# precision = TP / (TP + FP). recall = TP / (TP + FN).
# F1 is the harmonic mean of precision and recall.
precision_score(y_true, y_pred)  # => 0.8333333333333334
recall_score(y_true, y_pred)  # => 0.8333333333333334
round(f1_score(y_true, y_pred), 3)  # => 0.833

# fbeta_score() with beta > 1 gives more weight to recall.
round(fbeta_score(y_true, y_pred, beta=2), 3)  # => 0.833

# pos_label selects the positive class.
recall_score(y_true, y_pred, pos_label=0)  # => 0.75

# precision_recall_fscore_support() gives the 4 values for each class.
precision, recall, fscore, support = precision_recall_fscore_support(y_true, y_pred)
support  # => array([4, 6])

# classification_report() gives a text table. output_dict=True gives a dict.
print(classification_report(y_true, y_pred, target_names=["neg", "pos"]))
# prints:
#               precision    recall  f1-score   support
#
#          neg       0.75      0.75      0.75         4
#          pos       0.83      0.83      0.83         6
#
#     accuracy                           0.80        10
#    macro avg       0.79      0.79      0.79        10
# weighted avg       0.80      0.80      0.80        10
#
report = classification_report(y_true, y_pred, output_dict=True)
round(report["1"]["f1-score"], 3)  # => 0.833

# balanced_accuracy_score() is the mean recall of the classes. Use it for
# imbalanced classes. adjusted=True gives 0 for a random guess.
round(balanced_accuracy_score(y_true, y_pred), 3)  # => 0.792

# matthews_corrcoef() and cohen_kappa_score() use all four cells.
round(matthews_corrcoef(y_true, y_pred), 3)  # => 0.583
round(cohen_kappa_score(y_true, y_pred), 3)  # => 0.583

# New in 1.9: replace_undefined_by sets the value when kappa is undefined.
# It also gives an UndefinedMetricWarning. Here, the code hides it.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UndefinedMetricWarning)
    cohen_kappa_score([1, 1], [1, 1], labels=[0, 1], replace_undefined_by=0.0)  # => 0.0

# jaccard_score() is the intersection over the union.
round(jaccard_score(y_true, y_pred), 3)  # => 0.714

# zero_one_loss() is 1 - accuracy. hamming_loss() is the fraction of wrong
# labels (also for multilabel).
round(zero_one_loss(y_true, y_pred), 3)  # => 0.2
round(hamming_loss(y_true, y_pred), 3)  # => 0.2

# class_likelihood_ratios() gives LR+ and LR-.
positive_lr, negative_lr = class_likelihood_ratios(y_true, y_pred)
round(positive_lr, 3), round(negative_lr, 3)  # => (3.333, 0.222)

####################################################
## 2. Multiclass and multilabel averages
####################################################

y_true_3 = [0, 1, 2, 2, 1, 0]
y_pred_3 = [0, 2, 2, 2, 1, 1]

# average=None gives one value for each class.
f1_score(y_true_3, y_pred_3, average=None).round(3)  # => array([0.667, 0.5  , 0.8  ])

# "macro" is the mean over the classes. "weighted" uses the support.
# "micro" counts all the TP, FP, and FN together.
round(f1_score(y_true_3, y_pred_3, average="macro"), 3)  # => 0.656
round(f1_score(y_true_3, y_pred_3, average="weighted"), 3)  # => 0.656
round(f1_score(y_true_3, y_pred_3, average="micro"), 3)  # => 0.667

# zero_division sets the value when the metric divides by zero.
precision_score([0, 1], [0, 0], zero_division=0.0)  # => 0.0

# multilabel_confusion_matrix() gives one 2x2 matrix for each label.
multilabel_true = np.array([[1, 0, 1], [0, 1, 0]])
multilabel_pred = np.array([[1, 0, 0], [0, 1, 1]])
multilabel_confusion_matrix(multilabel_true, multilabel_pred).shape  # => (3, 2, 2)
accuracy_score(multilabel_true, multilabel_pred)  # => 0.0
round(hamming_loss(multilabel_true, multilabel_pred), 3)  # => 0.333
jaccard_score(multilabel_true, multilabel_pred, average="samples")  # => 0.5

####################################################
## 3. Metrics for scores and probabilities
####################################################

# roc_auc_score() is the area under the ROC curve (0.5 is random).
round(roc_auc_score(y_true, y_score), 3)  # => 0.958

# average_precision_score() summarizes the precision-recall curve.
round(average_precision_score(y_true, y_score), 3)  # => 0.976

# log_loss() is the cross-entropy. brier_score_loss() is the mean squared
# error of the probabilities. Smaller is better for both.
# Deprecated in 1.9: the y_pred parameter of log_loss(). Use y_proba.
round(log_loss(y_true, y_proba=y_score), 3)  # => 0.369
round(brier_score_loss(y_true, y_score), 3)  # => 0.113

# The D2 scores compare the loss with a model that predicts the class
# frequencies. 1 is best, 0 is no better than the baseline.
round(d2_log_loss_score(y_true, y_proba=y_score), 3)  # => 0.452
round(d2_brier_score(y_true, y_score), 3)  # => 0.531

# For multiclass, roc_auc_score() needs probabilities and multi_class.
proba_3 = np.array([[0.7, 0.2, 0.1], [0.2, 0.3, 0.5], [0.1, 0.2, 0.7]] * 2)
roc_auc_score(y_true_3, proba_3, multi_class="ovr")  # => 0.6666666666666666

# top_k_accuracy_score() counts a hit if the true class is in the top k.
top_k_accuracy_score(y_true_3, proba_3, k=2)  # => 0.6666666666666666

# hinge_loss() takes the decision function of a linear classifier.
round(hinge_loss([-1, 1, 1], [-2.0, 0.5, 2.0]), 3)  # => 0.167

####################################################
## 4. Curves and thresholds
####################################################

# roc_curve() gives the false and true positive rates at each threshold.
fpr, tpr, thresholds = roc_curve(y_true, y_score)
fpr  # => array([0.  , 0.  , 0.  , 0.25, 0.25, 1.  ])
tpr.round(3)  # => array([0.   , 0.167, 0.833, 0.833, 1.   , 1.   ])

# auc() computes the area under any curve with the trapezoidal rule.
round(auc(fpr, tpr), 3)  # => 0.958

# precision_recall_curve() gives the precision and the recall.
precision, recall, thresholds = precision_recall_curve(y_true, y_score)
precision.round(2)  # =>
# array([0.6 , 0.67, 0.75, 0.86, 0.83, 1.  , 1.  , 1.  , 1.  , 1.  , 1.  ])

# det_curve() gives the false positive and false negative rates.
fpr, fnr, thresholds = det_curve(y_true, y_score)
fnr.round(2)  # => array([0.  , 0.17, 0.17])

# New in 1.8: confusion_matrix_at_thresholds() gives TN, FP, FN, and TP at
# each threshold. Give pos_label and sample_weight as keywords.
tns, fps, fns, tps, thresholds = confusion_matrix_at_thresholds(y_true, y_score)
tps  # => array([1., 2., 3., 4., 5., 5., 6., 6., 6., 6.])

# New in 1.9: metric_at_thresholds() computes any metric at each threshold.
values, thresholds = metric_at_thresholds(y_true, y_score, accuracy_score)
thresholds[values.argmax()], values.max()  # => (np.float64(0.65), np.float64(0.9))

####################################################
## 5. Ranking metrics
####################################################

# These metrics compare a ranking (scores) with the relevant labels.
relevance = np.array([[1, 0, 1, 0]])
scores = np.array([[0.9, 0.8, 0.3, 0.1]])
round(label_ranking_average_precision_score(relevance, scores), 3)  # => 0.833
round(label_ranking_loss(relevance, scores), 3)  # => 0.25
coverage_error(relevance, scores)  # => 3.0

# dcg_score() and ndcg_score() give more weight to the top of the ranking.
# k keeps only the top k.
gains = np.array([[3, 2, 0, 1]])
round(dcg_score(gains, scores), 3)  # => 4.693
round(ndcg_score(gains, scores), 3)  # => 0.985
round(ndcg_score(gains, scores, k=2), 3)  # => 1.0

####################################################
## 6. Displays
####################################################

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
classifier = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)

# from_estimator() computes the values and draws the plot.
matrix = ConfusionMatrixDisplay.from_estimator(classifier, X_test, y_test)
matrix.confusion_matrix  # => array([[50,  3],
#                                    [ 3, 87]])

# from_predictions() uses labels or scores that you already have.
normalized = ConfusionMatrixDisplay.from_predictions(y_true, y_pred, normalize="true")
normalized.confusion_matrix  # => array([[0.75      , 0.25      ],
#                                        [0.16666667, 0.83333333]])

roc = RocCurveDisplay.from_estimator(classifier, X_test, y_test, name="logreg")
round(roc.roc_auc, 3)  # => 0.991
roc.line_.get_label()  # => 'logreg (AUC = 0.99)'

# Draw more curves on the same axes with ax.
y_test_score = classifier.decision_function(X_test)
fig, ax = plt.subplots()
PrecisionRecallDisplay.from_predictions(y_test, y_test_score, name="logreg", ax=ax)
det = DetCurveDisplay.from_predictions(y_test, y_test_score, name="logreg")
det.line_.get_label()  # => 'logreg'

# from_cv_results() draws one curve for each fold of cross_validate().
# It needs return_estimator=True and return_indices=True.
cv_results = cross_validate(
    classifier,
    X,
    y,
    cv=3,
    return_estimator=True,
    return_indices=True,
)
roc_folds = RocCurveDisplay.from_cv_results(cv_results, X, y)
len(roc_folds.line_)  # => 3

# New in 1.9: PrecisionRecallDisplay.from_cv_results().
pr_folds = PrecisionRecallDisplay.from_cv_results(cv_results, X, y)
len(pr_folds.line_)  # => 3

# Make a display from the values, then call plot().
manual = PrecisionRecallDisplay(precision=precision, recall=recall, name="manual")
manual.plot().line_.get_label()  # => 'manual'
plt.close("all")

####################################################
## 7. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.metrics.html
# - Classification metrics: https://scikit-learn.org/1.9/modules/model_evaluation.html#classification-metrics
# - Ranking metrics: https://scikit-learn.org/1.9/modules/model_evaluation.html#multilabel-ranking-metrics
# - Visualizations: https://scikit-learn.org/1.9/visualizations.html

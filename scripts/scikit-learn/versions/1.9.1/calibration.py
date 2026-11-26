"""Learn sklearn.calibration in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.calibration

sklearn.calibration makes the predicted probabilities of a classifier match
the real frequencies. Use it when you need good probabilities, not only good
labels. It also draws calibration curves (reliability diagrams).

Install:
    pip install scikit-learn==1.9.1
    pip install matplotlib
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.calibration import (
    CalibratedClassifierCV,
    CalibrationDisplay,
    calibration_curve,
)
from sklearn.datasets import make_classification
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC

X, y = make_classification(n_samples=1000, n_features=10, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

####################################################
## 1. Calibrate a classifier
####################################################

# LinearSVC has no predict_proba(). CalibratedClassifierCV adds it.
# method="sigmoid" (the default) is Platt scaling. cv=None uses 5 folds.
calibrated = CalibratedClassifierCV(LinearSVC(), method="sigmoid")
calibrated.fit(X_train, y_train)  # => CalibratedClassifierCV(estimator=LinearSVC())
calibrated.predict_proba(X_test[:2]).round(3)  # => array([[0.963, 0.037],
#                                                          [0.027, 0.973]])
calibrated.predict(X_test[:2])  # => array([0, 1])
calibrated.score(X_test, y_test)  # => 0.952

# With ensemble="auto" (the default) and cv, there is one calibrated
# classifier for each fold.
len(calibrated.calibrated_classifiers_)  # => 5
calibrated.classes_  # => array([0, 1])

####################################################
## 2. Calibration methods
####################################################

# method="isotonic" is non-parametric. Use it when you have much data
# (more than about 1000 samples).
isotonic = CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=3)
isotonic.fit(X_train, y_train)
isotonic.predict_proba(X_test[:1]).round(3)  # => array([[0.897, 0.103]])

# method="temperature" scales the logits with one parameter. It keeps the
# order of the predictions and also works well for multiclass problems.
temperature = CalibratedClassifierCV(GaussianNB(), method="temperature")
temperature.fit(X_train, y_train)
temperature.predict_proba(X_test[:1]).round(3)  # => array([[0.912, 0.088]])

# ensemble=False fits one calibrator on the cross-validated predictions.
# The final classifier is fit on all the data.
single = CalibratedClassifierCV(GaussianNB(), ensemble=False)
len(single.fit(X_train, y_train).calibrated_classifiers_)  # => 1

####################################################
## 3. Calibrate a fitted classifier
####################################################

# If the classifier is already fitted, wrap it in FrozenEstimator.
# Then fit() only fits the calibrator. Use data that the classifier did not see.
X_fit, X_calib, y_fit, y_calib = train_test_split(X_train, y_train, random_state=0)
svc = LinearSVC().fit(X_fit, y_fit)
prefit = CalibratedClassifierCV(FrozenEstimator(svc))
prefit.fit(X_calib, y_calib).score(X_test, y_test)  # => 0.952

####################################################
## 4. Calibration curve
####################################################

# calibration_curve() bins the probabilities. It returns the fraction of
# positives (prob_true) and the mean probability (prob_pred) in each bin.
y_prob = calibrated.predict_proba(X_test)[:, 1]
prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=5)
prob_true.round(2)  # => array([0.03, 0.3 , 1.  , 0.91, 0.97])
prob_pred.round(2)  # => array([0.05, 0.29, 0.52, 0.75, 0.97])

# strategy="quantile" makes bins with the same number of samples.
# The default is "uniform", which makes bins with the same width.
quantile_true, _ = calibration_curve(y_test, y_prob, n_bins=3, strategy="quantile")
quantile_true.round(2)  # => array([0.02, 0.51, 0.96])

####################################################
## 5. CalibrationDisplay
####################################################

# from_estimator() computes the curve and draws it.
display = CalibrationDisplay.from_estimator(calibrated, X_test, y_test, n_bins=5)
type(display.ax_).__name__  # => 'Axes'
display.prob_true.round(2)  # => array([0.03, 0.3 , 1.  , 0.91, 0.97])

# from_predictions() uses probabilities that you already have.
# Give ax to draw on an existing plot.
fig, ax = plt.subplots()
CalibrationDisplay.from_predictions(y_test, y_prob, n_bins=5, name="SVC", ax=ax)
ax.get_legend_handles_labels()[1]  # => ['Perfectly calibrated', 'SVC']

# You can also make the display from the values, then call plot().
display = CalibrationDisplay(prob_true, prob_pred, y_prob)
display.plot(name="manual")
display.line_.get_label()  # => 'manual'
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.calibration.html
# - User guide: https://scikit-learn.org/1.9/modules/calibration.html

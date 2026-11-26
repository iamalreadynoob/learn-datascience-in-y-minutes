"""Learn sklearn.metrics (regression) in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.metrics (regression metrics)

The regression metrics of sklearn.metrics compare true and predicted
numbers. Use the mean absolute error or the root mean squared error to get
the error in the units of the target. Use R^2 to compare with a model that
predicts the mean. PredictionErrorDisplay draws the errors.

Install:
    pip install scikit-learn==1.9.1
    pip install matplotlib
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    PredictionErrorDisplay,
    d2_absolute_error_score,
    d2_pinball_score,
    d2_tweedie_score,
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_gamma_deviance,
    mean_pinball_loss,
    mean_poisson_deviance,
    mean_squared_error,
    mean_squared_log_error,
    mean_tweedie_deviance,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
    root_mean_squared_log_error,
)

y_true = np.array([3.0, 5.0, 2.5, 7.0, 4.0])
y_pred = np.array([2.5, 5.0, 3.0, 8.0, 3.5])

####################################################
## 1. Errors
####################################################

# mean_absolute_error() (MAE) is in the units of the target.
mean_absolute_error(y_true, y_pred)  # => 0.5

# mean_squared_error() (MSE) gives more weight to large errors.
# root_mean_squared_error() (RMSE) is in the units of the target.
mean_squared_error(y_true, y_pred)  # => 0.35
round(root_mean_squared_error(y_true, y_pred), 3)  # => 0.592

# median_absolute_error() is robust to outliers. max_error() is the worst case.
median_absolute_error(y_true, y_pred)  # => 0.5
max_error(y_true, y_pred)  # => 1.0

# mean_absolute_percentage_error() (MAPE) is relative: 0.1 is 10 %.
round(mean_absolute_percentage_error(y_true, y_pred), 3)  # => 0.127

# The log errors are for targets that grow fast. y must be >= 0.
round(mean_squared_log_error(y_true, y_pred), 4)  # => 0.0121
round(root_mean_squared_log_error(y_true, y_pred), 4)  # => 0.1101

# sample_weight gives more weight to some samples.
weights = [1, 1, 1, 5, 1]
round(mean_absolute_error(y_true, y_pred, sample_weight=weights), 3)  # => 0.722

####################################################
## 2. Scores
####################################################

# r2_score() is 1 for a perfect model and 0 for a model that predicts the
# mean. It can be negative.
round(r2_score(y_true, y_pred), 3)  # => 0.863
r2_score(y_true, np.full(5, y_true.mean()))  # => 0.0

# explained_variance_score() ignores a constant bias in the prediction.
round(explained_variance_score(y_true, y_pred + 1.0), 3)  # => 0.867
round(r2_score(y_true, y_pred + 1.0), 3)  # => 0.395

# The D2 scores are like R^2 for other losses. Changed in 1.9: they always
# use the "averaged_inverted_cdf" quantile.
round(d2_absolute_error_score(y_true, y_pred), 3)  # => 0.615
round(d2_pinball_score(y_true, y_pred, alpha=0.9), 3)  # => 0.222
round(d2_tweedie_score(y_true, y_pred, power=1), 3)  # => 0.868

####################################################
## 3. Losses for quantiles and distributions
####################################################

# mean_pinball_loss() is the loss of a quantile model. alpha is the quantile.
mean_pinball_loss(y_true, y_pred, alpha=0.5)  # => 0.25
round(mean_pinball_loss(y_true, y_pred, alpha=0.9), 3)  # => 0.21

# The deviances are for GLMs. power=0 is MSE, 1 is Poisson, 2 is gamma.
round(mean_poisson_deviance(y_true, y_pred), 4)  # => 0.0762
round(mean_gamma_deviance(y_true, y_pred), 4)  # => 0.0205
round(mean_tweedie_deviance(y_true, y_pred, power=1.5), 4)  # => 0.0386

####################################################
## 4. Many targets
####################################################

Y_true = np.array([[0.5, 1.0], [-1.0, 1.0], [7.0, -6.0]])
Y_pred = np.array([[0.0, 2.0], [-1.0, 2.0], [8.0, -5.0]])

# multioutput="raw_values" gives one value for each target.
mean_absolute_error(Y_true, Y_pred, multioutput="raw_values")  # => array([0.5, 1. ])

# "uniform_average" (the default) is the mean. A list gives weights.
mean_absolute_error(Y_true, Y_pred)  # => 0.75
round(r2_score(Y_true, Y_pred, multioutput=[0.3, 0.7]), 3)  # => 0.925

# "variance_weighted" weights each target by its variance (R^2 only).
round(r2_score(Y_true, Y_pred, multioutput="variance_weighted"), 3)  # => 0.938

####################################################
## 5. PredictionErrorDisplay
####################################################

X, y = load_diabetes(return_X_y=True)
model = Ridge(alpha=0.1).fit(X, y)

# kind="residual_vs_predicted" (default) or "actual_vs_predicted".
# subsample limits the number of points.
display = PredictionErrorDisplay.from_estimator(
    model,
    X,
    y,
    kind="actual_vs_predicted",
    subsample=100,
    random_state=0,
)
display.ax_.get_xlabel()  # => 'Predicted values'

# from_predictions() uses predictions that you already have.
fig, ax = plt.subplots()
residuals = PredictionErrorDisplay.from_predictions(y, model.predict(X), ax=ax)
residuals.ax_.get_ylabel()  # => 'Residuals (actual - predicted)'

# Make the display from the values, then call plot().
manual = PredictionErrorDisplay(y_true=y_true, y_pred=y_pred)
manual.plot(kind="actual_vs_predicted").ax_.get_ylabel()  # => 'Actual values'
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.metrics.html
# - Regression metrics: https://scikit-learn.org/1.9/modules/model_evaluation.html#regression-metrics

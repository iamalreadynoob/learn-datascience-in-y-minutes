"""Learn sklearn.inspection in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.inspection

sklearn.inspection tells how a fitted model uses the features. Partial
dependence shows how the prediction changes with one or two features.
Permutation importance shows how much the score drops when a feature is
shuffled. DecisionBoundaryDisplay draws the decision regions.

Install:
    pip install scikit-learn==1.9.1
    pip install matplotlib
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes, load_iris
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import (
    DecisionBoundaryDisplay,
    PartialDependenceDisplay,
    partial_dependence,
    permutation_importance,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
model = HistGradientBoostingRegressor(max_iter=100, random_state=0)
model.fit(X_train, y_train)

####################################################
## 1. Permutation importance
####################################################

# permutation_importance() shuffles each feature n_repeats times and measures
# the drop of the score. Use test data to see what the model generalizes.
result = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=0)
sorted(result.keys())  # => ['importances', 'importances_mean', 'importances_std']
result.importances.shape  # => (10, 5)

# The two most important features.
top = result.importances_mean.argsort()[::-1][:2]
list(X.columns[top])  # => ['s5', 'bmi']
result.importances_mean[top].round(3)  # => array([0.117, 0.109])

# scoring changes the metric. A list gives one result for each metric.
# max_samples uses a part of the samples for each repeat (faster).
results = permutation_importance(
    model,
    X_test,
    y_test,
    scoring=["r2", "neg_mean_absolute_error"],
    n_repeats=3,
    max_samples=0.5,
    random_state=0,
)
sorted(results)  # => ['neg_mean_absolute_error', 'r2']

####################################################
## 2. Partial dependence
####################################################

# partial_dependence() gives the mean prediction for a grid of values of
# one feature. kind="average" (the default) gives the mean.
average = partial_dependence(model, X_train, features=["bmi"], grid_resolution=5)
average["grid_values"][0].round(3)  # => array([-0.068, -0.029,  0.01 ,  0.05 ,  0.089])
average["average"].round(1)  # => array([[-30. , -23.1,  20.8,  37.1,  71.7]])

# kind="individual" gives one curve for each sample (ICE curves).
# kind="both" gives the two.
individual = partial_dependence(
    model,
    X_train,
    features=["bmi"],
    kind="individual",
    grid_resolution=5,
)
individual["individual"].shape  # => (1, 331, 5)

# Two features give a 2D grid (the interaction of the features).
pair = partial_dependence(model, X_train, features=["bmi", "bp"], grid_resolution=4)
pair["average"].shape  # => (1, 4, 4)

# percentiles sets the range of the grid. custom_values gives the grid values.
custom = partial_dependence(
    model,
    X_train,
    features=["bmi"],
    custom_values={"bmi": [-0.05, 0.0, 0.05]},
)
custom["grid_values"][0]  # => array([-0.05,  0.  ,  0.05])

# method="brute" works with all estimators. "recursion" is faster, but only
# for some tree models. "auto" (the default) selects one.
# response_method selects predict_proba or decision_function for classifiers.
# categorical_features marks the categorical features.

####################################################
## 3. PartialDependenceDisplay
####################################################

# from_estimator() computes and draws the partial dependence.
display = PartialDependenceDisplay.from_estimator(
    model,
    X_train,
    features=["bmi", "bp", ("bmi", "bp")],
    grid_resolution=10,
)
display.axes_.shape  # => (1, 3)
len(display.pd_results)  # => 3

# kind="both" draws the ICE curves and their mean. subsample limits the
# number of ICE curves. centered=True starts each curve at 0.
ice = PartialDependenceDisplay.from_estimator(
    model,
    X_train,
    features=["bmi"],
    kind="both",
    subsample=20,
    centered=True,
    random_state=0,
)
ice.lines_.shape  # => (1, 1, 21)

# plot() draws again on new axes. Make the display with the results.
fig, ax = plt.subplots()
manual = PartialDependenceDisplay(
    [average],
    features=[(2,)],
    feature_names=list(X.columns),
    target_idx=0,
    deciles={2: X_train["bmi"].quantile([0.1, 0.9]).to_numpy()},
)
manual.plot(ax=ax).axes_.shape  # => (1, 1)
plt.close("all")

####################################################
## 4. DecisionBoundaryDisplay
####################################################

# DecisionBoundaryDisplay draws the decision regions of a classifier with
# two features.
X_iris, y_iris = load_iris(return_X_y=True)
X_two = X_iris[:, :2]
classifier = LogisticRegression().fit(X_two, y_iris)

# response_method: "auto" (default), "predict", "predict_proba", or
# "decision_function". plot_method: "contourf" (default), "contour", or
# "pcolormesh". grid_resolution sets the number of points on each axis.
boundary = DecisionBoundaryDisplay.from_estimator(
    classifier,
    X_two,
    response_method="predict",
    plot_method="pcolormesh",
    grid_resolution=50,
    xlabel="sepal length",
    ylabel="sepal width",
)
boundary.xx0.shape  # => (50, 50)
boundary.response.shape  # => (50, 50)
boundary.ax_.get_xlabel()  # => 'sepal length'

# Changed in 1.9: multiclass_colors uses the Petroff color sequence for up
# to 10 classes. multiclass_colors_ gives the colors as a NumPy array.
proba = DecisionBoundaryDisplay.from_estimator(
    classifier,
    X_two,
    response_method="predict_proba",
)
proba.multiclass_colors_.shape  # => (3, 4)

# plot() draws a display that you made from the values.
fig, ax = plt.subplots()
redraw = DecisionBoundaryDisplay(
    xx0=boundary.xx0,
    xx1=boundary.xx1,
    n_classes=3,
    response=boundary.response,
)
redraw.plot(ax=ax, plot_method="contour").ax_ is ax  # => True
plt.close("all")

####################################################
## 5. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.inspection.html
# - Partial dependence: https://scikit-learn.org/1.9/modules/partial_dependence.html
# - Permutation importance: https://scikit-learn.org/1.9/modules/permutation_importance.html

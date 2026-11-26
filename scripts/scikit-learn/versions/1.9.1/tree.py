"""Learn sklearn.tree in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.tree

sklearn.tree has decision trees for classification and regression. A tree
learns simple if-then rules from the features. Trees need no scaling and
are easy to explain, but one deep tree overfits. Limit the depth, or use a
forest (see ensemble.py).

Install:
    pip install scikit-learn==1.9.1
    pip install matplotlib
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes, load_iris
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    ExtraTreeClassifier,
    ExtraTreeRegressor,
    export_graphviz,
    export_text,
    plot_tree,
)

iris = load_iris()
X, y = iris.data, iris.target

####################################################
## 1. DecisionTreeClassifier
####################################################

# criterion: "gini" (default), "entropy", or "log_loss".
# max_depth limits the depth. random_state fixes the ties.
tree = DecisionTreeClassifier(max_depth=2, random_state=0)
tree.fit(X, y)  # => DecisionTreeClassifier(max_depth=2, random_state=0)
tree.predict(X[[0, 50, 100]])  # => array([0, 1, 2])
tree.predict_proba(X[[70]]).round(3)  # => array([[0.   , 0.022, 0.978]])
# A probability of 0 gives a log of -inf. np.errstate hides the warning.
with np.errstate(divide="ignore"):
    tree.predict_log_proba(X[[70]]).round(3)  # => array([[  -inf, -3.829, -0.022]])
round(tree.score(X, y), 3)  # => 0.96

# The size and the importance of each feature.
tree.get_depth(), tree.get_n_leaves()  # => (2, np.int64(3))
tree.feature_importances_.round(3)  # => array([0., 0., 0., 1.])

# apply() gives the leaf of each sample. decision_path() gives the nodes.
tree.apply(X[[0, 50, 100]])  # => array([1, 3, 4])
tree.decision_path(X[:1]).toarray()  # => array([[1, 1, 0, 0, 0]])

# tree_ has the arrays of the tree structure.
tree.tree_.node_count  # => 5
tree.tree_.feature[:3]  # => array([ 3, -2,  3], dtype=int64)
tree.tree_.threshold[:3].round(2)  # => array([ 0.8 , -2.  ,  1.75])

####################################################
## 2. Control the size
####################################################

# min_samples_split, min_samples_leaf, max_leaf_nodes, max_features, and
# min_impurity_decrease all limit the growth of the tree.
small = DecisionTreeClassifier(min_samples_leaf=10, max_leaf_nodes=4, random_state=0)
small.fit(X, y).get_n_leaves()  # => np.int64(4)

# class_weight="balanced" gives more weight to rare classes.
balanced = DecisionTreeClassifier(class_weight="balanced", max_depth=2).fit(X, y)
balanced.get_depth()  # => 2

# Cost-complexity pruning: a larger ccp_alpha gives a smaller tree.
# cost_complexity_pruning_path() gives the useful alphas.
path = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X, y)
path.ccp_alphas.round(3)[-3:]  # => array([0.03 , 0.26 , 0.333])
pruned = DecisionTreeClassifier(ccp_alpha=0.02, random_state=0).fit(X, y)
pruned.get_n_leaves()  # => np.int64(4)

# Trees support missing values (NaN) with splitter="best".
X_nan = X.copy()
X_nan[::10, 0] = np.nan
with_nan = DecisionTreeClassifier(max_depth=2).fit(X_nan, y)
with_nan.predict(X_nan[:2])  # => array([0, 0])

####################################################
## 3. DecisionTreeRegressor
####################################################

X_reg, y_reg = load_diabetes(return_X_y=True)

# criterion: "squared_error" (default), "absolute_error", "poisson", ...
# Deprecated in 1.9: criterion="friedman_mse". Use "squared_error".
regressor = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X_reg, y_reg)
round(regressor.score(X_reg, y_reg), 3)  # => 0.501
regressor.predict(X_reg[:2]).round(1)  # => array([208.6,  83.4])

# monotonic_cst forces an increasing (1) or decreasing (-1) effect.
# New in 1.9: it also works with missing values.
mono = DecisionTreeRegressor(max_depth=3, monotonic_cst=[0, 0, 1] + [0] * 7)
round(mono.fit(X_reg, y_reg).score(X_reg, y_reg), 3)  # => 0.501

# New in 1.9: criterion="absolute_error" supports missing values.
X_reg_nan = X_reg.copy()
X_reg_nan[::10, 2] = np.nan
absolute = DecisionTreeRegressor(
    criterion="absolute_error",
    max_depth=3,
    random_state=0,
)
absolute.fit(X_reg_nan, y_reg).get_depth()  # => 3

####################################################
## 4. Extremely randomized trees
####################################################

# ExtraTreeClassifier and ExtraTreeRegressor select random thresholds
# (splitter="random"). Use them in an ensemble (see ensemble.py).
extra = ExtraTreeClassifier(random_state=0).fit(X, y)
round(extra.score(X, y), 3)  # => 1.0
extra_reg = ExtraTreeRegressor(max_depth=5, random_state=0).fit(X_reg, y_reg)
round(extra_reg.score(X_reg, y_reg), 3)  # => 0.498

####################################################
## 5. Show the tree
####################################################

# export_text() gives the rules as text.
print(export_text(tree, feature_names=iris.feature_names))
# prints:
# |--- petal width (cm) <= 0.80
# |   |--- class: 0
# |--- petal width (cm) >  0.80
# |   |--- petal width (cm) <= 1.75
# |   |   |--- class: 1
# |   |--- petal width (cm) >  1.75
# |   |   |--- class: 2
#

# show_weights=True shows the class counts. decimals and max_depth help too.
export_text(tree, show_weights=True, max_depth=1).splitlines()[1]  # =>
# '|   |--- weights: [50.00, 0.00, 0.00] class: 0'

# export_graphviz() gives the tree in the DOT format of Graphviz.
dot = export_graphviz(
    tree,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True,
)
dot.splitlines()[0]  # => 'digraph Tree {'

# plot_tree() draws the tree with matplotlib.
fig, ax = plt.subplots()
annotations = plot_tree(tree, feature_names=iris.feature_names, filled=True, ax=ax)
len(annotations)  # => 7
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.tree.html
# - User guide: https://scikit-learn.org/1.9/modules/tree.html

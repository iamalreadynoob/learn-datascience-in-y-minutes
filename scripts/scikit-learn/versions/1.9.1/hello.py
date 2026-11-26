"""Learn scikit-learn in Y minutes.

Module: scikit-learn 1.9.1
Part:   hello (basic usage)

scikit-learn gives machine learning models with one common interface. Each
estimator learns from data with fit() and then uses predict() or transform().
Use it for classification, regression, clustering, and preprocessing.

Install:
    pip install scikit-learn==1.9.1
"""

import sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

####################################################
## 1. Load data
####################################################

# The import name is "sklearn", not "scikit-learn".
sklearn.__version__  # => '1.9.1'

# X is the feature matrix. y is the target vector.
X, y = load_iris(return_X_y=True)
X.shape  # => (150, 4)
y[:5]  # => array([0, 0, 0, 0, 0])

# Keep 25% of the rows for the test. Set random_state to get the same split.
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
X_train.shape, X_test.shape  # => ((112, 4), (38, 4))

####################################################
## 2. Fit an estimator and predict
####################################################

# Each estimator has fit(). fit() returns the estimator itself.
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)  # => LogisticRegression(max_iter=200)

# The attributes that fit() learns end with an underscore.
model.classes_  # => array([0, 1, 2])

# predict() gives the class labels. predict_proba() gives the probabilities.
model.predict(X_test[:3])  # => array([2, 1, 0])
model.predict_proba(X_test[:1]).round(3)  # => array([[0.   , 0.056, 0.944]])

# score() gives the accuracy for a classifier.
model.score(X_test, y_test)  # => 0.9736842105263158

####################################################
## 3. Chain steps in a pipeline
####################################################

# A pipeline puts a transformer and a model into one estimator.
pipe = make_pipeline(StandardScaler(), LogisticRegression())
pipe.fit(X_train, y_train)
pipe  # => Pipeline(steps=[('standardscaler', StandardScaler()),
#                          ('logisticregression', LogisticRegression())])
pipe.score(X_test, y_test)  # => 0.9736842105263158

####################################################
## 4. Evaluate with cross-validation
####################################################

# cross_val_score() fits a clone of the estimator on each of the 5 folds.
scores = cross_val_score(pipe, X, y, cv=5)
scores.round(3)  # => array([0.967, 1.   , 0.933, 0.9  , 1.   ])
scores.mean().round(3)  # => np.float64(0.96)

####################################################
## 5. Next steps
####################################################

# - sklearn_part.py: Global configuration (set_config, config_context).
# - base.py: Base classes, mixins, clone(), and estimator type checks.
# - calibration.py: Calibrated probabilities and calibration curves.
# - callback.py: Callbacks that monitor fit (experimental).
# - cluster.py: Clustering (KMeans, DBSCAN, HDBSCAN, and more).
# - compose.py: ColumnTransformer and TransformedTargetRegressor.
# - covariance.py: Covariance estimators and outlier detection.
# - cross_decomposition.py: PLS and CCA.
# - datasets.py: Toy datasets, generators, and fetchers.
# - decomposition.py: PCA, NMF, ICA, and other matrix decompositions.
# - discriminant_analysis.py: LDA and QDA.
# - dummy.py: Baseline estimators.
# - ensemble.py: Random forests, boosting, bagging, voting, and stacking.
# - exceptions.py: Warnings and errors of scikit-learn.
# - experimental.py: Enable experimental estimators.
# - feature_extraction.py: DictVectorizer and FeatureHasher.
# - feature_extraction_image.py: Patches and graphs from images.
# - feature_extraction_text.py: Bag of words and TF-IDF for text.
# - feature_selection.py: Select the most useful features.
# - frozen.py: FrozenEstimator.
# - gaussian_process.py: Gaussian process regression and classification.
# - gaussian_process_kernels.py: Kernels for Gaussian processes.
# - impute.py: Fill missing values.
# - inspection.py: Partial dependence and permutation importance.
# - isotonic.py: Isotonic regression.
# - kernel_approximation.py: Approximate kernel feature maps.
# - kernel_ridge.py: Kernel ridge regression.
# - linear_model.py: Linear and logistic regression, and more.
# - manifold.py: t-SNE, Isomap, MDS, and other embeddings.
# - metrics_scoring.py: Scorers and the scoring parameter.
# - metrics_classification.py: Classification metrics and plots.
# - metrics_regression.py: Regression metrics and plots.
# - metrics_cluster.py: Clustering metrics.
# - metrics_pairwise.py: Distances and kernels between samples.
# - mixture.py: Gaussian mixture models.
# - model_selection.py: Splitters, cross-validation, and search.
# - multiclass.py: One-vs-rest and one-vs-one strategies.
# - multioutput.py: Models for many targets.
# - naive_bayes.py: Naive Bayes classifiers.
# - neighbors.py: Nearest neighbors models.
# - neural_network.py: Multi-layer perceptrons and RBMs.
# - pipeline.py: Pipeline and FeatureUnion.
# - preprocessing.py: Scale, encode, and transform features.
# - random_projection.py: Random projections.
# - semi_supervised.py: Learn from data with few labels.
# - svm.py: Support vector machines.
# - tree.py: Decision trees.
# - utils.py: Utilities for validation, sparse data, and more.

####################################################
## 6. References
####################################################

# - Getting started: https://scikit-learn.org/1.9/getting_started.html
# - User guide: https://scikit-learn.org/1.9/user_guide.html
# - API reference: https://scikit-learn.org/1.9/api/index.html
# - Installation: https://scikit-learn.org/1.9/install.html

"""Learn sklearn.discriminant_analysis in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.discriminant_analysis

sklearn.discriminant_analysis models each class with a Gaussian distribution.
LinearDiscriminantAnalysis (LDA) uses one shared covariance and gives linear
boundaries. It can also reduce the number of features. Quadratic
Discriminant Analysis (QDA) uses one covariance for each class.

Install:
    pip install scikit-learn==1.9.1
"""

from sklearn.covariance import OAS
from sklearn.datasets import load_iris
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)

X, y = load_iris(return_X_y=True)

####################################################
## 1. LinearDiscriminantAnalysis
####################################################

# solver="svd" (the default) does not compute the covariance matrix.
lda = LinearDiscriminantAnalysis()
lda.fit(X, y)  # => LinearDiscriminantAnalysis()
lda.predict(X[[0, 50, 100]])  # => array([0, 1, 2])
lda.predict_proba(X[[70]]).round(3)  # => array([[0.   , 0.249, 0.751]])
lda.predict_log_proba(X[[0]]).round(1)  # => array([[  0. , -50.3, -97.7]])
round(lda.score(X, y), 3)  # => 0.98

# decision_function() gives one score for each class.
lda.decision_function(X[[0]]).round(1)  # => array([[ 32. , -18.3, -65.7]])

# The fitted attributes.
lda.means_.shape  # => (3, 4)
lda.priors_  # => array([0.33333333, 0.33333333, 0.33333333])
lda.explained_variance_ratio_.round(3)  # => array([0.991, 0.009])
lda.coef_.shape  # => (3, 4)

# Changed in 1.9.1: solver="svd" now uses 1/n_samples to normalize the
# covariance, the same as solver="eigen".
lda_cov = LinearDiscriminantAnalysis(store_covariance=True).fit(X, y)
lda_cov.covariance_.round(3)[0]  # => array([0.26 , 0.091, 0.164, 0.038])

####################################################
## 2. Reduce the number of features
####################################################

# transform() projects on at most n_classes - 1 directions.
X_2d = LinearDiscriminantAnalysis(n_components=2).fit_transform(X, y)
X_2d.shape  # => (150, 2)
list(lda.get_feature_names_out())  # => ['lineardiscriminantanalysis0',
#                                       'lineardiscriminantanalysis1']

####################################################
## 3. Shrinkage and priors
####################################################

# Shrinkage helps when there are few samples. It needs solver="lsqr" or
# "eigen". shrinkage="auto" uses the Ledoit-Wolf method.
shrunk = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(X, y)
round(shrunk.score(X, y), 3)  # => 0.98

# A float shrinkage is between 0 and 1.
eigen_lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage=0.5)
round(eigen_lda.fit(X, y).score(X, y), 3)  # => 0.973

# covariance_estimator uses any estimator with a covariance_ attribute.
oas_lda = LinearDiscriminantAnalysis(solver="lsqr", covariance_estimator=OAS())
round(oas_lda.fit(X, y).score(X, y), 3)  # => 0.98

# priors sets the class probabilities. The default uses the class frequencies.
weighted = LinearDiscriminantAnalysis(priors=[0.1, 0.1, 0.8]).fit(X, y)
weighted.priors_  # => array([0.1, 0.1, 0.8])

####################################################
## 4. QuadraticDiscriminantAnalysis
####################################################

# QDA has one covariance matrix for each class.
qda = QuadraticDiscriminantAnalysis(store_covariance=True)
qda.fit(X, y).predict(X[[0, 50, 100]])  # => array([0, 1, 2])
len(qda.covariance_)  # => 3
qda.predict_proba(X[[70]]).round(3)  # => array([[0.   , 0.328, 0.672]])
qda.decision_function(X[[0]]).round(1)  # => array([[  5.2, -54.2, -89.9]])
qda.predict_log_proba(X[[0]]).round(1)  # => array([[  0. , -59.4, -95.2]])
round(qda.score(X, y), 3)  # => 0.98

# reg_param adds regularization to each covariance matrix.
round(QuadraticDiscriminantAnalysis(reg_param=0.1).fit(X, y).score(X, y), 3)  # => 0.98

# New in 1.8: solver, shrinkage, and covariance_estimator, as in LDA.
# solver can be "svd" (the default) or "eigen". Shrinkage needs "eigen".
qda_shrunk = QuadraticDiscriminantAnalysis(solver="eigen", shrinkage="auto")
round(qda_shrunk.fit(X, y).score(X, y), 3)  # => 0.98

####################################################
## 5. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.discriminant_analysis.html
# - User guide: https://scikit-learn.org/1.9/modules/lda_qda.html

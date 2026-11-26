"""Learn sklearn.frozen in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.frozen

sklearn.frozen has FrozenEstimator. It wraps a fitted estimator, so that
fit() and clone() do not change it. Use it to put a fitted model into a
meta-estimator, for example a calibrator, a pipeline, or a stacking model.

Install:
    pip install scikit-learn==1.9.1
"""

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=200, random_state=0)
X_old, X_new, y_old, y_new = train_test_split(X, y, random_state=0)

####################################################
## 1. Freeze a fitted estimator
####################################################

model = LogisticRegression().fit(X_old, y_old)
frozen = FrozenEstimator(model)
frozen  # => FrozenEstimator(estimator=LogisticRegression())

# fit() does nothing. It does not fit the model again.
coef_before = model.coef_.copy()
frozen.fit(X_new, y_new)  # => FrozenEstimator(estimator=LogisticRegression())
(model.coef_ == coef_before).all()  # => np.True_

# The other methods and attributes come from the wrapped estimator.
frozen.predict(X_new[:3])  # => array([0, 0, 1])
frozen.classes_  # => array([0, 1])
frozen.estimator is model  # => True

# clone() returns the same frozen estimator, with the fitted state.
clone(frozen).predict(X_new[:3])  # => array([0, 0, 1])

# You cannot change the parameters of the wrapped estimator.
# frozen.set_params(estimator__C=2.0)  # Raises ValueError.

####################################################
## 2. Use it in a meta-estimator
####################################################

# Calibrate a fitted classifier on new data. Only the calibrator learns.
calibrated = CalibratedClassifierCV(FrozenEstimator(model)).fit(X_new, y_new)
calibrated.predict_proba(X_new[:1]).round(3)  # => array([[0.913, 0.087]])

# Use a fitted scaler in a pipeline. fit() of the pipeline does not change it.
scaler = StandardScaler().fit(X_old)
pipe = make_pipeline(FrozenEstimator(scaler), LogisticRegression())
pipe.fit(X_new, y_new).score(X_new, y_new)  # => 1.0

####################################################
## 3. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.frozen.html
# - FrozenEstimator: https://scikit-learn.org/1.9/modules/generated/sklearn.frozen.FrozenEstimator.html

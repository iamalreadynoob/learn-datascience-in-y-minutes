"""Learn sklearn.kernel_ridge in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.kernel_ridge

sklearn.kernel_ridge has KernelRidge: ridge regression with the kernel
trick. It learns non-linear functions. Use it for small and medium data.
It is like an SVR, but it has a closed-form solution.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from numpy.typing import NDArray
from sklearn.kernel_ridge import KernelRidge

X = np.linspace(0, 6, 30).reshape(-1, 1)
y = np.sin(X).ravel()

####################################################
## 1. KernelRidge
####################################################

# kernel="linear" (the default) is the same as Ridge with no intercept.
# alpha is the strength of the L2 penalty.
linear = KernelRidge(alpha=1.0)
linear.fit(X, y)  # => KernelRidge(alpha=1.0)
round(linear.score(X, y), 3)  # => 0.161

# kernel="rbf" learns a non-linear function. gamma is the width.
rbf = KernelRidge(alpha=0.1, kernel="rbf", gamma=0.5)
rbf.fit(X, y).predict([[1.5], [4.5]]).round(3)  # => array([ 0.991, -0.971])
np.sin([1.5, 4.5]).round(3)  # => array([ 0.997, -0.978])
round(rbf.score(X, y), 3)  # => 0.999

# dual_coef_ has one weight for each training sample.
rbf.dual_coef_.shape  # => (30,)

# kernel="poly" uses degree and coef0.
poly = KernelRidge(alpha=0.1, kernel="poly", degree=3, coef0=1.0)
round(poly.fit(X, y).score(X, y), 3)  # => 0.991

# kernel="precomputed" takes the kernel matrix in place of X.
gram = X @ X.T
precomputed = KernelRidge(kernel="precomputed").fit(gram, y)
precomputed.predict(gram[:2]).round(3)  # => array([ 0.   , -0.017])


# kernel can also be a callable. kernel_params gives it more parameters.
def laplace(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    scale: float = 1.0,
) -> float:
    return float(np.exp(-np.abs(a - b).sum() / scale))


custom = KernelRidge(kernel=laplace, kernel_params={"scale": 2.0}, alpha=0.1)
round(custom.fit(X, y).score(X, y), 3)  # => 0.999

# sample_weight gives more weight to some samples.
weights = np.ones(len(y))
weights[:5] = 10.0
weighted = KernelRidge(kernel="rbf", alpha=0.1).fit(X, y, sample_weight=weights)
weighted.predict(X[:1]).round(3)  # => array([0.012])

####################################################
## 2. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.kernel_ridge.html
# - User guide: https://scikit-learn.org/1.9/modules/kernel_ridge.html

"""Learn sklearn.preprocessing in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.preprocessing

sklearn.preprocessing scales, encodes, and transforms features before a
model uses them. Scale the features for linear models, SVMs, and neural
networks. Encode the categories as numbers. Fit each transformer on the
training data only, for example in a pipeline.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import (
    Binarizer,
    FunctionTransformer,
    KBinsDiscretizer,
    KernelCenterer,
    LabelBinarizer,
    LabelEncoder,
    MaxAbsScaler,
    MinMaxScaler,
    MultiLabelBinarizer,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    SplineTransformer,
    StandardScaler,
    TargetEncoder,
    add_dummy_feature,
    binarize,
    label_binarize,
    maxabs_scale,
    minmax_scale,
    normalize,
    power_transform,
    quantile_transform,
    robust_scale,
    scale,
)

X = np.array([[1.0, -2.0], [2.0, 0.0], [3.0, 2.0], [10.0, 4.0]])

####################################################
## 1. Scale the features
####################################################

# StandardScaler gives each feature a mean of 0 and a variance of 1.
scaler = StandardScaler()
scaler.fit_transform(X).round(2)  # => array([[-0.85, -1.34],
#                                             [-0.57, -0.45],
#                                             [-0.28,  0.45],
#                                             [ 1.7 ,  1.34]])
scaler.mean_  # => array([4., 1.])
scaler.scale_.round(3)  # => array([3.536, 2.236])

# transform() uses the mean and the scale from fit(). inverse_transform()
# goes back. with_mean=False does not center the data. Use it for sparse
# data, to keep it sparse.
scaler.transform([[4.0, 1.0]]).round(2)  # => array([[0., 0.]])
scaler.inverse_transform(scaler.transform(X[:1]))  # => array([[ 1., -2.]])
StandardScaler(with_mean=False).fit_transform(X)[0].round(2)  # => array([ 0.28, -0.89])

# partial_fit() learns from batches.
online = StandardScaler().partial_fit(X[:2]).partial_fit(X[2:])
online.mean_  # => array([4., 1.])

# MinMaxScaler scales each feature to feature_range (default (0, 1)).
# clip=True clips new values to the range.
MinMaxScaler().fit_transform(X).round(3)  # => array([[0.   , 0.   ],
#                                                     [0.111, 0.333],
#                                                     [0.222, 0.667],
#                                                     [1.   , 1.   ]])
clipped = MinMaxScaler(feature_range=(-1, 1), clip=True).fit(X)
clipped.transform([[20.0, 0.0]]).round(3)  # => array([[ 1.   , -0.333]])

# MaxAbsScaler divides by the maximum absolute value. It keeps the zeros
# (and the sparsity).
MaxAbsScaler().fit_transform(X)  # => array([[ 0.1, -0.5],
#                                            [ 0.2,  0. ],
#                                            [ 0.3,  0.5],
#                                            [ 1. ,  1. ]])

# RobustScaler uses the median and the interquartile range. Use it if the
# data has outliers.
RobustScaler().fit_transform(X).round(3)  # => array([[-0.5  , -1.   ],
#                                                     [-0.167, -0.333],
#                                                     [ 0.167,  0.333],
#                                                     [ 2.5  ,  1.   ]])
robust = RobustScaler(quantile_range=(10.0, 90.0), unit_variance=True).fit(X)
robust.scale_.round(3)  # => array([2.575, 1.873])

# The functions do fit and transform in one call. Use the classes in a
# pipeline.
scale(X).round(2)[0]  # => array([-0.85, -1.34])
minmax_scale(X)[0]  # => array([0., 0.])
maxabs_scale(X)[0]  # => array([ 0.1, -0.5])
robust_scale(X)[0].round(3)  # => array([-0.5, -1. ])

####################################################
## 2. Normalize and binarize samples
####################################################

# Normalizer scales each row (sample) to unit norm: "l2", "l1", or "max".
Normalizer(norm="l2").fit_transform([[3.0, 4.0], [1.0, 1.0]]).round(3)  # =>
# array([[0.6  , 0.8  ],
#        [0.707, 0.707]])
normalize([[3.0, 4.0]], norm="l1")  # => array([[0.42857143, 0.57142857]])
normalized, norms = normalize([[3.0, 4.0]], return_norm=True)
norms  # => array([5.])

# Binarizer gives 1 for values > threshold, else 0.
Binarizer(threshold=1.5).fit_transform(X)  # => array([[0., 0.],
#                                                      [1., 0.],
#                                                      [1., 1.],
#                                                      [1., 1.]])
binarize(X, threshold=0.0)  # => array([[1., 0.],
#                                       [1., 0.],
#                                       [1., 1.],
#                                       [1., 1.]])

####################################################
## 3. Change the distribution
####################################################

skewed = np.array([[1.0], [2.0], [3.0], [10.0], [100.0]])

# QuantileTransformer maps each feature to a uniform or normal distribution.
# It is robust to outliers. n_quantiles must be <= the number of samples.
QuantileTransformer(n_quantiles=5).fit_transform(skewed).ravel()  # =>
# array([0.  , 0.25, 0.5 , 0.75, 1.  ])
normal = QuantileTransformer(n_quantiles=5, output_distribution="normal")
normal.fit_transform(skewed).ravel().round(2)  # =>
# array([-5.2 , -0.67,  0.  ,  0.67,  5.2 ])
quantile_transform(skewed, n_quantiles=5).ravel()  # =>
# array([0.  , 0.25, 0.5 , 0.75, 1.  ])

# PowerTransformer makes the data more Gaussian. method="yeo-johnson"
# (default) accepts all values. "box-cox" needs positive values.
# Changed in 1.9: "yeo-johnson" uses scipy.stats.yeojohnson.
power = PowerTransformer(method="box-cox")
power.fit_transform(skewed).ravel().round(2)  # =>
# array([-1.35, -0.59, -0.22,  0.63,  1.54])
power.lambdas_.round(3)  # => array([-0.335])
power_transform(skewed, method="yeo-johnson").ravel().round(2)  # =>
# array([-1.27, -0.65, -0.29,  0.64,  1.57])

####################################################
## 4. Encode categories
####################################################

colors = np.array([["red", "S"], ["blue", "M"], ["red", "L"]], dtype=object)

# OneHotEncoder gives one 0/1 column for each category. The default output
# is sparse. sparse_output=False gives a dense array.
onehot = OneHotEncoder(sparse_output=False)
onehot.fit_transform(colors)  # => array([[0., 1., 0., 0., 1.],
#                                         [1., 0., 0., 1., 0.],
#                                         [0., 1., 1., 0., 0.]])
onehot.categories_  # =>
# [array(['blue', 'red'], dtype=object), array(['L', 'M', 'S'], dtype=object)]
onehot.get_feature_names_out()  # =>
# array(['x0_blue', 'x0_red', 'x1_L', 'x1_M', 'x1_S'], dtype=object)
onehot.inverse_transform([[0, 1, 0, 1, 0]])  # => array([['red', 'M']], dtype=object)

# handle_unknown="ignore" gives all zeros for a new category.
# "infrequent_if_exist" puts it with the infrequent categories.
ignore = OneHotEncoder(handle_unknown="ignore").fit(colors)
ignore.transform([["green", "S"]]).toarray()  # => array([[0., 0., 0., 0., 1.]])

# drop="first" drops one column for each feature. "if_binary" drops one only
# for features with 2 categories.
dropped = OneHotEncoder(drop="first", sparse_output=False).fit_transform(colors)
dropped.shape  # => (3, 3)

# min_frequency and max_categories group the rare categories.
many = np.array([["a"], ["a"], ["a"], ["b"], ["b"], ["c"]])
rare = OneHotEncoder(min_frequency=2, sparse_output=False).fit(many)
rare.get_feature_names_out()  # =>
# array(['x0_a', 'x0_b', 'x0_infrequent_sklearn'], dtype=object)
rare.infrequent_categories_  # => [array(['c'], dtype='<U1')]
OneHotEncoder(max_categories=2).fit(many).get_feature_names_out()  # =>
# array(['x0_a', 'x0_infrequent_sklearn'], dtype=object)

# OrdinalEncoder gives one integer column for each feature. categories
# sets the order. unknown_value is for new categories.
sizes = [["S", "M", "L"]]
ordinal = OrdinalEncoder(categories=[["blue", "red"], *sizes])
ordinal.fit_transform(colors)  # => array([[1., 0.],
#                                          [0., 1.],
#                                          [1., 2.]])
ordinal.inverse_transform([[1, 2]])  # => array([['red', 'L']], dtype=object)
unknown = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
unknown.fit(colors).transform([["green", "S"]])  # => array([[-1.,  2.]])

# encoded_missing_value sets the code of a missing value (NaN).
with_nan = np.array([["a"], [np.nan], ["b"]], dtype=object)
OrdinalEncoder(encoded_missing_value=-1).fit_transform(with_nan).ravel()  # =>
# array([ 0., -1.,  1.])

# TargetEncoder replaces each category with the mean of the target for that
# category. fit_transform() uses cross fitting to avoid overfitting.
# Deprecated in 1.9: shuffle and random_state. Give a CV splitter as cv.
cities = np.array([["a"], ["a"], ["b"], ["b"], ["c"], ["c"]] * 5, dtype=object)
target = np.array([1.0, 2.0, 5.0, 6.0, 9.0, 10.0] * 5)
splitter = KFold(n_splits=3, shuffle=True, random_state=0)
encoder = TargetEncoder(smooth=0.0, cv=splitter, target_type="continuous")
encoder.fit_transform(cities, target)[:2].round(2)  # => array([[1.5],
#                                                               [1.5]])
encoder.transform([["a"], ["c"]]).round(2)  # => array([[1.5],
#                                                       [9.5]])
encoder.encodings_  # => [array([1.5, 5.5, 9.5])]
encoder.target_mean_  # => np.float64(5.5)

####################################################
## 5. Encode the target
####################################################

# LabelEncoder encodes target labels as 0, ..., n_classes - 1.
# Use it for y, not for X.
label_encoder = LabelEncoder()
label_encoder.fit_transform(["cat", "dog", "cat", "bird"])  # => array([1, 2, 1, 0])
label_encoder.classes_  # => array(['bird', 'cat', 'dog'], dtype='<U4')
label_encoder.inverse_transform([2, 0])  # => array(['dog', 'bird'], dtype='<U4')

# LabelBinarizer gives a one-vs-all 0/1 matrix.
binarizer = LabelBinarizer()
binarizer.fit_transform(["cat", "dog", "bird"])  # => array([[0, 1, 0],
#                                                            [0, 0, 1],
#                                                            [1, 0, 0]])
binarizer.inverse_transform(np.array([[0, 1, 0]]))  # => array(['cat'], dtype='<U4')
label_binarize(["a", "c"], classes=["a", "b", "c"])  # => array([[1, 0, 0],
#                                                                [0, 0, 1]])

# MultiLabelBinarizer encodes sets of labels.
multi = MultiLabelBinarizer()
multi.fit_transform([{"sci", "news"}, {"sport"}])  # => array([[1, 1, 0],
#                                                              [0, 0, 1]])
multi.classes_  # => array(['news', 'sci', 'sport'], dtype=object)
multi.inverse_transform(np.array([[0, 1, 1]]))  # => [('sci', 'sport')]

####################################################
## 6. Make new features
####################################################

# PolynomialFeatures adds the powers and the products of the features.
poly = PolynomialFeatures(degree=2)
poly.fit_transform([[2.0, 3.0]])  # => array([[1., 2., 3., 4., 6., 9.]])
poly.get_feature_names_out()  # =>
# array(['1', 'x0', 'x1', 'x0^2', 'x0 x1', 'x1^2'], dtype=object)

# interaction_only=True keeps only the products. include_bias=False drops 1.
products = PolynomialFeatures(interaction_only=True, include_bias=False)
products.fit_transform([[2.0, 3.0]])  # => array([[2., 3., 6.]])

# SplineTransformer gives B-spline features for non-linear effects.
# n_knots and degree set the shape. extrapolation sets the values outside.
spline = SplineTransformer(n_knots=3, degree=2)
spline.fit_transform(np.linspace(0, 1, 3).reshape(-1, 1)).round(2)  # =>
# array([[0.5, 0.5, 0. , 0. ],
#        [0. , 0.5, 0.5, 0. ],
#        [0. , 0. , 0.5, 0.5]])
periodic = SplineTransformer(n_knots=4, extrapolation="periodic").fit(X[:, :1])
periodic.n_features_out_  # => 3

# KBinsDiscretizer puts each feature into n_bins bins.
# strategy: "quantile" (default), "uniform", or "kmeans".
# encode: "onehot" (default, sparse), "onehot-dense", or "ordinal".
bins = KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="uniform")
bins.fit_transform(skewed).ravel()  # => array([0., 0., 0., 0., 2.])
bins.bin_edges_[0]  # => array([  1.,  34.,  67., 100.])
bins.inverse_transform([[0.0], [2.0]]).ravel()  # => array([17.5, 83.5])

# FunctionTransformer applies any function. Use it in a pipeline.
log = FunctionTransformer(
    np.log1p,
    inverse_func=np.expm1,
    feature_names_out="one-to-one",
)
log.fit_transform(skewed).ravel().round(2)  # => array([0.69, 1.1 , 1.39, 2.4 , 4.62])
log.inverse_transform(log.transform([[1.0]]))  # => array([[1.]])

# kw_args gives more arguments to func.
clipper = FunctionTransformer(np.clip, kw_args={"a_min": 0, "a_max": 5})
clipper.transform(skewed).ravel()  # => array([1., 2., 3., 5., 5.])

# add_dummy_feature() adds a column of ones (for an intercept).
add_dummy_feature([[2.0, 3.0]])  # => array([[1., 2., 3.]])

# KernelCenterer centers a kernel matrix (as if the features were centered).
gram = X @ X.T
KernelCenterer().fit_transform(gram).sum(axis=0).round(6)  # => array([0., 0., 0., 0.])

####################################################
## 7. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.preprocessing.html
# - User guide: https://scikit-learn.org/1.9/modules/preprocessing.html
# - Target transforms: https://scikit-learn.org/1.9/modules/preprocessing_targets.html

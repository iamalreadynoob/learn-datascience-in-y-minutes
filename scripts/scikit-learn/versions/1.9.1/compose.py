"""Learn sklearn.compose in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.compose

sklearn.compose applies different transformers to different columns, and
transforms the target of a regressor. Use ColumnTransformer for tables with
numbers and categories. Use TransformedTargetRegressor when the target needs
a transform, for example a log.

Install:
    pip install scikit-learn==1.9.1
    pip install pandas
"""

import numpy as np
import pandas as pd
from sklearn.compose import (
    ColumnTransformer,
    TransformedTargetRegressor,
    make_column_selector,
    make_column_transformer,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

frame = pd.DataFrame(
    {
        "age": [25, 32, 47, 51],
        "income": [3000.0, 4200.0, 5100.0, 6100.0],
        "city": ["Paris", "Rome", "Paris", "Oslo"],
        "id": [101, 102, 103, 104],
    },
)
target = np.array([0, 1, 1, 0])

####################################################
## 1. ColumnTransformer
####################################################

# Each transformer is a tuple: (name, transformer, columns).
# remainder="drop" (the default) drops the other columns ("id" here).
preprocess = ColumnTransformer(
    [
        ("num", StandardScaler(), ["age", "income"]),
        ("cat", OneHotEncoder(), ["city"]),
    ],
)
encoded = preprocess.fit_transform(frame)
encoded.round(2)  # => array([[-1.29, -1.4 ,  0.  ,  1.  ,  0.  ],
#                             [-0.63, -0.35,  0.  ,  0.  ,  1.  ],
#                             [ 0.78,  0.44,  0.  ,  1.  ,  0.  ],
#                             [ 1.15,  1.31,  1.  ,  0.  ,  0.  ]])

# get_feature_names_out() gives "<name>__<column>" names.
names = preprocess.get_feature_names_out()
names  # => array(['num__age', 'num__income', 'cat__city_Oslo', 'cat__city_Paris',
#                  'cat__city_Rome'], dtype=object)

# verbose_feature_names_out=False gives the names without the prefix.
short_names = ColumnTransformer(
    [("num", StandardScaler(), ["age"])],
    verbose_feature_names_out=False,
)
short_names.fit(frame).get_feature_names_out()  # => array(['age'], dtype=object)

# The fitted transformers are in named_transformers_ and transformers_.
encoder = preprocess.named_transformers_["cat"]
encoder.categories_  # => [array(['Oslo', 'Paris', 'Rome'], dtype=object)]
[name for name, _, _ in preprocess.transformers_]  # => ['num', 'cat', 'remainder']

# output_indices_ gives the output columns of each transformer.
preprocess.output_indices_["cat"]  # => slice(2, 5, None)

####################################################
## 2. Select columns and the remainder
####################################################

# Columns can be names, int positions, a bool mask, or a slice.
by_position = ColumnTransformer([("num", StandardScaler(), [0, 1])])
by_position.fit_transform(frame).shape  # => (4, 2)

# remainder="passthrough" keeps the other columns with no change.
keep = ColumnTransformer(
    [("num", StandardScaler(), ["age", "income"])],
    remainder="passthrough",
)
row = keep.fit_transform(frame)[0]
row  # => array([-1.2924193878546955, -1.4006019505037073, 'Paris', 101],
#               dtype=object)

# The remainder can also be a transformer.
# "drop" or "passthrough" in place of a transformer drops or keeps columns.
mixed = ColumnTransformer(
    [("cat", OneHotEncoder(), ["city"]), ("id", "drop", ["id"])],
    remainder=StandardScaler(),
)
mixed.fit_transform(frame).shape  # => (4, 5)

# make_column_selector() selects columns by dtype or by a name pattern.
numbers = make_column_selector(dtype_include=np.number)
numbers(frame)  # => ['age', 'income', 'id']
make_column_selector(dtype_exclude=np.number)(frame)  # => ['city']
make_column_selector(pattern="^i")(frame)  # => ['income', 'id']

####################################################
## 3. Options
####################################################

# sparse_threshold: if the density of the output is lower than this value,
# the output is sparse. 0 always gives a dense array.
dense = ColumnTransformer([("cat", OneHotEncoder(), ["city"])], sparse_threshold=0)
type(dense.fit_transform(frame)).__name__  # => 'ndarray'

# transformer_weights multiplies the output of each transformer.
weighted = ColumnTransformer(
    [("cat", OneHotEncoder(), ["city"])],
    sparse_threshold=0,
    transformer_weights={"cat": 10.0},
)
weighted.fit_transform(frame)[0]  # => array([ 0., 10.,  0.])

# set_output(transform="pandas") returns a DataFrame.
# n_jobs runs the transformers in parallel. verbose=True prints the time.
as_frame = ColumnTransformer(
    [("num", StandardScaler(), ["age"])],
    verbose_feature_names_out=False,
    n_jobs=1,
).set_output(transform="pandas")
as_frame.fit_transform(frame).columns.tolist()  # => ['age']

####################################################
## 4. make_column_transformer()
####################################################

# make_column_transformer() names the transformers from the class names.
auto = make_column_transformer(
    (StandardScaler(), make_column_selector(dtype_include=np.number)),
    (OneHotEncoder(handle_unknown="ignore"), ["city"]),
)
names = auto.fit(frame).get_feature_names_out()
names  # => array(['standardscaler__age', 'standardscaler__income',
#                  'standardscaler__id', 'onehotencoder__city_Oslo',
#                  'onehotencoder__city_Paris', 'onehotencoder__city_Rome'],
#                 dtype=object)

# Put it into a pipeline with a model.
model = make_pipeline(auto, LogisticRegression())
model.fit(frame, target).predict(frame)  # => array([0, 1, 1, 0])

####################################################
## 5. TransformedTargetRegressor
####################################################

# It transforms y before fit() and inverts the transform after predict().
X = np.arange(1.0, 7.0).reshape(-1, 1)
y = np.exp(X.ravel())

# Give func and inverse_func, or a transformer.
log_model = TransformedTargetRegressor(
    regressor=LinearRegression(),
    func=np.log,
    inverse_func=np.exp,
)
log_model.fit(X, y).predict([[7.0]]).round(1)  # => array([1096.6])
log_model.regressor_.coef_.round(3)  # => array([1.])

# check_inverse=True (default) checks that inverse_func inverts func.
quantile_model = TransformedTargetRegressor(
    regressor=LinearRegression(),
    transformer=QuantileTransformer(n_quantiles=6),
)
quantile_model.fit(X, y)
round(quantile_model.score(X, y), 3)  # => 1.0
quantile_model.transformer_  # => QuantileTransformer(n_quantiles=6)

####################################################
## 6. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.compose.html
# - User guide: https://scikit-learn.org/1.9/modules/compose.html
# - Transform the target: https://scikit-learn.org/1.9/modules/compose.html#transforming-target-in-regression

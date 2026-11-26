"""Learn pandas DataFrame computations in Y minutes.

Module: pandas 3.1.1
Part:   DataFrame (operators, function application, descriptive stats)

DataFrame operators and methods align the data on the row and column
labels. The reductions (sum, mean, ...) work on each column by default
(axis=0), or on each row with axis=1. apply(), map(), and agg() call your
own functions.

Install:
    pip install pandas==3.1.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import numpy as np
import pandas as pd

df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, None, 6.0]}, index=["x", "y", "z"])

####################################################
## 1. Binary operator functions
####################################################

# Operators align rows and columns. Labels in only one side give NaN.
other = pd.DataFrame({"a": [10, 20], "c": [1, 1]}, index=["x", "y"])
print(df + other)
# prints:
#       a   b   c
# x  11.0 NaN NaN
# y  22.0 NaN NaN
# z   NaN NaN NaN

# The methods add, sub, mul, div (truediv), floordiv, mod, and pow take
# fill_value for a missing side. axis selects how a Series aligns.
print(df.add(other, fill_value=0))
# prints:
#       a    b    c
# x  11.0  4.0  1.0
# y  22.0  NaN  1.0
# z   3.0  6.0  NaN
print(df.sub(pd.Series({"a": 1, "b": 2}), axis="columns"))
# prints:
#    a    b
# x  0  2.0
# y  1  NaN
# z  2  4.0
df.mul(2)["a"].tolist(), df.div(2)["a"].tolist(), df.truediv(4)["a"].tolist()  # =>
# ([2, 4, 6], [0.5, 1.0, 1.5], [0.25, 0.5, 0.75])
df.floordiv(2)["a"].tolist(), df.mod(2)["a"].tolist(), df.pow(2)["a"].tolist()  # =>
# ([0, 1, 1], [1, 0, 1], [1, 4, 9])

# The r* methods swap the sides: df.rsub(10) is 10 - df.
df.radd(1)["a"].tolist(), df.rsub(10)["a"].tolist(), df.rmul(3)["a"].tolist()  # =>
# ([2, 3, 4], [9, 8, 7], [3, 6, 9])
df.rdiv(6)["a"].tolist(), df.rtruediv(6)["a"].tolist()  # =>
# ([6.0, 3.0, 2.0], [6.0, 3.0, 2.0])
df.rfloordiv(7)["a"].tolist()  # => [7, 3, 2]
df.rmod(7)["a"].tolist(), df.rpow(2)["a"].tolist()  # => ([0, 1, 1], [2, 4, 8])

# The comparison methods lt, gt, le, ge, ne, and eq give boolean DataFrames.
df.lt(2)["a"].tolist(), df.gt(2)["a"].tolist(), df.le(2)["a"].tolist()  # =>
# ([True, False, False], [False, False, True], [True, True, False])
df.ge(2)["a"].tolist(), df.ne(2)["a"].tolist(), df.eq(2)["a"].tolist()  # =>
# ([False, True, True], [True, False, True], [False, True, False])

# dot() multiplies matrices. The @ operator does the same.
print(df[["a"]].T.dot(df[["a"]]))
# prints:
#     a
# a  14

# combine() merges two DataFrames column by column with a function.
# combine_first() fills the missing values from another DataFrame.
print(df.combine(other, np.maximum, fill_value=0))
# prints:
#       a    b    c
# x  10.0  4.0  1.0
# y  20.0  0.0  1.0
# z   3.0  6.0  0.0
print(df.combine_first(pd.DataFrame({"b": [5.0]}, index=["y"])))
# prints:
#    a    b
# x  1  4.0
# y  2  5.0
# z  3  6.0

# ~ (__invert__) inverts a boolean DataFrame.
(~(df > 2))["a"].tolist()  # => [True, True, False]

####################################################
## 2. Function application
####################################################

# apply() calls a function on each column (axis=0) or each row (axis=1).
df.apply(lambda column: column.max() - column.min())  # => a    2.0
#                                                          b    2.0
#                                                          dtype: float64
df.apply(lambda row: row["a"] * 10, axis=1).tolist()  # => [10.0, 20.0, 30.0]

# result_type="expand" makes columns from list results.
print(df.apply(lambda row: [row["a"], row["a"] ** 2], axis=1, result_type="expand"))
# prints:
#      0    1
# x  1.0  1.0
# y  2.0  4.0
# z  3.0  9.0

# map() calls a function on each value. na_action="ignore" skips NaN.
print(df.map(lambda value: f"<{value}>", na_action="ignore"))
# prints:
#      a      b
# x  <1>  <4.0>
# y  <2>    NaN
# z  <3>  <6.0>

# agg() (aggregate) gives one row for each function. A dict gives
# functions for each column.
print(df.agg(["sum", "max"]))
# prints:
#      a     b
# sum  6  10.0
# max  3   6.0
df.aggregate({"a": "min", "b": "mean"})  # => a    1.0
#                                             b    5.0
#                                             dtype: float64

# transform() returns a result with the same shape.
print(df.transform(lambda column: column - column.mean()))
# prints:
#      a    b
# x -1.0 -1.0
# y  0.0  NaN
# z  1.0  1.0

# pipe() calls a function with the DataFrame. Use it to chain functions.
df.pipe(lambda frame, column: frame[column].sum(), column="a")  # => np.int64(6)

# groupby(), rolling(), expanding(), and ewm() make group and window
# objects. See groupby.py and window.py.
df.groupby(df["a"] > 1)["a"].sum().tolist()  # => [1, 5]
df.rolling(2).sum()["a"].tolist()  # => [nan, 3.0, 5.0]
df.expanding().mean()["a"].tolist()  # => [1.0, 1.5, 2.0]
df.ewm(span=2).mean()["a"].round(3).tolist()  # => [1.0, 1.75, 2.615]

####################################################
## 3. Reductions
####################################################

# The reductions skip NaN (skipna=True) and work on each column (axis=0).
df.sum()  # => a     6.0
#              b    10.0
#              dtype: float64
df.sum(axis=1).tolist()  # => [5.0, 2.0, 9.0]

# min_count sets the number of values that sum() and prod() need.
df.sum(min_count=3).tolist()  # => [6.0, nan]

# numeric_only=True uses only the number columns.
mixed = df.assign(name=["p", "q", "r"])
mixed.max(numeric_only=True).tolist()  # => [3.0, 6.0]

# mean(), median(), min(), max(), prod() (product), and count().
df.mean().tolist(), df.median().tolist()  # => ([2.0, 5.0], [2.0, 5.0])
df.min().tolist(), df.max().tolist()  # => ([1.0, 4.0], [3.0, 6.0])
df.prod().tolist(), df.product().tolist(), df.count().tolist()  # =>
# ([6.0, 24.0], [6.0, 24.0], [3, 2])

# std(), var(), and sem() use ddof=1 by default.
df.std().round(3).tolist(), df.var().tolist(), df.sem().round(3).tolist()  # =>
# ([1.0, 1.414], [1.0, 2.0], [0.577, 1.0])

# skew() and kurt() (kurtosis) need 3 and 4 values.
spread = pd.DataFrame({"v": [1.0, 2.0, 4.0, 8.0]})
spread.skew().round(3).tolist(), spread.kurt().round(3).tolist()  # =>
# ([1.138], [0.758])
spread.kurtosis().round(3).tolist()  # => [0.758]

# all() and any() reduce boolean values.
(df > 0).all().tolist(), (df > 5).any().tolist()  # => ([True, False], [False, True])

# nunique() counts the unique values in each column.
df.nunique().tolist()  # => [3, 2]

# idxmax() and idxmin() give the label of the largest and smallest value.
df.idxmax().tolist(), df.idxmin().tolist()  # => (['z', 'z'], ['x', 'x'])

####################################################
## 4. Element-wise computations
####################################################

# abs(), round(), and clip() work on each value. round() takes a dict too.
pd.DataFrame({"v": [-1.25, 2.5]}).abs()["v"].tolist()  # => [1.25, 2.5]
pd.DataFrame({"v": [1.234], "w": [5.678]}).round({"v": 1, "w": 2}).values.tolist()  # =>
# [[1.2, 5.68]]
df.clip(lower=2, upper=5)["a"].tolist()  # => [2, 2, 3]

# cumsum(), cumprod(), cummax(), and cummin() work down each column.
df.cumsum()["b"].tolist(), df.cumprod()["a"].tolist()  # =>
# ([4.0, nan, 10.0], [1, 2, 6])
df.cummax()["a"].tolist(), df.cummin()["a"].tolist()  # => ([1, 2, 3], [1, 1, 1])

# diff() and pct_change() compare each row to an earlier row.
df.diff()["a"].tolist(), df.pct_change()["a"].round(3).tolist()  # =>
# ([nan, 1.0, 1.0], [nan, 1.0, 0.5])

# rank() ranks the values of each column.
df.rank(ascending=False)["a"].tolist()  # => [3.0, 2.0, 1.0]

# eval() computes a string expression of columns.
(
    df.eval("a + b").tolist()  # type: ignore[operator,union-attr]
)  # => [5.0, nan, 9.0]
(
    df.eval("c = a * 2")["c"].tolist()  # type: ignore[call-overload,index,union-attr]
)  # => [2, 4, 6]

####################################################
## 5. Statistics
####################################################

# describe() summarizes each number column. include="all" adds the
# other columns.
print(df.describe().round(2))
# prints:
#          a     b
# count  3.0  2.00
# mean   2.0  5.00
# std    1.0  1.41
# min    1.0  4.00
# 25%    1.5  4.50
# 50%    2.0  5.00
# 75%    2.5  5.50
# max    3.0  6.00
print(mixed.describe(include="all").loc[["count", "unique", "top"]])
# prints:
#           a    b name
# count   3.0  2.0    3
# unique  NaN  NaN    3
# top     NaN  NaN    p

# quantile() gives the quantiles of each column.
print(df.quantile([0.5, 0.9]))
# prints:
#        a    b
# 0.5  2.0  5.0
# 0.9  2.8  5.8

# mode() gives the most common values of each column.
print(pd.DataFrame({"v": [1, 1, 2], "w": [3, 4, 4]}).mode())
# prints:
#    v  w
# 0  1  4

# corr() and cov() give the matrices between the columns. method can be
# "pearson" (the default), "kendall", or "spearman". min_periods sets the
# number of pairs that the computation needs.
pairs = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [1.0, 3.0, 2.0, 5.0]})
print(pairs.corr().round(3))
# prints:
#        x      y
# x  1.000  0.832
# y  0.832  1.000
pairs.corr(method="spearman").loc["x", "y"]  # => np.float64(0.8)
(
    pairs.cov().loc["x", "y"].round(3)  # type: ignore[arg-type,union-attr]
)  # => np.float64(1.833)

# corrwith() gives the correlation of each column with a Series or the
# same columns of another DataFrame.
pairs.corrwith(pairs["x"]).round(3).tolist()  # => [1.0, 0.832]

# value_counts() counts the unique rows. normalize=True gives fractions.
pd.DataFrame({"k": ["a", "a", "b"], "v": [1, 1, 2]}).value_counts()  # =>
# k  v
# a  1    2
# b  2    1
# Name: count, dtype: int64

####################################################
## 6. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/frame.html#binary-operator-functions
# - User guide (basics): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/basics.html

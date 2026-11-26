"""Learn pandas Series basics in Y minutes.

Module: pandas 3.1.1
Part:   Series (constructor, attributes, conversion, indexing, operators)

A Series is a one-dimensional array with labels (the index) and one dtype.
Each column of a DataFrame is a Series. This file shows how to make a
Series, read its attributes, convert it, select values, and do arithmetic.

Install:
    pip install pandas==3.1.1
    pip install pyarrow==26.0.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import numpy as np
import pandas as pd

####################################################
## 1. Constructor
####################################################

# pd.Series(data, index=None, dtype=None, name=None, copy=None).
# With no index, the index is a RangeIndex 0, 1, 2, ...
s = pd.Series([10, 20, 30], index=["a", "b", "c"], name="points")
s  # => a    10
#       b    20
#       c    30
#       Name: points, dtype: int64

# A dict gives the index from its keys. index then selects and orders keys.
pd.Series({"x": 1, "y": 2}, index=["y", "z"])  # => y    2.0
#                                                   z    NaN
#                                                   dtype: float64

# A scalar repeats for each label. dtype sets the dtype.
pd.Series(0.5, index=[1, 2], dtype="float32")  # => 1    0.5
#                                                   2    0.5
#                                                   dtype: float32

# Text uses the "str" dtype by default in pandas 3. It stores the text in
# pyarrow if pyarrow is installed. Use dtype=object to keep Python objects.
pd.Series(["x", None]).dtype  # => <StringDtype(na_value=nan)>
pd.Series(["x", None], dtype=object).dtype  # => dtype('O')

####################################################
## 2. Attributes
####################################################

# index, values, array, dtype, and name describe the Series.
s.index  # => Index(['a', 'b', 'c'], dtype='str')
s.values  # => array([10, 20, 30])
s.array  # => <NumpyExtensionArray>
#             [10, 20, 30]
#             Length: 3, dtype: int64
s.dtype, s.dtypes, s.name  # => (dtype('int64'), dtype('int64'), 'points')

# shape, size, ndim, nbytes, and empty describe the size.
s.shape, s.size, s.ndim, s.nbytes, s.empty  # => ((3,), 3, 1, 24, False)

# T is the transpose. For a Series, it is the same Series.
s.T.equals(s)  # => True

# hasnans tells if the Series has missing values.
s.hasnans, pd.Series([1.0, None]).hasnans  # => (False, True)

# memory_usage() gives the bytes. deep=True also counts the Python objects.
s.memory_usage(index=False)  # => 24

# info() prints a summary: the dtype, the non-null count, and the memory.
s.info()
# prints:
# <class 'pandas.Series'>
# Index: 3 entries, a to c
# Series name: points
# Non-Null Count  Dtype
# --------------  -----
# 3 non-null      int64
# dtypes: int64(1)
# memory usage: 51.0 bytes

# flags holds the properties of the object. set_flags() returns a copy with
# new flags. allows_duplicate_labels=False forbids duplicate labels.
s.flags  # => <Flags(allows_duplicate_labels=True)>
(
    s.set_flags(allows_duplicate_labels=False).flags.allows_duplicate_labels  # type: ignore[attr-defined]
)  # => False

####################################################
## 3. Conversion
####################################################

# astype() changes the dtype. It raises an error if a value cannot convert.
s.astype("float64")  # => a    10.0
#                         b    20.0
#                         c    30.0
#                         Name: points, dtype: float64
s.astype("str").tolist()  # => ['10', '20', '30']

# convert_dtypes() gives the best nullable dtypes. infer_objects() infers
# better dtypes for object columns.
pd.Series([1, None]).convert_dtypes()  # => 0       1
#                                           1    <NA>
#                                           dtype: Int64
pd.Series([1, 2], dtype=object).infer_objects().dtype  # => dtype('int64')

# copy() makes a new Series. With Copy-on-Write (the default in pandas 3),
# a change to a derived object never changes the original.
copied = s.copy()
copied.iloc[0] = 99
s.iloc[0]  # => np.int64(10)

# to_numpy() gives a NumPy array. na_value fills the missing values.
pd.Series([1.5, None]).to_numpy(na_value=0.0)  # => array([1.5, 0. ])
np.asarray(s)  # => array([10, 20, 30])

# to_list() (and tolist()) gives a list of Python scalars.
s.to_list()  # => [10, 20, 30]

# to_period() and to_timestamp() convert a DatetimeIndex and a PeriodIndex.
by_day = pd.Series([1, 2], index=pd.date_range("2024-01-01", periods=2, freq="D"))
by_day.to_period("M").index  # => PeriodIndex(['2024-01', '2024-01'], dtype='period[M]')
by_day.to_period("M").to_timestamp().index  # =>
# DatetimeIndex(['2024-01-01', '2024-01-01'], dtype='datetime64[us]', freq=None)

####################################################
## 4. Indexing and iteration
####################################################

# s[label] and s.loc[label] select by label. s.iloc[pos] selects by position.
# s[pos] with an integer is a label lookup if the index has integers.
s["b"], s.loc["b"], s.iloc[1]  # => (np.int64(20), np.int64(20), np.int64(20))

# A slice with loc includes the end label. A slice with iloc does not.
s.loc["a":"b"].tolist(), s.iloc[0:1].tolist()  # => ([10, 20], [10])

# A list or a boolean mask selects many values.
s[["c", "a"]].tolist(), s[s > 15].tolist()  # => ([30, 10], [20, 30])

# at and iat get or set one value fast.
s.at["c"], s.iat[2]  # => (np.int64(30), np.int64(30))

# get() returns default if the label is not there.
s.get("z", default=-1)  # => -1

# item() gives the only value of a Series with one value.
pd.Series([7]).item()  # => 7

# keys() is the index. items() gives (label, value) pairs. Iteration gives values.
s.keys()  # => Index(['a', 'b', 'c'], dtype='str')
list(s.items())  # => [('a', 10), ('b', 20), ('c', 30)]
list(iter(s))  # => [10, 20, 30]

# pop() removes a label and returns its value. It changes the Series.
popped = s.copy()
popped.pop("a")  # => np.int64(10)
popped.index.tolist()  # => ['b', 'c']

# xs() selects a cross-section by label, also on one level of a MultiIndex.
multi = pd.Series(
    [1, 2, 3],
    index=pd.MultiIndex.from_tuples([("x", 1), ("x", 2), ("y", 1)]),
)
multi.xs(1, level=1)  # => x    1
#                          y    3
#                          dtype: int64

####################################################
## 5. Binary operator functions
####################################################

a = pd.Series([1, 2, 3], index=["x", "y", "z"])
b = pd.Series([10, 20, 30], index=["y", "z", "w"])

# Operators align on the index. Labels in only one Series give NaN.
a + b  # => w     NaN
#           x     NaN
#           y    12.0
#           z    23.0
#           dtype: float64

# The methods add, sub, mul, div (truediv), floordiv, mod, and pow take
# fill_value. It replaces a missing side before the operation.
a.add(b, fill_value=0)  # => w    30.0
#                            x     1.0
#                            y    12.0
#                            z    23.0
#                            dtype: float64
a.sub(1).tolist(), a.mul(2).tolist(), a.div(2).tolist(), a.truediv(4).tolist()  # =>
# ([0, 1, 2], [2, 4, 6], [0.5, 1.0, 1.5], [0.25, 0.5, 0.75])
a.floordiv(2).tolist(), a.mod(2).tolist(), a.pow(2).tolist()  # =>
# ([0, 1, 1], [1, 0, 1], [1, 4, 9])

# The r* methods swap the sides: a.rsub(10) is 10 - a.
a.radd(10).tolist(), a.rsub(10).tolist(), a.rmul(3).tolist()  # =>
# ([11, 12, 13], [9, 8, 7], [3, 6, 9])
a.rdiv(6).tolist(), a.rtruediv(6).tolist(), a.rfloordiv(7).tolist()  # =>
# ([6.0, 3.0, 2.0], [6.0, 3.0, 2.0], [7, 3, 2])
a.rmod(7).tolist(), a.rpow(2).tolist()  # => ([0, 1, 1], [2, 4, 8])

# divmod() and rdivmod() return a tuple of two Series.
quotient, remainder = a.divmod(2)
(
    quotient.tolist(),  # type: ignore[attr-defined]
    remainder.tolist(),  # type: ignore[attr-defined]
)  # => ([0, 1, 1], [1, 0, 1])
(
    [part.tolist() for part in a.rdivmod(7)]  # type: ignore[attr-defined]
)  # => [[7, 3, 2], [0, 1, 1]]

# The comparison methods lt, gt, le, ge, ne, and eq give boolean Series.
a.lt(2).tolist(), a.gt(2).tolist(), a.le(2).tolist(), a.ge(2).tolist()  # =>
# ([True, False, False], [False, False, True], [True, True, False], [False, True, True])
a.ne(2).tolist(), a.eq(2).tolist()  # => ([True, False, True], [False, True, False])

# combine() applies a function to each pair. combine_first() fills the
# missing values of a with the values of b.
a.combine(b, max, fill_value=0)  # => w    30
#                                     x     1
#                                     y    10
#                                     z    20
#                                     dtype: int64
a.reindex(["w", "x"]).combine_first(b)  # => w    30.0
#                                            x     1.0
#                                            y    10.0
#                                            z    20.0
#                                            dtype: float64

# round() rounds to some decimals. product() (prod) multiplies the values.
pd.Series([1.234, 5.678]).round(1).tolist()  # => [1.2, 5.7]
a.product()  # => np.int64(6)

# dot() is the dot product. The @ operator does the same.
a.dot(pd.Series([1, 1, 1], index=["x", "y", "z"]))  # => np.int64(6)

# ~ inverts a boolean Series.
~pd.Series([True, False])  # => 0    False
#                               1     True
#                               dtype: bool

####################################################
## 6. Function application, GroupBy, and window
####################################################

# map() changes each value with a dict, a Series, or a function.
# na_action="ignore" does not call the function on missing values.
a.map({1: "one", 2: "two"}).tolist()  # => ['one', 'two', nan]
pd.Series([1.0, None]).map(lambda v: v * 10, na_action="ignore").tolist()  # =>
# [10.0, nan]

# apply() calls a function on each value. args passes more arguments.
a.apply(lambda v, k: v + k, args=(100,)).tolist()  # => [101, 102, 103]

# agg() (aggregate) gives one value for each function name.
a.agg(["min", "max", "sum"])  # => min    1
#                                  max    3
#                                  sum    6
#                                  dtype: int64
a.aggregate("mean")  # => np.float64(2.0)

# transform() returns a result with the same index.
(
    a.transform(lambda v: v - v.mean()).tolist()  # type: ignore[misc]
)  # => [-1.0, 0.0, 1.0]

# pipe() calls a function with the Series. Use it to chain functions.
a.pipe(lambda series, factor: series * factor, factor=3).tolist()  # => [3, 6, 9]

# groupby() groups by values, a function, or the index. See groupby.py.
a.groupby(a % 2).sum()  # => 0    2
#                            1    4
#                            dtype: int64

# rolling(), expanding(), and ewm() make window objects. See window.py.
a.rolling(2).sum().tolist()  # => [nan, 3.0, 5.0]
a.expanding().max().tolist()  # => [1.0, 2.0, 3.0]
a.ewm(alpha=0.5).mean().round(3).tolist()  # => [1.0, 1.667, 2.429]

####################################################
## 7. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/series.html
# - User guide (data structures): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/dsintro.html
# - User guide (Copy-on-Write): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/copy_on_write.html

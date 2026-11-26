"""Learn pandas Series reshaping and serialization in Y minutes.

Module: pandas 3.1.1
Part:   Series (reshaping, sorting, combining, time series, serialization)

These Series methods sort values, reshape a Series with a MultiIndex,
compare and update Series, work with a DatetimeIndex, and convert a Series
to other formats. Use them after you select the data.

Install:
    pip install pandas==3.1.1
    pip install pyarrow==26.0.1 tabulate==0.10.0 jinja2==3.1.6
    pip install matplotlib==3.11.2 scipy==1.18.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pyarrow as pa

s = pd.Series([3, 1, 2], index=["b", "c", "a"], name="n")

####################################################
## 1. Sorting and searching
####################################################

# sort_values() sorts by the values. ascending=False sorts from large to
# small. na_position puts NaN "last" (the default) or "first".
s.sort_values().tolist()  # => [1, 2, 3]
with_nan = pd.Series([2.0, None, 1.0])
with_nan.sort_values(ascending=False, na_position="first").tolist()  # =>
# [nan, 2.0, 1.0]

# key changes the values before the sort.
pd.Series(["b", "A", "c"]).sort_values(key=lambda v: v.str.lower()).tolist()  # =>
# ['A', 'b', 'c']

# sort_index() sorts by the labels.
s.sort_index().index.tolist()  # => ['a', 'b', 'c']

# argsort() gives the positions that sort the values. argmin() and argmax()
# give the positions of the smallest and the largest value.
s.argsort().tolist(), s.argmin(), s.argmax()  # => ([1, 2, 0], np.int64(1), np.int64(0))

# searchsorted() gives the position to insert a value in a sorted Series.
pd.Series([1, 3, 5]).searchsorted(4)  # => np.int64(2)
pd.Series([1, 3, 5]).searchsorted([3], side="right")  # => array([2])

####################################################
## 2. Reshaping
####################################################

# repeat() repeats each value. explode() makes one row for each list item.
s.repeat(2).tolist()  # => [3, 3, 1, 1, 2, 2]
pd.Series([[1, 2], [], [3]]).explode()  # => 0      1
#                                            0      2
#                                            1    NaN
#                                            2      3
#                                            dtype: object
pd.Series([[1, 2], [3]]).explode(ignore_index=True).tolist()  # => [1, 2, 3]

# squeeze() makes a scalar from a Series with one value.
pd.Series([42]).squeeze()  # => np.int64(42)

# unstack() moves the inner level of a MultiIndex into columns.
index = pd.MultiIndex.from_product([["x", "y"], [1, 2]], names=["key", "num"])
pairs = pd.Series([10, 20, 30, 40], index=index)
print(pairs.unstack())
# prints:
# num   1   2
# key
# x    10  20
# y    30  40

# swaplevel() swaps two levels. reorder_levels() gives the new order.
pairs.swaplevel().index.tolist()  # => [(1, 'x'), (2, 'x'), (1, 'y'), (2, 'y')]
(
    pairs.reorder_levels(["num", "key"]).index.names  # type: ignore[list-item]
)  # => FrozenList(['num', 'key'])

####################################################
## 3. Combining and comparing
####################################################

# compare() shows the values that are different.
other = pd.Series([3, 9, 2], index=["b", "c", "a"])
print(s.compare(other))
# prints:
#    self  other
# c   1.0    9.0
print(s.compare(other, keep_shape=True, keep_equal=True, result_names=("old", "new")))
# prints:
#    old  new
# b    3    3
# c    1    9
# a    2    2

# update() changes the values in place from another Series. Missing values
# in the other Series do not change anything.
updated = s.copy()
updated.update(pd.Series([100, None], index=["c", "a"]))
updated.tolist()  # => [3, 100, 2]

####################################################
## 4. Time series
####################################################

daily = pd.Series(
    [1.0, 2.0, 3.0, 4.0],
    index=pd.date_range("2024-01-01", periods=4, freq="D"),
)

# shift() moves the values. With freq, it moves the index.
daily.shift(1).tolist()  # => [nan, 1.0, 2.0, 3.0]
daily.shift(1, freq="D").index[0]  # => Timestamp('2024-01-02 00:00:00')

# shift() with a list of periods gives a DataFrame. suffix names the columns.
print(daily.shift([1, 2], suffix="_lag"))  # type: ignore[call-overload]
# prints:
#             0_lag_1  0_lag_2
# 2024-01-01      NaN      NaN
# 2024-01-02      1.0      NaN
# 2024-01-03      2.0      1.0
# 2024-01-04      3.0      2.0

# asfreq() gives a new frequency. New dates get NaN or fill_value.
daily.asfreq("12h").head(3).tolist()  # => [1.0, nan, 2.0]

# asof() gives the last valid value at or before a date.
daily.asof(pd.Timestamp("2024-01-10"))  # => np.float64(4.0)

# first_valid_index() and last_valid_index() skip the missing values.
pd.Series([None, 1.0, None], index=[10, 20, 30]).first_valid_index()  # => np.int64(20)
pd.Series([None, 1.0, None], index=[10, 20, 30]).last_valid_index()  # => np.int64(20)

# resample() groups by time. See resampling.py.
daily.resample("2D").sum().tolist()  # => [3.0, 7.0]

# tz_localize() sets a timezone. tz_convert() converts to another timezone.
local = daily.tz_localize("UTC")
local.tz_convert("Asia/Tokyo").index[0]  # =>
# Timestamp('2024-01-01 09:00:00+0900', tz='Asia/Tokyo')

# at_time() and between_time() select times of day.
hourly = pd.Series(
    range(4),
    index=pd.date_range("2024-01-01 08:00", periods=4, freq="h"),
)
hourly.at_time("09:00").tolist()  # => [1]
hourly.between_time("09:00", "10:30").tolist()  # => [1, 2]

####################################################
## 5. Metadata and plotting
####################################################

# attrs is a dict for your own metadata. Many operations keep it. This
# feature is experimental.
s.attrs["unit"] = "kg"
(s * 2).attrs  # => {'unit': 'kg'}

# plot() draws with matplotlib. kind can be "line" (the default), "bar",
# "barh", "hist", "box", "kde" (or "density"), "area", or "pie". plot.<kind>()
# does the same. hist() draws a histogram. See plotting.py.
axes = s.plot(kind="bar", title="n")
type(axes).__name__  # => 'Axes'
s.plot.line(xlabel="label", ylabel="n")
s.plot.barh()
s.plot.area()
s.plot.pie()  # type: ignore[call-overload]
s.plot.box()
s.plot.hist(bins=3)
s.plot.kde()
s.plot.density()
s.hist(bins=3)
s.plot.bar(rot=0).get_xticklabels()[0].get_text()  # => 'b'

####################################################
## 6. Serialization and conversion
####################################################

# to_frame() makes a DataFrame with one column.
print(s.to_frame())
# prints:
#    n
# b  3
# c  1
# a  2

# to_dict() gives a dict. into selects the mapping type.
s.to_dict()  # => {'b': 3, 'c': 1, 'a': 2}

# to_string() and to_markdown() give text. to_markdown() needs tabulate.
print(s.to_string(header=True, name=True))
# prints:
# b    3
# c    1
# a    2
# Name: n
print(s.to_markdown())
# prints:
# |    |   n |
# |:---|----:|
# | b  |   3 |
# | c  |   1 |
# | a  |   2 |

# to_json(), to_csv(), and to_latex() give text in other formats.
s.to_json()  # => '{"b":3,"c":1,"a":2}'
s.to_csv(header=False)  # => 'b,3\nc,1\na,2\n'
s.to_latex().splitlines()[0]  # => '\\begin{tabular}{lr}'

# from_arrow() makes a Series from an Arrow array (any object with the Arrow
# PyCapsule interface).
(
    pd.Series.from_arrow(pa.array([1, 2, None]))  # type: ignore[attr-defined]
)  # => 0    1.0
#       1    2.0
#       2    NaN
#       dtype: float64

# The other writers work as the DataFrame writers do. See the input/output files:
#   s.to_pickle(path), s.to_excel(path), s.to_hdf(path, key="s"),
#   s.to_sql("table", connection), s.to_clipboard(), s.to_xarray()

####################################################
## 7. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/series.html
# - User guide (reshaping): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/reshaping.html
# - User guide (time series): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/timeseries.html

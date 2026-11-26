"""Learn pandas Series selection and missing data in Y minutes.

Module: pandas 3.1.1
Part:   Series (selection, label manipulation, missing data)

These Series methods select values by condition or label, change the labels,
remove duplicates, and handle missing values. Most methods return a new
Series and do not change the original.

Install:
    pip install pandas==3.1.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import numpy as np
import pandas as pd

s = pd.Series([3, 1, 4, 1, 5], index=["a", "b", "c", "d", "e"], name="n")

####################################################
## 1. Head, tail, sample, and take
####################################################

# head(n) and tail(n) give the first and the last n values (default 5).
s.head(2).tolist(), s.tail(2).tolist()  # => ([3, 1], [1, 5])

# sample() selects random values. Set random_state to get the same values.
# frac selects a fraction. replace=True samples with replacement.
s.sample(n=2, random_state=0).tolist()  # => [4, 3]
s.sample(frac=1.0, replace=True, random_state=1).index.tolist()  # =>
# ['d', 'e', 'a', 'b', 'd']

# take() selects by position. Negative positions count from the end.
s.take([0, -1]).tolist()  # => [3, 5]

####################################################
## 2. Select by condition
####################################################

# isin() tests if each value is in a list.
s.isin([1, 5]).tolist()  # => [False, True, False, True, True]

# where() keeps the values where the condition is True. mask() is the
# opposite. other gives the new value (NaN by default).
s.where(s > 2).tolist()  # => [3.0, nan, 4.0, nan, 5.0]
s.mask(s > 2, other=0).tolist()  # => [0, 1, 0, 1, 0]

# case_when() selects the value of the first condition that is True.
# Values that no condition selects keep the original value.
s.case_when([(s < 2, "low"), (s > 3, "high")]).tolist()  # =>
# [3, 'low', 'high', 'low', 'high']

# filter(cond=...) keeps the values where a mask (or a function) is True.
# na=False (the default) drops the missing values of the mask. New in 3.1.
(
    s.filter(cond=s > 2).tolist()  # type: ignore[call-arg]
)  # => [3, 4, 5]
(
    s.filter(cond=lambda series: series % 2 == 1).index.tolist()  # type: ignore[call-arg]
)  # => ['a', 'b', 'd', 'e']

# filter() with items, like, or regex selects labels.
s.filter(items=["a", "e"]).tolist(), s.filter(regex="^[bc]").tolist()  # =>
# ([3, 5], [1, 4])
s.filter(like="d").tolist()  # => [1]

# idxmax() and idxmin() give the label of the largest and smallest value.
s.idxmax(), s.idxmin()  # => ('e', 'b')

# truncate() keeps the labels between before and after (sorted index).
s.truncate(before="b", after="d").tolist()  # => [1, 4, 1]

####################################################
## 3. Duplicates and equality
####################################################

# duplicated() marks repeated values. keep selects the value to keep:
# "first" (the default), "last", or False (mark all).
s.duplicated().tolist()  # => [False, False, False, True, False]
s.duplicated(keep=False).tolist()  # => [False, True, False, True, False]

# drop_duplicates() removes repeated values.
s.drop_duplicates(keep="last").index.tolist()  # => ['a', 'c', 'd', 'e']

# equals() tests that the values, the index, and the dtype are the same.
# NaN in the same place counts as equal.
pd.Series([1.0, np.nan]).equals(pd.Series([1.0, np.nan]))  # => True
pd.Series([1, 2]).equals(pd.Series([1.0, 2.0]))  # => False

####################################################
## 4. Labels: rename, add_prefix, set_axis, reset_index
####################################################

# rename() with a scalar changes the name. With a dict or a function, it
# changes the labels.
s.rename("count").name  # => 'count'
s.rename({"a": "A"}).index.tolist()  # => ['A', 'b', 'c', 'd', 'e']
s.rename(str.upper).index.tolist()  # => ['A', 'B', 'C', 'D', 'E']

# rename_axis() names the index.
s.rename_axis("letter").index.name  # => 'letter'

# add_prefix() and add_suffix() change each label.
s.add_prefix("id_").index[:2].tolist(), s.add_suffix("_x").index[:2].tolist()  # =>
# (['id_a', 'id_b'], ['a_x', 'b_x'])

# set_axis() replaces all the labels.
s.set_axis([10, 20, 30, 40, 50]).index.tolist()  # => [10, 20, 30, 40, 50]

# reset_index() moves the index into a column and returns a DataFrame.
# drop=True removes the index and returns a Series.
print(s.head(2).reset_index())
# prints:
#   index  n
# 0     a  3
# 1     b  1
s.head(2).reset_index(drop=True)  # => 0    3
#                                      1    1
#                                      Name: n, dtype: int64

# drop() removes labels. errors="ignore" skips labels that are not there.
s.drop(["a", "z"], errors="ignore").index.tolist()  # => ['b', 'c', 'd', 'e']

# droplevel() removes one level of a MultiIndex.
pairs = pd.Series(
    [1, 2],
    index=pd.MultiIndex.from_tuples([("x", 1), ("y", 2)], names=["k", "v"]),
)
pairs.droplevel("k").index.tolist()  # => [1, 2]

####################################################
## 5. Reindex and align
####################################################

# reindex() gives a new index. New labels get NaN or fill_value.
s.reindex(["a", "z"]).tolist()  # => [3.0, nan]
s.reindex(["a", "z"], fill_value=0).tolist()  # => [3, 0]

# method="ffill" or "bfill" fills new labels from a sorted index.
# limit sets the maximum number of filled values.
pd.Series([1, 2], index=[0, 10]).reindex([0, 5, 10, 15], method="ffill").tolist()  # =>
# [1, 1, 2, 2]

# reindex_like() uses the index of another object.
s.reindex_like(pd.Series(0, index=["e", "a"])).tolist()  # => [5, 3]

# align() gives two Series with the same index. join can be "outer" (the
# default), "inner", "left", or "right".
left, right = s.head(2).align(pd.Series([9], index=["b"]), join="outer")
left.tolist(), right.tolist()  # => ([3, 1], [nan, 9.0])

####################################################
## 6. Missing data
####################################################

m = pd.Series([1.0, None, None, 4.0, None])

# isna() (isnull) and notna() (notnull) find missing values.
m.isna().tolist(), m.notna().sum()  # => ([False, True, True, False, True], np.int64(2))
m.isnull().sum(), m.notnull().any()  # => (np.int64(3), np.True_)

# dropna() removes missing values.
m.dropna().tolist()  # => [1.0, 4.0]

# fillna() fills missing values with a value, a dict, or a Series.
# limit sets the maximum number of filled values.
m.fillna(0).tolist()  # => [1.0, 0.0, 0.0, 4.0, 0.0]
m.fillna(0, limit=1).tolist()  # => [1.0, 0.0, nan, 4.0, nan]

# ffill() copies the last valid value forward. bfill() copies the next one
# backward. limit and limit_area ("inside" or "outside") restrict the fill.
m.ffill().tolist()  # => [1.0, 1.0, 1.0, 4.0, 4.0]
m.bfill().tolist()  # => [1.0, 4.0, 4.0, 4.0, nan]
m.ffill(limit_area="inside").tolist()  # => [1.0, 1.0, 1.0, 4.0, nan]

# interpolate() fills with values between the neighbors. method="linear"
# (the default) uses the positions. method="index" uses the index values.
# limit_direction="both" also fills the missing values at the start.
m.interpolate().tolist()  # => [1.0, 2.0, 3.0, 4.0, 4.0]
pd.Series([None, 2.0, None, 4.0]).interpolate(limit_direction="both").tolist()  # =>
# [2.0, 2.0, 3.0, 4.0]
pd.Series([0.0, None, 10.0], index=[0, 1, 4]).interpolate(method="index").tolist()  # =>
# [0.0, 2.5, 10.0]

# replace() replaces values. Give two scalars, two lists, or a dict.
# regex=True treats the pattern as a regular expression.
s.replace(1, 100).tolist()  # => [3, 100, 4, 100, 5]
s.replace({3: 30, 4: 40}).tolist()  # => [30, 1, 40, 1, 5]
pd.Series(["cat", "car"]).replace(r"^ca", "ba", regex=True).tolist()  # =>
# ['bat', 'bar']

####################################################
## 7. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/series.html#reindexing-selection-label-manipulation
# - User guide (indexing): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/indexing.html
# - User guide (missing data): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/missing_data.html

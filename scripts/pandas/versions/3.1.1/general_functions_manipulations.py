"""Learn the pandas data manipulation functions in Y minutes.

Module: pandas 3.1.1
Part:   General functions (data manipulations)

The top-level pandas functions reshape, combine, and bin data. melt, pivot,
and pivot_table change the shape of a table. merge and concat combine
tables. cut, qcut, get_dummies, and factorize encode values.

Install:
    pip install pandas==3.1.1
    pip install pyarrow==26.0.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import numpy as np
import pandas as pd

sales = pd.DataFrame(
    {
        "region": ["north", "north", "south", "south"],
        "quarter": ["q1", "q2", "q1", "q2"],
        "units": [10, 12, 7, 9],
        "price": [2.0, 2.5, 3.0, 3.5],
    },
)

####################################################
## 1. Wide and long tables: melt, pivot, pivot_table
####################################################

# pivot() makes a wide table. index gives the rows, columns gives the new
# columns, and values gives the cells. Each (index, columns) pair must be unique.
print(pd.pivot(sales, index="region", columns="quarter", values="units"))
# prints:
# quarter  q1  q2
# region
# north    10  12
# south     7   9

# melt() makes a long table. id_vars stay as columns. value_vars become
# rows. var_name and value_name name the new columns.
wide = pd.DataFrame({"region": ["north", "south"], "q1": [10, 7], "q2": [12, 9]})
print(
    pd.melt(
        wide,
        id_vars="region",
        value_vars=["q1", "q2"],
        var_name="quarter",
        value_name="units",
    ),
)
# prints:
#   region quarter  units
# 0  north      q1     10
# 1  south      q1      7
# 2  north      q2     12
# 3  south      q2      9

# pivot_table() aggregates duplicates. aggfunc defaults to "mean".
# margins=True adds the "All" totals. fill_value fills empty cells.
print(
    pd.pivot_table(
        sales,
        index="region",
        columns="quarter",
        values="units",
        aggfunc="sum",
        margins=True,
    ),
)
# prints:
# quarter  q1  q2  All
# region
# north    10  12   22
# south     7   9   16
# All      17  21   38

# aggfunc can be a dict, one function for each column.
print(
    pd.pivot_table(
        sales,
        index="region",
        values=["units", "price"],
        aggfunc={"units": "sum", "price": "max"},
    ),
)
# prints:
#         price  units
# region
# north     2.5     22
# south     3.5     16

# crosstab() counts the pairs of two arrays. normalize gives fractions.
print(pd.crosstab(sales["region"], sales["units"] > 8))
# prints:
# units   False  True
# region
# north       0      2
# south       1      1
print(
    pd.crosstab(
        sales["region"],
        sales["quarter"],
        values=sales["units"],
        aggfunc="sum",
    ),
)
# prints:
# quarter  q1  q2
# region
# north    10  12
# south     7   9
print(pd.crosstab(sales["region"], sales["quarter"], normalize="all"))
# prints:
# quarter    q1    q2
# region
# north    0.25  0.25
# south    0.25  0.25

# wide_to_long() melts columns that share a prefix ("score1", "score2").
# i is the id column. j names the new column for the suffix.
scores = pd.DataFrame({"id": [1, 2], "score1": [5, 6], "score2": [7, 8]})
print(pd.wide_to_long(scores, stubnames="score", i="id", j="test").sort_index())
# prints:
#          score
# id test
# 1  1         5
#    2         7
# 2  1         6
#    2         8

# lreshape() melts groups of columns. Each key of the dict is a new column.
visits = pd.DataFrame({"id": [1, 2], "day1": ["mon", "tue"], "day2": ["wed", "thu"]})
print(pd.lreshape(visits, {"day": ["day1", "day2"]}))
# prints:
#    id  day
# 0   1  mon
# 1   2  tue
# 2   1  wed
# 3   2  thu

####################################################
## 2. Combine tables: merge, merge_ordered, merge_asof
####################################################

# merge() joins two tables on key columns, as SQL JOIN does.
# how is "inner" (the default), "left", "right", "outer", "cross",
# "left_anti", or "right_anti".
left = pd.DataFrame({"key": ["a", "b", "c"], "x": [1, 2, 3]})
right = pd.DataFrame({"key": ["a", "b", "d"], "y": [4, 5, 6]})
print(pd.merge(left, right, on="key"))
# prints:
#   key  x  y
# 0   a  1  4
# 1   b  2  5
print(pd.merge(left, right, on="key", how="outer", indicator=True))
# prints:
#   key    x    y      _merge
# 0   a  1.0  4.0        both
# 1   b  2.0  5.0        both
# 2   c  3.0  NaN   left_only
# 3   d  NaN  6.0  right_only
print(pd.merge(left, right, on="key", how="left_anti"))
# prints:
#   key  x   y
# 2   c  3 NaN

# left_on and right_on join columns with different names. suffixes renames
# the columns that are in both tables.
other = pd.DataFrame({"id": ["a", "b"], "x": [10, 20]})
print(pd.merge(left, other, left_on="key", right_on="id", suffixes=("_left", "_right")))
# prints:
#   key  x_left id  x_right
# 0   a       1  a       10
# 1   b       2  b       20

# validate checks the relation: "1:1", "1:m", "m:1", or "m:m".
# pd.merge(left, pd.concat([right, right]), on="key", validate="1:1")
#   # Raises MergeError: Merge keys are not unique in right dataset; ...

# merge_ordered() merges ordered data. fill_method="ffill" fills the gaps.
prices = pd.DataFrame({"day": [1, 3, 5], "price": [10.0, 11.0, 12.0]})
trades = pd.DataFrame({"day": [2, 3, 4], "qty": [1, 2, 3]})
print(pd.merge_ordered(prices, trades, on="day", fill_method="ffill"))
# prints:
#    day  price  qty
# 0    1   10.0  NaN
# 1    2   10.0  1.0
# 2    3   11.0  2.0
# 3    4   11.0  3.0
# 4    5   12.0  3.0

# merge_asof() joins each row to the last row with a key <= its key.
# Both tables must be sorted by the key. direction can be "backward"
# (the default), "forward", or "nearest". tolerance limits the distance.
print(pd.merge_asof(trades, prices, on="day"))
# prints:
#    day  qty  price
# 0    2    1   10.0
# 1    3    2   11.0
# 2    4    3   11.0
print(
    pd.merge_asof(
        trades,
        prices,
        on="day",
        direction="forward",
        allow_exact_matches=False,
    ),
)
# prints:
#    day  qty  price
# 0    2    1   11.0
# 1    3    2   12.0
# 2    4    3   12.0

####################################################
## 3. Combine tables: concat
####################################################

# concat() stacks tables. axis=0 (the default) adds rows. axis=1 adds columns.
# ignore_index=True makes a new RangeIndex.
print(pd.concat([left, right], ignore_index=True))
# prints:
#   key    x    y
# 0   a  1.0  NaN
# 1   b  2.0  NaN
# 2   c  3.0  NaN
# 3   a  NaN  4.0
# 4   b  NaN  5.0
# 5   d  NaN  6.0
print(pd.concat([left, right], axis=1))
# prints:
#   key  x key  y
# 0   a  1   a  4
# 1   b  2   b  5
# 2   c  3   d  6

# join="inner" keeps only the shared columns. keys adds an outer index level.
print(pd.concat([left, right], join="inner", keys=["l", "r"]))
# prints:
#     key
# l 0   a
#   1   b
#   2   c
# r 0   a
#   1   b
#   2   d

# union_categories=True keeps the category dtype for different categories.
# New in 3.1.
cats_a = pd.Series(["x", "y"], dtype="category")
cats_b = pd.Series(["z"], dtype="category")
pd.concat([cats_a, cats_b]).dtype  # => <StringDtype(na_value=nan)>
(
    pd.concat([cats_a, cats_b], union_categories=True).dtype  # type: ignore[call-overload]
)  # =>
# CategoricalDtype(categories=['x', 'y', 'z'], ordered=False, categories_dtype=str)

####################################################
## 4. Bin and encode values
####################################################

# cut() puts values into bins. Give the number of bins or the bin edges.
# labels names the bins. right=False makes the bins closed on the left.
ages = pd.Series([5, 17, 30, 64, 80])
pd.cut(ages, bins=[0, 18, 65, 100], labels=["child", "adult", "senior"])  # =>
# 0     child
# 1     child
# 2     adult
# 3     adult
# 4    senior
# dtype: category
# Categories (3, str): ['child' < 'adult' < 'senior']
pd.cut(ages, bins=3, precision=1).cat.categories  # =>
# IntervalIndex([(4.9, 30.0], (30.0, 55.0], (55.0, 80.0]],
#               dtype='interval[float64, right]')
pd.cut(ages, bins=[0, 18, 100], right=False, retbins=True)[1]  # =>
# array([  0,  18, 100])

# qcut() makes bins with the same number of values (quantiles).
pd.qcut(ages, q=2, labels=["low", "high"]).tolist()  # =>
# ['low', 'low', 'low', 'high', 'high']
pd.qcut(ages, q=[0, 0.5, 1]).value_counts().tolist()  # => [3, 2]

# get_dummies() makes one indicator column for each value (one-hot encoding).
# drop_first=True drops the first level. dtype sets the column dtype.
print(pd.get_dummies(sales["region"]))
# prints:
#    north  south
# 0   True  False
# 1   True  False
# 2  False   True
# 3  False   True
print(pd.get_dummies(sales, columns=["quarter"], drop_first=True, dtype=int))
# prints:
#   region  units  price  quarter_q2
# 0  north     10    2.0           0
# 1  north     12    2.5           1
# 2  south      7    3.0           0
# 3  south      9    3.5           1

# from_dummies() reverses get_dummies(). default_category fills the rows
# with no indicator.
dummies = pd.get_dummies(pd.Series(["a", "b", "a"]), dtype=int)
print(pd.from_dummies(dummies))
# prints:
#
# 0  a
# 1  b
# 2  a
print(pd.from_dummies(dummies[["b"]], default_category="a"))
# prints:
#
# 0  a
# 1  b
# 2  a

# factorize() gives integer codes and the unique values.
codes, uniques = pd.factorize(pd.Series(["b", "a", "b", None]))
codes  # => array([ 0,  1,  0, -1])
uniques  # => Index(['b', 'a'], dtype='str')
pd.factorize(np.array(["b", "a", "b"]), sort=True)[0]  # => array([1, 0, 1])

# unique() gives the unique values in the order that they appear.
pd.unique(pd.Series([3, 1, 3, 2]))  # => array([3, 1, 2])
pd.unique(np.array(["b", "a", "b"]))  # => array(['b', 'a'], dtype='<U1')

####################################################
## 5. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/general_functions.html
# - User guide (reshaping): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/reshaping.html
# - User guide (merge): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/merging.html

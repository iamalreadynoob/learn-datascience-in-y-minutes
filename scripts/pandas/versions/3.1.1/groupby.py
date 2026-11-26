"""Learn pandas GroupBy in Y minutes.

Module: pandas 3.1.1
Part:   GroupBy (DataFrameGroupBy, SeriesGroupBy, Grouper, NamedAgg, NamedFunc)

groupby() splits the rows into groups by keys, applies a function to each
group, and combines the results. Aggregations give one row for each group.
Transformations give one row for each input row. Filters keep or drop
whole groups.

Install:
    pip install pandas==3.1.1
    pip install matplotlib==3.11.2
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import matplotlib

matplotlib.use("Agg")

import pandas as pd

df = pd.DataFrame(
    {
        "team": ["red", "blue", "red", "blue", "red"],
        "player": ["ann", "bob", "cy", "dee", "eve"],
        "points": [10, 7, 3, 12, 8],
        "minutes": [30.0, 25.0, None, 35.0, 20.0],
    },
)
groups = df.groupby("team")

####################################################
## 1. Make groups
####################################################

# groupby(by) groups by a column name, a list of names, a Series, a
# function of the index, or a dict.
groups["points"].sum()  # => team
#                            blue    19
#                            red     21
#                            Name: points, dtype: int64
df.groupby(["team", "player"])["points"].sum().head(2)  # => team  player
#                                                            blue  bob        7
#                                                                  dee       12
#                                                            Name: points, dtype: int64
df.groupby(df["points"] > 8)["player"].count().tolist()  # => [3, 2]

# as_index=False keeps the keys as columns. sort=False keeps the order
# that the keys appear in.
print(df.groupby("team", as_index=False, sort=False)["points"].sum())
# prints:
#    team  points
# 0   red      21
# 1  blue      19

# dropna=False keeps a group for missing keys. observed=True (the
# default) shows only the categories that appear.
with_missing = pd.DataFrame({"k": ["a", None, "a"], "v": [1, 2, 3]})
with_missing.groupby("k", dropna=False)["v"].sum().to_dict()  # => {'a': 4, nan: 2}

# level groups by a level of the index.
df.set_index("team").groupby(level="team")["points"].max().tolist()  # => [12, 10]

# Grouper groups by a column with a frequency, or by an index level.
dated = pd.DataFrame(
    {"day": pd.date_range("2024-01-01", periods=4, freq="W"), "n": [1, 2, 3, 4]},
)
dated.groupby(pd.Grouper(key="day", freq="ME"))["n"].sum()  # =>
# day
# 2024-01-31    10
# Freq: ME, Name: n, dtype: int64

####################################################
## 2. Look at the groups
####################################################

# groups maps each key to the index labels. indices maps it to positions.
groups.groups  # => {'blue': [1, 3], 'red': [0, 2, 4]}
groups.indices  # => {'blue': array([1, 3]), 'red': array([0, 2, 4])}

# get_group() gives the rows of one group. Iteration gives (key, rows) pairs.
groups.get_group("blue")["player"].tolist()  # => ['bob', 'dee']
[(key, len(rows)) for key, rows in groups]  # => [('blue', 2), ('red', 3)]

# SeriesGroupBy has the same attributes.
points = groups["points"]
points.groups.keys(), list(points.indices)  # =>
# (dict_keys(['blue', 'red']), ['blue', 'red'])
points.get_group("red").tolist(), [key for key, _ in points]  # =>
# ([10, 3, 8], ['blue', 'red'])

# ngroup() numbers the groups. cumcount() numbers the rows in each group.
# size() counts the rows. count() counts the values that are not missing.
groups.ngroup().tolist(), groups.cumcount().tolist()  # =>
# ([1, 0, 1, 0, 1], [0, 0, 1, 1, 2])
groups.size().to_dict(), groups["minutes"].count().to_dict()  # =>
# ({'blue': 2, 'red': 3}, {'blue': 2, 'red': 2})

####################################################
## 3. Aggregate: agg, NamedAgg
####################################################

# agg() (aggregate) takes a name, a function, a list, or a dict.
print(groups["points"].agg(["sum", "mean", "max"]))
# prints:
#       sum  mean  max
# team
# blue   19   9.5   12
# red    21   7.0   10
print(groups.agg({"points": "sum", "minutes": "mean"}))
# prints:
#       points  minutes
# team
# blue      19     30.0
# red       21     25.0

# Named aggregation: keyword=(column, function), or keyword=NamedAgg(...).
print(
    groups.agg(
        total=("points", "sum"),
        longest=pd.NamedAgg(column="minutes", aggfunc="max"),
    ),
)
# prints:
#       total  longest
# team
# blue     19     35.0
# red      21     30.0

# SeriesGroupBy.agg() uses keyword=function.
groups["points"].aggregate(low="min", high="max").to_dict()  # =>
# {'low': {'blue': 7, 'red': 3}, 'high': {'blue': 12, 'red': 10}}

# A function gets each group as a Series.
groups["points"].agg(lambda values: values.max() - values.min()).to_dict()  # =>
# {'blue': 5, 'red': 7}

####################################################
## 4. Transform and filter
####################################################

# transform() returns a result with the same index as the input.
groups["points"].transform("sum").tolist()  # => [21, 19, 21, 19, 21]
centered = groups["points"].transform(lambda values: values - values.mean())
centered.round(2).tolist()  # => [3.0, -2.5, -4.0, 2.5, 1.0]

# transform() also takes a list or a dict, and NamedFunc (an alias of
# NamedAgg for functions that are not aggregations). New in 3.1.
print(groups[["points"]].transform(["sum", "cumsum"]))  # type: ignore[call-overload]
# prints:
#   points
#      sum cumsum
# 0     21     10
# 1     19      7
# 2     21     13
# 3     19     19
# 4     21     21
print(groups.transform(rank=pd.NamedFunc(column="points", aggfunc="rank")))  # type: ignore[attr-defined,call-overload]
# prints:
#    rank
# 0   3.0
# 1   1.0
# 2   1.0
# 3   2.0
# 4   2.0

# filter() keeps the groups where the function returns True. dropna=False
# keeps the other rows as NaN.
groups.filter(lambda rows: rows["points"].sum() > 20)["player"].tolist()  # =>
# ['ann', 'cy', 'eve']
groups["points"].filter(lambda values: values.max() > 10).tolist()  # => [7, 12]

####################################################
## 5. apply and pipe
####################################################

# apply() calls a function on each group and combines the results. In
# pandas 3, the group columns are not passed to the function.
rate = groups.apply(lambda rows: rows["points"].sum() / rows["minutes"].sum())
rate.round(3).to_dict()  # => {'blue': 0.317, 'red': 0.42}
groups["points"].apply(lambda values: values.nlargest(1)).tolist()  # => [12, 10]

# group_keys=False does not add the keys to the index of the apply() result.
no_keys = df.groupby("team", group_keys=False)[["points"]]
no_keys.apply(lambda rows: rows.head(1)).index.tolist()  # => [1, 0]

# pipe() calls a function with the GroupBy object.
groups.pipe(lambda grouped: grouped["points"].sum() / grouped.size()).to_dict()  # =>
# {'blue': 9.5, 'red': 7.0}
groups["points"].pipe(lambda grouped: grouped.max()).to_dict()  # =>
# {'blue': 12, 'red': 10}

####################################################
## 6. Reductions
####################################################

# sum, mean, median, min, max, prod, std, var, sem, skew, and kurt.
groups["points"].sum().tolist(), groups["points"].mean().tolist()  # =>
# ([19, 21], [9.5, 7.0])
groups["points"].median().tolist(), groups["points"].min().tolist()  # =>
# ([9.5, 8.0], [7, 3])
groups["points"].max().tolist()  # => [12, 10]
groups["points"].prod().tolist(), groups["points"].std().round(3).tolist()  # =>
# ([84, 240], [3.536, 3.606])
groups["points"].var().round(3).tolist()  # => [12.5, 13.0]
groups["points"].sem().round(3).tolist()  # => [2.5, 2.082]
groups["points"].skew().round(3).tolist()  # => [nan, -1.152]
df.groupby([0, 0, 0, 0, 1])["points"].kurt().round(3).tolist()  # => [-0.768, nan]

# numeric_only=True skips the text columns of a DataFrameGroupBy.
groups.sum(numeric_only=True).columns.tolist()  # => ['points', 'minutes']
groups.mean(numeric_only=True)["points"].tolist()  # => [9.5, 7.0]
groups.median(numeric_only=True).shape, groups.min()["player"].tolist()  # =>
# ((2, 2), ['bob', 'ann'])
groups.max()["player"].tolist()  # => ['dee', 'eve']
groups.prod(numeric_only=True)["points"].tolist()  # => [84, 240]
groups.std(numeric_only=True)["points"].round(3).tolist()  # => [3.536, 3.606]
groups.var(numeric_only=True)["points"].round(3).tolist()  # => [12.5, 13.0]
groups.sem(numeric_only=True)["points"].round(3).tolist()  # => [2.5, 2.082]
groups.skew(numeric_only=True)["points"].round(3).tolist()  # => [nan, -1.152]
(
    groups.kurt(numeric_only=True)["points"].isna().all()  # type: ignore[operator]
)  # => np.True_

# first() and last() give the first and the last value that is not missing.
groups["minutes"].first().tolist(), groups["minutes"].last().tolist()  # =>
# ([25.0, 30.0], [35.0, 20.0])
groups.first()["player"].tolist(), groups.last()["player"].tolist()  # =>
# (['bob', 'ann'], ['dee', 'eve'])

# idxmax() and idxmin() give the index label of the largest and smallest value.
groups["points"].idxmax().tolist(), groups["points"].idxmin().tolist()  # =>
# ([3, 0], [1, 2])
groups[["points"]].idxmax()["points"].tolist()  # => [3, 0]
groups[["points"]].idxmin()["points"].tolist()  # => [1, 2]

# all() and any() test the values. nunique() counts the unique values.
groups["minutes"].all().tolist(), groups["minutes"].any().tolist()  # =>
# ([True, True], [True, True])
groups[["points"]].all()["points"].tolist()  # => [True, True]
groups[["points"]].any()["points"].tolist()  # => [True, True]
groups["points"].nunique().tolist(), groups.nunique()["player"].tolist()  # =>
# ([2, 3], [2, 3])

# quantile() gives a quantile of each group.
groups["points"].quantile(0.5).tolist()  # => [9.5, 8.0]
groups[["points"]].quantile(0.5)["points"].tolist()  # => [9.5, 8.0]

# ohlc() gives the first, the largest, the smallest, and the last value.
print(groups["points"].ohlc())
# prints:
#       open  high  low  close
# team
# blue     7    12    7     12
# red     10    10    3      8
groups[["points"]].ohlc().columns.tolist()  # =>
# [('points', 'open'), ('points', 'high'), ('points', 'low'), ('points', 'close')]

# describe() gives summary statistics for each group.
groups["points"].describe()[["count", "mean", "max"]].values.tolist()  # =>
# [[2.0, 9.5, 12.0], [3.0, 7.0, 10.0]]
groups.describe().shape  # => (2, 16)

# value_counts() counts the values in each group.
groups["points"].value_counts().head(2)  # => team  points
#                                             blue  7         1
#                                                   12        1
#                                             Name: count, dtype: int64
groups[["player"]].value_counts().shape  # => (5,)

# corr(), cov(), and corrwith() compare columns in each group.
# DataFrameGroupBy.corrwith() is deprecated in 3.0. It warns.
groups[["points", "minutes"]].corr().shape  # => (4, 2)
groups[["points", "minutes"]].cov().shape  # => (4, 2)
groups["points"].corr(df["minutes"]).round(3).tolist()  # => [1.0, 1.0]
groups["points"].cov(df["minutes"]).round(3).tolist()  # => [25.0, 10.0]
(
    groups[["points"]].corrwith(df["minutes"]).round(3)["points"].tolist()  # type: ignore[operator]
)  # => [1.0, 1.0]

####################################################
## 7. Row selection and order
####################################################

# head() and tail() give the first and last rows of each group.
groups.head(1)["player"].tolist(), groups.tail(1)["player"].tolist()  # =>
# (['ann', 'bob'], ['dee', 'eve'])
points.head(1).tolist(), points.tail(1).tolist()  # => ([10, 7], [12, 8])

# nth() gives rows by position in each group. Use nth(n), not nth[n]:
# the [] form is deprecated in 3.1.
groups.nth(1)["player"].tolist(), groups.nth([0, -1])["player"].tolist()  # =>
# (['cy', 'dee'], ['ann', 'bob', 'dee', 'eve'])
(
    points.nth(0).tolist()  # type: ignore[operator]
)  # => [10, 7]

# take() selects positions in each group.
groups.take([0])["player"].tolist(), points.take([0]).tolist()  # =>
# (['bob', 'ann'], [7, 10])

# sample() selects random rows in each group. Set random_state.
groups.sample(n=1, random_state=0)["player"].tolist()  # => ['dee', 'eve']
points.sample(n=1, random_state=0).tolist()  # => [12, 8]

# nlargest(), nsmallest(), and unique() work on a SeriesGroupBy.
points.nlargest(1).tolist(), points.nsmallest(1).tolist()  # => ([12, 10], [7, 3])
points.unique().tolist()  # => [array([ 7, 12]), array([10,  3,  8])]

# is_monotonic_increasing and is_monotonic_decreasing test each group.
points.is_monotonic_increasing.tolist(), points.is_monotonic_decreasing.tolist()  # =>
# ([True, False], [False, False])

####################################################
## 8. Cumulative and shifted values
####################################################

# cumsum(), cumprod(), cummax(), and cummin() work in each group.
points.cumsum().tolist(), points.cumprod().tolist()  # =>
# ([10, 7, 13, 19, 21], [10, 7, 30, 84, 240])
points.cummax().tolist(), points.cummin().tolist()  # =>
# ([10, 7, 10, 12, 10], [10, 7, 3, 7, 3])
groups[["points"]].cumsum()["points"].tolist()  # => [10, 7, 13, 19, 21]
groups[["points"]].cumprod()["points"].tolist()  # => [10, 7, 30, 84, 240]
groups[["points"]].cummax()["points"].tolist()  # => [10, 7, 10, 12, 10]
groups[["points"]].cummin()["points"].tolist()  # => [10, 7, 3, 7, 3]

# shift(), diff(), and pct_change() compare with earlier rows of the group.
points.shift(1).tolist(), points.diff().tolist()  # =>
# ([nan, nan, 10.0, 7.0, 3.0], [nan, nan, -7.0, 5.0, 5.0])
points.pct_change().round(3).tolist()  # => [nan, nan, -0.7, 0.714, 1.667]
groups[["points"]].shift(1)["points"].tolist()  # => [nan, nan, 10.0, 7.0, 3.0]
groups[["points"]].diff()["points"].tolist()  # => [nan, nan, -7.0, 5.0, 5.0]
groups[["points"]].pct_change()["points"].round(3).tolist()  # =>
# [nan, nan, -0.7, 0.714, 1.667]

# rank() ranks in each group.
points.rank().tolist()  # => [3.0, 1.0, 1.0, 2.0, 2.0]
groups[["points"]].rank(ascending=False)["points"].tolist()  # =>
# [1.0, 2.0, 3.0, 1.0, 2.0]

# ffill() and bfill() fill the missing values from the same group.
groups["minutes"].ffill().tolist(), groups["minutes"].bfill().tolist()  # =>
# ([30.0, 25.0, 30.0, 35.0, 20.0], [30.0, 25.0, 20.0, 35.0, 20.0])
groups[["minutes"]].ffill()["minutes"].tolist()  # => [30.0, 25.0, 30.0, 35.0, 20.0]
groups[["minutes"]].bfill()["minutes"].tolist()  # => [30.0, 25.0, 20.0, 35.0, 20.0]

####################################################
## 9. Windows and resampling in groups
####################################################

# rolling(), expanding(), and ewm() make windows in each group. See window.py.
points.rolling(2).sum().tolist()  # => [nan, 19.0, nan, 13.0, 11.0]
points.expanding().max().tolist(), points.ewm(span=2).mean().round(2).tolist()  # =>
# ([7.0, 12.0, 10.0, 10.0, 10.0], [7.0, 10.75, 10.0, 4.75, 7.0])
groups[["points"]].rolling(2).sum()["points"].tolist()  # =>
# [nan, 19.0, nan, 13.0, 11.0]
groups[["points"]].expanding().max()["points"].tolist()  # =>
# [7.0, 12.0, 10.0, 10.0, 10.0]
groups[["points"]].ewm(span=2).mean()["points"].round(2).tolist()  # =>
# [7.0, 10.75, 10.0, 4.75, 7.0]

# resample() resamples the time index of each group. See resampling.py.
timed = df.set_index(pd.date_range("2024-01-01", periods=5, freq="D"))
timed.groupby("team")["points"].resample("2D").sum().tolist()  # => [7, 12, 10, 3, 8]
timed.groupby("team")[["points"]].resample("2D").sum()["points"].tolist()  # =>
# [7, 12, 10, 3, 8]

####################################################
## 10. Plotting
####################################################

# plot, hist(), and boxplot() draw each group with matplotlib.
type(groups["points"].plot(kind="bar")).__name__  # => 'Series'
groups["points"].hist()
groups.hist(column="points")
groups.boxplot(column="points")
groups.plot(x="player", y="points")

####################################################
## 11. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/groupby.html
# - User guide (group by): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/groupby.html

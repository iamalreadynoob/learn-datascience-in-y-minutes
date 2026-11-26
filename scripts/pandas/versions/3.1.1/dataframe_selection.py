"""Learn pandas DataFrame selection and missing data in Y minutes.

Module: pandas 3.1.1
Part:   DataFrame (selection, label manipulation, missing data)

These DataFrame methods select columns and rows, change the row and column
labels, remove duplicates, and fill or drop missing values. They return a
new DataFrame. Assign the result to a name, because the inplace keyword is
deprecated for most of them in pandas 3.1.

Install:
    pip install pandas==3.1.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import numpy as np
import pandas as pd

df = pd.DataFrame(
    {
        "first_name": ["Ann", "Bob", "Cy", "Bob"],
        "age": [28, 35, 42, 35],
        "city": ["Oslo", "Lima", "Oslo", "Lima"],
    },
)

####################################################
## 1. Select columns: select and filter
####################################################

# select() returns the columns in the order of the arguments. Keyword
# arguments add new columns from an expression or a function. New in 3.1.
print(df.select("first_name", "age"))  # type: ignore[operator]
# prints:
#   first_name  age
# 0        Ann   28
# 1        Bob   35
# 2         Cy   42
# 3        Bob   35
print(df.select("first_name", months=pd.col("age") * 12))  # type: ignore[operator]
# prints:
#   first_name  months
# 0        Ann     336
# 1        Bob     420
# 2         Cy     504
# 3        Bob     420

# filter(cond=...) keeps the rows where a mask, a function, or an
# expression is True. na sets what a missing value in the mask does:
# False (the default) drops the row, True keeps it. New in 3.1.
print(df.filter(cond=pd.col("age") > 30))  # type: ignore[call-arg]
# prints:
#   first_name  age  city
# 1        Bob   35  Lima
# 2         Cy   42  Oslo
# 3        Bob   35  Lima
(
    df.filter(cond=lambda frame: frame["city"] == "Oslo").index.tolist()  # type: ignore[call-arg]
)  # => [0, 2]

# filter() with items, like, or regex selects columns by name.
# axis=0 selects rows by index label.
df.filter(items=["age", "city"]).columns.tolist()  # => ['age', 'city']
df.filter(like="name").columns.tolist()  # => ['first_name']
df.filter(regex="^c").columns.tolist()  # => ['city']
df.filter(items=[0, 2], axis=0).index.tolist()  # => [0, 2]

####################################################
## 2. Select rows: sample, take, truncate, and times
####################################################

# sample() selects random rows. Set random_state to get the same rows.
df.sample(n=2, random_state=0).index.tolist()  # => [2, 3]
df.sample(frac=0.5, random_state=1, weights="age").index.tolist()  # => [1, 2]

# take() selects by position. axis=1 selects columns.
df.take([0, -1]).index.tolist(), df.take([1], axis=1).columns.tolist()  # =>
# ([0, 3], ['age'])

# truncate() keeps the rows between before and after (sorted index).
df.truncate(before=1, after=2).index.tolist()  # => [1, 2]

# at_time() and between_time() select rows by the time of a DatetimeIndex.
logs = pd.DataFrame(
    {"n": [1, 2, 3]},
    index=pd.to_datetime(["2024-01-01 09:00", "2024-01-01 12:00", "2024-01-02 09:00"]),
)
logs.at_time("09:00")["n"].tolist()  # => [1, 3]
logs.between_time("08:00", "10:00", inclusive="left")["n"].tolist()  # => [1, 3]

# idxmax() and idxmin() give the index label of the largest and smallest values.
df.idxmax(numeric_only=True).tolist(), df["age"].idxmin()  # => ([2], 0)

####################################################
## 3. Duplicates and equality
####################################################

# duplicated() marks repeated rows. subset uses only some columns. keep can
# be "first" (the default), "last", or False.
df.duplicated().tolist()  # => [False, False, False, True]
df.duplicated(subset=["city"], keep="last").tolist()  # => [True, True, False, False]

# drop_duplicates() removes repeated rows. ignore_index=True renumbers rows.
df.drop_duplicates(subset=["city"], ignore_index=True)["first_name"].tolist()  # =>
# ['Ann', 'Bob']

# equals() tests that the shape, the values, and the dtypes are the same.
df.equals(df.copy()), df.equals(df.astype({"age": "float64"}))  # => (True, False)

####################################################
## 4. Labels: rename, prefixes, set_axis, set_index, reset_index
####################################################

# rename() changes labels with a dict or a function. columns= changes the
# columns. index= changes the rows. errors="raise" fails for missing labels.
df.rename(columns={"first_name": "name"}).columns.tolist()  # => ['name', 'age', 'city']
df.rename(columns=str.upper, index=lambda label: label * 10).index.tolist()  # =>
# [0, 10, 20, 30]

# rename_axis() names the index or the columns axis.
df.rename_axis("row").index.name, df.rename_axis(columns="field").columns.name  # =>
# ('row', 'field')

# add_prefix() and add_suffix() change the column names (axis=0: the rows).
df.add_prefix("p_").columns.tolist()  # => ['p_first_name', 'p_age', 'p_city']
df.add_suffix("_x", axis=0).index.tolist()  # => ['0_x', '1_x', '2_x', '3_x']

# set_axis() replaces the labels of one axis.
df.set_axis(["a", "b", "c"], axis=1).columns.tolist()  # => ['a', 'b', 'c']

# set_index() makes columns into the index. drop=False keeps the column.
# append=True keeps the old index as a level.
df.set_index("first_name").index.tolist()  # => ['Ann', 'Bob', 'Cy', 'Bob']
df.set_index(["city", "first_name"]).index.names  # =>
# FrozenList(['city', 'first_name'])

# reset_index() moves the index into columns. drop=True removes it.
# names names the new columns.
indexed = df.set_index("first_name")
indexed.reset_index().columns.tolist()  # => ['first_name', 'age', 'city']
indexed.reset_index(drop=True).index.tolist()  # => [0, 1, 2, 3]
indexed.reset_index(names="person").columns[0]  # => 'person'

# drop() removes rows or columns. errors="ignore" skips missing labels.
df.drop(columns=["city"]).columns.tolist()  # => ['first_name', 'age']
df.drop(index=[0, 9], errors="ignore").index.tolist()  # => [1, 2, 3]

# The inplace keyword of drop(), rename(), set_index(), reset_index(),
# dropna(), sort_values(), and more is deprecated in 3.1. Assign the result.
#   df.drop(columns=["city"], inplace=True)  # Deprecated in 3.1.
#   df = df.drop(columns=["city"])  # Use this.

####################################################
## 5. Reindex and align
####################################################

# reindex() conforms to new labels. New labels get NaN or fill_value.
df.reindex([0, 5])["age"].tolist()  # => [28.0, nan]
df.reindex(columns=["age", "zip"], fill_value=0).values.tolist()[:2]  # =>
# [[28, 0], [35, 0]]

# method="ffill", "bfill", or "nearest" fills new labels from a sorted index.
sparse_rows = pd.DataFrame({"v": [1, 2]}, index=[0, 10])
sparse_rows.reindex([0, 4, 10, 14], method="nearest")["v"].tolist()  # => [1, 1, 2, 2]

# reindex_like() uses the labels of another object.
df.reindex_like(df.iloc[:2, :2]).shape  # => (2, 2)

# align() gives two objects with the same labels. join can be "outer" (the
# default), "inner", "left", or "right".
left, right = df[["age"]].align(df[["city"]].head(2), join="inner", axis=0)
left.shape, right.shape  # => ((2, 1), (2, 1))

####################################################
## 6. Missing data
####################################################

holes = pd.DataFrame({"a": [1.0, None, 3.0, None], "b": [None, "x", None, "y"]})

# isna() (isnull) and notna() (notnull) mark the missing values.
holes.isna().sum().tolist(), holes.notna().sum().tolist()  # => ([2, 2], [2, 2])
holes.isnull().any().tolist(), holes.notnull().all().tolist()  # =>
# ([True, True], [False, False])

# dropna() drops rows with a missing value. how="all" needs all values
# missing. thresh sets the number of values that a row needs. subset uses
# some columns. axis=1 drops columns.
holes.dropna().shape, holes.dropna(how="all").shape  # => ((0, 2), (4, 2))
holes.dropna(subset=["a"]).index.tolist(), holes.dropna(thresh=1).shape  # =>
# ([0, 2], (4, 2))
holes.dropna(axis=1, how="any").shape  # => (4, 0)

# fillna() fills with one value or a dict of values for each column.
print(holes.fillna({"a": 0.0, "b": "-"}))
# prints:
#      a  b
# 0  1.0  -
# 1  0.0  x
# 2  3.0  -
# 3  0.0  y

# ffill() and bfill() copy the last or the next valid value. limit and
# limit_area restrict the fill. axis=1 fills along the rows.
holes.ffill()["a"].tolist(), holes.bfill()["b"].tolist()  # =>
# ([1.0, 1.0, 3.0, 3.0], ['x', 'x', 'y', 'y'])
holes.ffill(limit=1, limit_area="inside")["a"].tolist()  # => [1.0, 1.0, 3.0, nan]

# interpolate() fills numeric columns. method="linear" (the default).
pd.DataFrame({"v": [1.0, None, 3.0]}).interpolate()["v"].tolist()  # => [1.0, 2.0, 3.0]

# replace() replaces values. A nested dict selects the column.
# regex=True uses regular expressions.
df.replace({"city": {"Oslo": "OSL"}})["city"].tolist()  # =>
# ['OSL', 'Lima', 'OSL', 'Lima']
df.replace(to_replace=r"^B", value="b", regex=True)["first_name"].tolist()  # =>
# ['Ann', 'bob', 'Cy', 'bob']
df.replace([28, 42], np.nan)["age"].tolist()  # => [nan, 35.0, nan, 35.0]

####################################################
## 7. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/frame.html#reindexing-selection-label-manipulation
# - User guide (indexing): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/indexing.html
# - User guide (missing data): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/missing_data.html

"""Learn pandas DataFrame basics in Y minutes.

Module: pandas 3.1.1
Part:   DataFrame (constructor, attributes, conversion, indexing, iteration)

A DataFrame is a two-dimensional table with labeled rows (the index) and
labeled columns. Each column is a Series with one dtype. This file shows
how to make a DataFrame, read its attributes, convert its dtypes, and select
and change rows and columns.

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

# pd.DataFrame(data, index=None, columns=None, dtype=None, copy=None).
# A dict of lists gives one column for each key.
df = pd.DataFrame(
    {"name": ["Ann", "Bob", "Cy"], "age": [28, 35, 42], "score": [9.5, 7.0, 8.0]},
    index=["a", "b", "c"],
)
print(df)
# prints:
#   name  age  score
# a  Ann   28    9.5
# b  Bob   35    7.0
# c   Cy   42    8.0

# A list of dicts gives one row for each dict. Missing keys give NaN.
print(pd.DataFrame([{"x": 1, "y": 2}, {"x": 3}]))
# prints:
#    x    y
# 0  1  2.0
# 1  3  NaN

# A 2D NumPy array needs the column names. dtype sets one dtype for all.
print(
    pd.DataFrame(np.arange(6).reshape(2, 3), columns=["a", "b", "c"], dtype="float32"),
)
# prints:
#      a    b    c
# 0  0.0  1.0  2.0
# 1  3.0  4.0  5.0

# columns selects and orders the keys of a dict.
pd.DataFrame({"x": [1], "y": [2], "z": [3]}, columns=["z", "x"]).columns.tolist()  # =>
# ['z', 'x']

####################################################
## 2. Attributes and underlying data
####################################################

# index and columns are Index objects. axes gives both.
df.index  # => Index(['a', 'b', 'c'], dtype='str')
df.columns  # => Index(['name', 'age', 'score'], dtype='str')
len(df.axes)  # => 2

# dtypes gives the dtype of each column.
df.dtypes  # => name         str
#               age        int64
#               score    float64
#               dtype: object

# shape, size, ndim, and empty describe the size.
df.shape, df.size, df.ndim, df.empty  # => ((3, 3), 9, 2, False)

# values gives a NumPy array with a common dtype: int and float give float64.
# Text columns give an object array.
df[["age", "score"]].values  # => array([[28. ,  9.5],
#                                        [35. ,  7. ],
#                                        [42. ,  8. ]])

# info() prints the columns, the non-null counts, the dtypes, and the memory.
df.info()
# prints:
# <class 'pandas.DataFrame'>
# Index: 3 entries, a to c
# Data columns (total 3 columns):
#  #   Column  Non-Null Count  Dtype
# ---  ------  --------------  -----
#  0   name    3 non-null      str
#  1   age     3 non-null      int64
#  2   score   3 non-null      float64
# dtypes: float64(1), int64(1), str(1)
# memory usage: 107.0 bytes

# memory_usage() gives the bytes of each column. deep=True counts the
# Python objects too.
df.memory_usage(index=False)  # => name     32
#                                  age      24
#                                  score    24
#                                  dtype: int64

# select_dtypes() selects columns by dtype. Use "number", "str",
# "datetime64", "category", or a NumPy dtype. exclude removes dtypes.
df.select_dtypes(include="number").columns.tolist()  # => ['age', 'score']
df.select_dtypes(exclude=["number"]).columns.tolist()  # => ['name']

# set_flags() returns a copy with new flags. allows_duplicate_labels=False
# raises an error for duplicate labels.
df.set_flags(allows_duplicate_labels=False).flags  # =>
# <Flags(allows_duplicate_labels=False)>

####################################################
## 3. Conversion
####################################################

# astype() changes the dtype of all columns, or of the columns in a dict.
df.astype({"age": "float64"}).dtypes["age"]  # => dtype('float64')
df[["age"]].astype("int8").dtypes.tolist()  # => [dtype('int8')]

# convert_dtypes() changes the columns to the best nullable dtypes.
# dtype_backend="pyarrow" gives pyarrow dtypes.
df.convert_dtypes().dtypes  # => name      string
#                                age        Int64
#                                score    Float64
#                                dtype: object

# infer_objects() infers better dtypes for object columns.
pd.DataFrame({"x": [1, 2]}, dtype=object).infer_objects().dtypes.tolist()  # =>
# [dtype('int64')]

# copy() makes a new DataFrame. With Copy-on-Write (the default in
# pandas 3), changes to a derived DataFrame never change the original.
subset = df[["age"]]
subset.loc["a", "age"] = 0
df.loc["a", "age"]  # => np.int64(28)
df.copy(deep=True).equals(df)  # => True

# to_numpy() gives a NumPy array. dtype and na_value control the result.
df[["age", "score"]].to_numpy(dtype="float64")  # => array([[28. ,  9.5],
#                                                           [35. ,  7. ],
#                                                           [42. ,  8. ]])

####################################################
## 4. Select with [], loc, and iloc
####################################################

# df["col"] gives a Series. df[["col", ...]] gives a DataFrame.
df["age"].tolist()  # => [28, 35, 42]
df[["name", "age"]].shape  # => (3, 2)

# A slice in [] selects rows. A boolean Series in [] filters rows.
df[0:2].index.tolist()  # => ['a', 'b']
df[df["age"] > 30]["name"].tolist()  # => ['Bob', 'Cy']

# loc selects by label: loc[rows, columns]. A label slice includes the end.
df.loc["b", "score"]  # => np.float64(7.0)
df.loc["a":"b", ["name", "score"]].shape  # => (2, 2)
df.loc[df["score"] > 7.5, "name"].tolist()  # => ['Ann', 'Cy']

# iloc selects by position. A position slice excludes the end.
df.iloc[0, 1]  # => np.int64(28)
df.iloc[[0, 2], :2].values.tolist()  # => [['Ann', 28], ['Cy', 42]]

# loc and iloc also accept a function of the DataFrame.
df.loc[lambda frame: frame["age"] < 40, "name"].tolist()  # => ['Ann', 'Bob']

# at and iat get or set one value fast.
df.at["c", "name"], df.iat[2, 0]  # => ('Cy', 'Cy')

# get() returns default if the column is not there.
df.get("height", default="no column")  # => 'no column'

# xs() selects a cross-section. It works on one level of a MultiIndex too.
df.xs("b")  # => name     Bob
#                age       35
#                score    7.0
#                Name: b, dtype: object

####################################################
## 5. Change rows and columns
####################################################

# df["col"] = value adds or replaces a column.
work = df.copy()
work["passed"] = work["score"] >= 8
work.columns.tolist()  # => ['name', 'age', 'score', 'passed']

# loc with a new row label adds a row.
work.loc["d"] = ["Dee", 51, 6.5, False]  # type: ignore[assignment]
work.shape  # => (4, 4)

# insert() adds a column at a position. allow_duplicates=False (the
# default) raises if the column exists.
work.insert(1, "id", [1, 2, 3, 4])
work.columns.tolist()  # => ['name', 'id', 'age', 'score', 'passed']

# pop() removes a column and returns it.
work.pop("passed").tolist()  # => [True, False, True, False]

# isetitem() sets a column by position.
work.isetitem(1, [10, 20, 30, 40])
work["id"].tolist()  # => [10, 20, 30, 40]

####################################################
## 6. Filter with isin, where, mask, and query
####################################################

# isin() tests each value. A dict tests only some columns.
print(df.isin({"name": ["Ann"], "age": [42]}))
# prints:
#     name    age  score
# a   True  False  False
# b  False  False  False
# c  False   True  False

# where() keeps the values where the condition is True. mask() replaces them.
print(df[["age", "score"]].where(df[["age", "score"]] > 9, other=0))
# prints:
#    age  score
# a   28    9.5
# b   35    0.0
# c   42    0.0
df[["age"]].mask(df[["age"]] > 30, -1)["age"].tolist()  # => [28, -1, -1]

# query() filters rows with a string expression. @name uses a variable.
min_age = 30
df.query("age > @min_age and score < 9")["name"].tolist()  # => ['Bob', 'Cy']
df.query("name in ['Ann', 'Cy']").index.tolist()  # => ['a', 'c']

####################################################
## 7. Iteration
####################################################

# Iteration gives the column names. keys() gives the columns too.
list(df), df.keys().tolist()  # => (['name', 'age', 'score'], ['name', 'age', 'score'])

# items() gives (column name, Series) pairs.
[(name, column.dtype.kind) for name, column in df.items()]  # =>
# [('name', 'O'), ('age', 'i'), ('score', 'f')]

# iterrows() gives (index, row Series) pairs. It is slow and does not keep
# the dtypes. Use vectorized operations if possible.
[(label, row["name"]) for label, row in df.iterrows()]  # =>
# [('a', 'Ann'), ('b', 'Bob'), ('c', 'Cy')]

# itertuples() gives namedtuples. It is faster than iterrows().
next(df.itertuples(index=True, name="Row"))  # =>
# Row(Index='a', name='Ann', age=28, score=9.5)

# head() and tail() give the first and the last rows.
df.head(1).index.tolist(), df.tail(1).index.tolist()  # => (['a'], ['c'])

####################################################
## 8. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/frame.html
# - User guide (data structures): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/dsintro.html
# - User guide (indexing): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/indexing.html

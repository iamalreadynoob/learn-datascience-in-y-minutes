"""Learn pandas DataFrame reshaping and serialization in Y minutes.

Module: pandas 3.1.1
Part:   DataFrame (reshaping, combining, time series, serialization)

These DataFrame methods sort and reshape tables, join tables, move data in
time, and convert a DataFrame to dicts, records, text, and other formats.
Use them to change the layout of the data for analysis or output.

Install:
    pip install pandas==3.1.1
    pip install pyarrow==26.0.1 scipy==1.18.1 tabulate==0.10.0 jinja2==3.1.6
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import pandas as pd
import pyarrow as pa
from scipy import sparse

df = pd.DataFrame(
    {
        "city": ["Oslo", "Lima", "Oslo", "Lima"],
        "year": [2023, 2023, 2024, 2024],
        "temp": [5.0, 19.0, 6.0, 20.0],
    },
)

####################################################
## 1. Sorting
####################################################

# sort_values() sorts by one or more columns. ascending takes a list.
# na_position puts NaN "last" (the default) or "first". kind selects the algorithm.
print(df.sort_values(["city", "year"], ascending=[True, False]))
# prints:
#    city  year  temp
# 3  Lima  2024  20.0
# 1  Lima  2023  19.0
# 2  Oslo  2024   6.0
# 0  Oslo  2023   5.0

# key changes the values before the sort.
df.sort_values("city", key=lambda column: column.str.len())["city"].tolist()  # =>
# ['Oslo', 'Lima', 'Oslo', 'Lima']

# sort_index() sorts by the labels. axis=1 sorts the columns.
df.sort_index(ascending=False).index.tolist()  # => [3, 2, 1, 0]
df.sort_index(axis=1).columns.tolist()  # => ['city', 'temp', 'year']

# nlargest() and nsmallest() give the rows with the n largest or smallest values.
df.nlargest(2, "temp")["temp"].tolist()  # => [20.0, 19.0]
df.nsmallest(1, ["temp", "year"])["temp"].tolist()  # => [5.0]

####################################################
## 2. Reshape: pivot, stack, unstack, melt
####################################################

# pivot() makes a wide table. pivot_table() also aggregates duplicates.
# See general_functions_manipulations.py.
print(df.pivot(index="city", columns="year", values="temp"))
# prints:
# year  2023  2024
# city
# Lima  19.0  20.0
# Oslo   5.0   6.0
df.pivot_table(index="city", values="temp", aggfunc="max")["temp"].tolist()  # =>
# [20.0, 6.0]

# stack() moves the columns into the inner level of the index.
# unstack() moves the inner level of the index into columns.
wide = df.pivot(index="city", columns="year", values="temp")
wide.stack()  # => city  year
#                  Lima  2023    19.0
#                        2024    20.0
#                  Oslo  2023     5.0
#                        2024     6.0
#                  dtype: float64
print(wide.stack().unstack(level=0))
# prints:
# city  Lima  Oslo
# year
# 2023  19.0   5.0
# 2024  20.0   6.0

# melt() makes a long table from a wide table.
print(wide.reset_index().melt(id_vars="city", value_name="temp"))
# prints:
#    city  year  temp
# 0  Lima  2023  19.0
# 1  Oslo  2023   5.0
# 2  Lima  2024  20.0
# 3  Oslo  2024   6.0

# transpose() (or T) swaps the rows and the columns.
wide.T.index.tolist(), wide.transpose().columns.tolist()  # =>
# ([2023, 2024], ['Lima', 'Oslo'])

# explode() makes one row for each item of a list column.
print(pd.DataFrame({"k": ["a", "b"], "v": [[1, 2], [3]]}).explode("v"))
# prints:
#    k  v
# 0  a  1
# 0  a  2
# 1  b  3

# squeeze() makes a Series from a one-column DataFrame, or a scalar from 1x1.
(
    df[["temp"]].squeeze().name,  # type: ignore[union-attr]
    df[["temp"]].head(1).squeeze(),
)  # => ('temp', np.float64(5.0))

####################################################
## 3. MultiIndex levels
####################################################

multi = df.set_index(["city", "year"])

# swaplevel() swaps two levels. reorder_levels() gives a new order.
multi.swaplevel().index[0], multi.reorder_levels(["year", "city"]).index.names  # =>
# ((np.int64(2023), 'Oslo'), FrozenList(['year', 'city']))

# droplevel() removes a level of the index (or the columns with axis=1).
multi.droplevel("year").index.tolist()  # => ['Oslo', 'Lima', 'Oslo', 'Lima']

####################################################
## 4. Combine: assign, join, merge, update, compare
####################################################

# assign() adds columns. A value can be an expression or a function.
assigned = df.assign(temp_f=pd.col("temp") * 1.8 + 32, hot=lambda f: f["temp"] > 10)
assigned.columns.tolist()  # => ['city', 'year', 'temp', 'temp_f', 'hot']

# merge() joins on columns, as SQL does. See general_functions_manipulations.py.
codes = pd.DataFrame({"city": ["Oslo", "Lima"], "code": ["OSL", "LIM"]})
df.merge(codes, on="city", how="left")["code"].tolist()  # =>
# ['OSL', 'LIM', 'OSL', 'LIM']

# join() joins on the index of the other DataFrame. on selects a column of
# the caller. suffixes renames shared columns. lsuffix and rsuffix are
# deprecated in 3.1; use suffixes.
print(df.join(codes.set_index("city"), on="city"))
# prints:
#    city  year  temp code
# 0  Oslo  2023   5.0  OSL
# 1  Lima  2023  19.0  LIM
# 2  Oslo  2024   6.0  OSL
# 3  Lima  2024  20.0  LIM
left = pd.DataFrame({"v": [1, 2]}, index=["x", "y"])
right = pd.DataFrame({"v": [3]}, index=["x"])
print(left.join(right, how="left", suffixes=("_left", "_right")))  # type: ignore[call-arg]
# prints:
#    v_left  v_right
# x       1      3.0
# y       2      NaN

# update() changes the values in place from another DataFrame, aligned on
# the labels. overwrite=False changes only the missing values.
updated = left.copy()
updated.update(pd.DataFrame({"v": [10]}, index=["y"]))
updated["v"].tolist()  # => [1, 10]

# compare() shows the differences of two DataFrames with the same labels.
print(left.compare(pd.DataFrame({"v": [1, 5]}, index=["x", "y"])))
# prints:
#      v
#   self other
# y  2.0   5.0

####################################################
## 5. Time series
####################################################

daily = pd.DataFrame(
    {"sales": [3.0, None, 5.0, 4.0]},
    index=pd.date_range("2024-01-01", periods=4, freq="D"),
)

# shift() moves the values down by periods. freq moves the index instead.
daily.shift(1)["sales"].tolist(), daily.shift(1, freq="D").index[0]  # =>
# ([nan, 3.0, nan, 5.0], Timestamp('2024-01-02 00:00:00'))

# asfreq() changes the frequency. method="ffill" fills the new rows.
daily.asfreq("12h", method="ffill").shape  # => (7, 1)

# asof() gives the last row without NaN at or before each date.
daily.asof(pd.DatetimeIndex(["2024-01-02"]))["sales"].tolist()  # => [3.0]

# first_valid_index() and last_valid_index() skip rows with all NaN.
pd.DataFrame({"v": [None, 1.0, None]}).first_valid_index()  # => 1
pd.DataFrame({"v": [None, 1.0, None]}).last_valid_index()  # => 1

# resample() groups by time. See resampling.py.
daily.resample("2D").sum()["sales"].tolist()  # => [3.0, 9.0]

# to_period() and to_timestamp() convert the index.
daily.to_period("M").index[0], daily.to_period("D").to_timestamp().index[0]  # =>
# (Period('2024-01', 'M'), Timestamp('2024-01-01 00:00:00'))

# tz_localize() sets a timezone. tz_convert() converts the timezone.
daily.tz_localize("UTC").tz_convert("Asia/Kolkata").index[0]  # =>
# Timestamp('2024-01-01 05:30:00+0530', tz='Asia/Kolkata')

####################################################
## 6. Flags, metadata, and plotting
####################################################

# flags holds properties such as allows_duplicate_labels. pd.Flags is its class.
(
    isinstance(df.flags, pd.Flags),  # type: ignore[attr-defined]
    df.flags.allows_duplicate_labels,
)  # => (True, True)

# attrs is a dict for your own metadata. It is experimental.
annotated = df.copy()
annotated.attrs["source"] = "weather station"
annotated.head(1).attrs  # => {'source': 'weather station'}

# plot, boxplot(), and hist() draw with matplotlib. See plotting.py.
#   df.plot(x="year", y="temp", kind="scatter"); df.boxplot(column="temp"); df.hist()

####################################################
## 7. Sparse accessor
####################################################

# DataFrame.sparse works on a DataFrame with only sparse columns.
# from_spmatrix() makes one from a scipy.sparse matrix.
matrix = sparse.csr_matrix([[0, 1], [0, 0], [2, 0]])
sparse_df = pd.DataFrame.sparse.from_spmatrix(matrix, columns=["a", "b"])  # type: ignore[attr-defined]
sparse_df.dtypes.tolist()  # => [Sparse[int64, 0], Sparse[int64, 0]]

# density is the fraction of stored values. to_dense() gives normal
# columns. to_coo() gives a scipy.sparse COO matrix.
sparse_df.sparse.density  # => np.float64(0.3333333333333333)
sparse_df.sparse.to_dense().values.tolist()  # => [[0, 1], [0, 0], [2, 0]]
sparse_df.sparse.to_coo().nnz  # => 2

####################################################
## 8. Serialization and conversion
####################################################

# to_dict() gives a dict. orient can be "dict" (the default), "list",
# "series", "split", "tight", "records", or "index".
df.head(2).to_dict(orient="list")  # =>
# {'city': ['Oslo', 'Lima'], 'year': [2023, 2023], 'temp': [5.0, 19.0]}
df.head(1).to_dict(orient="records")  # => [{'city': 'Oslo', 'year': 2023, 'temp': 5.0}]

# from_dict() makes a DataFrame from a dict. orient="index" uses the keys as rows.
print(pd.DataFrame.from_dict({"r1": {"a": 1}, "r2": {"a": 2}}, orient="index"))
# prints:
#     a
# r1  1
# r2  2

# to_records() gives a NumPy record array. from_records() reverses it.
records = df.head(2).to_records(index=False)
records  # => rec.array([('Oslo', 2023,  5.), ('Lima', 2023, 19.)],
#                       dtype=[('city', 'O'), ('year', '<i8'), ('temp', '<f8')])
pd.DataFrame.from_records(records).shape  # => (2, 3)

# from_records() with a dict is deprecated in 3.1. Use pd.DataFrame(data).
# from_dict() with a list of dicts is deprecated too.

# from_arrow() makes a DataFrame from an Arrow table (any object with the
# Arrow PyCapsule interface).
(
    pd.DataFrame.from_arrow(pa.table({"x": [1, 2]})).dtypes.tolist()  # type: ignore[attr-defined]
)  # => [dtype('int64')]

# to_string() and to_markdown() give text. to_markdown() needs tabulate.
print(df.head(2).to_string(index=False))
# prints:
# city  year  temp
# Oslo  2023   5.0
# Lima  2023  19.0
print(df.head(2).to_markdown(index=False))
# prints:
# | city   |   year |   temp |
# |:-------|-------:|-------:|
# | Oslo   |   2023 |      5 |
# | Lima   |   2023 |     19 |

# style gives a Styler object. See style.py.
type(df.style).__name__  # => 'Styler'

# The writers save in other formats. See the input/output files:
#   to_csv, to_json, to_html, to_xml, to_latex, to_pickle, to_clipboard,
#   to_excel, to_parquet, to_feather, to_orc, to_hdf, to_stata, to_sql,
#   to_iceberg. to_xarray() needs xarray.

# __dataframe__() gives an object for the DataFrame interchange protocol.
# The protocol is deprecated. It warns. Use the Arrow PyCapsule interface
# (from_arrow() and pyarrow.table(df)) or narwhals.
#   df.__dataframe__()

####################################################
## 9. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/frame.html#reshaping-sorting-transposing
# - User guide (reshaping): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/reshaping.html
# - User guide (merge): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/merging.html

"""Learn pandas in Y minutes.

Module: pandas 3.1.1
Part:   hello (basic usage)

pandas gives labeled tables (DataFrame) and labeled columns (Series) for
Python. Use it to load, clean, select, group, and summarize tabular data.

Install:
    pip install pandas==3.1.1
"""

import pandas as pd

####################################################
## 1. Make a DataFrame
####################################################

# The import name is "pandas". The usual alias is "pd".
pd.__version__  # => '3.1.1'

# A DataFrame is a table. Each column is a Series with one dtype.
df = pd.DataFrame(
    {
        "city": ["Oslo", "Lima", "Oslo", "Pune"],
        "temp": [3.5, 19.0, 5.0, 31.0],
        "rain": [True, False, False, True],
    },
)
print(df)
# prints:
#    city  temp   rain
# 0  Oslo   3.5   True
# 1  Lima  19.0  False
# 2  Oslo   5.0  False
# 3  Pune  31.0   True

# Text columns use the "str" dtype by default in pandas 3.
df.shape  # => (4, 3)
df.dtypes  # => city        str
#               temp    float64
#               rain       bool
#               dtype: object

####################################################
## 2. Select rows and columns
####################################################

# df["col"] gives one column as a Series.
df["temp"]  # => 0     3.5
#                1    19.0
#                2     5.0
#                3    31.0
#                Name: temp, dtype: float64

# loc selects by label. iloc selects by position.
df.loc[0, "city"]  # => 'Oslo'
df.iloc[1, 1]  # => np.float64(19.0)

# A boolean Series selects the rows where it is True.
print(df[df["temp"] > 10])
# prints:
#    city  temp   rain
# 1  Lima  19.0  False
# 3  Pune  31.0   True

####################################################
## 3. Add a column
####################################################

# pd.col("name") refers to a column. assign() adds the result as a new column.
df = df.assign(temp_f=pd.col("temp") * 9 / 5 + 32)
df["temp_f"].tolist()  # => [38.3, 66.2, 41.0, 87.8]

####################################################
## 4. Group and summarize
####################################################

# groupby() splits the rows by a key. Then an aggregation gives one row for each key.
df.groupby("city")["temp"].mean()  # => city
#                                       Lima    19.00
#                                       Oslo     4.25
#                                       Pune    31.00
#                                       Name: temp, dtype: float64

# describe() gives summary statistics of the numeric columns.
print(df.describe().round(2))
# prints:
#         temp  temp_f
# count   4.00    4.00
# mean   14.62   58.32
# std    12.96   23.32
# min     3.50   38.30
# 25%     4.62   40.33
# 50%    12.00   53.60
# 75%    22.00   71.60
# max    31.00   87.80

####################################################
## 5. Next steps
####################################################

# - input_output_text.py: Pickle, CSV, fixed-width, clipboard, JSON, HTML, XML, LaTeX.
# - input_output_binary.py: Excel, HDF5, Parquet, Feather, ORC, and more.
# - input_output_sql.py: Read and write SQL databases.
# - general_functions_manipulations.py: melt, pivot, merge, concat, cut, get_dummies.
# - general_functions_conversions.py: to_numeric, to_datetime, date_range, col.
# - series_basics.py: Make a Series, attributes, conversion, indexing, operators.
# - series_computations.py: Statistics, cumulative values, ranks, value counts.
# - series_selection.py: Select, relabel, deduplicate, and fill missing values.
# - series_reshaping.py: Sort, reshape, compare, time series, and serialization.
# - series_dt_accessor.py: Series.dt for dates, times, durations, and periods.
# - series_str_accessor.py: Series.str for text.
# - series_other_accessors.py: Series.cat, .sparse, .list, and .struct.
# - dataframe_basics.py: Make a DataFrame, attributes, conversion, loc, iloc.
# - dataframe_computations.py: Operators, apply, agg, and statistics.
# - dataframe_selection.py: select, filter, labels, duplicates, missing data.
# - dataframe_reshaping.py: Sort, pivot, stack, join, time series, to_dict.
# - arrays_dtypes.py: pd.array, nullable, Arrow, categorical, interval, sparse.
# - arrays_datetimelike.py: Timestamp, Timedelta, Period, and their arrays.
# - arrays_utilities.py: pandas.api.types tests for dtypes and objects.
# - index_objects.py: Index, RangeIndex, CategoricalIndex, IntervalIndex.
# - index_objects_multiindex.py: MultiIndex and IndexSlice.
# - index_objects_datetimelike.py: DatetimeIndex, TimedeltaIndex, PeriodIndex.
# - date_offsets.py: Business days, month ends, and other date offsets.
# - date_offsets_holidays.py: Holidays and holiday calendars.
# - window.py: rolling, expanding, and ewm windows.
# - groupby.py: groupby, agg, transform, filter, and group statistics.
# - resampling.py: resample to new time frequencies.
# - style.py: Styler for formatted HTML, LaTeX, and Excel output.
# - plotting.py: DataFrame.plot and pandas.plotting charts.
# - options_and_settings.py: get_option, set_option, option_context.
# - extensions.py: Accessors and custom extension dtypes.
# - testing.py: assert_frame_equal, pandas.errors, show_versions.
# - missing_values.py: NaN, pd.NA, and pd.NaT.
# - pandas_typing_aliases.py: Type aliases and the pandas.api.typing classes.

####################################################
## 6. References
####################################################

# - Getting started: https://pandas.pydata.org/pandas-docs/version/3.1/getting_started/index.html
# - 10 minutes to pandas: https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/10min.html
# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/index.html

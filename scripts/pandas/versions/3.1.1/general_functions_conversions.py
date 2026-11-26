"""Learn the pandas conversion and evaluation functions in Y minutes.

Module: pandas 3.1.1
Part:   General functions (missing data, conversion, ranges, evaluation, hashing)

The top-level pandas functions find missing values, convert values to
numbers, dates, and durations, and make ranges of dates and intervals.
pd.col() and eval() compute new values from columns. The hashing and
interchange functions connect pandas to other tools.

Install:
    pip install pandas==3.1.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import numpy as np
import pandas as pd
from pandas.api.interchange import from_dataframe
from pandas.api.typing import Expression
from pandas.tseries.api import guess_datetime_format
from pandas.util import hash_array, hash_pandas_object

####################################################
## 1. Missing data: isna, isnull, notna, notnull
####################################################

# isna() finds None, NaN, NaT, and pd.NA. It works on scalars and arrays.
pd.isna(None), pd.isna(np.nan), pd.isna(pd.NaT), pd.isna(pd.NA), pd.isna(0)  # =>
# (True, True, True, True, False)
pd.isna(np.array([1.0, np.nan]))  # => array([False,  True])
pd.isna(pd.Series(["a", None]))  # => 0    False
#                                     1     True
#                                     dtype: bool

# notna() is the inverse. isnull() and notnull() are aliases.
pd.notna([1, None, 3])  # => array([ True, False,  True])
pd.isnull(np.nan), pd.notnull("x")  # => (True, True)

####################################################
## 2. Numbers: to_numeric
####################################################

# to_numeric() converts values to numbers.
pd.to_numeric(pd.Series(["1", "2.5", "-3"]))  # => 0    1.0
#                                                  1    2.5
#                                                  2   -3.0
#                                                  dtype: float64

# errors="coerce" gives NaN for values that it cannot convert.
# errors="raise" (the default) raises an error.
pd.to_numeric(pd.Series(["1", "x"]), errors="coerce").tolist()  # => [1.0, nan]
# pd.to_numeric(pd.Series(["1", "x"]))  # Raises ValueError: Unable to parse ...

# downcast selects the smallest dtype: "integer", "signed", "unsigned", or "float".
pd.to_numeric(pd.Series([1, 2]), downcast="integer").dtype  # => dtype('int8')

# dtype_backend gives nullable dtypes.
pd.to_numeric(pd.Series(["1", None]), dtype_backend="numpy_nullable")  # => 0       1
#                                                                           1    <NA>
#                                                                           dtype: Int64

####################################################
## 3. Dates and durations: to_datetime and to_timedelta
####################################################

# to_datetime() parses strings, numbers, and dicts. The default unit of the
# result is microseconds ("us") in pandas 3.
pd.to_datetime("2024-03-01 08:30")  # => Timestamp('2024-03-01 08:30:00')
pd.to_datetime(["2024-03-01", "2024-03-05"])  # =>
# DatetimeIndex(['2024-03-01', '2024-03-05'], dtype='datetime64[us]', freq=None)

# format gives the strftime format. "ISO8601" and "mixed" are also valid.
# dayfirst=True reads "01/02/2024" as 1 February.
pd.to_datetime("01/02/2024", format="%d/%m/%Y")  # => Timestamp('2024-02-01 00:00:00')
pd.to_datetime("01/02/2024", dayfirst=True)  # => Timestamp('2024-02-01 00:00:00')

# errors="coerce" gives NaT for values that it cannot parse.
pd.to_datetime(["2024-01-01", "not a date"], errors="coerce")  # =>
# DatetimeIndex(['2024-01-01', 'NaT'], dtype='datetime64[us]', freq=None)

# unit reads numbers as times since origin ("unix", 1970-01-01, by default).
pd.to_datetime([0, 86400], unit="s")  # =>
# DatetimeIndex(['1970-01-01', '1970-01-02'], dtype='datetime64[us]', freq=None)
pd.to_datetime([1, 2], unit="D", origin="2024-01-01")  # =>
# DatetimeIndex(['2024-01-02', '2024-01-03'], dtype='datetime64[us]', freq=None)

# utc=True gives timezone-aware UTC values. A DataFrame of parts also works.
pd.to_datetime("2024-01-01 12:00+02:00", utc=True)  # =>
# Timestamp('2024-01-01 10:00:00+0000', tz='UTC')
pd.to_datetime(pd.DataFrame({"year": [2024], "month": [2], "day": [29]}))  # =>
# 0   2024-02-29
# dtype: datetime64[us]

# to_timedelta() parses durations. unit sets the unit of numbers.
pd.to_timedelta("1 days 02:30:00")  # => Timedelta('1 days 02:30:00')
pd.to_timedelta([1, 90], unit="min")  # =>
# TimedeltaIndex(['0 days 00:01:00', '0 days 01:30:00'], dtype='timedelta64[us]',
#                freq=None)
pd.to_timedelta(["1h", "bad"], errors="coerce")  # =>
# TimedeltaIndex(['0 days 01:00:00', NaT], dtype='timedelta64[us]', freq=None)

# guess_datetime_format() finds the strftime format of a date string.
guess_datetime_format("2024-03-01 08:30:00")  # => '%Y-%m-%d %H:%M:%S'
guess_datetime_format("01/02/2024", dayfirst=True)  # => '%d/%m/%Y'

####################################################
## 4. Ranges: date_range, bdate_range, period_range, timedelta_range
####################################################

# date_range() makes a DatetimeIndex. Give two of start, end, and periods.
# freq sets the step: "D" (day), "h" (hour), "W" (week), "ME" (month end), ...
pd.date_range("2024-01-01", periods=3, freq="D")  # =>
# DatetimeIndex(['2024-01-01', '2024-01-02', '2024-01-03'],
#               dtype='datetime64[us]', freq='D')
pd.date_range("2024-01-01", "2024-03-31", freq="ME")  # =>
# DatetimeIndex(['2024-01-31', '2024-02-29', '2024-03-31'],
#               dtype='datetime64[us]', freq='ME')

# tz makes timezone-aware values. inclusive says which ends to keep.
# unit sets the resolution.
pd.date_range("2024-01-01", periods=2, freq="h", tz="Europe/Oslo")  # =>
# DatetimeIndex(['2024-01-01 00:00:00+01:00', '2024-01-01 01:00:00+01:00'],
#               dtype='datetime64[us, Europe/Oslo]', freq='h')
pd.date_range("2024-01-01", "2024-01-03", inclusive="left", unit="s")  # =>
# DatetimeIndex(['2024-01-01', '2024-01-02'], dtype='datetime64[s]', freq='D')

# bdate_range() uses business days. freq="C" with holidays and weekmask
# makes a custom business calendar.
pd.bdate_range("2024-01-05", periods=3)  # =>
# DatetimeIndex(['2024-01-05', '2024-01-08', '2024-01-09'],
#               dtype='datetime64[us]', freq='B')
custom = {"holidays": ["2024-01-02"], "weekmask": "Mon Tue Wed Thu"}
pd.bdate_range(  # type: ignore[call-overload]
    "2024-01-01",
    "2024-01-05",
    freq="C",
    **custom,
)  # => DatetimeIndex(['2024-01-01', '2024-01-03', '2024-01-04'],
#                     dtype='datetime64[us]', freq='C')

# period_range() makes a PeriodIndex. timedelta_range() makes a TimedeltaIndex.
pd.period_range("2024-01", periods=3, freq="M")  # =>
# PeriodIndex(['2024-01', '2024-02', '2024-03'], dtype='period[M]')
pd.timedelta_range(start="0s", periods=3, freq="90min")  # =>
# TimedeltaIndex(['0 days 00:00:00', '0 days 01:30:00', '0 days 03:00:00'],
#                dtype='timedelta64[us]', freq='90min')

# infer_freq() finds the frequency of regular dates. It returns a string
# and warns that a future version returns a DateOffset. Set the option
# "future.infer_freq_returns_offset" to True to get the DateOffset now, or
# to False to keep the string. Changed in 3.1.
regular = pd.DatetimeIndex(["2024-01-01", "2024-01-03", "2024-01-05"])
with pd.option_context("future.infer_freq_returns_offset", False):
    pd.infer_freq(regular)  # => '2D'
with pd.option_context("future.infer_freq_returns_offset", True):
    pd.infer_freq(regular)  # => <2 * Days>

####################################################
## 5. Intervals: interval_range
####################################################

# interval_range() makes an IntervalIndex. closed sets the closed side:
# "right" (the default), "left", "both", or "neither".
pd.interval_range(start=0, end=6, freq=2)  # =>
# IntervalIndex([(0, 2], (2, 4], (4, 6]], dtype='interval[int64, right]')
pd.interval_range(start=0, periods=2, freq=5, closed="left")  # =>
# IntervalIndex([[0, 5), [5, 10)], dtype='interval[int64, left]')
pd.interval_range(start=pd.Timestamp("2024-01-01"), periods=2, freq="W")  # =>
# IntervalIndex([(2024-01-07 00:00:00, 2024-01-14 00:00:00],
#                (2024-01-14 00:00:00, 2024-01-21 00:00:00]],
#               dtype='interval[datetime64[us], right]')

####################################################
## 6. Evaluation: col, Expression, eval
####################################################

df = pd.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]})

# pd.col("name") makes an Expression. It refers to a column of the DataFrame
# that uses it. assign(), loc[], select(), and filter() accept expressions.
expression = pd.col("a") * 2 + pd.col("b")
expression  # => (col('a') * 2) + col('b')
isinstance(expression, Expression)  # => True
df.assign(c=expression)["c"].tolist()  # => [12, 24, 36]
print(df.loc[pd.col("a") > 1])
# prints:
#    a   b
# 1  2  20
# 2  3  30

# Expressions support operators, comparisons, and Series methods.
df.assign(big=(pd.col("b") >= 20) & (pd.col("a") != 3))["big"].tolist()  # =>
# [False, True, False]
df.assign(text=pd.col("a").astype(str).str.zfill(3))[  # type: ignore[attr-defined]
    "text"
].tolist()  # => ['001', '002', '003']

# eval() evaluates a string expression. Pass a DataFrame or local
# variables with local_dict. engine is "numexpr" (if installed) or "python".
pd.eval("df.a + df.b")  # => 0    11
#                            1    22
#                            2    33
#                            dtype: int64
pd.eval("x * 2", local_dict={"x": np.array([1, 2])})  # => array([2, 4])
pd.eval("df.a > 1", engine="python")  # => 0    False
#                                          1     True
#                                          2     True
#                                          Name: a, dtype: bool

####################################################
## 7. Hashing
####################################################

# hash_pandas_object() gives a uint64 hash for each row. index=False
# ignores the index. The hash is the same on each run.
hash_pandas_object(df, index=False)  # => 0     912933651372556365
#                                         1    2058288944137990103
#                                         2    1448569499672317777
#                                         dtype: uint64

# hash_array() hashes a NumPy array.
hash_array(np.array([1, 2, 3]))  # =>
# array([ 6238072747940578789, 15839785061582574730,  2185194620014831856],
#       dtype=uint64)

####################################################
## 8. Import from other DataFrame libraries
####################################################

# from_dataframe() converts a DataFrame of another library (for example
# polars or pyarrow) through the DataFrame interchange protocol. The protocol
# is deprecated, so DataFrame.__dataframe__() warns. For new code, use the
# Arrow PyCapsule interface with DataFrame.from_arrow().
from_dataframe(df).equals(df)  # => True

####################################################
## 9. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/general_functions.html
# - User guide (time series): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/timeseries.html
# - User guide (missing data): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/missing_data.html

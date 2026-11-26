"""Learn pandas resampling in Y minutes.

Module: pandas 3.1.1
Part:   Resampling (Resampler)

resample() groups time series data by time bins, such as days or months.
Downsampling aggregates the rows of each bin. Upsampling makes more rows
and fills them. The object that resample() returns is a Resampler.

Install:
    pip install pandas==3.1.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import pandas as pd

hourly = pd.Series(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    index=pd.date_range("2024-01-01 00:00", periods=6, freq="h"),
)
bins = hourly.resample("2h")

####################################################
## 1. Make a Resampler
####################################################

# resample(rule) takes a frequency string or an offset. The result of an
# aggregation has one row for each bin.
bins.sum()  # => 2024-01-01 00:00:00     3.0
#                2024-01-01 02:00:00     7.0
#                2024-01-01 04:00:00    11.0
#                Freq: 2h, dtype: float64

# closed and label select the side of the bin: "left" (the default for
# most frequencies) or "right".
hourly.resample("2h", closed="right", label="right").sum().tolist()  # =>
# [1.0, 5.0, 9.0, 6.0]

# origin and offset move the bin edges. origin can be "epoch",
# "start", "start_day" (the default), "end", "end_day", or a Timestamp.
hourly.resample("4h", origin="start", offset="1h").sum()  # =>
# 2023-12-31 21:00:00     1.0
# 2024-01-01 01:00:00    14.0
# 2024-01-01 05:00:00     6.0
# Freq: 4h, dtype: float64

# on selects a datetime column of a DataFrame. level selects an index level.
frame = pd.DataFrame({"when": hourly.index, "value": hourly.to_numpy()})
frame.resample("3h", on="when")["value"].mean().tolist()  # => [2.0, 5.0]

####################################################
## 2. Look at the bins
####################################################

# groups maps each bin to its end position. indices maps it to positions.
# get_group() gives the rows of one bin. Iteration gives (bin, rows) pairs.
bins.groups  # =>
# {Timestamp('2024-01-01 00:00:00'): np.int64(2), Timestamp('2024-01-01 02:00:00'):
# np.int64(4), Timestamp('2024-01-01 04:00:00'): np.int64(6)}
bins.indices  # =>
# defaultdict(<class 'list'>, {Timestamp('2024-01-01 00:00:00'): [0, 1],
# Timestamp('2024-01-01 02:00:00'): [2, 3], Timestamp('2024-01-01 04:00:00'): [4, 5]})
bins.get_group(pd.Timestamp("2024-01-01 02:00")).tolist()  # => [3.0, 4.0]
[
    (start.hour, rows.tolist())  # type: ignore[attr-defined]
    for start, rows in bins
]  # => [(0, [1.0, 2.0]), (2, [3.0, 4.0]), (4, [5.0, 6.0])]

####################################################
## 3. Downsample: statistics of each bin
####################################################

# sum, mean, median, min, max, prod, std, var, sem, and quantile.
bins.mean().tolist(), bins.median().tolist()  # => ([1.5, 3.5, 5.5], [1.5, 3.5, 5.5])
bins.min().tolist(), bins.max().tolist(), bins.prod().tolist()  # =>
# ([1.0, 3.0, 5.0], [2.0, 4.0, 6.0], [2.0, 12.0, 30.0])
bins.std().round(3).tolist(), bins.var().tolist(), bins.sem().round(3).tolist()  # =>
# ([0.707, 0.707, 0.707], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
bins.quantile(0.5).tolist()  # => [1.5, 3.5, 5.5]

# count() counts the values. size() counts the rows. nunique() counts the
# unique values. first() and last() give the first and the last value.
bins.count().tolist(), bins.size().tolist(), bins.nunique().tolist()  # =>
# ([2, 2, 2], [2, 2, 2], [2, 2, 2])
bins.first().tolist(), bins.last().tolist()  # => ([1.0, 3.0, 5.0], [2.0, 4.0, 6.0])

# ohlc() gives the open, high, low, and close values of each bin.
print(bins.ohlc())
# prints:
#                      open  high  low  close
# 2024-01-01 00:00:00   1.0   2.0  1.0    2.0
# 2024-01-01 02:00:00   3.0   4.0  3.0    4.0
# 2024-01-01 04:00:00   5.0   6.0  5.0    6.0

####################################################
## 4. Function application
####################################################

# aggregate() (agg) takes names, functions, a list, or a dict.
print(bins.aggregate(["min", "max"]))
# prints:
#                      min  max
# 2024-01-01 00:00:00  1.0  2.0
# 2024-01-01 02:00:00  3.0  4.0
# 2024-01-01 04:00:00  5.0  6.0
frame.resample("3h", on="when").agg({"value": "sum"})["value"].tolist()  # =>
# [6.0, 15.0]

# apply() calls a function on each bin.
bins.apply(lambda values: values.max() - values.min()).tolist()  # => [1.0, 1.0, 1.0]

# transform() gives a result with the same index as the input.
(
    bins.transform("sum").tolist()  # type: ignore[arg-type]
)  # => [3.0, 3.0, 7.0, 7.0, 11.0, 11.0]

# pipe() calls a function with the Resampler.
bins.pipe(lambda resampler: resampler.max() - resampler.min()).tolist()  # =>
# [1.0, 1.0, 1.0]

####################################################
## 5. Upsample: fill the new rows
####################################################

two_hourly = pd.Series(
    [1.0, 3.0],
    index=pd.date_range("2024-01-01", periods=2, freq="2h"),
)
finer = two_hourly.resample("30min")

# asfreq() gives NaN for the new rows. fill_value fills them.
finer.asfreq().tolist()  # => [1.0, nan, nan, nan, 3.0]
finer.asfreq(fill_value=0).tolist()  # => [1.0, 0.0, 0.0, 0.0, 3.0]

# ffill() copies the last value forward. bfill() copies the next value
# backward. nearest() uses the nearest value. limit sets the maximum fill.
finer.ffill().tolist(), finer.bfill().tolist()  # =>
# ([1.0, 1.0, 1.0, 1.0, 3.0], [1.0, 3.0, 3.0, 3.0, 3.0])
finer.nearest().tolist(), finer.ffill(limit=1).tolist()  # =>
# ([1.0, 1.0, 3.0, 3.0, 3.0], [1.0, 1.0, nan, nan, 3.0])

# interpolate() computes values between the known values.
finer.interpolate().tolist()  # => [1.0, 1.5, 2.0, 2.5, 3.0]

####################################################
## 6. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/resampling.html
# - User guide (resampling): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/timeseries.html#resampling

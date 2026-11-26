"""Learn the pandas window functions in Y minutes.

Module: pandas 3.1.1
Part:   Window (Rolling, Window, Expanding, ExponentialMovingWindow, indexers)

A window function computes a statistic over a moving group of rows.
rolling() uses a fixed number of rows or a time span, expanding() uses all
the rows up to each row, and ewm() gives more weight to recent rows. Use
them for moving averages and other smoothing.

Install:
    pip install pandas==3.1.1
    pip install scipy==1.18.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import numpy as np
import numpy.typing as npt
import pandas as pd
from pandas.api.indexers import (
    BaseIndexer,
    FixedForwardWindowIndexer,
    VariableOffsetWindowIndexer,
)

s = pd.Series([1.0, 3.0, 2.0, 5.0, 4.0])

####################################################
## 1. Rolling windows
####################################################

# rolling(window) uses the last window rows. The first rows give NaN until
# min_periods rows are in the window (default: window).
s.rolling(3).sum().tolist()  # => [nan, nan, 6.0, 10.0, 11.0]
s.rolling(3, min_periods=1).mean().tolist()  # =>
# [1.0, 2.0, 2.0, 3.3333333333333335, 3.6666666666666665]

# center=True puts the label in the middle of the window.
s.rolling(3, center=True).max().tolist()  # => [nan, 3.0, 5.0, 5.0, nan]

# closed selects the closed ends: "right" (the default), "left", "both", or "neither".
s.rolling(2, closed="both").sum().tolist()  # => [nan, 4.0, 6.0, 10.0, 11.0]

# step evaluates only every step rows.
s.rolling(2, step=2).mean().tolist()  # => [nan, 2.5, 4.5]

# A time window (such as "2D") uses the index dates.
daily = pd.Series(
    [1.0, 2.0, 4.0],
    index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-05"]),
)
daily.rolling("2D").sum().tolist()  # => [1.0, 3.0, 4.0]

####################################################
## 2. Rolling statistics
####################################################

roll = s.rolling(3)

# count, sum, mean, median, min, and max.
roll.count().tolist(), roll.median().tolist()  # =>
# ([nan, nan, 3.0, 3.0, 3.0], [nan, nan, 2.0, 3.0, 4.0])
roll.min().tolist(), roll.max().tolist()  # =>
# ([nan, nan, 1.0, 2.0, 2.0], [nan, nan, 3.0, 5.0, 5.0])

# var, std, and sem use ddof=1. skew needs 3 rows and kurt needs 4.
roll.var().tolist(), roll.std().round(3).tolist()  # =>
# ([nan, nan, 1.0, 2.333333333333333, 2.333333333333333], [nan, nan, 1.0, 1.528, 1.528])
roll.sem().round(3).tolist(), roll.skew().round(3).tolist()  # =>
# ([nan, nan, 0.577, 0.882, 0.882], [nan, nan, 0.0, 0.935, -0.935])
s.rolling(4).kurt().round(3).tolist()  # => [nan, nan, nan, 0.343, -1.2]

# first() and last() give the first and the last value in each window.
roll.first().tolist(), roll.last().tolist()  # =>
# ([nan, nan, 1.0, 3.0, 2.0], [nan, nan, 2.0, 5.0, 4.0])

# quantile() gives a quantile. rank() gives the rank of the last value.
# nunique() counts the unique values.
roll.quantile(0.5).tolist(), roll.rank().tolist(), roll.nunique().tolist()  # =>
# ([nan, nan, 2.0, 3.0, 4.0], [nan, nan, 2.0, 3.0, 2.0], [nan, nan, 3.0, 3.0, 3.0])

# corr() and cov() compare with another Series in the same windows.
other = pd.Series([2.0, 6.0, 4.0, 9.0, 8.0])
roll.corr(other).round(3).tolist()  # => [nan, nan, 1.0, 0.997, 0.99]
roll.cov(other).round(3).tolist()  # => [nan, nan, 2.0, 3.833, 4.0]

# apply() calls a function on each window. raw=True passes NumPy arrays (faster).
roll.apply(lambda values: values[-1] - values[0], raw=True).tolist()  # =>
# [nan, nan, 1.0, 2.0, 2.0]

# aggregate() (agg) gives many statistics. pipe() calls a function with the window.
print(roll.aggregate(["min", "max"]))
# prints:
#    min  max
# 0  NaN  NaN
# 1  NaN  NaN
# 2  1.0  3.0
# 3  2.0  5.0
# 4  2.0  5.0
roll.pipe(lambda window: window.mean() * 10).tolist()  # =>
# [nan, nan, 20.0, 33.333333333333336, 36.666666666666664]

####################################################
## 3. Weighted windows
####################################################

# win_type gives weights to the rows in the window. It needs SciPy.
# A Window object has mean(), sum(), var(), and std().
weighted = s.rolling(3, win_type="triang")
type(weighted).__name__  # => 'Window'
weighted.mean().round(3).tolist()  # => [nan, nan, 2.25, 3.0, 4.0]
weighted.sum().tolist()  # => [nan, nan, 4.5, 6.0, 8.0]

# Some window types need parameters, for example std for "gaussian".
s.rolling(3, win_type="gaussian").var(std=1.0).round(3).tolist()  # =>
# [nan, nan, 1.041, 1.943, 1.943]
s.rolling(3, win_type="gaussian").std(std=1.0).round(3).tolist()  # =>
# [nan, nan, 1.021, 1.394, 1.394]

####################################################
## 4. Expanding windows
####################################################

# expanding() uses all the rows up to each row. min_periods sets the
# number of rows that the first result needs.
grow = s.expanding(min_periods=2)
grow.sum().tolist(), grow.mean().tolist()  # =>
# ([nan, 4.0, 6.0, 11.0, 15.0], [nan, 2.0, 2.0, 2.75, 3.0])

# Expanding has the same methods as Rolling.
grow.count().tolist(), grow.median().tolist()  # =>
# ([nan, 2.0, 3.0, 4.0, 5.0], [nan, 2.0, 2.0, 2.5, 3.0])
grow.min().tolist(), grow.max().tolist()  # =>
# ([nan, 1.0, 1.0, 1.0, 1.0], [nan, 3.0, 3.0, 5.0, 5.0])
grow.var().tolist()  # => [nan, 2.0, 1.0, 2.9166666666666665, 2.5]
grow.std().round(3).tolist(), grow.sem().round(3).tolist()  # =>
# ([nan, 1.414, 1.0, 1.708, 1.581], [nan, 1.0, 0.577, 0.854, 0.707])
s.expanding(3).skew().round(3).tolist(), s.expanding(4).kurt().round(3).tolist()  # =>
# ([nan, nan, 0.0, 0.753, 0.0], [nan, nan, nan, 0.343, -1.2])
grow.first().tolist(), grow.last().tolist(), grow.quantile(0.5).tolist()  # =>
# ([nan, 1.0, 1.0, 1.0, 1.0], [nan, 3.0, 2.0, 5.0, 4.0], [nan, 2.0, 2.0, 2.5, 3.0])
grow.rank().tolist(), grow.nunique().tolist()  # =>
# ([nan, 2.0, 2.0, 4.0, 4.0], [nan, 2.0, 3.0, 4.0, 5.0])
grow.corr(other).round(3).tolist(), grow.cov(other).round(3).tolist()  # =>
# ([nan, 1.0, 1.0, 0.997, 0.994], [nan, 4.0, 2.0, 5.083, 4.5])
grow.apply(np.ptp, raw=True).tolist(), grow.agg("max").tolist()  # =>
# ([nan, 2.0, 2.0, 4.0, 4.0], [nan, 3.0, 3.0, 5.0, 5.0])
grow.pipe(lambda window: window.sum() - 1).tolist()  # => [nan, 3.0, 5.0, 10.0, 14.0]

####################################################
## 5. Exponentially weighted windows
####################################################

# ewm() gives weights that decay. Give one of com, span, halflife, or alpha.
# adjust=True (the default) divides by the sum of the weights.
ewm = s.ewm(span=3)
ewm.mean().round(3).tolist()  # => [1.0, 2.333, 2.143, 3.667, 3.839]
s.ewm(alpha=0.5, adjust=False).mean().tolist()  # => [1.0, 2.0, 2.0, 3.5, 3.75]

# halflife with times uses the time between the rows.
times = pd.to_datetime(
    ["2024-01-01", "2024-01-02", "2024-01-04", "2024-01-05", "2024-01-08"],
)
s.ewm(halflife="1 day", times=times).mean().round(  # type: ignore[arg-type]
    3,
).tolist()  # => [1.0, 2.333, 2.091, 3.815, 3.968]

# sum(), std(), var(), corr(), and cov() also use the weights.
ewm.sum().round(3).tolist(), ewm.std().round(3).tolist()  # =>
# ([1.0, 3.5, 3.75, 6.875, 7.438], [nan, 1.414, 0.845, 1.89, 1.308])
ewm.var().round(3).tolist()  # => [nan, 2.0, 0.714, 3.571, 1.71]
ewm.corr(other).round(3).tolist(), ewm.cov(other).round(3).tolist()  # =>
# ([nan, 1.0, 1.0, 0.998, 0.984], [nan, 4.0, 1.429, 6.0, 2.955])

####################################################
## 6. Window indexers
####################################################

# FixedForwardWindowIndexer looks forward: each window starts at the row.
forward = FixedForwardWindowIndexer(window_size=2)
s.rolling(forward, min_periods=1).sum().tolist()  # => [4.0, 5.0, 7.0, 9.0, 4.0]

# VariableOffsetWindowIndexer uses an offset, such as business days.
business = VariableOffsetWindowIndexer(index=daily.index, offset=pd.offsets.BDay(1))  # type: ignore[arg-type]
daily.rolling(business).sum().tolist()  # => [1.0, 2.0, 4.0]


# A subclass of BaseIndexer defines your own windows. get_window_bounds()
# returns the start and the end position of each window.
class EvenRowsIndexer(BaseIndexer):
    # pandas checks that the method has all these parameters, also the
    # parameters that this indexer does not use.
    def get_window_bounds(
        self,
        num_values: int = 0,
        min_periods: int | None = None,  # noqa: ARG002
        center: bool | None = None,  # noqa: ARG002
        closed: str | None = None,  # noqa: ARG002
        step: int | None = None,  # noqa: ARG002
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        ends = np.arange(1, num_values + 1, dtype=np.int64)
        starts = ends - 1 - (ends - 1) % 2
        return starts, ends


# Each window of EvenRowsIndexer starts at an even row.
s.rolling(EvenRowsIndexer(), min_periods=1).sum().tolist()  # =>
# [1.0, 4.0, 2.0, 7.0, 4.0]

####################################################
## 7. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/window.html
# - User guide (windowing): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/window.html

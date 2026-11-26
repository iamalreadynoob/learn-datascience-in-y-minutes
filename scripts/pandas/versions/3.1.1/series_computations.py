"""Learn pandas Series computations in Y minutes.

Module: pandas 3.1.1
Part:   Series (computations / descriptive stats)

The Series methods compute statistics (sum, mean, std, quantile), cumulative
values, ranks, and counts of values. Most methods skip missing values
(skipna=True). Use them to summarize one column.

Install:
    pip install pandas==3.1.1
    pip install scipy==1.18.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import pandas as pd

s = pd.Series([4.0, 1.0, None, 3.0, 1.0], index=list("abcde"))

####################################################
## 1. Sums, means, and spread
####################################################

# sum(), mean(), median(), min(), and max() skip missing values.
s.sum(), s.mean(), s.median(), s.min(), s.max()  # =>
# (np.float64(9.0), np.float64(2.25), np.float64(2.0), np.float64(1.0), np.float64(4.0))

# skipna=False gives NaN if a value is missing. min_count sets the number
# of values that sum() and prod() need.
s.sum(skipna=False)  # => np.float64(nan)
pd.Series([None], dtype=float).sum(min_count=1)  # => np.float64(nan)

# prod() (product) multiplies the values.
s.prod()  # => np.float64(12.0)

# std(), var(), and sem() use ddof=1 (the sample formula) by default.
(
    round(s.std(), 3),
    round(s.var(), 3),
    round(s.sem(), 3),  # type: ignore[arg-type]
)  # => (np.float64(1.5), np.float64(2.25), np.float64(0.75))
round(s.std(ddof=0), 3)  # => np.float64(1.299)

# skew() and kurt() (kurtosis) describe the shape of the distribution.
(
    round(s.skew(), 3),  # type: ignore[arg-type]
    round(s.kurt(), 3),  # type: ignore[arg-type]
    round(s.kurtosis(), 3),  # type: ignore[arg-type]
)  # => (np.float64(0.37), np.float64(-3.901), np.float64(-3.901))

# count() counts the values that are not missing.
s.count()  # => np.int64(4)

# abs() gives absolute values. clip() limits the values to a range.
pd.Series([-2, 0, 3]).abs().tolist()  # => [2, 0, 3]
s.clip(lower=2, upper=3.5).tolist()  # => [3.5, 2.0, nan, 3.0, 2.0]

####################################################
## 2. Quantiles, describe, and mode
####################################################

# quantile() gives the value below which a fraction q of the data falls.
# interpolation selects the method: "linear" (the default), "lower", ...
s.quantile(0.5)  # => np.float64(2.0)
s.quantile([0.25, 0.75], interpolation="lower").tolist()  # => [1.0, 3.0]

# describe() summarizes the values. percentiles changes the percentiles.
s.describe(percentiles=[0.5])  # => count    4.00
#                                   mean     2.25
#                                   std      1.50
#                                   min      1.00
#                                   50%      2.00
#                                   max      4.00
#                                   dtype: float64

# describe() of text gives count, unique, top, and freq.
pd.Series(["x", "y", "x"]).describe()  # => count     3
#                                           unique    2
#                                           top       x
#                                           freq      2
#                                           dtype: object

# mode() gives the most common values (all of them if they tie).
s.mode().tolist()  # => [1.0]

####################################################
## 3. Logic and ranges
####################################################

# all() and any() test boolean values.
(s > 0).all(), (s > 3).any()  # => (np.False_, np.True_)

# between() tests left <= value <= right. inclusive can be "both" (the
# default), "neither", "left", or "right".
s.between(1, 3).tolist()  # => [False, True, False, True, True]
s.between(1, 3, inclusive="neither").tolist()  # => [False, False, False, False, False]

####################################################
## 4. Cumulative values and differences
####################################################

# cumsum(), cumprod(), cummax(), and cummin() keep missing values as NaN.
s.cumsum().tolist()  # => [4.0, 5.0, nan, 8.0, 9.0]
s.cumprod().tolist(), s.cummax().tolist(), s.cummin().tolist()  # =>
# ([4.0, 4.0, nan, 12.0, 12.0], [4.0, 4.0, nan, 4.0, 4.0], [4.0, 1.0, nan, 1.0, 1.0])

# diff() gives the difference to an earlier value. periods sets the distance.
s.diff().tolist()  # => [nan, -3.0, nan, nan, -2.0]
s.diff(periods=2).tolist()  # => [nan, nan, nan, 2.0, nan]

# pct_change() gives the change as a fraction. It does not fill the gaps.
pd.Series([100, 110, 99]).pct_change().round(3).tolist()  # => [nan, 0.1, -0.1]

####################################################
## 5. Correlation
####################################################

x = pd.Series([1.0, 2.0, 3.0, 4.0])
y = pd.Series([2.0, 4.1, 5.9, 8.2])

# corr() gives the correlation with another Series. method can be
# "pearson" (the default), "kendall", or "spearman".
round(x.corr(y), 4), x.corr(y, method="spearman")  # =>
# (np.float64(0.999), np.float64(1.0))

# cov() gives the covariance.
round(x.cov(y), 4)  # => np.float64(3.4)

# autocorr() gives the correlation with the Series moved by lag.
pd.Series([1, 2, 1, 2, 1]).autocorr(lag=2)  # => np.float64(1.0)

####################################################
## 6. Order statistics and ranks
####################################################

# nlargest() and nsmallest() give the n largest or smallest values.
# keep="first" (the default), "last", or "all" handles ties.
s.nlargest(2)  # => a    4.0
#                   d    3.0
#                   dtype: float64
s.nsmallest(2, keep="all").index.tolist()  # => ['b', 'e']

# rank() gives the rank of each value. method handles ties: "average"
# (the default), "min", "max", "first", or "dense". pct=True gives fractions.
s.rank().tolist()  # => [4.0, 1.5, nan, 3.0, 1.5]
s.rank(method="dense", ascending=False).tolist()  # => [1.0, 3.0, nan, 2.0, 3.0]
s.rank(pct=True, na_option="bottom").tolist()  # => [0.8, 0.3, 1.0, 0.6, 0.3]

####################################################
## 7. Unique values and counts
####################################################

# unique() gives the unique values. nunique() counts them. dropna=False
# also counts NaN.
s.unique()  # => array([ 4.,  1., nan,  3.])
s.nunique(), s.nunique(dropna=False)  # => (3, 4)

# is_unique, is_monotonic_increasing, and is_monotonic_decreasing test the values.
s.is_unique, pd.Series([1, 2, 2]).is_monotonic_increasing  # => (False, True)
pd.Series([3, 2, 1]).is_monotonic_decreasing  # => True

# value_counts() counts each value, the largest count first.
# normalize=True gives fractions. dropna=False also counts NaN.
s.value_counts()  # => 1.0    2
#                      4.0    1
#                      3.0    1
#                      Name: count, dtype: int64
s.value_counts(normalize=True, dropna=False).round(2).tolist()  # =>
# [0.4, 0.2, 0.2, 0.2]

# bins puts numbers into bins first (only for numbers).
s.value_counts(bins=2, sort=False)  # => (0.996, 2.5]    2
#                                        (2.5, 4.0]      2
#                                        Name: count, dtype: int64

# factorize() gives integer codes and the unique values.
codes, uniques = s.factorize()
codes, uniques  # =>
# (array([ 0,  1, -1,  2,  1]), Index([4.0, 1.0, 3.0], dtype='float64'))

####################################################
## 8. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/series.html#computations-descriptive-stats
# - User guide (basics): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/basics.html#descriptive-statistics

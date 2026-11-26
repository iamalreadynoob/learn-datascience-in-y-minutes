"""Learn the pandas missing values NA and NaT in Y minutes.

Module: pandas 3.1.1
Part:   Missing values (pandas.NA, pandas.NaT)

pandas marks missing data with three values. NaN is the missing value of
float columns (and of the default "str" dtype). pd.NA is the missing value
of the nullable dtypes, such as Int64 and boolean. pd.NaT is the missing
value of datetime and timedelta data.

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
## 1. The three missing values
####################################################

# Each dtype family uses its own missing value. isna() finds all of them.
pd.Series([1.0, None]).tolist(), pd.Series([1, None], dtype="Int64").tolist()  # =>
# ([1.0, nan], [1, <NA>])
pd.Series(
    pd.to_datetime(["2024-01-01", None]),  # type: ignore[arg-type]
).tolist()  # => [Timestamp('2024-01-01 00:00:00'), NaT]
pd.isna(np.nan), pd.isna(pd.NA), pd.isna(pd.NaT)  # => (True, True, True)

# pd.NA and pd.NaT are singletons. Their types are NAType and NaTType.
pd.NA is pd.NA, type(pd.NA).__name__, type(pd.NaT).__name__  # =>
# (True, 'NAType', 'NaTType')

# The default "str" dtype uses NaN. StringDtype ("string") uses pd.NA.
pd.Series(["a", None]).tolist(), pd.Series(["a", None], dtype="string").tolist()  # =>
# (['a', nan], ['a', <NA>])

####################################################
## 2. pd.NA
####################################################

# Arithmetic and comparisons with pd.NA give pd.NA.
(
    pd.NA + 1,
    pd.NA * 0,
    pd.NA == 1,
    pd.NA == pd.NA,  # type: ignore[operator]
)  # => (<NA>, <NA>, <NA>, <NA>)

# Some results do not depend on the missing value: NA ** 0 is 1.
pd.NA**0, 1**pd.NA  # => (1, 1)

# Logic uses three values (Kleene logic): True | NA is True, False & NA is False.
pd.NA | True, pd.NA | False, pd.NA & False, pd.NA & True  # => (True, <NA>, False, <NA>)

# bool(pd.NA) raises TypeError. Use pd.isna() in if statements.
# if pd.NA: ...  # Raises TypeError: boolean value of NA is ambiguous

# Nullable reductions skip pd.NA. A comparison gives a boolean array with pd.NA.
nullable = pd.Series([1, None, 3], dtype="Int64")
nullable.sum(), nullable.mean(), (nullable > 1).tolist()  # =>
# (np.int64(4), np.float64(2.0), [False, <NA>, True])

# The future.distinguish_nan_and_na option keeps NaN and pd.NA as different
# values in the nullable float dtypes. The default (False) converts NaN to pd.NA.
pd.Series([1.0, np.nan], dtype="Float64").isna().tolist()  # => [False, True]

####################################################
## 3. pd.NaT
####################################################

# Arithmetic with NaT gives NaT. NaT is not equal to itself (as NaN).
pd.NaT + pd.Timedelta("1D"), pd.NaT == pd.NaT, np.nan == np.nan  # =>
# (NaT, False, False)

# NaT has many Timestamp attributes and methods. They give NaN or NaT.
(
    pd.NaT.year,
    pd.NaT.round("h"),
    pd.NaT.isoformat(),  # type: ignore[attr-defined]
)  # => (nan, NaT, 'NaT')

# A datetime Series with NaT: the dt accessor gives NaN for the parts.
dates = pd.Series(pd.to_datetime(["2024-03-01", None]))  # type: ignore[arg-type]
dates.dt.month.tolist(), dates.isna().tolist()  # => ([3.0, nan], [False, True])

####################################################
## 4. Work with missing values
####################################################

# fillna(), dropna(), and the other methods work with each missing value.
# See series_selection.py and dataframe_selection.py.
nullable.fillna(0).tolist(), dates.fillna(pd.Timestamp("2000-01-01")).tolist()  # =>
# ([1, 0, 3], [Timestamp('2024-03-01 00:00:00'), Timestamp('2000-01-01 00:00:00')])

# convert_dtypes() gives nullable dtypes, so the missing values become pd.NA.
with_missing = pd.DataFrame({"n": [1.0, None], "s": ["a", None]})
with_missing.convert_dtypes().dtypes.tolist()  # =>
# [Int64Dtype(), <StringDtype(na_value=<NA>)>]

####################################################
## 5. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/missing_value.html
# - User guide (missing data): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/missing_data.html

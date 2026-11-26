"""Learn pandas testing, errors, and warnings in Y minutes.

Module: pandas 3.1.1
Part:   Testing (pandas.testing, pandas.errors, show_versions, test)

pandas.testing has assert functions that compare DataFrames, Series, Index
objects, and extension arrays in unit tests. pandas.errors has the exceptions
and the warnings of pandas. show_versions() prints the versions for a bug
report.

Install:
    pip install pandas==3.1.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import contextlib
import io
import warnings

import numpy as np
import pandas as pd
from pandas import errors
from pandas import testing as tm

####################################################
## 1. assert_frame_equal and assert_series_equal
####################################################

expected = pd.DataFrame({"x": [1, 2], "y": [0.5, 1.5]})

# assert_frame_equal() does nothing if the DataFrames are equal. Else it
# raises AssertionError with the differences.
tm.assert_frame_equal(expected, expected.copy())
try:
    tm.assert_frame_equal(expected, expected.assign(x=[1, 3]))
except AssertionError as error:
    str(error).splitlines()[0]  # =>
    # 'DataFrame.iloc[:, 0] (column name="x") are different'

# check_dtype=False ignores the dtypes. check_like=True ignores the order
# of the rows and the columns.
tm.assert_frame_equal(expected, expected.astype("float64"), check_dtype=False)
tm.assert_frame_equal(expected, expected[["y", "x"]], check_like=True)

# rtol and atol set the tolerance for floats. check_exact=True needs the
# same values.
tm.assert_series_equal(pd.Series([1.0]), pd.Series([1.0001]), rtol=1e-3)
# tm.assert_series_equal(pd.Series([1.0]), pd.Series([1.0001]), check_exact=True)
#   # Raises AssertionError: Series values are different (100.0 %)

# check_names=False ignores the Series names. check_index=False ignores the index.
tm.assert_series_equal(
    pd.Series([1], name="a"),
    pd.Series([1], name="b"),
    check_names=False,
)
tm.assert_series_equal(pd.Series([1], index=[5]), pd.Series([1]), check_index=False)

####################################################
## 2. assert_index_equal and assert_extension_array_equal
####################################################

# assert_index_equal() compares two Index objects. exact="equiv" treats
# RangeIndex and Index of int64 as equal. The default "equiv" is deprecated
# in 3.1 (it will become True), so give exact.
tm.assert_index_equal(pd.RangeIndex(3), pd.Index([0, 1, 2]), exact="equiv")

# The default check_freq of assert_index_equal() will become True. In 3.1
# it warns if the freq is different. Give check_freq to silence the warning.
tm.assert_index_equal(  # type: ignore[call-arg]
    pd.date_range("2024-01-01", periods=2),
    pd.DatetimeIndex(["2024-01-01", "2024-01-02"]),
    check_freq=False,
)

# assert_extension_array_equal() compares two extension arrays.
tm.assert_extension_array_equal(pd.array([1, None]), pd.array([1, None]))

####################################################
## 3. Errors when you read data
####################################################

# ParserError: read_csv() cannot parse the text. EmptyDataError: the file
# has no data. DtypeWarning: a column has mixed types in different chunks.
try:
    pd.read_csv(io.StringIO('a,b\n1,"x'))
except errors.ParserError as error:
    type(error).__name__, str(error)[:22]  # =>
    # ('ParserError', 'Error tokenizing data.')
try:
    pd.read_csv(io.StringIO(""))
except errors.EmptyDataError as error:
    str(error)  # => 'No columns to parse from file'

# ParserWarning: the parser falls back to another engine.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    pd.read_csv(io.StringIO("a;b\n1;2"), sep=";;?", engine=None)
[warning.category.__name__ for warning in caught]  # => ['ParserWarning']

####################################################
## 4. Errors when you compute
####################################################

frame = pd.DataFrame({"x": [1, 2]})

# MergeError: merge() arguments are not valid.
try:
    pd.merge(frame, frame, on="x", how="cross")
except errors.MergeError as error:
    str(error)[:28]  # => 'Can not pass on, right_on, l'

# OutOfBoundsDatetime and OutOfBoundsTimedelta: a value does not fit the unit.
try:
    pd.Timestamp("3000-01-01").as_unit("ns")
except errors.OutOfBoundsDatetime as error:
    str(error)  # => "Cannot cast 3000-01-01 00:00:00 to unit='ns' without overflow."
try:
    pd.Timedelta(days=10**6).as_unit("ns")
except errors.OutOfBoundsTimedelta as error:
    type(error).__name__  # => 'OutOfBoundsTimedelta'

# IntCastingNaNError: NaN cannot become an integer.
try:
    pd.Series([1.0, np.nan]).astype("int64")
except errors.IntCastingNaNError as error:
    str(error)[:44]  # => 'Cannot convert non-finite values (NA or inf)'

# UndefinedVariableError: query() or eval() uses an unknown name.
try:
    frame.query("missing > 1")
except errors.UndefinedVariableError as error:
    str(error)  # => "name 'missing' is not defined"

# SpecificationError: agg() gets a nested dict of functions.
try:
    frame.groupby("x").agg({"x": {"total": "sum"}})  # type: ignore[dict-item]
except errors.SpecificationError as error:
    str(error)  # => 'nested renamer is not supported'

# NullFrequencyError: shift() needs a frequency. IncompatibleFrequency:
# two periods have different frequencies.
try:
    pd.DatetimeIndex(["2024-01-01", "2024-01-05"]).shift(1)
except errors.NullFrequencyError as error:
    str(error)  # => 'Cannot shift with no freq'
try:
    pd.Period("2024", "Y") - pd.Period("2024-01", "M")
except errors.IncompatibleFrequency as error:
    type(error).__name__  # => 'IncompatibleFrequency'

# DataError: an aggregation gets no numeric data.
try:
    pd.Series(["a"], dtype=object).rolling(1).sum()
except errors.DataError as error:
    str(error)  # => 'No numeric types to aggregate'

####################################################
## 5. Errors when you select data
####################################################

# IndexingError: a boolean indexer does not align.
try:
    pd.Series([1, 2])[pd.Series([True], index=[5])]
except errors.IndexingError as error:
    str(error)[:38]  # => 'Unalignable boolean Series provided as'

# UnsortedIndexError: a slice of a MultiIndex needs a sorted index.
unsorted = pd.DataFrame(
    {"v": [1, 2]},
    index=pd.MultiIndex.from_tuples([("b", 1), ("a", 2)]),
)
try:
    unsorted.loc[("a", 1) : ("b", 2)]
except errors.UnsortedIndexError as error:
    type(error).__name__  # => 'UnsortedIndexError'

# DuplicateLabelError: allows_duplicate_labels=False and the labels repeat.
try:
    pd.Series([1, 2], index=["a", "a"]).set_flags(allows_duplicate_labels=False)
except errors.DuplicateLabelError as error:
    str(error).splitlines()[0]  # => 'Index has duplicates.'

# OptionError: the option name is not known.
try:
    pd.get_option("no.such.option")
except errors.OptionError as error:
    str(error)  # => "No such keys(s): 'no.such.option'"

# ChainedAssignmentError: a chained assignment such as df["x"][0] = 5 does
# nothing with Copy-on-Write. pandas warns with this class.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    frame["x"][0] = 5
[warning.category.__name__ for warning in caught], frame.loc[0, "x"]  # =>
# (['ChainedAssignmentError'], np.int64(1))

####################################################
## 6. Warnings and the other exceptions
####################################################

# The deprecation warnings: Pandas4Warning (removed in pandas 4.0),
# Pandas5Warning, PandasDeprecationWarning, PandasFutureWarning,
# PandasPendingDeprecationWarning, and their base PandasChangeWarning.
(
    issubclass(errors.Pandas4Warning, errors.PandasChangeWarning)  # type: ignore[attr-defined]
)  # => True
(
    issubclass(errors.PandasFutureWarning, FutureWarning)  # type: ignore[attr-defined]
)  # => True
(
    issubclass(errors.Pandas5Warning, DeprecationWarning)  # type: ignore[attr-defined]
)  # => False
(
    errors.PandasDeprecationWarning.__mro__[1].__name__  # type: ignore[attr-defined]
)  # => 'PandasChangeWarning'
(
    errors.PandasPendingDeprecationWarning.__mro__[1].__name__  # type: ignore[attr-defined]
)  # => 'PandasChangeWarning'

# These are all the warning classes of pandas.errors. Filter them with the
# warnings module, for example warnings.simplefilter("ignore", category=...).
error_classes = [getattr(errors, name) for name in errors.__all__]  # type: ignore[attr-defined]
sorted(cls.__name__ for cls in error_classes if issubclass(cls, Warning))  # =>
# ['AttributeConflictWarning', 'CSSWarning', 'CategoricalConversionWarning',
# 'ChainedAssignmentError', 'DtypeWarning', 'IncompatibilityWarning',
# 'InvalidColumnName', 'Pandas4Warning', 'Pandas5Warning', 'PandasChangeWarning',
# 'PandasDeprecationWarning', 'PandasFutureWarning', 'PandasPendingDeprecationWarning',
# 'ParserWarning', 'PerformanceWarning', 'PossiblePrecisionLoss',
# 'ValueLabelTypeMismatch']

# These are all the exception classes. Catch them with try and except.
sorted(cls.__name__ for cls in error_classes if not issubclass(cls, Warning))  # =>
# ['AbstractMethodError', 'ClosedFileError', 'DataError', 'DatabaseError',
# 'DuplicateLabelError', 'EmptyDataError', 'IncompatibleFrequency', 'IndexingError',
# 'IntCastingNaNError', 'InvalidComparison', 'InvalidIndexError', 'InvalidVersion',
# 'LossySetitemError', 'MergeError', 'NoBufferPresent', 'NullFrequencyError',
# 'NumExprClobberingError', 'NumbaUtilError', 'OptionError', 'OutOfBoundsDatetime',
# 'OutOfBoundsTimedelta', 'ParserError', 'PossibleDataLossError', 'PyperclipException',
# 'PyperclipWindowsException', 'SpecificationError', 'UndefinedVariableError',
# 'UnsortedIndexError', 'UnsupportedFunctionCall']

# Many classes also subclass a built-in exception.
issubclass(errors.AbstractMethodError, NotImplementedError)  # => True
issubclass(errors.UnsupportedFunctionCall, ValueError)  # => True

####################################################
## 7. Bug reports and the test suite
####################################################

# show_versions() prints the versions of pandas, Python, and the optional
# packages. Give the output in bug reports. as_json=True gives JSON.
report = io.StringIO()
with contextlib.redirect_stdout(report):
    pd.show_versions()
"pandas" in report.getvalue(), "numpy" in report.getvalue()  # => (True, True)

# pd.test() runs the pandas test suite. It needs pytest and hypothesis.
#   pd.test(extra_args=["-m not slow"])

####################################################
## 8. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/testing.html
# - Contributing (bug reports): https://pandas.pydata.org/pandas-docs/version/3.1/development/contributing.html#bug-reports-and-enhancement-requests

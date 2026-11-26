"""Learn the pandas typing aliases in Y minutes.

Module: pandas 3.1.1
Part:   pandas typing aliases (pandas.api.typing.aliases, pandas.api.typing)

pandas.api.typing.aliases has the type aliases that pandas uses in its
signatures, such as MergeHow and DtypeArg. pandas.api.typing has the
classes that pandas methods return, such as DataFrameGroupBy and Rolling.
Use them in the type hints of your own code. The aliases can change in any
release; for full type checks, use the pandas-stubs package.

Install:
    pip install pandas==3.1.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import io
import typing

import pandas as pd
from pandas.api import typing as pd_typing
from pandas.api.typing import aliases

df = pd.DataFrame({"k": ["a", "b", "a"], "v": [1, 2, 3]})

####################################################
## 1. Use an alias in a type hint
####################################################


# An alias gives the valid values of a parameter, for example the "how"
# of merge().
def join_on_key(
    left: pd.DataFrame,
    right: pd.DataFrame,
    how: aliases.MergeHow = "inner",
) -> pd.DataFrame:
    return left.merge(right, on="k", how=how)


# mypy checks that how is one of the MergeHow values.
join_on_key(df, df.head(1), how="left").shape  # => (3, 3)


# Axis, DtypeArg, and FilePath are other common aliases.
def total(frame: pd.DataFrame, axis: aliases.Axis = 0) -> pd.Series:
    return frame.sum(axis=axis, numeric_only=True)


# axis accepts 0, 1, "index", "columns", or "rows".
total(df, axis="index").tolist()  # => [6]

####################################################
## 2. Literal aliases
####################################################

# Many aliases are typing.Literal types. typing.get_args() gives the values.
typing.get_args(aliases.MergeHow)  # =>
# ('left', 'right', 'inner', 'outer', 'cross', 'left_anti', 'right_anti')
typing.get_args(aliases.JoinHow), typing.get_args(aliases.AlignJoin)  # =>
# (('left', 'right', 'inner', 'outer'), ('outer', 'inner', 'left', 'right'))
typing.get_args(aliases.DropKeep), typing.get_args(aliases.NaPosition)  # =>
# (('first', 'last', False), ('first', 'last'))
typing.get_args(aliases.TimeUnit), typing.get_args(aliases.DtypeBackend)  # =>
# (('s', 'ms', 'us', 'ns'), ('pyarrow', 'numpy_nullable'))

# These are all the Literal aliases.
alias_values = {name: getattr(aliases, name) for name in aliases.__all__}
literal_names = [
    name
    for name, value in alias_values.items()
    if typing.get_origin(value) is typing.Literal
]
literal_names  # =>
# ['AlignJoin', 'AnyAll', 'CSVEngine', 'DropKeep', 'DtypeBackend',
# 'ExcelWriterIfSheetExists', 'FillnaOptions', 'FromDictOrient', 'HTMLFlavors',
# 'IgnoreRaise', 'InterpolateOptions', 'IntervalLeftRight', 'JSONEngine', 'JoinHow',
# 'JoinValidate', 'MergeHow', 'MergeValidate', 'NaPosition', 'NsmallestNlargestKeep',
# 'OpenFileErrors', 'QuantileInterpolation', 'SortKind', 'TimeUnit',
# 'ToStataByteorder', 'ToTimestampHow', 'UpdateJoin', 'WindowingRankType', 'XMLParsers']

####################################################
## 3. Union aliases and protocols
####################################################

# The other aliases are unions of types, for example ArrayLike and Scalar.
typing.get_args(aliases.ArrayLike)  # =>
# (ForwardRef('ExtensionArray'), <class 'numpy.ndarray'>)
typing.get_args(aliases.Ordered), typing.get_args(aliases.FilePath)  # =>
# ((<class 'bool'>, <class 'NoneType'>), (<class 'str'>, os.PathLike[str]))

# The protocols are classes with no type arguments, for example the buffer
# aliases: an object with read() or write().
protocol_names = [
    name for name, value in alias_values.items() if not typing.get_args(value)
]
protocol_names  # =>
# ['ReadBuffer', 'ReadCsvBuffer', 'ReadPickleBuffer', 'SequenceNotStr', 'WriteBuffer',
# 'WriteExcelBuffer']

# These are the other aliases: unions and generic types.
[name for name in alias_values if name not in literal_names + protocol_names]  # =>
# ['AggFuncType', 'AnyArrayLike', 'ArrayLike', 'AstypeArg', 'Axes', 'Axis',
# 'ColspaceArgType', 'CompressionOptions', 'CorrelationMethod', 'Dtype', 'DtypeArg',
# 'DtypeObj', 'ExcelWriterMergeCells', 'FilePath', 'FloatFormatType', 'FormattersType',
# 'IndexLabel', 'IntervalClosedType', 'JSONSerializable', 'ListLike', 'Ordered',
# 'ParquetCompressionOptions', 'ReindexMethod', 'Scalar', 'ScalarIndexer',
# 'SequenceIndexer', 'SliceType', 'StorageOptions', 'Suffixes', 'TakeIndexer',
# 'TimeAmbiguous', 'TimeGrouperOrigin', 'TimeNonexistent', 'TimedeltaConvertibleTypes',
# 'TimestampConvertibleTypes', 'UsecolsArgType']


def first_line(buffer: aliases.ReadCsvBuffer[str]) -> str:
    return pd.read_csv(buffer, nrows=1).columns[0]


# Each object with read() fits ReadCsvBuffer, for example a StringIO.
first_line(io.StringIO("name\nAnn\n"))  # => 'name'

####################################################
## 4. The pandas.api.typing classes
####################################################

# pandas.api.typing has the classes of the objects that methods return.
# Use them in type hints and in isinstance() checks.
isinstance(df.groupby("k"), pd_typing.DataFrameGroupBy)  # => True
isinstance(df.groupby("k")["v"], pd_typing.SeriesGroupBy)  # => True
isinstance(df["v"].rolling(2), pd_typing.Rolling)  # => True
isinstance(df["v"].expanding(), pd_typing.Expanding)  # => True
isinstance(df["v"].ewm(span=2), pd_typing.ExponentialMovingWindow)  # => True

# The window classes of a GroupBy end with "GroupBy". The Groupby names
# (RollingGroupby and others) are deprecated in 3.1.
isinstance(df.groupby("k")["v"].rolling(2), pd_typing.RollingGroupBy)  # => True
isinstance(df.groupby("k")["v"].expanding(), pd_typing.ExpandingGroupBy)  # => True
group_ewm = df.groupby("k")["v"].ewm(span=2)
isinstance(group_ewm, pd_typing.ExponentialMovingWindowGroupBy)  # => True

# Resampler and the resampler GroupBy classes.
timed = df.set_index(pd.date_range("2024-01-01", periods=3, freq="D"))
isinstance(timed.resample("D"), pd_typing.Resampler)  # => True
group_resampler = timed.groupby("k").resample("D")
isinstance(group_resampler, pd_typing.DatetimeIndexResamplerGroupBy)  # => True
pd_typing.PeriodIndexResamplerGroupBy.__name__  # => 'PeriodIndexResamplerGroupBy'
pd_typing.TimedeltaIndexResamplerGroupBy.__name__  # => 'TimedeltaIndexResamplerGroupBy'

# Window is the weighted window. TimeGrouper is the Grouper with a freq.
pd_typing.Window.__name__  # => 'Window'
isinstance(pd.Grouper(freq="D"), pd_typing.TimeGrouper)  # => True

# The reader classes, the scalar types, and other classes. NoDefault is the
# type of pandas.api.extensions.no_default.
json_reader = pd.read_json(io.StringIO('{"a": 1}\n'), lines=True, chunksize=1)  # type: ignore[call-overload]
isinstance(json_reader, pd_typing.JsonReader)  # => True
(
    pd_typing.StataReader.__name__,
    pd_typing.SASReader.__name__,  # type: ignore[attr-defined]
)  # => ('StataReader', 'SASReader')
isinstance(pd.NA, pd_typing.NAType), isinstance(pd.NaT, pd_typing.NaTType)  # =>
# (True, True)
pd_typing.NoDefault  # => typing.Literal[<no_default>]
isinstance(pd.col("v"), pd_typing.Expression)  # => True
isinstance(df.set_index(["k", "v"]).index.names, pd_typing.FrozenList)  # => True

####################################################
## 5. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/aliases.html
# - pandas-stubs: https://github.com/pandas-dev/pandas-stubs

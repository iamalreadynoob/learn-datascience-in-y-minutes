"""Learn pandera Narwhals Backend in Y minutes.

Module: pandera 0.36.0
Part:   Narwhals Backend

The Narwhals backend runs the validation of polars, Ibis, PySpark SQL, and
pandas through one code path, with Narwhals expressions. It is opt-in. Use
it to keep LazyFrame validation lazy, or to write one custom check for many
libraries.

Install:
    pip install pandera==0.36.0
    pip install polars==2.1.0 narwhals==2.29.0 pyarrow==26.0.1
"""

import warnings

import narwhals.stable.v1 as nw
import pandera
import pandera.polars as pa
import polars as pl
from pandera.api.narwhals.types import NarwhalsCheckResult, NarwhalsData
from pandera.backends.narwhals import builtin_checks
from pandera.backends.narwhals.base import NarwhalsSchemaBackend
from pandera.backends.narwhals.checks import NarwhalsCheckBackend
from pandera.backends.narwhals.components import ColumnBackend
from pandera.backends.narwhals.container import DataFrameSchemaBackend
from pandera.config import config_context
from pandera.engines import narwhals_engine

####################################################
## 1. Turn on the Narwhals backend
####################################################

# The backend is off by default. Turn it on with set_config(), or with
# PANDERA_USE_NARWHALS_BACKEND=True before Python starts. pandera registers
# the backends at the first schema, so set it first.
# The CLI option is "pandera validate ... --backend narwhals" (see cli.py).
pandera.set_config(use_narwhals_backend=True)

schema = pa.DataFrameSchema(
    {
        "id": pa.Column(int, pa.Check.ge(1)),
        "city": pa.Column(str, pa.Check.isin(["Oslo", "Rome"])),
    },
)
weather = pl.DataFrame({"id": [1, 2], "city": ["Oslo", "Rome"]})

# The public API does not change. Only the backend class changes.
type(schema.get_backend(weather)).__module__  # => 'pandera.backends.narwhals.container'
schema.validate(weather).shape  # => (2, 2)

####################################################
## 2. Lazy validation stays lazy
####################################################

# For a LazyFrame, the default depth checks only the schema. With the depth
# SCHEMA_AND_DATA, the backend also runs the data checks, but it does not
# collect the full data. It collects only the failure cases. The failure
# case report needs pyarrow.
lazy_bad = pl.LazyFrame({"id": [0, 2], "city": ["Oslo", "Paris"]})
type(schema.validate(lazy_bad)).__name__  # => 'LazyFrame'
try:
    with config_context(validation_depth="SCHEMA_AND_DATA"):
        schema.validate(lazy_bad, lazy=True)
except pa.errors.SchemaErrors as errors:
    failed_checks = errors.failure_cases["check"].to_list()
sorted(failed_checks)  # => ['greater_than_or_equal_to(1)',
#                           "isin(['Oslo', 'Rome'])"]

####################################################
## 3. Portable custom checks
####################################################

# native=True (the default) gives the check function the native frame of the
# library. native=False gives a Narwhals expression, nw.col(key). Then one
# check works with polars, Ibis, PySpark SQL, and pandas.
positive = pa.Check(lambda col: col > 0, native=False, name="positive")
portable = pa.DataFrameSchema({"x": pa.Column(int, positive)})
portable.validate(pl.DataFrame({"x": [1, 2]})).shape  # => (2, 1)


# With native=True, a check function with two arguments gets the native
# frame and the column name. A function with one argument gets PolarsData,
# as with the native polars backend (see core_polars.py).
def below_ten(frame: pl.LazyFrame, key: str) -> pl.LazyFrame:
    return frame.select(pl.col(key) < 10)


small = pa.DataFrameSchema({"x": pa.Column(int, pa.Check(below_ten))})
small.validate(pl.DataFrame({"x": [3, 4]})).shape  # => (2, 1)

# NarwhalsData is the object that the check backend gets: a Narwhals
# LazyFrame (frame) and the column name (key).
NarwhalsData._fields  # => ('frame', 'key')
NarwhalsData(nw.from_native(pl.LazyFrame({"x": [1]})).lazy()).key  # => '*'

# The check backend returns a NarwhalsCheckResult.
NarwhalsCheckResult._fields  # => ('check_output', 'check_passed', 'checked_object',
#                                 'failure_cases')

####################################################
## 4. Built-in check expressions
####################################################

# pandera.backends.narwhals.builtin_checks has one function for each built-in
# check. Each function takes a Narwhals expression and returns an expression.
frame = nw.from_native(pl.DataFrame({"a": [1, 5, 9], "s": ["ab", "abc", "b"]}))
a, s = nw.col("a"), nw.col("s")
checks = {
    "eq": builtin_checks.equal_to(a, 5),
    "ne": builtin_checks.not_equal_to(a, 5),
    "gt": builtin_checks.greater_than(a, 1),
    "ge": builtin_checks.greater_than_or_equal_to(a, 1),
    "lt": builtin_checks.less_than(a, 9),
    "le": builtin_checks.less_than_or_equal_to(a, 9),
    "in_range": builtin_checks.in_range(a, 2, 9),
    "isin": builtin_checks.isin(a, [1, 9]),
    "notin": builtin_checks.notin(a, [1, 9]),
    "str_matches": builtin_checks.str_matches(s, "a"),
    "str_contains": builtin_checks.str_contains(s, "b"),
    "str_startswith": builtin_checks.str_startswith(s, "a"),
    "str_endswith": builtin_checks.str_endswith(s, "c"),
    "str_length": builtin_checks.str_length(s, min_value=2),
}
results = frame.select(**checks).to_native()
results.row(0, named=True)  # => {'eq': False, 'ne': True, 'gt': False, 'ge': True,
#                                'lt': True, 'le': True, 'in_range': False, 'isin':
#                                True, 'notin': False, 'str_matches': True,
#                                'str_contains': True, 'str_startswith': True,
#                                'str_endswith': False, 'str_length': True}

####################################################
## 5. Data types and the engine
####################################################

# narwhals_engine.Engine maps Narwhals data types to pandera data types.
narwhals_engine.Engine.dtype(nw.Int64)  # => DataType(Int64)
narwhals_engine.Engine.dtype(nw.String)  # => DataType(String)
float64 = narwhals_engine.Engine.dtype(nw.Float64)
isinstance(float64, narwhals_engine.DataType)  # => True

# The data types are Int8 to Int64, UInt8 to UInt64, Float32, Float64,
# String, Bool, Date, DateTime, Duration, Categorical, List, and Struct.
narwhals_engine.Engine.dtype(nw.Boolean)  # => DataType(Boolean)
narwhals_engine.List  # => <class 'pandera.engines.narwhals_engine.List'>

####################################################
## 6. Backend classes
####################################################

# NarwhalsSchemaBackend is the base class. DataFrameSchemaBackend validates
# the frame, ColumnBackend validates one column, and NarwhalsCheckBackend
# runs one check.
issubclass(DataFrameSchemaBackend, NarwhalsSchemaBackend)  # => True
issubclass(ColumnBackend, NarwhalsSchemaBackend)  # => True
NarwhalsCheckBackend.__name__  # => 'NarwhalsCheckBackend'

####################################################
## 7. Turn the backend off
####################################################

# If you change the setting after the first schema, pandera registers the
# backends again and gives a UserWarning.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    pandera.set_config(use_narwhals_backend=False)
str(caught[0].message)  # => 'Re-registered pandera backends after use_narwhals_backend
#                            changed. Existing schema objects continue to work; backend
#                            classes were swapped in the registry.'
type(schema.get_backend(weather)).__module__  # => 'pandera.backends.polars.container'

# PyArrow tables and DataFusion DataFrames always use the Narwhals backend.
# They need "pip install pandera[pyarrow]" or "pandera[datafusion]".

####################################################
## 8. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/narwhals.html
# - Narwhals backend guide: https://pandera.readthedocs.io/en/v0.36.0/narwhals_backend.html
# - Configuration: https://pandera.readthedocs.io/en/v0.36.0/configuration.html

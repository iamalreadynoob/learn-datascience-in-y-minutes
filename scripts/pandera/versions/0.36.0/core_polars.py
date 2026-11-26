"""Learn pandera Core: polars schemas in Y minutes.

Module: pandera 0.36.0
Part:   Core (polars DataFrameSchema, Column, and PolarsData)

pandera.polars validates polars DataFrames and LazyFrames. It has the same
DataFrameSchema, Column, and Check classes as the pandas API. A custom check
gets a PolarsData object and returns a LazyFrame of booleans.

Install:
    pip install pandera==0.36.0
    pip install polars==2.1.0
"""

from datetime import UTC, datetime

import pandera.polars as pa
import polars as pl
from pandera.api.dataframe.container import DataFrameSchema as BaseDataFrameSchema
from pandera.engines.polars_engine import DateTime
from pandera.polars import PolarsData

####################################################
## 1. DataFrameSchema and Column for polars
####################################################

# Import the classes from pandera.polars. Python types map to polars types:
# int is pl.Int64, str is pl.String, and float is pl.Float64.
schema = pa.DataFrameSchema(
    {
        "id": pa.Column(int, pa.Check.ge(1), unique=True),
        "city": pa.Column(str, pa.Check.isin(["Oslo", "Rome", "Lima"])),
        "temp": pa.Column(pl.Float64, nullable=True),
    },
    strict=True,
)
schema.columns["id"]  # => <Schema Column(name=id, type=DataType(Int64))>
isinstance(schema, BaseDataFrameSchema)  # => True

weather = pl.DataFrame(
    {"id": [1, 2, 3], "city": ["Oslo", "Rome", "Lima"], "temp": [3.5, None, 21.2]},
)
schema.validate(weather).shape  # => (3, 3)

# A Column validates a DataFrame alone. It returns a LazyFrame.
type(pa.Column(int, name="id").validate(weather)).__name__  # => 'LazyFrame'

####################################################
## 2. DataFrame and LazyFrame
####################################################

# For a DataFrame, validate() checks the schema (names and types) and the data
# (the values). For a LazyFrame, validate() checks only the schema by default.
# Thus it does not call collect().
bad_values = pl.LazyFrame({"id": [0], "city": ["Paris"], "temp": [1.0]})
type(schema.validate(bad_values)).__name__  # => 'LazyFrame'

# Call collect() first to check the values too.
try:
    schema.validate(bad_values.collect())
except pa.errors.SchemaError as error:
    str(error)  # => "Column 'id' failed validator number 0: <Check
    #                greater_than_or_equal_to: greater_than_or_equal_to(1)> failure case
    #                examples: [{'id': 0}]"

# Use the schema in a method chain with pipe().
chained = (
    pl.LazyFrame({"id": [1.0, 2.0], "city": ["Oslo", "Rome"], "temp": [1.0, 2.0]})
    .cast({"id": pl.Int64})
    .pipe(schema.validate)
    .with_columns(warm=pl.col("temp") > 1.5)
    .collect()
)
chained.columns  # => ['id', 'city', 'temp', 'warm']

# To check the values of a LazyFrame, you can also set the validation depth
# to SCHEMA_AND_DATA (see configuration.py).

####################################################
## 3. Errors and lazy validation
####################################################

# A wrong data type raises SchemaError at once.
as_text = pl.DataFrame({"id": ["1"], "city": ["Oslo"], "temp": [1.0]})
try:
    schema.validate(as_text)
except pa.errors.SchemaError as error:
    error.reason_code  # => <SchemaErrorReason.WRONG_DATATYPE: 'wrong_dtype'>

# lazy=True collects all the failures. This is not the polars lazy API.
many_errors = pl.DataFrame(
    {"id": [0, 0], "city": ["Oslo", "Paris"], "temp": [1.0, 2.0]},
)
try:
    schema.validate(many_errors, lazy=True)
except pa.errors.SchemaErrors as errors:
    failures = errors.failure_cases
failures.columns  # => ['failure_case', 'schema_context', 'column', 'check',
#                      'check_number', 'index']
failures["check"].to_list()  # => ['field_uniqueness', 'field_uniqueness',
#                 'greater_than_or_equal_to(1)', 'greater_than_or_equal_to(1)',
#                 "isin(['Oslo', 'Rome', 'Lima'])"]

####################################################
## 4. Coercion, defaults, and dropped rows
####################################################

# coerce=True casts the column. default fills the null values.
# add_missing_columns=True adds a missing column with its default.
loose = pa.DataFrameSchema(
    {
        "id": pa.Column(int, coerce=True),
        "flag": pa.Column(bool, default=False, nullable=True),
    },
    add_missing_columns=True,
)
loose.validate(pl.DataFrame({"id": ["1", "2"]})).to_dicts()  # => [{'id': 1, 'flag':
#     False}, {'id': 2, 'flag': False}]

# strict="filter" removes the columns that the schema does not have.
pa.DataFrameSchema({"id": pa.Column(int)}, strict="filter").validate(
    weather,
).columns  # => ['id']

# drop_invalid_rows=True removes the rows that fail. Use it with lazy=True.
dropping = pa.DataFrameSchema(
    {"id": pa.Column(int, pa.Check.gt(1))},
    drop_invalid_rows=True,
)
dropping.validate(weather, lazy=True)["id"].to_list()  # => [2, 3]

# regex=True selects the columns with a polars (Rust) regular expression.
sensors = pl.DataFrame({"temp_1": [1.0], "temp_2": [2.0]})
pa.DataFrameSchema({"^temp_\\d$": pa.Column(float, regex=True)}).validate(
    sensors,
).shape  # => (1, 2)

####################################################
## 5. Custom checks with PolarsData
####################################################


# A custom check gets PolarsData: a LazyFrame (lazyframe) and a column name
# (key). It returns a LazyFrame with one boolean column or one boolean value.
def is_positive(data: PolarsData) -> pl.LazyFrame:
    return data.lazyframe.select(pl.col(data.key).gt(0))


def all_positive(data: PolarsData) -> pl.LazyFrame:
    return data.lazyframe.select(pl.col(data.key).gt(0).all())


positive = pa.DataFrameSchema(
    {
        "a": pa.Column(
            int,
            checks=[
                pa.Check(is_positive),
                pa.Check(all_positive),
                pa.Check(lambda value: value > 0, element_wise=True),
            ],
        ),
    },
)
positive.validate(pl.DataFrame({"a": [1, 2, 3]})).shape  # => (3, 1)

# PolarsData is a NamedTuple. key is "*" for a DataFrame-level check.
PolarsData._fields  # => ('lazyframe', 'key')
PolarsData(pl.LazyFrame({"a": [1]})).key  # => '*'


# A DataFrame-level check can return many boolean columns. Extra keyword
# arguments of Check go to the function.
def col1_gt_col2(data: PolarsData, col1: str, col2: str) -> pl.LazyFrame:
    return data.lazyframe.select(pl.col(col1) > pl.col(col2))


pairs = pa.DataFrameSchema(
    {"a": pa.Column(int), "b": pa.Column(int)},
    checks=[pa.Check(col1_gt_col2, col1="a", col2="b")],
)
pairs.validate(pl.DataFrame({"a": [2, 3], "b": [1, 2]})).shape  # => (2, 2)

####################################################
## 6. Nested data types
####################################################

# List, Array, and Struct columns use the polars data type objects.
nested = pa.DataFrameSchema(
    {
        "tags": pa.Column(pl.List(pl.String())),
        "xyz": pa.Column(pl.Array(pl.Int64(), 3)),
        "point": pa.Column(pl.Struct({"x": pl.Float64(), "y": pl.Float64()})),
    },
)
nested_frame = pl.DataFrame(
    {
        "tags": [["a", "b"]],
        "xyz": [[1, 2, 3]],
        "point": [{"x": 1.0, "y": 2.0}],
    },
    schema_overrides={"xyz": pl.Array(pl.Int64, 3)},
)
nested.validate(nested_frame).shape  # => (1, 3)

# A schema can be the data type of a Struct column. pandera then validates
# each field of the struct with that schema.
coordinates = pa.DataFrameSchema(
    {"x": pa.Column(int, pa.Check.ge(0)), "y": pa.Column(int)},
)
locations = pa.DataFrameSchema(
    {
        "name": pa.Column(str),
        # The type hints of Column do not list a schema. mypy needs the ignore.
        "coordinates": pa.Column(coordinates, coerce=True),  # type: ignore[arg-type]
    },
)
places = pl.DataFrame({"name": ["home"], "coordinates": [{"x": 0, "y": 0}]})
locations.validate(places).shape  # => (1, 2)

# DateTime(time_zone_agnostic=True) accepts a datetime with each time zone.
# The type hints of Column do not list this class. mypy needs the ignore.
agnostic = DateTime(time_zone_agnostic=True)
any_zone = pa.DataFrameSchema({"at": pa.Column(agnostic)})  # type: ignore[arg-type]
utc_stamps = pl.DataFrame({"at": [datetime(2025, 1, 1, tzinfo=UTC)]})
naive_stamps = utc_stamps.with_columns(pl.col("at").dt.replace_time_zone(None))
any_zone.validate(utc_stamps).shape  # => (1, 1)
any_zone.validate(naive_stamps).shape  # => (1, 1)

####################################################
## 7. The class-based API for polars
####################################################


# DataFrameModel works in the same way as with pandas (see dataframe_models.py).
# The custom check methods get PolarsData.
class Weather(pa.DataFrameModel):
    id: int = pa.Field(ge=1)
    city: str

    @pa.check("id")
    @classmethod
    def id_is_small(cls, data: PolarsData) -> pl.LazyFrame:
        return data.lazyframe.select(pl.col(data.key) < 100)

    @pa.dataframe_check
    @classmethod
    def has_rows(cls, data: PolarsData) -> pl.LazyFrame:
        return data.lazyframe.select(pl.len() > 0)


Weather.validate(weather.drop("temp")).shape  # => (3, 2)

# The decorators also work with polars (see decorators.py).
# infer_schema() makes a schema from a polars DataFrame (see schema_inference.py).
# example() and the to_yaml()/from_yaml() methods are in
# data_synthesis_strategies.py and io_utilities.py.

####################################################
## 8. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/core.html
# - Polars guide: https://pandera.readthedocs.io/en/v0.36.0/polars.html
# - Lazy validation: https://pandera.readthedocs.io/en/v0.36.0/lazy_validation.html

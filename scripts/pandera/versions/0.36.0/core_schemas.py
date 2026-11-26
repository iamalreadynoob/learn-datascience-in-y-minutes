"""Learn pandera Core: Schemas in Y minutes.

Module: pandera 0.36.0
Part:   Core (Schemas)

A schema object tells what a valid DataFrame or Series looks like.
DataFrameSchema validates a pandas DataFrame, and SeriesSchema validates a
pandas Series. Use a schema at the boundary of a pipeline, so that bad data
stops there.

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1
"""

import warnings

import pandas as pd
import pandera.pandas as pa
from pandera.api.dataframe.container import DataFrameSchema as BaseDataFrameSchema

####################################################
## 1. DataFrameSchema basics
####################################################

# columns maps each column name to a Column (see core_schema_components.py).
# A plain type (int, float, str, bool) or a dtype string ("int64") sets the
# data type.
schema = pa.DataFrameSchema(
    {
        "id": pa.Column(int),
        "city": pa.Column(str),
        "temp": pa.Column(float, pa.Check.between(-50, 60)),
    },
    name="weather",
)
weather = pd.DataFrame(
    {"id": [1, 2, 3], "city": ["Oslo", "Rome", "Lima"], "temp": [3.5, 18.0, 21.2]},
)

# validate() returns the validated DataFrame. Calling the schema does the same.
schema.validate(weather).shape  # => (3, 3)
schema(weather).shape  # => (3, 3)

# The columns attribute is a dict of Column objects.
list(schema.columns)  # => ['id', 'city', 'temp']
schema.name  # => 'weather'

# dtypes maps each column name to a pandera DataType.
schema.dtypes  # => {'id': DataType(int64), 'city': DataType(string[python]), 'temp':
#                   DataType(float64)}

# The pandas DataFrame.pipe() method also works with a schema.
weather.pipe(schema.validate).shape  # => (3, 3)

####################################################
## 2. Validation options
####################################################

# If a check fails, validate() raises SchemaError at the first failure.
hot = weather.assign(temp=[3.5, 70.0, 99.0])
try:
    schema.validate(hot)
except pa.errors.SchemaError as error:
    error.failure_cases["failure_case"].tolist()  # => [70.0, 99.0]

# lazy=True runs all the checks, then raises one SchemaErrors with all the
# failures (see errors.py).
try:
    schema.validate(hot.assign(id=["a", "b", "c"]), lazy=True)
except pa.errors.SchemaErrors as errors:
    len(errors.schema_errors)  # => 2

# head, tail, and sample validate only a part of the rows. Use them to check
# a large DataFrame faster. random_state makes the sample the same each time.
schema.validate(hot, head=1).shape  # => (3, 3)
schema.validate(weather, tail=2, sample=1, random_state=0).shape  # => (3, 3)

# inplace=True lets coerce change the input DataFrame. The default (False)
# works on a copy.
coerce_schema = pa.DataFrameSchema({"id": pa.Column(float)}, coerce=True)
raw = pd.DataFrame({"id": [1, 2]})
coerce_schema.validate(raw, inplace=True)["id"].dtype  # => dtype('float64')
raw["id"].dtype  # => dtype('float64')

####################################################
## 3. Data types and coercion
####################################################

# coerce=True converts each column to its data type before the checks.
# Use it when a CSV file gives strings or the wrong number types.
as_text = pd.DataFrame({"id": ["1", "2"], "temp": ["1.5", "2.5"]})
coercing = pa.DataFrameSchema(
    {"id": pa.Column(int), "temp": pa.Column(float)},
    coerce=True,
)
coercing.validate(as_text).dtypes.tolist()  # => [dtype('int64'), dtype('float64')]
coercing.coerce  # => True

# coerce_dtype() only converts. It does not run the checks.
coercing.coerce_dtype(as_text)["id"].tolist()  # => [1, 2]

# dtype sets one data type for all the columns.
all_floats = pa.DataFrameSchema(dtype=float, coerce=True)
two_ints = pd.DataFrame({"a": [1], "b": [2]})
all_floats.validate(two_ints).dtypes.tolist()  # => [dtype('float64'), dtype('float64')]
all_floats.dtype  # => DataType(float64)

# get_dtypes() gives the data types for a DataFrame. It also resolves the
# columns that a regex selects.
regex_schema = pa.DataFrameSchema({"x_.+": pa.Column(int, regex=True)})
x_frame = pd.DataFrame({"x_1": [1], "x_2": [2]})
regex_schema.get_dtypes(x_frame)  # => {'x_1': DataType(int64), 'x_2': DataType(int64)}

####################################################
## 4. Columns that are not in the schema
####################################################

# strict=True fails if the DataFrame has a column that the schema does not have.
extra = weather.assign(wind=[1, 2, 3])
strict_schema = pa.DataFrameSchema({"id": pa.Column(int)}, strict=True)
try:
    strict_schema.validate(extra)
except pa.errors.SchemaErrors as errors:
    errors.schema_errors[0].reason_code  # => <SchemaErrorReason.COLUMN_NOT_IN_SCHEMA:
    #                                         'column_not_in_schema'>

# strict="filter" removes the extra columns instead.
filter_schema = pa.DataFrameSchema({"id": pa.Column(int)}, strict="filter")
filter_schema.validate(extra).columns.tolist()  # => ['id']

# ordered=True fails if the columns are not in the order of the schema.
ordered_schema = pa.DataFrameSchema(
    {"city": pa.Column(str), "id": pa.Column(int)},
    ordered=True,
)
try:
    ordered_schema.validate(weather)
except pa.errors.SchemaErrors as errors:
    errors.schema_errors[0].reason_code  # => <SchemaErrorReason.COLUMN_NOT_ORDERED:
    #                                         'column_not_ordered'>

# unique_column_names=True fails if two columns have the same name.
twice = pd.DataFrame([[1, 2]], columns=["a", "a"])
try:
    pa.DataFrameSchema(unique_column_names=True).validate(twice)
except pa.errors.SchemaError as error:
    error.reason_code  # => <SchemaErrorReason.DUPLICATE_COLUMN_LABELS:
    #                       'duplicate_dataframe_column_labels'>

####################################################
## 5. Missing columns
####################################################

# add_missing_columns=True adds the required columns that are missing. It uses
# the column default, or a null value if the column is nullable.
filling = pa.DataFrameSchema(
    {
        "id": pa.Column(int),
        "score": pa.Column(int, default=0),
        "note": pa.Column(str, nullable=True),
    },
    add_missing_columns=True,
)
filled = filling.validate(pd.DataFrame({"id": [1, 2]}))
filled.to_dict("list")  # => {'id': [1, 2], 'score': [0, 0], 'note': [nan, nan]}

# on_missing_columns="warn" gives a SchemaWarning for each optional
# (required=False) column that is missing.
warn_schema = pa.DataFrameSchema(
    {"id": pa.Column(int), "note": pa.Column(str, required=False)},
    on_missing_columns="warn",
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    warn_schema.validate(pd.DataFrame({"id": [1]}))
caught[0].category  # => <class 'pandera.errors.SchemaWarning'>

####################################################
## 6. Unique rows and dropped rows
####################################################

# unique fails if two rows have the same values in these columns.
# report_duplicates selects the duplicates to report: "all" (the default),
# "exclude_first", or "exclude_last".
pairs = pd.DataFrame({"a": [1, 1, 2], "b": [5, 5, 6]})
unique_schema = pa.DataFrameSchema(unique=["a", "b"], report_duplicates="exclude_first")
unique_schema.unique  # => ['a', 'b']
try:
    unique_schema.validate(pairs)
except pa.errors.SchemaError as error:
    error.failure_cases.to_dict("list")  # => {'column': ['a', 'b'], 'index': [1, 1],
    #                                         'failure_case': [1, 5]}

# drop_invalid_rows=True removes the rows that fail a check. It needs lazy=True.
positive = pa.DataFrameSchema(
    {"a": pa.Column(int, pa.Check.gt(1))},
    drop_invalid_rows=True,
)
positive.validate(pairs, lazy=True)["a"].tolist()  # => [2]

####################################################
## 7. DataFrame-level checks and the index
####################################################

# checks at the schema level get the full DataFrame (see core_checks.py).
row_check = pa.DataFrameSchema(
    {"low": pa.Column(int), "high": pa.Column(int)},
    checks=pa.Check(lambda df: df["low"] <= df["high"]),
)
row_check.validate(pd.DataFrame({"low": [1, 2], "high": [3, 4]})).shape  # => (2, 2)

# index validates the index of the DataFrame (see core_schema_components.py).
indexed = pa.DataFrameSchema(
    {"temp": pa.Column(float)},
    index=pa.Index(str, name="city"),
)
indexed.validate(weather.set_index("city")[["temp"]]).index.name  # => 'city'
indexed.index  # => <Schema Index(name=city, type=DataType(string[python]))>

####################################################
## 8. Documentation fields
####################################################

# title, description, and metadata only document the schema. They do not
# change the validation. get_metadata() collects the metadata of the
# schema and of each column, with the schema name as the key.
documented = pa.DataFrameSchema(
    {"id": pa.Column(int, metadata={"source": "crm"})},
    name="customers",
    title="Customers",
    description="One row for each customer.",
    metadata={"owner": "sales"},
)
documented.title  # => 'Customers'
documented.description  # => 'One row for each customer.'
documented.get_metadata()  # => {'customers': {'columns': {'id': {'source': 'crm'}},
#                               'dataframe': {'owner': 'sales'}}}

# set_name() returns the schema with a new name.
documented.set_name("clients").name  # => 'clients'

####################################################
## 9. Change a schema
####################################################

# Each method returns a new schema. The original schema does not change.
base = pa.DataFrameSchema({"id": pa.Column(int), "city": pa.Column(str)})

# Add, remove, and select columns.
list(base.add_columns({"temp": pa.Column(float)}).columns)  # => ['id', 'city', 'temp']
list(base.remove_columns(["city"]).columns)  # => ['id']
list(base.select_columns(["city"]).columns)  # => ['city']

# Change the settings of one column, or of many columns.
base.update_column("id", dtype=float).dtypes["id"]  # => DataType(float64)
base.update_columns({"id": {"nullable": True}}).columns["id"].nullable  # => True
list(base.rename_columns({"city": "town"}).columns)  # => ['id', 'town']

# set_index() moves columns into the index. reset_index() moves them back.
by_id = base.set_index(["id"])
by_id.index  # => <Schema Index(name=id, type=DataType(int64))>
list(by_id.reset_index().columns)  # => ['city', 'id']

# Change the index components.
by_id.update_index("id", dtype=str).index  # => <Schema Index(name=id,
#                                               type=DataType(string[python]))>
by_id.update_indexes({"id": {"nullable": True}}).index.nullable  # => True
by_id.rename_indexes({"id": "key"}).index.name  # => 'key'

####################################################
## 10. SeriesSchema
####################################################

# SeriesSchema validates one pandas Series. It has the same arguments as a
# Column, and also index.
prices = pa.SeriesSchema(
    float,
    checks=pa.Check.ge(0),
    nullable=False,
    unique=True,
    name="price",
    index=pa.Index(int),
)
prices.validate(pd.Series([1.5, 2.0], name="price")).tolist()  # => [1.5, 2.0]
try:
    prices.validate(pd.Series([1.5, 1.5], name="price"))
except pa.errors.SchemaError as error:
    error.reason_code  # => <SchemaErrorReason.SERIES_CONTAINS_DUPLICATES:
    #                       'series_contains_duplicates'>

####################################################
## 11. Other schema classes and backends
####################################################

# pandera.api.dataframe.container.DataFrameSchema is the base class of the
# DataFrameSchema of each library.
isinstance(schema, BaseDataFrameSchema)  # => True

# The polars schema has the same arguments (see core_polars.py).
# import pandera.polars as pa_pl; pa_pl.DataFrameSchema({"id": pa_pl.Column(int)})

# The pyspark.sql schema is in pandera.pyspark (see core_pyspark.py).
# import pandera.pyspark as pa_ps; pa_ps.DataFrameSchema({"id": pa_ps.Column(...)})

# GeoDataFrameSchema validates a geopandas GeoDataFrame (see geopandas_part.py).
# from pandera.geopandas import GeoDataFrameSchema

# A backend runs the validation for one data type. get_backend() returns it.
# register_backend() adds a backend for your own data type.
type(schema.get_backend(weather)).__name__  # => 'DataFrameSchemaBackend'

# These methods have their own cheat sheets:
# - schema.example(size=3) and schema.strategy(): see data_synthesis_strategies.py.
# - schema.to_yaml(), to_json(), to_script(), from_yaml(), from_json(): see
#   io_utilities.py.

####################################################
## 12. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/core.html
# - DataFrame schemas: https://pandera.readthedocs.io/en/v0.36.0/dataframe_schemas.html
# - Series schemas: https://pandera.readthedocs.io/en/v0.36.0/series_schemas.html
# - Lazy validation: https://pandera.readthedocs.io/en/v0.36.0/lazy_validation.html
# - Dropping invalid rows: https://pandera.readthedocs.io/en/v0.36.0/drop_invalid_rows.html

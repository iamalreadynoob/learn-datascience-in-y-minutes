"""Learn pandera Core: Schema Components in Y minutes.

Module: pandera 0.36.0
Part:   Core (Schema Components)

A schema component validates one part of a DataFrame: a Column, the Index,
or a MultiIndex. You put the components in a DataFrameSchema. You can also
validate a DataFrame with one component alone.

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1
"""

import warnings

import pandas as pd
import pandera.pandas as pa
from pandera.api.dataframe.components import ComponentSchema

####################################################
## 1. Column: data type and checks
####################################################

# The first argument is the data type. checks is one Check or a list.
age = pa.Column(int, checks=[pa.Check.ge(0), pa.Check.lt(150)], name="age")
age  # => <Schema Column(name=age, type=DataType(int64))>
age.dtype  # => DataType(int64)
len(age.checks)  # => 2

# A Column validates a DataFrame alone. Calling the Column does the same.
people = pd.DataFrame({"age": [31, 42], "city": ["Oslo", "Rome"]})
age.validate(people).shape  # => (2, 2)
age(people).shape  # => (2, 2)

# If dtype is None (the default), the Column accepts each data type.
pa.Column(name="city").validate(people).shape  # => (2, 2)

####################################################
## 2. Column: null values, unique values, and coercion
####################################################

# nullable=False (the default) fails if the column has a null value.
with_null = pd.DataFrame({"score": [1.5, None]})
try:
    pa.Column(float, name="score").validate(with_null)
except pa.errors.SchemaError as error:
    error.reason_code  # => <SchemaErrorReason.SERIES_CONTAINS_NULLS:
    #                       'series_contains_nulls'>
pa.Column(float, nullable=True, name="score").validate(with_null).shape  # => (2, 1)

# unique=True fails if a value occurs two times. report_duplicates selects the
# duplicates to report: "all" (the default), "exclude_first", "exclude_last".
ids = pd.DataFrame({"id": [1, 2, 2, 2]})
unique_id = pa.Column(int, unique=True, report_duplicates="exclude_first", name="id")
try:
    unique_id.validate(ids)
except pa.errors.SchemaError as error:
    error.failure_cases["index"].tolist()  # => [2, 3]

# coerce=True converts the column to the data type before the checks.
as_text = pd.DataFrame({"id": ["1", "2"]})
pa.Column(int, coerce=True, name="id").validate(as_text)["id"].tolist()  # => [1, 2]

# coerce_dtype() only converts the data. It does not run the checks.
# It does nothing if coerce is False.
to_float = pa.Column(float, coerce=True, name="id")
to_float.coerce_dtype(pd.DataFrame({"id": [1, 2]}))["id"].tolist()  # => [1.0, 2.0]

####################################################
## 3. Column: missing columns and default values
####################################################

# required=True (the default) fails if the column is missing.
optional = pa.DataFrameSchema(
    {"age": pa.Column(int), "email": pa.Column(str, required=False)},
)
optional.validate(people).shape  # => (2, 2)

# on_missing="warn" gives a SchemaWarning if an optional column is missing.
warned = pa.DataFrameSchema(
    {"email": pa.Column(str, required=False, on_missing="warn")},
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    warned.validate(people)
str(caught[0].message)  # => "optional column 'email' is missing from the dataframe"

# default fills the null values. It also fills a missing column if the schema
# has add_missing_columns=True (see core_schemas.py).
filled = pa.Column(float, nullable=True, default=0.0, name="score")
filled.validate(with_null)["score"].tolist()  # => [1.5, 0.0]

####################################################
## 4. Column: select many columns with a regex
####################################################

# regex=True uses the name as a regular expression. The Column then
# validates each matching column.
sensors = pd.DataFrame({"temp_1": [1.0], "temp_2": [2.0], "label": ["a"]})
temps = pa.Column(float, pa.Check.ge(0), regex=True, name="temp_.+")
temps.regex  # => True
temps.validate(sensors).shape  # => (1, 3)
list(temps.get_regex_columns(sensors))  # => ['temp_1', 'temp_2']

# For MultiIndex columns, the name is a tuple, one item for each level.
wide = pd.DataFrame({("temp", "a"): [1.0], ("temp", "b"): [2.0]})
pa.DataFrameSchema(
    {("temp", ".+"): pa.Column(float, regex=True)},
).validate(wide).shape  # => (1, 2)

####################################################
## 5. Column: settings and documentation
####################################################

# title, description, and metadata document the column. They do not change
# the validation.
price = pa.Column(
    float,
    title="Price",
    description="The price in euros.",
    metadata={"unit": "EUR"},
)
price.title  # => 'Price'
price.metadata  # => {'unit': 'EUR'}

# A Column in a DataFrameSchema gets its name from the dict key.
# set_name() sets the name of a stand-alone Column.
price.set_name("price").name  # => 'price'

# properties gives the settings of the Column as a dict.
sorted(price.properties)[:5]  # => ['checks', 'coerce', 'default', 'description',
#                                  'dtype']

# update_checks() returns a new Column with a new list of checks. The old
# set_checks() does the same. Its docstring tells that it will be deprecated.
age.update_checks([pa.Check.lt(120)]).checks  # => [<Check less_than: less_than(120)>]
price.set_checks([pa.Check.gt(0)]).checks  # => [<Check greater_than: greater_than(0)>]

# drop_invalid_rows=True removes the rows that fail. Use it with lazy=True.
positive = pa.Column(int, pa.Check.gt(0), drop_invalid_rows=True, name="id")
positive.validate(pd.DataFrame({"id": [-1, 5]}), lazy=True)["id"].tolist()  # => [5]

# parsers change the values before the checks (see parsers_and_derived_columns.py).
# pa.Column(float, parsers=pa.Parser(lambda s: s.clip(lower=0)))

####################################################
## 6. Index
####################################################

# Index validates the index of a DataFrame or a Series. It has the same
# arguments as a Column, but no required and no regex.
city_index = pa.Index(str, pa.Check.str_length(min_value=2), name="city", unique=True)
by_city = people.set_index("city")
city_schema = pa.DataFrameSchema({"age": pa.Column(int)}, index=city_index)
city_schema.validate(by_city).shape  # => (2, 1)
city_index.names  # => ['city']

# An Index validates an index alone.
city_index.validate(by_city).index.tolist()  # => ['Oslo', 'Rome']

####################################################
## 7. MultiIndex
####################################################

# MultiIndex takes a list of Index objects, one for each level.
two_levels = pa.MultiIndex(
    [pa.Index(str, name="city"), pa.Index(int, name="year")],
    coerce=False,
    strict=False,
    ordered=True,
)
two_levels.names  # => ['city', 'year']
list(two_levels.named_indexes)  # => ['city', 'year']
two_levels.coerce  # => False

panel = pd.DataFrame(
    {"temp": [3.5, 4.0]},
    index=pd.MultiIndex.from_arrays(
        [["Oslo", "Oslo"], [2024, 2025]],
        names=["city", "year"],
    ),
)
panel_schema = pa.DataFrameSchema({"temp": pa.Column(float)}, index=two_levels)
panel_schema.validate(panel).shape  # => (2, 1)

# ordered=True (the default) fails if the levels are in a different order.
# strict=True fails if the MultiIndex has more levels than the schema.
# unique gives the levels that must be unique together.
swapped = panel.swaplevel()
try:
    pa.DataFrameSchema(index=two_levels).validate(swapped)
except pa.errors.SchemaError as error:
    error.reason_code  # => <SchemaErrorReason.COLUMN_NOT_ORDERED: 'column_not_ordered'>
unique_levels = pa.MultiIndex(
    [pa.Index(str, name="city"), pa.Index(int, name="year")],
    unique=["city", "year"],
)
pa.DataFrameSchema(index=unique_levels).validate(panel).shape  # => (2, 1)

####################################################
## 8. Base class and other libraries
####################################################

# ComponentSchema is the base class of Column, Index, and of the components of
# the other libraries.
isinstance(age, ComponentSchema)  # => True

# The polars Column is in pandera.polars (see core_polars.py).
# The pyspark.sql Column is in pandera.pyspark (see core_pyspark.py).

# example(), strategy(), and strategy_component() make data for a component
# (see data_synthesis_strategies.py).

####################################################
## 9. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/core.html
# - DataFrame schemas: https://pandera.readthedocs.io/en/v0.36.0/dataframe_schemas.html
# - Checks: https://pandera.readthedocs.io/en/v0.36.0/checks.html

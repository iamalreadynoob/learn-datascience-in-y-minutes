"""Learn pandera in Y minutes.

Module: pandera 0.36.0
Part:   hello (basic usage)

pandera validates dataframes. A schema tells the columns, the data types, and
the checks that the data must pass. Use it to find bad data early, before a
model or a report uses it.

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1
"""

import pandas as pd
import pandera
import pandera.pandas as pa

####################################################
## 1. Make a schema
####################################################

# Import the pandas API from pandera.pandas. The classes from the top-level
# "import pandera" give a FutureWarning.
pandera.__version__  # => '0.36.0'

# A DataFrameSchema maps each column name to a Column.
# A Column has a data type and an optional list of checks.
schema = pa.DataFrameSchema(
    {
        "name": pa.Column(str),
        "age": pa.Column(int, pa.Check.ge(0)),
        "score": pa.Column(float, pa.Check.in_range(0, 100), nullable=True),
    },
)
schema.columns["age"]  # => <Schema Column(name=age, type=DataType(int64))>

####################################################
## 2. Validate a DataFrame
####################################################

# validate() returns the DataFrame if all the checks pass.
people = pd.DataFrame(
    {"name": ["Ann", "Bob"], "age": [31, 42], "score": [88.5, None]},
)
print(schema.validate(people))
# prints:
#   name  age  score
# 0  Ann   31   88.5
# 1  Bob   42    NaN

# If a check fails, validate() raises SchemaError at the first failure.
bad_people = pd.DataFrame(
    {"name": ["Ann", "Bob"], "age": [31, -1], "score": [88.5, 120.0]},
)
try:
    schema.validate(bad_people)
except pa.errors.SchemaError as error:
    error.check  # => <Check greater_than_or_equal_to: greater_than_or_equal_to(0)>

# Use lazy=True to collect all the failures in one SchemaErrors.
try:
    schema.validate(bad_people, lazy=True)
except pa.errors.SchemaErrors as errors:
    failure_cases = errors.failure_cases

# failure_cases is a DataFrame with one row for each failed value.
summary = failure_cases[["column", "check", "failure_case"]]
summary.to_dict("list")  # => {'column': ['age', 'score'],
#                              'check': ['greater_than_or_equal_to(0)',
#                                        'in_range(0, 100)'],
#                              'failure_case': [-1.0, 120.0]}

####################################################
## 3. Write the schema as a class
####################################################


# A DataFrameModel is a class-based schema. The type annotations are the
# data types. Field() adds the checks.
class People(pa.DataFrameModel):
    name: str
    age: int = pa.Field(ge=0)
    score: float = pa.Field(ge=0, le=100, nullable=True)


People.validate(people).shape  # => (2, 3)
list(People.to_schema().columns)  # => ['name', 'age', 'score']

####################################################
## 4. Next steps
####################################################

# - cli.py: The pandera command (validate, infer, and generate).
# - core_schemas.py: DataFrameSchema, SeriesSchema, and the validation options.
# - core_schema_components.py: Column, Index, and MultiIndex.
# - core_checks.py: Built-in checks, custom checks, and Hypothesis tests.
# - core_polars.py: Schemas for polars DataFrames and LazyFrames.
# - core_pyspark.py: Schemas for pyspark.sql and pyspark.pandas DataFrames.
# - geopandas_part.py: GeoDataFrameSchema, GeoDataFrameModel, and Geometry.
# - data_types.py: The pandera data types and the engines.
# - dataframe_models.py: DataFrameModel, Field, Config, and typing.
# - decorators.py: check_input, check_output, check_io, and check_types.
# - schema_inference.py: infer_schema() and the schema statistics.
# - io_utilities.py: Save and load schemas as YAML, JSON, or Python code.
# - data_synthesis_strategies.py: Make test data from a schema.
# - narwhals_backend.py: The opt-in Narwhals validation backend.
# - parsers_and_derived_columns.py: Parser, ParsedColumn, and ParsedField.
# - decision_parsing.py: Fill columns with answers of a decision model.
# - extensions.py: Register your own checks.
# - errors.py: SchemaError, SchemaErrors, and the other exceptions.
# - xarray_part.py: Schemas for xarray DataArray, Dataset, and DataTree.
# - pytorch.py: Schemas for TensorDict and tensorclass objects.
# - configuration.py: Turn validation on or off, and set the depth.

####################################################
## 5. References
####################################################

# - Documentation: https://pandera.readthedocs.io/en/v0.36.0/
# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/index.html

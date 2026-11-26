"""Learn pandera Schema Inference in Y minutes.

Module: pandera 0.36.0
Part:   Schema Inference (pandera.schema_inference)

infer_schema() reads a DataFrame or a Series and writes a draft schema. The
draft has the data types and simple range checks. Use it to start a schema
for a wide table, then change the draft before you use it.

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1 polars==2.1.0
"""

import pandas as pd
import pandera.pandas as pa
import pandera.polars as pa_pl
import polars as pl
from pandera.schema_inference.pandas import (
    infer_dataframe_schema,
    infer_schema,
    infer_series_schema,
)
from pandera.schema_statistics.pandas import (
    get_dataframe_schema_statistics,
    infer_dataframe_statistics,
    infer_series_statistics,
)

people = pd.DataFrame(
    {
        "age": [25, 32, 47],
        "city": ["Oslo", "Rome", "Lima"],
        "joined": pd.to_datetime(["2020-01-01", "2021-06-15", "2022-12-31"]),
    },
)

####################################################
## 1. Infer a DataFrameSchema
####################################################

# pa.infer_schema() is the same function as
# pandera.schema_inference.pandas.infer_schema().
pa.infer_schema is infer_schema  # => True

# For a DataFrame, infer_schema() returns a DataFrameSchema.
schema = infer_schema(people)
type(schema).__name__  # => 'DataFrameSchema'
schema.dtypes  # => {'age': DataType(int64), 'city': DataType(string[python]), 'joined':
#                   DataType(datetime64[ns])}

# Numeric and datetime columns get the min and max of the data as checks.
schema.columns["age"].checks  # => [<Check greater_than_or_equal_to:
#                                  greater_than_or_equal_to(25.0)>, <Check
#                                  less_than_or_equal_to: less_than_or_equal_to(47.0)>]
schema.columns["city"].checks  # => []

# The draft also has nullable, unique, coerce, and the index.
schema.columns["age"].nullable  # => False
schema.coerce  # => True
schema.index  # => <Schema Index(name=None, type=DataType(int64))>

# The draft accepts the data that made it.
schema.validate(people).shape  # => (3, 3)

####################################################
## 2. Change the draft
####################################################

# The draft is a starting point. Change it with the DataFrameSchema methods
# (see core_schemas.py), for example to add a business rule.
final = schema.update_column("age", checks=[pa.Check.in_range(0, 120)]).remove_columns(
    ["joined"],
)
final.columns["age"].checks  # => [<Check in_range: in_range(0, 120)>]
list(final.columns)  # => ['age', 'city']

# To edit the draft in a file, save it with to_script(), to_yaml(), or
# to_json() (see io_utilities.py).

####################################################
## 3. Infer a SeriesSchema
####################################################

# For a Series, infer_schema() returns a SeriesSchema.
series_schema = infer_schema(pd.Series([1.5, 2.5, None], name="price"))
series_schema  # => <Schema SeriesSchema(name=price, type=DataType(float64))>
series_schema.nullable  # => True

# infer_dataframe_schema() and infer_series_schema() work only on one type.
infer_dataframe_schema(people).name is None  # => True
infer_series_schema(people["age"]).dtype  # => DataType(int64)

####################################################
## 4. Statistics
####################################################

# infer_dataframe_statistics() and infer_series_statistics() return the
# statistics that the draft uses, as a dict.
stats = infer_dataframe_statistics(people)
stats["columns"]["age"]  # => {'dtype': DataType(int64), 'nullable': False, 'checks':
#       {'greater_than_or_equal_to': 25.0, 'less_than_or_equal_to': 47.0}}
infer_series_statistics(people["city"])  # => {'dtype': DataType(string[python]),
#                                             'nullable': False, 'checks': None, 'name':
#                                             'city'}

# pandera.schema_statistics reads the statistics of a schema. The IO
# functions use it.
# get_dataframe_schema_statistics() has no type hints. mypy needs the ignore.
final_stats = get_dataframe_schema_statistics(final)  # type: ignore[no-untyped-call]
final_stats["columns"]["age"]["checks"]  # => [{'min_value': 0, 'max_value': 120,
#     'include_min': True, 'include_max': True, 'options': {'check_name': 'in_range',
#     'raise_warning': False, 'ignore_na': True}}]

####################################################
## 5. Other libraries
####################################################

# pandera.polars.infer_schema() infers a polars DataFrameSchema.
polars_people = pl.DataFrame({"age": [25, 32, 47], "city": ["Oslo", "Rome", "Lima"]})
polars_schema = pa_pl.infer_schema(polars_people)
polars_schema.dtypes  # => {'age': DataType(Int64), 'city': DataType(String)}
polars_schema.columns["age"].checks  # => [<Check greater_than_or_equal_to:
#                                         greater_than_or_equal_to(25.0)>, <Check
#                                         less_than_or_equal_to:
#                                         less_than_or_equal_to(47.0)>]

# pandera.schema_inference.geopandas.infer_schema() infers a schema for a
# GeoDataFrame (see geopandas_part.py). pandera.xarray has infer_schema()
# for xarray objects (see xarray_part.py).

####################################################
## 6. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/schema_inference.html
# - Schema inference guide: https://pandera.readthedocs.io/en/v0.36.0/schema_inference.html

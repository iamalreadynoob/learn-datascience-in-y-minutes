"""Learn pandera IO Utilities in Y minutes.

Module: pandera 0.36.0
Part:   IO Utilities (pandera.io)

pandera.io saves a schema as YAML, JSON, or Python code, and loads it again.
Use it to keep a schema in a file next to the data, to review a schema, or
to share it with a tool that does not run Python.

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1 polars==2.1.0 pyyaml==6.0.3 black==26.10.1
    pip install ibis-framework==12.0.0
"""

import json
import tempfile
from pathlib import Path

import pandera.ibis as pa_ibis
import pandera.pandas as pa
import pandera.polars as pa_pl
from pandera.io import ibis_io, pandas_io, polars_io

schema = pa.DataFrameSchema(
    {
        "id": pa.Column(int, pa.Check.ge(1), unique=True),
        "city": pa.Column(str, pa.Check.isin(["Oslo", "Rome"]), nullable=True),
    },
    name="places",
    strict=True,
)

####################################################
## 1. YAML
####################################################

# to_yaml() returns a YAML string. It needs pyyaml.
# By default (minimal=True), it writes only the values that are not defaults.
yaml_text = pandas_io.to_yaml(schema)
print(yaml_text)
# prints:
# schema_type: dataframe
# api: pandas
# columns:
#   id:
#     dtype: int64
#     unique: true
#     greater_than_or_equal_to: 1
#   city:
#     dtype: string[python]
#     nullable: true
#     isin:
#     - Oslo
#     - Rome
# strict: true
# name: places
#

# minimal=False writes all the settings.
len(pandas_io.to_yaml(schema, minimal=False).splitlines())  # => 42

# from_yaml() reads a YAML string or a file path. It returns a schema.
# The from_* functions of pandera.io have no type hints. mypy needs the
# ignore comments.
loaded = pandas_io.from_yaml(yaml_text)  # type: ignore[no-untyped-call]
loaded.columns["id"].checks  # => [<Check greater_than_or_equal_to:
#                                 greater_than_or_equal_to(1)>]
loaded.strict  # => True

# The schema methods do the same: schema.to_yaml() and
# DataFrameSchema.from_yaml().
schema.to_yaml() == yaml_text  # => True
pa.DataFrameSchema.from_yaml(yaml_text).name  # => 'places'

# dataframe_library tells the API of the data: "pandas" (the default),
# "modin", "dask", or "pyspark.pandas".
pandas_io.to_yaml(schema, dataframe_library="dask").splitlines()[1]  # => 'api: dask'

####################################################
## 2. JSON
####################################################

# to_json() returns a JSON string. The extra keyword arguments go to
# json.dumps(), for example indent.
json_text = pandas_io.to_json(schema)
json.loads(json_text)["columns"]["id"]  # => {'dtype': 'int64', 'unique': True,
#                                            'greater_than_or_equal_to': 1}
print(pandas_io.to_json(schema, indent=2).splitlines()[1])
# prints:
#   "schema_type": "dataframe",

# from_json() reads a JSON string or a file path.
loaded_json = pandas_io.from_json(json_text)  # type: ignore[no-untyped-call]
loaded_json.columns["city"].nullable  # => True
pa.DataFrameSchema.from_json(json_text) == loaded  # => True

####################################################
## 3. Files
####################################################

# Give a path to write a file. Then the functions return None.
with tempfile.TemporaryDirectory() as folder:
    yaml_path = Path(folder) / "places.yaml"
    json_path = Path(folder) / "places.json"
    schema.to_yaml(yaml_path)
    schema.to_json(json_path)
    pa.DataFrameSchema.from_yaml(yaml_path).name  # => 'places'
    pa.DataFrameSchema.from_json(json_path).name  # => 'places'

####################################################
## 4. Python code
####################################################

# to_script() writes Python code that makes the schema. It needs black.
script = pandas_io.to_script(schema)
print(script)
# prints:
# from pandera import DataFrameSchema, Column, Check, Index, MultiIndex
#
# schema = DataFrameSchema(
#     columns={
#         "id": Column(
#             dtype="int64",
#             checks=[
#                 Check.greater_than_or_equal_to(
#                     min_value=1, raise_warning=False, ignore_na=True
#                 )
#             ],
#             unique=True,
#         ),
#         "city": Column(
#             dtype="string[python]",
#             checks=[
#                 Check.isin(
#                     allowed_values=["Oslo", "Rome"],
#                     raise_warning=False,
#                     ignore_na=True,
#                 )
#             ],
#             nullable=True,
#         ),
#     },
#     strict=True,
#     name="places",
# )
#

# The script imports from the top-level pandera package. Change it to
# pandera.pandas to avoid the FutureWarning.

# script_type="model" writes a DataFrameModel class.
model_script = str(schema.to_script(script_type="model"))
model_script.splitlines()[5]  # => 'class places(pa.DataFrameModel):'

####################################################
## 5. Polars and Ibis schemas
####################################################

# pandera.io.polars_io has the same functions for pandera.polars schemas.
polars_schema = pa_pl.DataFrameSchema({"id": pa_pl.Column(int, pa_pl.Check.ge(1))})
polars_yaml = polars_io.to_yaml(polars_schema)
polars_yaml.splitlines()[:2]  # => ['schema_type: polars_dataframe', 'api: polars']
polars_loaded = polars_io.from_yaml(polars_yaml)  # type: ignore[no-untyped-call]
polars_loaded.columns["id"].dtype  # => DataType(Int64)
polars_json = polars_io.to_json(polars_schema)
polars_from_json = polars_io.from_json(polars_json)  # type: ignore[no-untyped-call]
polars_from_json.columns["id"].checks  # => [<Check greater_than_or_equal_to:
#                                           greater_than_or_equal_to(1)>]

# pandera.io.ibis_io has the same functions for pandera.ibis schemas.
ibis_schema = pa_ibis.DataFrameSchema({"id": pa_ibis.Column(int, pa_ibis.Check.ge(1))})
ibis_yaml = ibis_io.to_yaml(ibis_schema)
ibis_yaml.splitlines()[:2]  # => ['schema_type: ibis_table', 'api: ibis']
ibis_loaded = ibis_io.from_yaml(ibis_yaml)  # type: ignore[no-untyped-call]
ibis_loaded.columns["id"].dtype  # => DataType(int64)
ibis_json = ibis_io.to_json(ibis_schema)
json.loads(ibis_json)["api"]  # => 'ibis'
ibis_from_json = ibis_io.from_json(ibis_json)  # type: ignore[no-untyped-call]
ibis_from_json.columns["id"].checks  # => [<Check greater_than_or_equal_to:
#                                         greater_than_or_equal_to(1)>]

# pandera.io.pyspark_sql_io is for pandera.pyspark schemas (see core_pyspark.py).
# from pandera.io import pyspark_sql_io; pyspark_sql_io.to_yaml(pyspark_schema)

####################################################
## 6. Limits
####################################################

# Only the built-in checks and the registered checks (see extensions.py) can
# be saved. A lambda check is lost, with a UserWarning:
# "Only registered checks may be serialized to statistics. ..."
# pandas_io.from_frictionless_schema() reads a Frictionless table schema. It
# needs "pip install pandera[frictionless]".

####################################################
## 7. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/io.html
# - Schema persistence: https://pandera.readthedocs.io/en/v0.36.0/schema_inference.html
# - Frictionless: https://pandera.readthedocs.io/en/v0.36.0/frictionless.html

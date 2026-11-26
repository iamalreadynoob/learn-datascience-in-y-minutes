"""Learn pandera Core: PySpark schemas in Y minutes.

Module: pandera 0.36.0
Part:   Core (pyspark DataFrameSchema, Column, and PysparkDataframeColumnObject)

pandera.pyspark validates pyspark.sql DataFrames. validate() does not raise an
error. It collects the errors in the df.pandera.errors attribute, so that a
production job can continue. Use the pyspark.sql data types for the columns.

Install:
    pip install pandera==0.36.0
    pip install pyspark==4.3.0 pyarrow==26.0.1 pandas==2.3.3 pyyaml==6.0.3
    # PySpark needs Java 17 or later.
"""

import json
from typing import Any, cast

import pandera.pandas as pa_pandas
import pandera.pyspark as pa
import pyspark.pandas as ps
import pyspark.sql.types as T
from pandera.api.extensions import register_check_method
from pandera.api.pyspark.types import PysparkDataframeColumnObject
from pandera.io import pyspark_sql_io
from pandera.typing.pyspark import DataFrame as PsDataFrame
from pandera.typing.pyspark import Series as PsSeries
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col

# PySpark 4.x recommends pandas < 3.0.0. With pandas 3, the import of
# pyspark.pandas gives a FutureWarning.

# Start a local Spark session. The JVM prints some log lines at the start.
spark = (
    SparkSession.builder.master("local[1]")
    .appName("pandera")
    .config("spark.ui.enabled", "false")
    .config("spark.ui.showConsoleProgress", "false")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")


def error_report(validated: DataFrame) -> dict[str, Any]:
    """Return the error report that validate() adds to the DataFrame."""
    # The type hints of pyspark do not know the pandera accessor.
    return cast("dict[str, Any]", validated.pandera.errors)


####################################################
## 1. DataFrameSchema and Column for pyspark.sql
####################################################

# Import the classes from pandera.pyspark. Use the pyspark.sql.types data types.
schema = pa.DataFrameSchema(
    {
        "id": pa.Column(T.IntegerType(), pa.Check.gt(5)),
        "product": pa.Column(T.StringType(), pa.Check.str_startswith("B")),
        "price": pa.Column(T.DoubleType(), nullable=True),
    },
    name="products",
)
schema.columns["id"]  # => <Schema Column(name=id, type=DataType(IntegerType()))>

products = spark.createDataFrame(
    [(5, "Bread", 4.4), (15, "Butter", None)],
    "id int, product string, price double",
)

####################################################
## 2. Validate and read the error report
####################################################

# validate() returns the DataFrame. It does not raise an error. The default
# is lazy=True: it collects all the errors.
validated = schema.validate(products)
type(validated).__name__  # => 'DataFrame'

# df.pandera.errors is a dict: "SCHEMA" or "DATA", then the error category.
# Read it at once. Other pyspark operations can reset it.
errors = error_report(validated)
list(errors)  # => ['DATA']
errors["DATA"]["DATAFRAME_CHECK"][0]["check"]  # => 'greater_than(5)'

# A wrong data type is a SCHEMA error.
as_long = products.withColumn("id", col("id").cast("long"))
schema_errors = error_report(schema.validate(as_long))["SCHEMA"]
schema_errors["WRONG_DATATYPE"][0]["column"]  # => 'id'

# A valid DataFrame has an empty error report.
error_report(schema.validate(products.filter(col("id") > 5)))  # => {}

# A Column validates a DataFrame alone.
pa.Column(T.StringType(), name="product").validate(products).count()  # => 2

####################################################
## 3. Schema settings
####################################################

# coerce=True casts the columns to the schema data types.
coercing = pa.DataFrameSchema({"id": pa.Column(T.LongType())}, coerce=True)
coercing.validate(products).schema["id"].dataType  # => LongType()

# strict=True reports the columns that the schema does not have.
strict = pa.DataFrameSchema({"id": pa.Column(T.IntegerType())}, strict=True)
list(error_report(strict.validate(products))["SCHEMA"])  # => ['COLUMN_NOT_IN_SCHEMA']

# unique is the only way to check unique values in pyspark. It can be slow.
unique_ids = pa.DataFrameSchema({"id": pa.Column(T.IntegerType())}, unique=["id"])
error_report(unique_ids.validate(products))  # => {}

# metadata documents the schema and the columns.
documented = pa.DataFrameSchema(
    {"id": pa.Column(T.IntegerType(), metadata={"pii": False})},
    name="products",
    metadata={"owner": "sales"},
)
documented.get_metadata()  # => {'products': {'columns': {'id': {'pii': False}},
#                               'dataframe': {'owner': 'sales'}}}

# to_structtype() and to_ddl() give the Spark schema. All the fields are
# nullable in the result.
documented.to_structtype()  # => StructType([StructField('id', IntegerType(), True)])
documented.to_ddl()  # => 'id INT'

####################################################
## 4. Custom checks with PysparkDataframeColumnObject
####################################################


# pyspark has no lambda checks. Register a check function with
# register_check_method (see extensions.py). The function gets a
# PysparkDataframeColumnObject (dataframe and column_name). It returns one bool.
@register_check_method
def max_value_check(
    pyspark_obj: PysparkDataframeColumnObject,
    *,
    max_value: int,
) -> bool:
    # For pyspark.sql, dataframe is a pyspark.sql DataFrame.
    frame = cast("DataFrame", pyspark_obj.dataframe)
    too_large = col(pyspark_obj.column_name) > max_value
    return frame.filter(too_large).limit(1).count() == 0


limited = pa.DataFrameSchema(
    {"id": pa.Column(T.IntegerType(), pa.Check.max_value_check(max_value=10))},
)
data_errors = error_report(limited.validate(products))["DATA"]
data_errors["DATAFRAME_CHECK"][0]["check"]  # => 'max_value_check'

PysparkDataframeColumnObject._fields  # => ('dataframe', 'column_name')

####################################################
## 5. DataFrameModel for pyspark.sql
####################################################


# The type annotations are pyspark.sql.types data types (see dataframe_models.py).
# The pyspark DataFrameModel is generic in its type hints. mypy needs the ignore.
class Products(pa.DataFrameModel):  # type: ignore[type-arg]
    id: T.IntegerType = pa.Field(gt=5)
    product: T.StringType = pa.Field(str_startswith="B")
    price: T.DoubleType = pa.Field(nullable=True)

    class Config:
        name = "products"
        strict = True


validated_model = cast("DataFrame", Products.validate(products))  # type: ignore[arg-type]
error_report(validated_model)["DATA"]["DATAFRAME_CHECK"][0]["column"]  # => 'id'
Products.to_ddl()  # => 'id INT,product STRING,price DOUBLE'

####################################################
## 6. Save and load a pyspark.sql schema
####################################################

# pandera.io.pyspark_sql_io has to_yaml, from_yaml, to_json, and from_json.
# The schema methods to_yaml() and from_yaml() call them (see io_utilities.py).
plain = pa.DataFrameSchema(
    {
        "id": pa.Column(T.IntegerType()),
        "price": pa.Column(T.DoubleType(), nullable=True),
    },
    name="products",
)
yaml_text = pyspark_sql_io.to_yaml(plain)
print(yaml_text)
# prints:
# schema_type: pyspark_sql_dataframe
# api: pyspark.sql
# columns:
#   id:
#     dtype: IntegerType()
#   price:
#     dtype: DoubleType()
#     nullable: true
# name: products
#
# from_yaml() and from_json() have no type hints. mypy needs the ignore.
loaded = pyspark_sql_io.from_yaml(yaml_text)  # type: ignore[no-untyped-call]
loaded.columns["id"].dtype  # => DataType(IntegerType())
plain.to_yaml() == yaml_text  # => True
json_text = pyspark_sql_io.to_json(plain)
json.loads(json_text)["columns"]["id"]  # => {'dtype': 'IntegerType()'}
loaded_json = pyspark_sql_io.from_json(json_text)  # type: ignore[no-untyped-call]
loaded_json.name  # => 'products'

# In 0.36.0, the serialization fails if a column has a check:
# pyspark_sql_io.to_yaml(schema)
# Raises TypeError: Data type '<class 'pandera.dtypes.Timestamp'>' not
# understood by Engine.

####################################################
## 7. pyspark.pandas DataFrames
####################################################

# A pyspark.pandas DataFrame uses the pandas API of pandera (pandera.pandas).
# The validation raises errors, as with pandas. pyspark.pandas has
# incomplete type hints, so mypy needs the ignore comments.
prices: Any = ps.DataFrame({"city": ["Oslo", "Rome"], "price": [8, 12]})  # type: ignore[no-untyped-call]
pandas_schema = pa_pandas.DataFrameSchema(
    {
        "city": pa_pandas.Column(str),
        "price": pa_pandas.Column(int, pa_pandas.Check.in_range(5, 20)),
    },
)
pandas_schema.validate(prices).shape  # => (2, 2)


# pandera.typing.pyspark has DataFrame, Series, and Index for pyspark.pandas.
# DataFrame[Model](...) validates the data when it makes the DataFrame.
class Prices(pa_pandas.DataFrameModel):
    city: PsSeries[str]
    price: PsSeries[int] = pa_pandas.Field(in_range={"min_value": 5, "max_value": 20})


typed_prices = PsDataFrame[Prices]({"city": ["Oslo"], "price": [8]})  # type: ignore[no-untyped-call]
typed_prices.shape  # => (1, 2)

spark.stop()

####################################################
## 8. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/core.html
# - PySpark SQL guide: https://pandera.readthedocs.io/en/v0.36.0/pyspark_sql.html
# - pyspark.pandas guide: https://pandera.readthedocs.io/en/v0.36.0/pyspark.html
# - IO utilities: https://pandera.readthedocs.io/en/v0.36.0/reference/io.html

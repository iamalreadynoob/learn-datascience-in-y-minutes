"""Learn pandera DataFrame Models in Y minutes.

Module: pandera 0.36.0
Part:   DataFrame Models

A DataFrameModel is a schema that you write as a class, like a dataclass or
a pydantic model. The annotations are the column data types, and Field()
adds the checks. Use it when you want type hints and reusable schemas.

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1 polars==2.1.0 pyarrow==26.0.1
"""

import io
from functools import partial
from typing import Annotated, ClassVar

import pandas as pd
import pandera.pandas as pa
import pandera.polars as pa_pl
import polars as pl
import pydantic
from pandera.api.dataframe.model import DataFrameModel as BaseDataFrameModel
from pandera.api.pandas.model_config import BaseConfig
from pandera.typing import DataFrame, FieldType, Index, Series
from pandera.typing.formats import Formats

sales = pd.DataFrame({"year": [2001, 2002], "month": [3, 12], "revenue": [9.5, 7.0]})

####################################################
## 1. Define and use a model
####################################################


# Each annotation is a column. A plain type (int, float, str) or
# Series[type] sets the data type. Field() adds checks and options.
class Sales(pa.DataFrameModel):
    year: int = pa.Field(gt=2000)
    month: Series[int] = pa.Field(ge=1, le=12)
    revenue: float


# validate() returns the DataFrame. Calling the class does the same.
Sales.validate(sales).shape  # => (2, 3)
isinstance(Sales(sales), pd.DataFrame)  # => True

# A class attribute gives the column name. Use it in place of a string.
Sales.year  # => 'year'
sales[Sales.revenue].tolist()  # => [9.5, 7.0]

# to_schema() gives the DataFrameSchema (see core_schemas.py).
type(Sales.to_schema()).__name__  # => 'DataFrameSchema'
Sales.to_schema().columns["month"].checks  # => [<Check greater_than_or_equal_to:
#                                               greater_than_or_equal_to(1)>, <Check
#                                               less_than_or_equal_to:
#                                               less_than_or_equal_to(12)>]

# DataFrame[Model] validates the data when it makes the DataFrame.
DataFrame[Sales]({"year": [2003], "month": [1], "revenue": [1.0]}).shape  # => (1, 3)

# empty() makes an empty DataFrame with the right columns and data types.
Sales.empty().dtypes.astype(str).tolist()  # => ['int64', 'int64', 'float64']

# pandera.api.dataframe.model.DataFrameModel is the base class of the
# model of each library.
issubclass(Sales, BaseDataFrameModel)  # => True

####################################################
## 2. Field arguments
####################################################


# The built-in checks are Field arguments: eq, ne, gt, ge, lt, le, in_range,
# isin, notin, str_contains, str_endswith, str_length, str_matches,
# str_startswith. Registered checks are also Field arguments (see
# extensions.py).
class Products(pa.DataFrameModel):
    code: str = pa.Field(str_matches=r"^[A-Z]{2}\d$", str_length={"min_value": 3})
    price: float = pa.Field(in_range={"min_value": 0, "max_value": 100})
    color: str = pa.Field(isin=["red", "blue"], notin=["green"])
    stock: int = pa.Field(ne=-1, unique=True)
    # nullable allows nulls. coerce converts the data type.
    rating: float = pa.Field(nullable=True, coerce=True)
    # title, description, and metadata document the column.
    note: str = pa.Field(
        title="Note",
        description="A free text.",
        metadata={"pii": False},
    )


products = pd.DataFrame(
    {
        "code": ["AB1", "CD2"],
        "price": [9.5, 20.0],
        "color": ["red", "blue"],
        "stock": [3, 4],
        "rating": [4, None],
        "note": ["new", "old"],
    },
)
Products.validate(products)["rating"].tolist()  # => [4.0, nan]
Products.to_schema().columns["note"].description  # => 'A free text.'

# ignore_na, raise_warning, and n_failure_cases work as in Check
# (see core_checks.py). regex=True uses the name as a regular expression.


# Use functools.partial to reuse a Field. Each attribute gets a new Field.
Normalized = partial(pa.Field, ge=0, le=1)


class Scores(pa.DataFrameModel):
    x: float = Normalized()
    y: float = Normalized()


Scores.validate(pd.DataFrame({"x": [0.5], "y": [1.0]})).shape  # => (1, 2)

####################################################
## 3. Optional and nullable columns
####################################################


# T: the column is required, and nulls are not allowed.
# FieldType[T | None]: the column is required, and nulls are allowed.
# T | None: the column is optional.
class Nullability(pa.DataFrameModel):
    required: str
    with_nulls: FieldType[float | None]
    optional: float | None


with_null = pd.DataFrame({"required": ["a", "b"], "with_nulls": [1.5, None]})
Nullability.validate(with_null).shape  # => (2, 2)
Nullability.to_schema().columns["optional"].required  # => False


# FieldType[T] tells type checkers (such as ty) that the class attribute is
# a str. Annotated[T, pa.Field(...)] puts the Field in the annotation.
# pandera also accepts FieldType[T, pa.Field(...)], but mypy rejects it.
class Inline(pa.DataFrameModel):
    age: FieldType[int] = pa.Field(ge=0, description="Age in years")
    size: Annotated[int, pa.Field(gt=0)]


Inline.to_schema().columns["age"].description  # => 'Age in years'

####################################################
## 4. Data types with parameters
####################################################


# Annotated gives the parameters of a data type, in the order of its
# constructor. dtype_kwargs gives them by name. Do not use both.
class Stamps(pa.DataFrameModel):
    utc: Series[Annotated[pd.DatetimeTZDtype, "ns", "UTC"]]
    local: Series[pd.DatetimeTZDtype] = pa.Field(
        dtype_kwargs={"unit": "ns", "tz": "EST"},
    )


Stamps.to_schema().columns["utc"].dtype  # => DataType(datetime64[ns, UTC])
Stamps.to_schema().columns["local"].dtype  # => DataType(datetime64[ns, EST])

####################################################
## 5. Index and MultiIndex
####################################################


# Index[T] annotates the index. check_name=True also checks the index name.
class ByCity(pa.DataFrameModel):
    temp: float
    city: Index[str] = pa.Field(check_name=True)


by_city = pd.DataFrame({"temp": [3.5]}, index=pd.Index(["Oslo"], name="city"))
ByCity.validate(by_city).shape  # => (1, 1)


# Two or more Index fields make a MultiIndex. Config sets its options.
class Panel(pa.DataFrameModel):
    city: Index[str]
    year: Index[int] = pa.Field(gt=2000)
    temp: float

    class Config:
        multiindex_name = "key"
        multiindex_strict = True
        multiindex_coerce = True
        multiindex_ordered = True
        multiindex_unique: ClassVar[list[str]] = ["city", "year"]


Panel.to_schema().index.names  # => ['city', 'year']

####################################################
## 6. Custom checks
####################################################


# @pa.check gets one column. @pa.dataframe_check gets the full DataFrame.
# pandera makes the methods classmethods. Add @classmethod below the
# decorator so that type checkers know it too.
class Ranges(pa.DataFrameModel):
    low: int
    high: int

    @pa.check("low", "high", name="positive")
    @classmethod
    def positive(cls, column: Series[int]) -> "pd.Series[bool]":
        return column > 0

    @pa.check("^h", regex=True)
    @classmethod
    def small(cls, column: Series[int]) -> "pd.Series[bool]":
        return column < 100

    @pa.dataframe_check
    @classmethod
    def low_le_high(cls, df: pd.DataFrame) -> "pd.Series[bool]":
        return df["low"] <= df["high"]


Ranges.validate(pd.DataFrame({"low": [1, 2], "high": [3, 4]})).shape  # => (2, 2)
try:
    Ranges.validate(pd.DataFrame({"low": [5], "high": [3]}))
except pa.errors.SchemaError as error:
    error.check  # => <Check low_le_high>


# Check arguments, such as groupby, are keyword arguments of the decorator.
class Groups(pa.DataFrameModel):
    value: int
    group: str = pa.Field(isin=["A", "B"])

    @pa.check("value", groupby="group")
    @classmethod
    def a_below_b(cls, groups: dict[str, Series[int]]) -> bool:
        return bool(groups["A"].mean() < groups["B"].mean())


Groups.validate(pd.DataFrame({"value": [1, 9], "group": ["A", "B"]})).shape  # => (2, 2)

# @pa.parser and @pa.dataframe_parser change the data before the checks
# (see parsers_and_derived_columns.py).

####################################################
## 7. Config
####################################################


# The inner class Config sets the options of the schema. BaseConfig has the
# defaults. Each name that is not an option is a registered DataFrame check.
class Strict(pa.DataFrameModel):
    year: int

    class Config:
        name = "strict_sales"
        title = "Sales"
        description = "Yearly sales."
        strict = "filter"
        coerce = True
        ordered = False
        unique = "year"
        unique_column_names = False
        add_missing_columns = False
        drop_invalid_rows = False
        metadata: ClassVar[dict[str, str]] = {"owner": "sales"}


Strict.validate(sales).columns.tolist()  # => ['year']
Strict.get_metadata()  # => {'strict_sales': {'columns': {'year': None}, 'dataframe':
#                           {'owner': 'sales'}}}
BaseConfig.strict  # => False

# Other options: dtype (one type for all columns), on_missing_columns
# (see core_schemas.py), and parser_source (see decision_parsing.py).

####################################################
## 8. Inheritance, aliases, and changes
####################################################


# A subclass adds columns and can change the columns of the parent.
class SalesWithTax(Sales):
    tax: float = pa.Field(ge=0)


list(SalesWithTax.to_schema().columns)  # => ['year', 'month', 'revenue', 'tax']


# alias sets a column name that is not a valid Python name. Checks use it.
class Yearly(pa.DataFrameModel):
    col_2020: int = pa.Field(alias=2020)

    @pa.check(2020)
    @classmethod
    def below_100(cls, column: Series[int]) -> "pd.Series[bool]":
        return column < 100


Yearly.col_2020  # => 2020
Yearly.validate(pd.DataFrame({2020: [99]})).shape  # => (1, 1)


# Override to_schema() to remove or change columns of a parent.
class SalesNoMonth(Sales):
    @classmethod
    def to_schema(cls) -> pa.DataFrameSchema:
        return super().to_schema().remove_columns(["month"])


list(SalesNoMonth.to_schema().columns)  # => ['year', 'revenue']

####################################################
## 9. Data format conversion
####################################################


# from_format reads the input of a @pa.check_types function. to_format
# writes the output (see decorators.py). Formats lists the formats.
[f.value for f in Formats]  # => ['csv', 'dict', 'json', 'feather', 'parquet', 'pickle',
#                                'json_normalize']


class FromCsv(Sales):
    class Config:
        from_format = "csv"


class ToRecords(Sales):
    class Config:
        to_format = "dict"
        to_format_kwargs: ClassVar[dict[str, str]] = {"orient": "records"}


@pa.check_types
def double(df: DataFrame[FromCsv]) -> DataFrame[ToRecords]:
    return df.assign(revenue=df["revenue"] * 2)  # type: ignore[return-value]


# The input is CSV text. The output is a list of records.
records = double(io.StringIO("year,month,revenue\n2001,3,1.5\n"))  # type: ignore[arg-type]
records  # => [{'year': 2001, 'month': 3, 'revenue': 3.0}]

####################################################
## 10. Pydantic, JSON schema, and other libraries
####################################################


# A pandera DataFrame type works as a pydantic field.
class Report(pydantic.BaseModel):
    name: str
    data: DataFrame[Sales]


Report(name="q1", data=sales).data.shape  # => (2, 3)

# A model class can also be a pydantic field (type[Sales]). pydantic then
# calls pydantic_validate(). It accepts the class or a subclass.
Sales.pydantic_validate(SalesWithTax)  # => SalesWithTax

# to_json_schema() gives a JSON schema of the columns.
# to_json_schema() has no type hints. mypy needs the ignore.
json_schema = Sales.to_json_schema()  # type: ignore[no-untyped-call]
json_schema["properties"]["year"]  # => {'type': 'array', 'items': {'type': 'integer'}}


# The polars model is in pandera.polars (see core_polars.py).
class PlSales(pa_pl.DataFrameModel):
    year: int = pa_pl.Field(gt=2000)


PlSales.validate(pl.DataFrame({"year": [2001]})).shape  # => (1, 1)

# Other models and types:
# - pandera.pyspark.DataFrameModel and pandera.typing.pyspark: core_pyspark.py.
# - pandera.geopandas.GeoDataFrameModel and pandera.typing.geopandas:
#   geopandas_part.py.
# - pandera.typing.dask and pandera.typing.modin have DataFrame, Series, and
#   Index for dask and modin. They use the pandas backend.
# - pandera.typing.fastapi.UploadFile reads and validates a file in a
#   FastAPI endpoint.
# - example() and strategy(): data_synthesis_strategies.py.
# - to_yaml(), to_json(), from_yaml(), from_json(): io_utilities.py.

####################################################
## 11. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/dataframe_models.html
# - DataFrame models: https://pandera.readthedocs.io/en/v0.36.0/dataframe_models.html
# - Data format conversion: https://pandera.readthedocs.io/en/v0.36.0/data_format_conversion.html
# - Pydantic: https://pandera.readthedocs.io/en/v0.36.0/pydantic_integration.html
# - FastAPI: https://pandera.readthedocs.io/en/v0.36.0/fastapi.html

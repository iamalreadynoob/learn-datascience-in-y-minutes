"""Learn pandera Data Types in Y minutes.

Module: pandera 0.36.0
Part:   Data Types (pandera.dtypes and pandera.engines)

pandera has its own data type classes. An engine maps the data types of a
library (numpy, pandas, pyarrow, polars) to them. Use the native types of
your library in a schema. Use the pandera types for portable schemas, for
types with parameters, and for your own data types.

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1 polars==2.1.0 pyarrow==26.0.1
"""

import dataclasses
import datetime
import enum
from collections.abc import Callable
from typing import Any, Literal, NamedTuple, TypedDict

import pandas as pd
import pandera.pandas as pa
import polars as pl
import pyarrow
import pydantic
from pandera import dtypes
from pandera.config import SILENCE_WARNING_PYDANTIC_MODEL, config_context
from pandera.engines import engine, numpy_engine, pandas_engine, polars_engine

####################################################
## 1. Library-agnostic data types (pandera.dtypes)
####################################################


# In 0.36.0, the type hints of many data type classes are incomplete. Thus
# this file calls them with make(): make(cls, **params) is cls(**params).
type PandasObject = pd.Series[Any] | pd.DataFrame


def make(
    dtype_class: Callable[..., dtypes.DataType],
    **params: object,
) -> dtypes.DataType:
    return dtype_class(**params)


# Each data type is a class. The classes form a hierarchy:
# Int is the parent of Int8, Int16, Int32, and Int64.
make(dtypes.Int64)  # => DataType(int64)
make(dtypes.Int)  # => DataType(int)
[make(c) for c in (dtypes.Int8, dtypes.Int16, dtypes.Int32)]  # => [DataType(int8),
#     DataType(int16), DataType(int32)]
unsigned = (dtypes.UInt, dtypes.UInt8, dtypes.UInt16, dtypes.UInt32, dtypes.UInt64)
[make(c) for c in unsigned]  # => [DataType(uint), DataType(uint8), DataType(uint16),
#                                  DataType(uint32), DataType(uint64)]
floats = (dtypes.Float, dtypes.Float16, dtypes.Float32, dtypes.Float64, dtypes.Float128)
[make(c) for c in floats]  # => [DataType(float), DataType(float16), DataType(float32),
#                                DataType(float64), DataType(float128)]
complexes = (dtypes.Complex, dtypes.Complex64, dtypes.Complex128, dtypes.Complex256)
[make(c) for c in complexes]  # => [DataType(complex), DataType(complex64),
#                                   DataType(complex128), DataType(complex256)]
others = (dtypes.Bool, dtypes.String, dtypes.Timedelta)
[make(c) for c in others]  # => [DataType(bool), DataType(string), DataType(timedelta)]

# DateTime is an alias of Timestamp.
dtypes.DateTime is dtypes.Timestamp  # => True

# Category and Decimal take parameters.
dtypes.Category(categories=["a", "b"], ordered=True).ordered  # => True
dtypes.Decimal(precision=10, scale=2)  # => DataType(Decimal(10, 2))

# DataType is the base class. A pandera data type works in a Column. The
# pandas engine turns it into the pandas data type.
issubclass(dtypes.Int64, dtypes.DataType)  # => True
pa.Column(make(dtypes.Int64), name="n").dtype  # => DataType(int64)

####################################################
## 2. Helper functions
####################################################

# is_subdtype() tests the hierarchy. The is_* functions test one kind.
dtypes.is_subdtype(dtypes.Int64, dtypes.Int)  # => True
int64 = pandas_engine.Engine.dtype(int)
[dtypes.is_int(int64), dtypes.is_uint(int64), dtypes.is_float(int64)]  # => [True,
#     False, False]
[
    dtypes.is_numeric(int64),
    dtypes.is_complex(int64),
    dtypes.is_bool(int64),
]  # => [True, False, False]
str_type = pandas_engine.Engine.dtype(str)
[
    dtypes.is_string(str_type),
    dtypes.is_datetime(str_type),
    dtypes.is_timedelta(str_type),
]  # => [True, False, False]
dtypes.is_category(pandas_engine.Engine.dtype("category"))  # => True


# immutable makes a frozen dataclass for your own data type (see section 9).
@dtypes.immutable
class Even(dtypes.Int):
    pass


dataclasses.is_dataclass(Even)  # => True

####################################################
## 3. The pandas engine
####################################################

# Engine.dtype() maps each pandas or numpy data type to a pandera DataType.
# The same happens when you give a type to Column.
pandas_engine.Engine.dtype("int64")  # => DataType(int64)
pandas_engine.Engine.dtype(pd.Int64Dtype())  # => DataType(Int64)
# With pyarrow installed, str maps to the pyarrow string type.
pandas_engine.Engine.dtype(str)  # => DataType(string[pyarrow])

# The pandas nullable types: BOOL, INT8 to INT64, UINT8 to UINT64, and STRING.
nullable = (
    pandas_engine.BOOL,
    pandas_engine.INT8,
    pandas_engine.INT64,
    pandas_engine.UINT64,
)
[make(c) for c in nullable]  # => [DataType(boolean), DataType(Int8), DataType(Int64),
#                                  DataType(UInt64)]
more_ints = (
    pandas_engine.INT16,
    pandas_engine.INT32,
    pandas_engine.UINT8,
    pandas_engine.UINT16,
    pandas_engine.UINT32,
)
[make(c) for c in more_ints]  # => [DataType(Int16), DataType(Int32), DataType(UInt8),
#                                   DataType(UInt16), DataType(UInt32)]

# STRING uses pyarrow storage if pyarrow is installed. NpString is the numpy
# object str. numpy_engine.Object accepts each Python object.
text_types = (pandas_engine.STRING, pandas_engine.NpString, numpy_engine.Object)
[make(c) for c in text_types]  # => [DataType(string[pyarrow]), DataType(str),
#                                    DataType(object)]

# Types with parameters.
make(pandas_engine.DateTime, unit="ns", tz="UTC")  # => DataType(datetime64[ns, UTC])
make(pandas_engine.Date)  # => DataType(date)
make(pandas_engine.Period, freq="D")  # => DataType(period[D])
make(pandas_engine.Sparse, dtype=float)  # => DataType(Sparse[float64, nan])
make(pandas_engine.Interval, subtype="int64")  # => DataType(interval[int64])
make(pandas_engine.Decimal, precision=28, scale=2)  # => DataType(Decimal(28, 2))
make(
    pandas_engine.Category,
    categories=["a", "b"],
    ordered=True,
)  # => DataType(category)

# Date checks that each value is a datetime.date. Decimal checks the scale.
dates = pa.Column(pandas_engine.Date(), name="d")
dates.validate(pd.DataFrame({"d": [datetime.date(2025, 1, 1)]})).shape  # => (1, 1)

####################################################
## 4. Enum and Literal
####################################################


# New in 0.36.0. An Enum or a Literal maps to a categorical data type. The
# members are the categories.
class Color(enum.Enum):
    red = "red"
    blue = "blue"


pandas_engine.Engine.dtype(Color)  # => DataType(category)
colors = pa.DataFrameSchema({"c": pa.Column(Color, coerce=True)})
colors.validate(pd.DataFrame({"c": ["red", "blue"]}))[
    "c"
].dtype  # => CategoricalDtype(categories=['red',
#     'blue'], ordered=False, categories_dtype=str)


class Shirts(pa.DataFrameModel):
    size: Literal["S", "M", "L"]


Shirts.to_schema().columns["size"].dtype  # => DataType(category)

# polars maps an Enum to pl.Enum.
polars_engine.Engine.dtype(Color)  # => DataType(Enum(categories=['red', 'blue']))

####################################################
## 5. Python object types
####################################################


# These types check each Python object in an object column.
class Point(TypedDict):
    x: int
    y: int


class Pair(NamedTuple):
    a: int
    b: str


python_types = pa.DataFrameSchema(
    {
        "d": pa.Column(pandas_engine.PythonDict(dict[str, int])),
        "l": pa.Column(pandas_engine.PythonList(list[int])),
        "t": pa.Column(pandas_engine.PythonTuple(tuple[int, str])),
        "td": pa.Column(pandas_engine.PythonTypedDict(Point)),
        "nt": pa.Column(pandas_engine.PythonNamedTuple(Pair)),
    },
)
objects = pd.DataFrame(
    {
        "d": [{"a": 1}],
        "l": [[1, 2]],
        "t": [(1, "x")],
        "td": [{"x": 1, "y": 2}],
        "nt": [Pair(1, "x")],
    },
)
python_types.validate(objects).shape  # => (1, 5)


# PydanticModel validates each row with a pydantic model. Use it at the
# DataFrame level, with coerce=True.
class Row(pydantic.BaseModel):
    name: str
    age: int


# It checks each row in Python, so it logs a warning about the speed. Silence
# the warning with SILENCE_WARNING_PYDANTIC_MODEL=true, or in the
# configuration (see configuration.py).
rows = pa.DataFrameSchema(dtype=pandas_engine.PydanticModel(Row), coerce=True)
with config_context(silenced_warnings=[SILENCE_WARNING_PYDANTIC_MODEL]):
    rows.validate(pd.DataFrame({"name": ["Ann"], "age": [31]})).shape  # => (1, 2)

####################################################
## 6. Pyarrow data types
####################################################

# New in 0.20.0. A pandas column can use pyarrow storage (pd.ArrowDtype).
# The pandas engine maps each pyarrow type to an Arrow* data type.
pandas_engine.Engine.dtype(
    pd.ArrowDtype(pyarrow.int64()),
)  # => DataType(int64[pyarrow])
arrow_schema = pa.DataFrameSchema(
    {
        "n": pa.Column(pd.ArrowDtype(pyarrow.int64())),
        "s": pa.Column(make(pandas_engine.ArrowString)),
        "ts": pa.Column(make(pandas_engine.ArrowTimestamp, unit="s")),
    },
)
arrow_frame = pd.DataFrame(
    {
        "n": pd.Series([1, 2], dtype="int64[pyarrow]"),
        "s": pd.Series(["a", "b"], dtype=pd.ArrowDtype(pyarrow.string())),
        "ts": pd.Series([0, 1], dtype=pd.ArrowDtype(pyarrow.timestamp("s"))),
    },
)
arrow_schema.validate(arrow_frame).dtypes.astype(str).tolist()  # => ['int64[pyarrow]',
#     'string[pyarrow]', 'timestamp[s][pyarrow]']

# The other Arrow types: ArrowBool, ArrowInt8 to ArrowInt64, ArrowUInt8 to
# ArrowUInt64, ArrowFloat16, ArrowFloat32, ArrowFloat64, ArrowDecimal128,
# ArrowDictionary, ArrowList, ArrowStruct, ArrowNull, ArrowDate32,
# ArrowDate64, ArrowDuration, ArrowTime32, ArrowTime64, ArrowBinary,
# ArrowLargeBinary, and ArrowLargeString.
arrow_types = (
    pandas_engine.ArrowBool,
    pandas_engine.ArrowFloat64,
    pandas_engine.ArrowDate32,
)
[
    make(c) for c in arrow_types
]  # => [DataType(bool[pyarrow]), DataType(double[pyarrow]),
#                                     DataType(date32[day][pyarrow])]
pandas_engine.ArrowList(pyarrow.int64())  # => DataType(list<item: int64>[pyarrow])

####################################################
## 7. The polars engine
####################################################

# polars_engine maps the polars data types. Python types work too.
polars_engine.Engine.dtype(pl.Int64)  # => DataType(Int64)
polars_engine.Engine.dtype(int)  # => DataType(Int64)
polars_engine.Engine.dtype(pl.List(pl.String))  # => DataType(List(String))
polars_names = [
    "Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64",
    "Float32", "Float64", "Decimal", "Date", "DateTime", "Time", "Timedelta",
    "Array", "List", "Struct", "Bool", "String", "Enum", "Categorical",
    "Category", "Binary", "Null", "Object",
]  # fmt: skip
all(hasattr(polars_engine, name) for name in polars_names)  # => True

# DateTime(time_zone_agnostic=True) accepts each time zone (see core_polars.py).
polars_engine.DateTime(time_zone_agnostic=True).time_zone_agnostic  # => True

# Category is a pandera type: it checks that the values are in the list.
polars_engine.Category(categories=["a", "b"]).categories  # => ('a', 'b')

####################################################
## 8. Engines
####################################################

# engine.Engine is the metaclass of each engine. numpy_engine.Engine and
# pandas_engine.Engine are for pandas data.
type(pandas_engine.Engine) is engine.Engine  # => True
numpy_engine.Engine.dtype("float32")  # => DataType(float32)
len(pandas_engine.Engine.get_registered_dtypes()) > 50  # => True

# Other engines:
# - pandera.engines.geopandas_engine.Geometry: see geopandas_part.py.
# - pandera.engines.pyspark_engine.Engine: the pyspark.sql types (see
#   core_pyspark.py).
# - pandera.engines.xarray_engine.Engine and DataType: see xarray_part.py.
# - pandera.engines.narwhals_engine: see narwhals_backend.py.

####################################################
## 9. Your own data type
####################################################


# register_dtype() adds a data type to an engine. equivalents are the
# native types that map to it. check() and coerce() change the behavior.
@pandas_engine.Engine.register_dtype(equivalents=["literal_int"])
@dtypes.immutable
class LiteralInt(pandas_engine.INT64):
    def coerce(self, data_container: PandasObject) -> PandasObject:
        return data_container.map(len).astype("Int64")


pandas_engine.Engine.dtype("literal_int")  # => DataType(Int64)
words = pa.DataFrameSchema({"w": pa.Column("literal_int", coerce=True)})
words.validate(pd.DataFrame({"w": ["abc", "de"]}))["w"].tolist()  # => [3, 2]

####################################################
## 10. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/dtypes.html
# - Data type validation: https://pandera.readthedocs.io/en/v0.36.0/dtype_validation.html
# - Custom data types: https://pandera.readthedocs.io/en/v0.36.0/dtypes.html
# - PyArrow: https://pandera.readthedocs.io/en/v0.36.0/pyarrow.html

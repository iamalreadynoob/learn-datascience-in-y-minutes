"""Learn pandera Xarray in Y minutes.

Module: pandera 0.36.0
Part:   Xarray (pandera.xarray)

pandera.xarray validates xarray DataArray, Dataset, and DataTree objects. A
schema checks the data type, the dimension names and sizes, the coordinates,
the attributes, and the values. Use it for labelled N-dimensional data, for
example climate or sensor grids.

Install:
    pip install pandera==0.36.0
    pip install xarray==2026.9.0 numpy==2.5.5 pandas==3.1.1
    pip install pyyaml==6.0.3 hypothesis==6.170.17
"""

import random
import tempfile

import hypothesis
import numpy as np
import pandera.xarray as pa
import xarray as xr
from hypothesis import settings
from hypothesis.configuration import set_hypothesis_home_dir
from pandera.api.xarray.base import (
    BaseDataArraySchema,
    BaseDatasetSchema,
    BaseDataTreeSchema,
)
from pandera.api.xarray.model_config import (
    DataArrayConfig,
    DatasetConfig,
    DataTreeConfig,
)
from pandera.api.xarray.types import (
    XARRAY_CHECK_OBJECT_TYPES,
    XarrayCheckObjects,
    XarrayData,
)
from pandera.config import ValidationDepth, ValidationScope
from pandera.engines import xarray_engine
from pandera.strategies import xarray_strategies
from pandera.typing.xarray import (
    Coordinate,
    DataArray,
    Dataset,
    DataTree,
    XarrayAnnotationBase,
)

temps = xr.DataArray(
    np.linspace(0.0, 30.0, 6).reshape(2, 3),
    dims=("x", "y"),
    coords={"x": [0.0, 1.0], "y": [10.0, 20.0, 30.0]},
    name="temperature",
    attrs={"units": "degC", "standard_name": "air_temperature"},
)

####################################################
## 1. DataArraySchema
####################################################

# dtype, dims (in order), sizes or shape, name, and attrs are the main
# arguments. None in dims or shape matches each value.
schema = pa.DataArraySchema(
    dtype=np.float64,
    dims=("x", "y"),
    sizes={"x": 2, "y": None},
    name="temperature",
    attrs={"units": "degC"},
    checks=pa.Check.in_range(-50, 60),
)
schema.validate(temps).shape  # => (2, 3)
pa.DataArraySchema(dims=("x", None), shape=(2, 3)).validate(temps).ndim  # => 2

# A wrong dimension raises SchemaError.
try:
    pa.DataArraySchema(dims=("x", "y", "z")).validate(temps)
except pa.errors.SchemaError as error:
    error.reason_code  # => <SchemaErrorReason.MISMATCH_INDEX: 'mismatch_index'>

# coerce=True converts the data type. nullable=False (the default) fails on
# NaN values.
as_int = xr.DataArray(np.array([1, 2]), dims="x")
pa.DataArraySchema(dtype="float32", coerce=True).validate(
    as_int,
).dtype  # => dtype('float32')
with_nan = xr.DataArray(np.array([1.0, np.nan]), dims="x")
pa.DataArraySchema(nullable=True).validate(with_nan).size  # => 2

# coords takes Coordinate components, or a list of names that must exist.
# strict_coords=True fails on other coordinates. strict_attrs works the same
# for attrs. chunked and array_type check dask-backed or other arrays.
with_coords = pa.DataArraySchema(
    coords={"x": pa.Coordinate(dtype=np.float64, dimension=True), "y": pa.Coordinate()},
    strict_coords=True,
)
with_coords.validate(temps).name  # => 'temperature'
pa.DataArraySchema(coords=["x", "y"], chunked=False).validate(
    temps,
).name  # => 'temperature'

####################################################
## 2. Checks for xarray
####################################################

# The built-in checks work on the values. The xarray checks test the
# structure and the metadata.
structure = pa.DataArraySchema(
    checks=[
        pa.Check.has_dims(("x", "y")),
        pa.Check.has_coords(("x",)),
        pa.Check.has_attrs({"units": "degC"}),
        pa.Check.ndim(2),
        pa.Check.dim_size("y", 3),
        pa.Check.is_monotonic("x"),
        pa.Check.no_duplicates_in_coord("y"),
        pa.Check.cf_standard_name("air_temperature"),
        pa.Check.cf_units("degC"),
    ],
)
structure.validate(temps).shape  # => (2, 3)

# has_encoding() checks da.encoding. cf_has_cell_methods() checks the
# "cell_methods" attribute. cf_has_standard_names() needs cf_xarray.
encoded = xr.DataArray(np.ones(2), dims="x")
encoded.encoding = {"_FillValue": -999.0}
pa.DataArraySchema(checks=pa.Check.has_encoding({"_FillValue": -999.0})).validate(
    encoded,
).size  # => 2
monthly = xr.DataArray(np.ones(2), dims="t", attrs={"cell_methods": "t: mean"})
pa.DataArraySchema(checks=pa.Check.cf_has_cell_methods("t: mean")).validate(
    monthly,
).size  # => 2

# A custom check gets the DataArray. It returns a bool or a boolean array.
pa.DataArraySchema(checks=pa.Check(lambda da: float(da.max()) < 100)).validate(
    temps,
).size  # => 6

# A Parser changes the data before the checks.
clip = pa.DataArraySchema(parsers=pa.Parser(lambda da: da.clip(min=5)))
float(clip.validate(temps).min())  # => 5.0

####################################################
## 3. DatasetSchema and DataVar
####################################################

weather = xr.Dataset(
    {
        "temperature": temps,
        "pressure": (("x", "y"), np.full((2, 3), 1013.0)),
    },
    attrs={"source": "station"},
)

# DataVar describes one data variable. It has the DataArraySchema arguments,
# and also required, alias, regex, default, aligned_with, and
# broadcastable_with.
dataset_schema = pa.DatasetSchema(
    data_vars={
        "temperature": pa.DataVar(dtype=np.float64, dims=("x", "y")),
        "pressure": pa.DataVar(dtype=np.float64, aligned_with=("temperature",)),
        "humidity": pa.DataVar(required=False),
    },
    coords={"x": pa.Coordinate(dtype=np.float64)},
    dims=("x", "y"),
    attrs={"source": "station"},
    strict=True,
)
list(dataset_schema.validate(weather).data_vars)  # => ['temperature', 'pressure']

# strict=True fails on data variables that the schema does not have.
try:
    dataset_schema.validate(weather.assign(wind=temps))
except pa.errors.SchemaError as error:
    error.reason_code  # => <SchemaErrorReason.COLUMN_NOT_IN_SCHEMA:
    #                       'column_not_in_schema'>

# A Dataset-level check gets the full Dataset.
positive_pressure = pa.DatasetSchema(
    checks=pa.Check(lambda ds: bool((ds["pressure"] > 0).all())),
)
positive_pressure.validate(weather).sizes["y"]  # => 3

####################################################
## 4. DataTreeSchema
####################################################

# DataTreeSchema validates a tree of datasets. children maps a path to a
# DatasetSchema or another DataTreeSchema. dataset validates the root node.
tree = xr.DataTree.from_dict(
    {
        "/": xr.Dataset(attrs={"conventions": "CF-1.8"}),
        "/surface": xr.Dataset({"t": ("x", np.ones(3))}),
        "/surface/daily": xr.Dataset({"rmse": ("x", np.ones(3))}),
    },
)
tree_schema = pa.DataTreeSchema(
    attrs={"conventions": "CF-1.8"},
    children={
        "surface": pa.DatasetSchema(data_vars={"t": pa.DataVar(dtype=np.float64)}),
        "surface/daily": pa.DatasetSchema(data_vars={"rmse": pa.DataVar()}),
    },
    dataset=pa.DatasetSchema(),
    strict=False,
)
sorted(tree_schema.validate(tree).children)  # => ['surface']

####################################################
## 5. Models
####################################################


# DataArrayModel: the "data" field is the array. Coordinate[T] fields are
# coordinates. Config sets the DataArraySchema options.
class Temperature(pa.DataArrayModel):
    data: np.float64 = pa.Field(ge=-50, le=60)
    x: Coordinate[np.float64]
    y: Coordinate[np.float64]

    class Config(DataArrayConfig):
        dims = ("x", "y")
        name = "temperature"


Temperature.validate(temps).shape  # => (2, 3)
Temperature.x  # => 'x'


# DatasetModel: each field is a data variable. Field() takes dims, sizes,
# shape, aligned_with, and broadcastable_with.
class Weather(pa.DatasetModel):
    temperature: np.float64 = pa.Field(dims=("x", "y"))
    pressure: np.float64 = pa.Field(dims=("x", "y"), gt=0)
    x: Coordinate[np.float64]

    class Config(DatasetConfig):
        strict = False


list(Weather.validate(weather).data_vars)  # => ['temperature', 'pressure']
type(Weather.to_schema()).__name__  # => 'DatasetSchema'


# DataTreeModel: each field is a child node (a DatasetModel).
class Surface(pa.DatasetModel):
    t: np.float64


class Tree(pa.DataTreeModel):
    surface: Surface

    class Config(DataTreeConfig):
        attrs = {"conventions": "CF-1.8"}  # noqa: RUF012


sorted(Tree.validate(tree).children)  # => ['surface']

####################################################
## 6. Decorators and typing
####################################################


# pandera.typing.xarray has DataArray[Model], Dataset[Model], and
# DataTree[Model] for check_types (see decorators.py).
@pa.check_types
def warm(da: DataArray[Temperature]) -> DataArray[Temperature]:
    return da + 1


# For mypy, a plain DataArray is not a DataArray[Model]. Thus the call needs
# an ignore comment.
warmer = warm(temps)  # type: ignore[arg-type]
float(warmer.max())  # => 31.0
issubclass(Dataset, XarrayAnnotationBase)  # => True
issubclass(DataTree, XarrayAnnotationBase)  # => True

# check_input, check_output, and check_io take xarray schemas too.
pa.check_input(schema)(lambda da: da.sum())(temps).item()  # => 90.0

####################################################
## 7. Types, depth, and base classes
####################################################

# XarrayData is the object that a check backend gets. XarrayCheckObjects is
# the same three types.
XARRAY_CHECK_OBJECT_TYPES  # => (<class 'xarray.core.dataarray.DataArray'>, <class
#                               'xarray.core.dataset.Dataset'>, <class
#                               'xarray.core.datatree.DataTree'>)
XarrayData._fields  # => ('obj', 'key')
XarrayCheckObjects == XARRAY_CHECK_OBJECT_TYPES  # => True

# get_validation_depth() gives the depth that pandera uses for an object.
# A dask-backed (lazy) array gets SCHEMA_ONLY. Numpy data gets SCHEMA_AND_DATA.
pa.get_validation_depth(temps)  # => <ValidationDepth.SCHEMA_AND_DATA:
#                                    'SCHEMA_AND_DATA'>
(ValidationDepth.SCHEMA_ONLY.value, ValidationScope.DATA.value)  # => ('SCHEMA_ONLY',
#     'data')

# The base classes of the schemas.
isinstance(schema, BaseDataArraySchema)  # => True
isinstance(dataset_schema, BaseDatasetSchema)  # => True
isinstance(tree_schema, BaseDataTreeSchema)  # => True

# xarray_engine maps numpy data types.
xarray_engine.Engine.dtype(np.float64)  # => DataType(float64)
isinstance(xarray_engine.Engine.dtype("int32"), xarray_engine.DataType)  # => True

####################################################
## 8. Inference and IO
####################################################

# infer_schema() makes a draft schema from an object.
inferred = pa.infer_schema(temps)
type(inferred).__name__  # => 'DataArraySchema'
inferred.dims  # => ('x', 'y')

# to_yaml(), from_yaml(), to_json(), and from_json() save and load a schema.
yaml_text = pa.to_yaml(schema)
yaml_text.splitlines()[0]  # => 'schema_type: data_array'
# from_yaml() and from_json() have no type hints. mypy needs the ignore.
from_yaml = pa.from_yaml(yaml_text)  # type: ignore[no-untyped-call]
from_yaml.dims  # => ('x', 'y')
from_json = pa.from_json(pa.to_json(dataset_schema))  # type: ignore[no-untyped-call]
from_json.strict  # => True

####################################################
## 9. Hypothesis strategies
####################################################

# The strategies make random xarray objects that pass a schema. Keep the
# hypothesis cache in a temporary folder, and seed the search.
hypothesis_home = tempfile.TemporaryDirectory()
set_hypothesis_home_dir(hypothesis_home.name)


def smallest(
    strategy: hypothesis.strategies.SearchStrategy[xr.DataArray],
) -> xr.DataArray:
    """Return the smallest example of a strategy. The result is always the same."""
    return hypothesis.find(
        strategy,
        lambda _: True,
        settings=settings(database=None),
        random=random.Random(0),
    )


smallest(xarray_strategies.data_array_schema_strategy(schema)).shape  # => (2, 3)
smallest(
    xarray_strategies.data_array_strategy(dtype=np.int64, dims=("x",), size=3),
).values.tolist()  # => [0, 0, 0]
smallest(xarray_strategies.xarray_dtype_strategy(np.float64))  # => np.float64(0.0)
small_ds = hypothesis.find(
    xarray_strategies.dataset_strategy(
        data_vars={"a": {"dtype": np.int64, "dims": ("x",)}},
        size=2,
    ),
    lambda _: True,
    settings=settings(database=None),
    random=random.Random(0),
)
list(small_ds.data_vars)  # => ['a']
dataset_schema_data = hypothesis.find(
    xarray_strategies.dataset_schema_strategy(
        pa.DatasetSchema(data_vars={"a": pa.DataVar(dtype=np.int64, dims=("x",))}),
        size=2,
    ),
    lambda _: True,
    settings=settings(database=None),
    random=random.Random(0),
)
dataset_schema_data["a"].shape  # => (2,)
hypothesis_home.cleanup()

####################################################
## 10. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/xarray.html
# - Xarray guide: https://pandera.readthedocs.io/en/v0.36.0/xarray_guide/index.html
# - CF conventions: https://pandera.readthedocs.io/en/v0.36.0/xarray_guide/cf_conventions.html

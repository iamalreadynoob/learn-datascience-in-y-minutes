"""Learn pandera GeoPandas in Y minutes.

Module: pandera 0.36.0
Part:   GeoPandas (pandera.geopandas)

pandera.geopandas validates geopandas GeoDataFrames and GeoSeries. It has the
full pandera.pandas API, and also GeoDataFrameSchema and GeoDataFrameModel.
Their validate() returns a GeoDataFrame. Use them for geospatial data.

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1 geopandas==1.2.0 shapely==2.2.0 pyproj==3.8.0
"""

import geopandas as gpd
import pandas as pd
import pandera.geopandas as pg
from pandera.engines.geopandas_engine import Geometry
from pandera.schema_inference.geopandas import infer_schema
from pandera.typing import Series
from pandera.typing.geopandas import GeoDataFrame, GeoSeries
from shapely.geometry import Point, Polygon

square = Polygon(((0, 0), (0, 1), (1, 1), (1, 0)))
other_square = Polygon(((0, 0), (0, -1), (-1, -1), (-1, 0)))
regions = gpd.GeoDataFrame({"geometry": [square, other_square], "region": ["NA", "SA"]})

####################################################
## 1. GeoDataFrameSchema
####################################################

# pandera.geopandas has the full pandera.pandas API. Column("geometry") or
# Column(Geometry) checks that the column has shapes.
schema = pg.GeoDataFrameSchema(
    {
        "geometry": pg.Column("geometry"),
        "region": pg.Column(str, pg.Check.isin(["NA", "SA"])),
    },
)
type(schema.validate(regions)).__name__  # => 'GeoDataFrame'

# GeoDataFrameSchema returns a GeoDataFrame, also for a plain pandas input.
# In a plain DataFrame, the shapes have the object type. coerce=True converts
# them. DataFrameSchema keeps the input type.
plain = pd.DataFrame({"geometry": [square], "region": ["NA"]})
coercing = pg.GeoDataFrameSchema(
    {"geometry": pg.Column("geometry", coerce=True), "region": pg.Column(str)},
)
type(coercing.validate(plain)).__name__  # => 'GeoDataFrame'
type(
    pg.DataFrameSchema({"region": pg.Column(str)}).validate(plain),
).__name__  # => 'DataFrame'

# A column with other values fails the geometry data type.
try:
    schema.validate(pd.DataFrame({"geometry": ["a", "b"], "region": ["NA", "SA"]}))
except pg.errors.SchemaError as error:
    error.reason_code  # => <SchemaErrorReason.WRONG_DATATYPE: 'wrong_dtype'>

####################################################
## 2. The Geometry data type
####################################################

# Geometry(crs=...) also checks the coordinate reference system (CRS).
wgs84 = pg.GeoDataFrameSchema({"geometry": pg.Column(Geometry(crs="EPSG:4326"))})
points = gpd.GeoDataFrame({"geometry": [Point(10.7, 59.9)]}, crs="EPSG:4326")
wgs84.validate(points).crs.to_string()  # => 'EPSG:4326'
# In 0.36.0, a wrong CRS raises TypeError, not SchemaError.
try:
    wgs84.validate(points.to_crs("EPSG:3857"))
except TypeError as error:
    str(error)  # => 'CRS mismatch; actual EPSG:3857, expected EPSG:4326'

# coerce=True sets the CRS of shapes that have no CRS, or converts the CRS.
to_wgs84 = pg.GeoDataFrameSchema(
    {"geometry": pg.Column(Geometry(crs="EPSG:4326"), coerce=True)},
)
to_wgs84.validate(points.to_crs("EPSG:3857")).crs.to_string()  # => 'EPSG:4326'
Geometry(crs="EPSG:4326").crs  # => 'EPSG:4326'

# The geopandas GeometryDtype also works as the data type.
pg.DataFrameSchema({"geometry": pg.Column(gpd.array.GeometryDtype())}).validate(
    regions,
).shape  # => (2, 2)

# Checks get a GeoSeries. Use the geopandas methods in a custom check.
inside = pg.Check(lambda geoms: geoms.area <= 1, name="small_area")
area_schema = pg.GeoDataFrameSchema({"geometry": pg.Column("geometry", inside)})
area_schema.validate(regions).shape  # => (2, 2)

####################################################
## 3. GeoDataFrameModel and the typing module
####################################################


# GeoSeries[Geometry] annotates a geometry column. A bare GeoSeries also
# works, but mypy wants the type argument. GeoDataFrameModel.validate()
# returns a GeoDataFrame.
class Regions(pg.GeoDataFrameModel):
    geometry: GeoSeries[Geometry]
    region: Series[str]

    class Config:
        coerce = True


type(Regions.validate(plain)).__name__  # => 'GeoDataFrame'
type(Regions.empty()).__name__  # => 'GeoDataFrame'
type(Regions.to_schema()).__name__  # => 'GeoDataFrameSchema'


# GeoDataFrame[Model] validates the data when it makes the GeoDataFrame.
# It works with DataFrameModel and with GeoDataFrameModel.
class Places(pg.DataFrameModel):
    geometry: GeoSeries[Geometry]
    name: Series[str]


places = GeoDataFrame[Places]({"geometry": [Point(0, 0)], "name": ["origin"]})
type(places).__name__  # => 'GeoDataFrame'

# The decorators work with GeoDataFrame[Model] (see decorators.py).
# example() and strategy() make shapes too (see data_synthesis_strategies.py).

####################################################
## 4. Schema inference
####################################################

# pandera.schema_inference.geopandas.infer_schema() infers a
# GeoDataFrameSchema from a GeoDataFrame.
inferred = infer_schema(points)
type(inferred).__name__  # => 'GeoDataFrameSchema'
inferred.dtypes  # => {'geometry': DataType(geometry)}

####################################################
## 5. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/geopandas.html
# - GeoPandas guide: https://pandera.readthedocs.io/en/v0.36.0/geopandas.html
# - Data types: https://pandera.readthedocs.io/en/v0.36.0/reference/dtypes.html

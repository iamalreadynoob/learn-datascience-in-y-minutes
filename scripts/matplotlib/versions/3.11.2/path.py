"""Learn matplotlib.path in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.path

matplotlib.path gives Path: a series of vertices and codes that describe
lines and curves. Each shape that matplotlib draws is a Path. Use Path to
draw your own shapes with PathPatch, to test if points are inside a shape,
and to make markers.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.path import Path, get_path_collection_extents
from matplotlib.transforms import Affine2D, Bbox, IdentityTransform

####################################################
## 1. Vertices and codes
####################################################

# A Path has vertices (an (n, 2) array) and codes. MOVETO starts a new
# part, LINETO draws a line, CURVE3 and CURVE4 draw Bezier curves, and
# CLOSEPOLY closes the shape.
vertices = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]
codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]
square = Path(vertices, codes)
np.shape(square.vertices), square.codes  # => ((5, 2), array([ 1, 2, 2, 2, 79],
#                                         dtype=uint8))
Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE4, Path.CLOSEPOLY, Path.STOP  # =>
#     (np.uint8(1), np.uint8(2), np.uint8(3), np.uint8(4), np.uint8(79), np.uint8(0))

# With no codes, the path is a line through all the vertices.
Path([(0, 0), (1, 1)]).codes is None  # => True

# NUM_VERTICES_FOR_CODE gives the number of vertices for each code.
Path.NUM_VERTICES_FOR_CODE[Path.CURVE4]  # => 3

# Draw a path with PathPatch.
fig, ax = plt.subplots()
ax.add_patch(PathPatch(square, facecolor="tab:blue", alpha=0.5))
ax.set_xlim(-1, 2)
ax.set_ylim(-1, 2)
plt.close(fig)

####################################################
## 2. Tests and extents
####################################################

# contains_point() and contains_points() test points. radius adds a
# margin.
square.contains_point((0.5, 0.5)), square.contains_point((2, 2))  # => (True, False)
square.contains_points([(0.5, 0.5), (1.5, 0.5)])  # => array([ True, False])

# contains_path(), intersects_path(), and intersects_bbox() compare
# shapes.
small = Path([(0.2, 0.2), (0.4, 0.2), (0.4, 0.4), (0.2, 0.2)])
square.contains_path(small)  # => True
square.intersects_path(Path([(0.5, -1), (0.5, 2)]))  # => True
square.intersects_bbox(Bbox.from_bounds(0.5, 0.5, 2, 2))  # => True

# get_extents() returns the Bbox of the path.
square.get_extents().bounds  # => (np.float64(0.0), np.float64(0.0), np.float64(1.0),
#                                 np.float64(1.0))

# get_path_collection_extents() returns the Bbox of many paths with
# offsets.
get_path_collection_extents(
    IdentityTransform(),
    [square],
    [Affine2D()],
    [(0, 0), (5, 5)],
    Affine2D(),
).bounds  # => (np.float64(0.0), np.float64(0.0), np.float64(6.0), np.float64(6.0))

####################################################
## 3. Transform and change paths
####################################################

# transformed() returns a new path with a transform applied.
moved = square.transformed(Affine2D().scale(2).translate(1, 0))
np.asarray(moved.vertices)[2]  # => array([3., 2.])

# interpolated() adds steps - 1 points on each segment.
np.shape(Path([(0, 0), (1, 0)]).interpolated(4).vertices)[0]  # => 5

# cleaned() removes NaN values and simplifies. to_polygons() returns a list
# of closed polygons.
Path([(0, 0), (np.nan, np.nan), (1, 1)]).cleaned(remove_nans=True).codes  # => array([1,
#     1, 0], dtype=uint8)
len(square.to_polygons())  # => 1

# clip_to_bbox() clips the path to a box.
square.clip_to_bbox(Bbox.from_bounds(0, 0, 0.5, 0.5)).get_extents().bounds  # =>
#     (np.float64(0.0), np.float64(0.0), np.float64(0.5), np.float64(0.5))

# iter_segments() returns (vertices, code) pairs. iter_bezier() returns
# BezierSegment objects.
[int(code) for _, code in square.iter_segments()]  # => [1, 2, 2, 2, 79]
degrees = [segment.degree for segment, _ in square.iter_bezier()]  # type: ignore[misc, has-type]
degrees  # => [0, 1, 1, 1, 1]

# make_compound_path() joins paths. make_compound_path_from_polys() makes
# one path from many polygons.
np.shape(Path.make_compound_path(square, small).vertices)[0]  # => 9
polys = np.array([[[0, 0], [1, 0], [1, 1]], [[2, 2], [3, 2], [3, 3]]])
np.shape(Path.make_compound_path_from_polys(polys).vertices)[0]  # => 8

# copy() and deepcopy() copy a path. readonly paths (such as the unit
# shapes) raise an error if you change them.
square.copy() is not square, Path.unit_circle().readonly  # => (True, True)
square.deepcopy().vertices is not square.vertices  # => True

# should_simplify and simplify_threshold control the simplification of
# long paths at draw time. code_type is the dtype of codes.
square.should_simplify, square.simplify_threshold, Path.code_type  # => (False,
#     0.111111111111, <class 'numpy.uint8'>)

####################################################
## 4. Unit shapes
####################################################

# The class methods make standard shapes.
(
    np.shape(Path.unit_rectangle().vertices)[0],
    np.shape(Path.unit_circle().vertices)[0],
)  # => (5, 26)
np.shape(Path.unit_regular_polygon(5).vertices)[0]  # => 6
np.shape(Path.unit_regular_star(5, 0.5).vertices)[0]  # => 11
np.shape(Path.unit_regular_asterisk(4).vertices)[0]  # => 9
np.shape(Path.unit_circle_righthalf().vertices)[0]  # => 14

# circle(), arc(), and wedge() make other shapes. hatch() makes a hatch
# pattern.
Path.circle(center=(1, 1), radius=2).get_extents().bounds  # => (np.float64(-1.0),
#     np.float64(-1.0), np.float64(4.0), np.float64(4.0))
(
    np.shape(Path.arc(0, 90).vertices)[0],
    np.shape(Path.wedge(0, 90).vertices)[0],
)  # => (7, 10)
np.shape(Path.hatch("/", density=4).vertices)[0]  # => 10

####################################################
## 5. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/path_api.html
# - Path tutorial: https://matplotlib.org/3.11.2/users/explain/artists/paths.html

"""Learn matplotlib.collections in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.collections

A Collection draws many similar shapes as one artist. It is much faster than
one artist for each shape. scatter() makes a PathCollection, pcolormesh()
makes a QuadMesh, and LineCollection draws many lines. Use collections for
large numbers of lines, polygons, or markers.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import collections
from matplotlib.patches import Circle, Rectangle
from matplotlib.path import Path
from matplotlib.tri import Triangulation

####################################################
## 1. LineCollection
####################################################

# LineCollection draws many lines. Each segment is a list of (x, y) points.
# colors, linewidths, and linestyles can be one value or one for each line.
fig, ax = plt.subplots()
segments = [[(0, 0), (1, 1)], [(0, 1), (1, 0), (2, 1)]]
lines = collections.LineCollection(segments, colors=["red", "blue"], linewidths=[1, 3])
ax.add_collection(lines)
len(lines.get_segments()), lines.get_linewidth()  # => (2, [np.int64(1), np.int64(3)])

# set_segments() changes the lines. get_colors() returns RGBA colors.
lines.set_segments([[(0, 0), (2, 2)]])
lines.get_colors()[0]  # => array([1., 0., 0., 1.])

# Give array and cmap to color the lines by values.
valued = collections.LineCollection(
    segments,
    array=np.array([1.0, 2.0]),
    cmap="viridis",
)
valued.get_array()  # => masked_array(data=[1., 2.],
#                                     mask=False,
#                               fill_value=1e+20)

# get_gapcolor() and set_gapcolor() color the gaps of dashed lines.
valued.set_linestyle("--")
valued.set_gapcolor("yellow")
valued.get_gapcolor()  # => array([[1., 1., 0., 1.]])
plt.close(fig)

####################################################
## 2. Polygon and patch collections
####################################################

# PolyCollection draws polygons. Each polygon is a list of vertices.
fig, ax = plt.subplots()
squares = collections.PolyCollection(
    [[(0, 0), (1, 0), (1, 1), (0, 1)], [(2, 0), (3, 0), (3, 1)]],
    facecolors=["tab:blue", "tab:orange"],
    edgecolors="black",
)
ax.add_collection(squares)
len(squares.get_paths())  # => 2
squares.set_verts([[(0, 0), (2, 0), (1, 2)]])
np.shape(squares.get_paths()[0].vertices)  # => (4, 2)

# PatchCollection draws patches. match_original=True keeps their colors.
# A PatchCollection with a label shows in the legend (new in 3.11).
patches = collections.PatchCollection(
    [Circle((0.5, 0.5), 0.2), Rectangle((1, 1), 0.5, 0.5)],
    facecolor="green",
    label="shapes",
)
ax.add_collection(patches)
ax.legend().get_texts()[0].get_text()  # => 'shapes'

# hatch and hatchcolor fill with a pattern. hatchcolor is new in 3.11.
patches.set_hatch("x")
patches.set_hatchcolor("red")
patches.get_hatch(), patches.get_hatchcolor()[0]  # => ('x', array([1., 0., 0., 1.]))
plt.close(fig)

####################################################
## 3. Collections of regular shapes
####################################################

# PathCollection draws one path at many positions. scatter() returns one.
# offsets are the positions and sizes are the areas in points squared.
fig, ax = plt.subplots()
markers = collections.PathCollection(
    [Path.unit_circle()],
    sizes=[20, 40],
    offsets=[(0, 0), (1, 1)],
    offset_transform=ax.transData,
)
ax.add_collection(markers)
markers.get_offsets()  # => array([[0., 0.],
#                                  [1., 1.]])
markers.get_sizes()  # => array([20, 40])
markers.set_offsets([(2, 2), (3, 3)])
markers.set_sizes([10, 10])

# legend_elements() makes legend handles for the colors or the sizes.
colored = ax.scatter([0, 1, 2], [0, 1, 2], c=[1, 2, 3], s=[10, 20, 30])
handles, labels = colored.legend_elements(prop="colors")
labels  # => ['$\\mathdefault{1}$', '$\\mathdefault{2}$', '$\\mathdefault{3}$']
colored.legend_elements(prop="sizes", num=3)[1]  # => ['$\\mathdefault{16}$',
#                                                     '$\\mathdefault{24}$']

# RegularPolyCollection draws regular polygons. numsides sets the number of
# sides. StarPolygonCollection and AsteriskPolygonCollection draw stars
# and asterisks.
hexagons = collections.RegularPolyCollection(6, sizes=[50], offsets=[(0, 0)])
stars = collections.StarPolygonCollection(5, sizes=[50], offsets=[(1, 0)])
asterisks = collections.AsteriskPolygonCollection(4, sizes=[50], offsets=[(2, 0)])
hexagons.get_numsides(), stars.get_numsides(), asterisks.get_rotation()  # => (6, 5, 0)

# CircleCollection draws circles. EllipseCollection draws ellipses with
# widths, heights, and angles in the units of units ("points", "x", "xy").
circles = collections.CircleCollection([30, 60], offsets=[(0, 0), (1, 1)])
circles.get_sizes()  # => array([30, 60])
ellipses = collections.EllipseCollection(
    widths=[1, 2],
    heights=[0.5, 1],
    angles=[0, 45],
    units="xy",
    offsets=[(0, 0), (3, 3)],
    offset_transform=ax.transData,
)
ellipses.get_widths(), ellipses.get_angles()  # => (array([1., 2.]), array([ 0., 45.]))
ellipses.set_widths([2, 2])
ellipses.set_heights([1, 1])
ellipses.set_angles([10, 20])
ellipses.get_heights()  # => array([1., 1.])
plt.close(fig)

####################################################
## 4. Mesh and special collections
####################################################

# QuadMesh draws a grid of quadrilaterals. pcolormesh() returns one.
# coordinates has the shape (rows + 1, columns + 1, 2).
grid_x, grid_y = np.meshgrid([0, 1, 2], [0, 1])
coords = np.stack([grid_x, grid_y], axis=-1)
mesh = collections.QuadMesh(coords, array=np.array([[1.0, 2.0]]))
np.shape(mesh.get_coordinates())  # => (2, 3, 2)

# PolyQuadMesh is a QuadMesh drawn as polygons, so it can skip masked
# cells. pcolor() returns one.
masked = np.ma.masked_equal([[1.0, 2.0]], 2.0)
quads = collections.PolyQuadMesh(coords, array=masked)
len(quads.get_paths())  # => 1

# TriMesh draws a triangulation with Gouraud shading. tripcolor() uses it.
tri_mesh = collections.TriMesh(Triangulation([0, 1, 0], [0, 0, 1]))
type(tri_mesh.get_paths()[0]).__name__  # => 'Path'

# EventCollection draws a short line at each position. eventplot() uses it.
events = collections.EventCollection([1, 3, 4], orientation="horizontal", lineoffset=2)
events.get_positions(), events.get_lineoffset()  # => ([np.float64(1.0),
#                                                     np.float64(3.0), np.float64(4.0)],
#                                                     2)
events.add_positions([5])
events.extend_positions([6])
events.switch_orientation()
events.get_orientation(), events.is_horizontal()  # => ('vertical', False)

# FillBetweenPolyCollection is the result of fill_between(). set_data()
# changes the curves.
fig, ax = plt.subplots()
area = ax.fill_between([0, 1, 2], [1, 2, 1])
type(area).__name__  # => 'FillBetweenPolyCollection'
area.set_data([0, 1, 2], [2, 3, 2], 1)
area.get_datalim(ax.transData).bounds  # => (np.float64(0.0), np.float64(1.0),
#                                           np.float64(2.0), np.float64(2.0))
plt.close(fig)

####################################################
## 5. The Collection base class
####################################################

# Collection has the shared properties: facecolors, edgecolors, linewidths,
# linestyles, alpha, offsets, and a colormap for array values.
base = collections.Collection(
    facecolors="red",
    edgecolors="black",
    linewidths=2,
    linestyles="dashed",
    antialiaseds=False,
)
base.get_facecolor()[0], base.get_linewidth()  # => (array([1., 0., 0., 1.]),
#                                                   array([2]))
base.set_facecolor(["blue", "green"])
base.set_edgecolor("none")
base.set_alpha(0.5)
base.set_capstyle("round")
base.set_joinstyle("bevel")
np.shape(base.get_facecolor()), base.get_capstyle(), base.get_joinstyle()  # => ((2, 4),
#     'round', 'bevel')

# get_datalim() is the data box. get_fill() is True if it fills the shapes.
base.get_fill(), base.get_urls(), base.get_pickradius()  # => (True, [None], 5.0)

# set_paths() and get_paths() change the shapes. set_sizes() and
# get_sizes() are on the collections with sizes.
base.set_paths([Path.unit_rectangle()])
len(base.get_paths())  # => 1

####################################################
## 6. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/collections_api.html
# - Line collection example: https://matplotlib.org/3.11.2/gallery/shapes_and_collections/line_collection.html
# - Patch collection example: https://matplotlib.org/3.11.2/gallery/shapes_and_collections/patch_collection.html

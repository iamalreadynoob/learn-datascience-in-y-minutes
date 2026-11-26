"""Learn the 2D plotting methods of matplotlib.axes in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.axes (Plotting: 2D arrays, Contours, Triangles, and Vector fields)

These Axes methods draw data on a 2D grid or on triangles. They draw images,
colored meshes, contour lines, filled contours, and arrows of vector fields.
Use them for maps, heat maps, functions of two variables, and flows.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# A function of two variables on a 5 x 4 grid.
xs = np.linspace(-2, 2, 4)
ys = np.linspace(-2, 2, 5)
X, Y = np.meshgrid(xs, ys)
Z = np.exp(-(X**2) - Y**2)

####################################################
## 1. imshow() and matshow(): arrays as images
####################################################

# imshow() draws each value of a 2D array as a pixel. cmap selects the
# colormap. It returns an AxesImage.
fig, ax = plt.subplots()
image = ax.imshow(Z, cmap="magma")
type(image).__name__, image.get_size()  # => ('AxesImage', (5, 4))

# origin="lower" puts row 0 at the bottom. extent gives the data coordinates
# (left, right, bottom, top). aspect="auto" fills the Axes.
placed = ax.imshow(Z, origin="lower", extent=(-2, 2, -2, 2), aspect="auto")
placed.get_extent()  # => [-2, 2, -2, 2]

# vmin and vmax (or norm) set the color range. interpolation smooths the
# pixels. alpha can be one value or an array.
smooth = ax.imshow(Z, vmin=0, vmax=0.5, interpolation="bilinear", alpha=0.8)
smooth.get_clim(), smooth.get_interpolation()  # => ((0.0, 0.5), 'bilinear')

# An (M, N, 3) or (M, N, 4) array is an RGB or RGBA image.
rgb = np.zeros((2, 2, 3))
rgb[0, 0] = [1, 0, 0]
np.shape(np.asarray(ax.imshow(rgb).get_array()))  # => (2, 2, 3)
plt.close(fig)

# matshow() draws a matrix with row 0 at the top and the x ticks on top.
fig, ax = plt.subplots()
ax.matshow(np.eye(3)).get_extent()  # => [-0.5, 2.5, 2.5, -0.5]
ax.get_ylim()  # => (np.float64(2.5), np.float64(-0.5))
plt.close(fig)

####################################################
## 2. pcolormesh(), pcolor(), pcolorfast(), and spy()
####################################################

# pcolormesh() colors the cells of a grid. X and Y are the cell corners
# (one more than Z on each side) or the cell centers with shading="nearest".
fig, ax = plt.subplots()
x_edges = np.arange(5)
y_edges = np.arange(6)
mesh = ax.pcolormesh(x_edges, y_edges, Z, cmap="viridis", edgecolors="white")
type(mesh).__name__, np.shape(np.asarray(mesh.get_array()))  # => ('QuadMesh', (5, 4))
centered = ax.pcolormesh(X, Y, Z, shading="nearest")
np.shape(centered.get_coordinates())  # => (6, 5, 2)

# shading="gouraud" interpolates the colors between the grid points.
type(ax.pcolormesh(X, Y, Z, shading="gouraud")).__name__  # => 'QuadMesh'

# pcolor() does the same with a PolyQuadMesh. It is slower, but it accepts
# masked arrays and missing cells.
masked = np.ma.masked_less(Z, 0.1)
type(ax.pcolor(x_edges, y_edges, masked)).__name__  # => 'PolyQuadMesh'

# pcolorfast() selects the fastest method for the grid. Use it for large
# regular grids.
type(ax.pcolorfast(Z)).__name__  # => 'AxesImage'
plt.close(fig)

# spy() shows the nonzero values of a matrix. precision sets the zero limit.
fig, ax = plt.subplots()
sparse = np.array([[1, 0, 0], [0, 0, 2], [0, 0.001, 0]])
type(ax.spy(sparse, precision=0.01)).__name__  # => 'AxesImage'
marker_line = ax.spy(sparse, marker="s", markersize=5)
marker_xy = marker_line.get_xydata()  # type: ignore[attr-defined]
marker_xy  # => array([[0., 0.],
#                      [2., 1.],
#                      [1., 2.]])
plt.close(fig)

####################################################
## 3. Contours
####################################################

# contour() draws lines of equal value. levels is a number of levels or a
# list of values. It returns a QuadContourSet.
fig, ax = plt.subplots()
lines = ax.contour(X, Y, Z, levels=[0.1, 0.5, 0.9], colors="black")
type(lines).__name__, lines.levels  # => ('QuadContourSet', array([0.1, 0.5, 0.9]))

# contourf() fills the areas between the levels. extend="both" also colors
# the values outside the levels.
filled = ax.contourf(X, Y, Z, levels=4, cmap="Blues", extend="both")
filled.levels  # => array([0.15, 0.3 , 0.45, 0.6 ])
filled.extend  # => 'both'

# clabel() writes the level values on the contour lines. fmt formats them.
labels = ax.clabel(lines, inline=True, fontsize=8, fmt="%.1f")
sorted({label.get_text() for label in labels})  # => ['0.1', '0.5']

# clabel() on contourf() output is deprecated in 3.11. Draw contour() lines
# over the filled contours, and label the lines.
# ax.clabel(filled)  # Warns: MatplotlibDeprecationWarning

# linestyles, linewidths, and negative_linestyles style the lines. Use
# algorithm to select the contour algorithm of contourpy.
dashed = ax.contour(Z, levels=3, linestyles="dashed", linewidths=2, algorithm="serial")
dashed.get_linewidth()  # => array([2, 2, 2, 2, 2])

# hatches fills the areas with patterns.
hatched = ax.contourf(X, Y, Z, levels=2, hatches=["//", "..", ""], alpha=0)
hatched.hatches  # => ['//', '..', '']
plt.close(fig)

####################################################
## 4. Unstructured triangles
####################################################

# These methods work on points with no grid. matplotlib makes a Delaunay
# triangulation of the points. See tri.py.
points_x = np.array([0.0, 1.0, 0.0, 1.0, 0.5])
points_y = np.array([0.0, 0.0, 1.0, 1.0, 0.5])
values = points_x + points_y

# triplot() draws the edges of the triangles. It returns two Line2D objects:
# the lines and the markers.
fig, ax = plt.subplots()
edges, markers = ax.triplot(points_x, points_y, "go-")
np.size(edges.get_xdata())  # => 24

# tripcolor() colors each triangle. shading="gouraud" interpolates the
# colors.
type(ax.tripcolor(points_x, points_y, values, shading="flat")).__name__  # =>
#     'PolyCollection'

# tricontour() and tricontourf() draw contours on the triangles.
tri_lines = ax.tricontour(points_x, points_y, values, levels=[0.5, 1.0, 1.5])
tri_lines.levels  # => array([0.5, 1. , 1.5])
tri_filled = ax.tricontourf(points_x, points_y, values, levels=3)
type(tri_filled).__name__  # => 'TriContourSet'
plt.close(fig)

####################################################
## 5. Vector fields
####################################################

# The vector (U, V) at each grid point.
U = -Y
V = X

# quiver() draws an arrow at each point. scale, units, and width set the
# arrow size. The color can be an array of values.
fig, ax = plt.subplots()
arrows = ax.quiver(X, Y, U, V, np.hypot(U, V), angles="xy", scale_units="xy", scale=4)
type(arrows).__name__, arrows.N  # => ('Quiver', 20)

# quiverkey() draws a reference arrow with a label.
key = ax.quiverkey(arrows, X=0.8, Y=1.05, U=1, label="1 m/s", labelpos="E")
key.text.get_text()  # => '1 m/s'

# barbs() draws wind barbs. Each flag is 50, each full barb is 10, and each
# half barb is 5 units.
wind = ax.barbs([0, 1], [0, 0], [10, 55], [0, 0], length=6)
type(wind).__name__  # => 'Barbs'
plt.close(fig)

# streamplot() draws the stream lines of the field. density sets the number
# of lines. It returns a StreamplotSet with lines and arrows.
fig, ax = plt.subplots()
grid_x, grid_y = np.meshgrid(np.linspace(-2, 2, 20), np.linspace(-2, 2, 20))
stream = ax.streamplot(grid_x, grid_y, -grid_y, grid_x, density=0.5, color="gray")
type(stream).__name__, type(stream.lines).__name__  # => ('StreamplotSet',
#                                                        'LineCollection')

# num_arrows draws many arrows on each stream line. The integration_max_step
# _scale and integration_max_error_scale parameters change the accuracy.
# All three are new in 3.11.
many = ax.streamplot(
    grid_x,
    grid_y,
    -grid_y,
    grid_x,
    density=0.3,
    num_arrows=3,
    integration_max_step_scale=0.5,
    integration_max_error_scale=0.5,
    broken_streamlines=False,
)
len(many.arrows.get_paths()) >= 3  # => True
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/axes_api.html#d-arrays
# - Images, contours, and fields examples: https://matplotlib.org/3.11.2/gallery/images_contours_and_fields/index.html
# - Plot types: https://matplotlib.org/3.11.2/plot_types/index.html

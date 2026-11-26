"""Learn mpl_toolkits.mplot3d in Y minutes.

Module: matplotlib 3.11.2
Part:   mpl_toolkits.mplot3d

mpl_toolkits.mplot3d adds 3D plots to matplotlib. projection="3d" makes an
Axes3D with an x-axis, a y-axis, and a z-axis. Axes3D draws 3D lines,
scatter plots, surfaces, wireframes, bars, contours, and voxels. Use it for
functions of two variables and for 3D point data.

Install:
    pip install matplotlib==3.11.2
"""

from typing import cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d import Axes3D, art3d, axis3d, proj3d

grid_x, grid_y = np.meshgrid(np.linspace(-2, 2, 9), np.linspace(-2, 2, 9))
grid_z = np.exp(-(grid_x**2) - grid_y**2)

####################################################
## 1. Make a 3D Axes
####################################################

# projection="3d" makes an Axes3D. The mpl_toolkits.mplot3d import is not
# necessary in new code, but it gives the Axes3D class for type hints.
fig = plt.figure()
ax = cast("Axes3D", fig.add_subplot(projection="3d"))
type(ax).__name__, ax.name  # => ('Axes3D', '3d')

# plt.subplots(subplot_kw={"projection": "3d"}) also works.
fig2, ax2 = plt.subplots(subplot_kw={"projection": "3d"})
type(ax2).__name__  # => 'Axes3D'
plt.close(fig2)

####################################################
## 2. Plot in 3D
####################################################

# plot() takes x, y, and z. scatter() takes x, y, z, and sizes and colors.
# zdir selects the axis of 2D data.
t = np.linspace(0, 4 * np.pi, 50)
(helix,) = ax.plot(np.cos(t), np.sin(t), t / 10, label="helix")
points = ax.scatter([0, 1], [0, 1], [0, 1], c=[1, 2], s=40, depthshade=True)
type(helix).__name__, type(points).__name__  # => ('Line3D', 'Path3DCollection')

# plot_surface() draws a surface with a colormap. rstride and cstride (or
# rcount and ccount) set the sampling.
surface = ax.plot_surface(grid_x, grid_y, grid_z, cmap="viridis", rcount=9, ccount=9)
type(surface).__name__  # => 'Poly3DCollection'

# plot_wireframe() draws the grid lines. plot_trisurf() draws a surface on
# triangles.
type(ax.plot_wireframe(grid_x, grid_y, grid_z, rstride=2, cstride=2)).__name__  # =>
#     'Line3DCollection'
type(ax.plot_trisurf(grid_x.ravel(), grid_y.ravel(), grid_z.ravel())).__name__  # =>
#     'Poly3DCollection'

# contour() and contourf() draw contours at a z offset. tricontour() and
# tricontourf() work on triangles.
type(ax.contour(grid_x, grid_y, grid_z, zdir="z", offset=-1, levels=3)).__name__  # =>
#     'QuadContourSet3D'
type(ax.contourf(grid_x, grid_y, grid_z, levels=3)).__name__  # => 'QuadContourSet3D'
type(ax.tricontour(grid_x.ravel(), grid_y.ravel(), grid_z.ravel())).__name__  # =>
#     'TriContourSet3D'
type(ax.tricontourf(grid_x.ravel(), grid_y.ravel(), grid_z.ravel())).__name__  # =>
#     'TriContourSet3D'
plt.close(fig)

# bar3d() draws 3D bars: positions, then sizes dx, dy, dz. bar() draws 2D
# bars at a zs position.
fig = plt.figure()
ax = cast("Axes3D", fig.add_subplot(projection="3d"))
type(ax.bar3d([0, 1], [0, 1], [0, 0], 0.5, 0.5, [1, 2], shade=True)).__name__  # =>
#     'Poly3DCollection'
type(ax.bar([0, 1], [3, 4], zs=2, zdir="y")).__name__  # => 'BarContainer'

# quiver() draws 3D arrows. stem() draws stems. errorbar() draws error
# bars. fill_between() fills between two 3D lines.
type(ax.quiver([0], [0], [0], [1], [1], [1], length=0.5, normalize=True)).__name__  # =>
#     'Line3DCollection'
type(ax.stem([0, 1], [0, 1], [1, 2])).__name__  # => 'StemContainer'
type(ax.errorbar([0, 1], [0, 1], [1, 2], zerr=0.1)).__name__  # => 'tuple'
type(ax.fill_between([0, 1], [0, 1], [0, 0], [0, 1], [1, 1], [1, 1])).__name__  # =>
#     'Poly3DCollection'

# voxels() draws filled cubes from a 3D boolean array.
filled = np.zeros((2, 2, 2), dtype=bool)
filled[0, 0, 0] = True
len(ax.voxels(filled, facecolors="tab:blue", edgecolor="k"))  # => 1

# text() writes text at (x, y, z). text2D() writes in Axes coordinates.
ax.text(0, 0, 1, "top", zdir="x").get_text()  # => 'top'
ax.text2D(0.05, 0.95, "2D note", transform=ax.transAxes).get_text()  # => '2D note'

# The 3D aliases: plot3D, scatter3D, contour3D, contourf3D, quiver3D,
# stem3D, and text3D.
ax.plot3D is not None, ax.scatter3D is not None  # => (True, True)
plt.close(fig)

####################################################
## 3. The z-axis, limits, and labels
####################################################

# set_zlim(), set_zlabel(), set_zticks(), and set_zscale() work like the x
# and y versions. Log scales on 3D axes are new in 3.11.
fig = plt.figure()
ax = cast("Axes3D", fig.add_subplot(projection="3d"))
ax.plot([0, 1], [0, 1], [1, 100])
ax.set_xlim(0, 1)
ax.set_zlim(1, 100)
ax.set_zlabel("height")
ax.set_zscale("log")
ax.get_zlim(), ax.get_zlabel(), ax.get_zscale()  # => ((np.float64(1.0),
#                                                     np.float64(100.0)), 'height',
#                                                     'log')
ax.set_zticks([1, 10, 100])
[float(tick) for tick in ax.get_zticks()]  # => [1.0, 10.0, 100.0]

# get_zaxis() and zaxis return the ZAxis (an axis3d.Axis).
type(ax.zaxis).__name__, isinstance(ax.get_zaxis(), axis3d.Axis)  # => ('ZAxis', True)

# get_w_lims() returns the six limits. set_zbound(), get_zbound(),
# invert_zaxis(), and set_zinverted() work as for 2D axes.
ax.set_zscale("linear")
ax.set_zbound(0, 50)
ax.get_zbound(), len(ax.get_w_lims())  # => ((np.float64(0.0), np.float64(50.0)), 6)
ax.set_zinverted(True)
ax.get_zinverted(), ax.zaxis_inverted()  # => (np.True_, np.True_)
plt.close(fig)

####################################################
## 4. View, aspect, and projection
####################################################

# view_init() sets the elevation, the azimuth, and the roll in degrees.
fig = plt.figure()
ax = cast("Axes3D", fig.add_subplot(projection="3d"))
ax.view_init(elev=30, azim=-60, roll=0)
ax.elev, ax.azim, ax.roll  # => (30, -60, 0)

# set_proj_type() is "persp" (default) or "ortho". focal_length changes the
# perspective.
ax.set_proj_type("ortho")
ax.get_proj().shape  # => (4, 4)

# set_box_aspect() sets the ratio of the box sides. set_aspect("equal")
# uses the same unit on all axes.
ax.set_box_aspect((2, 1, 1))
ax.set_aspect("equal")
ax.get_box_aspect().round(3)  # => array([1.1, 1.1, 1.1])

# disable_mouse_rotation() stops rotation by the mouse. mouse_init() turns
# it on. shareview() shares the view angles with another 3D Axes.
ax.disable_mouse_rotation()
ax.mouse_init()
other = cast("Axes3D", fig.add_subplot(122, projection="3d"))
other.shareview(ax)
plt.close(fig)

# proj3d.proj_transform() projects 3D points to 2D with a projection
# matrix.
fig = plt.figure()
ax = cast("Axes3D", fig.add_subplot(projection="3d"))
fig.canvas.draw()
x2, y2, _depth = proj3d.proj_transform(0.0, 0.0, 0.0, ax.get_proj())
isinstance(float(x2), float)  # => True
plt.close(fig)

####################################################
## 5. 3D artists (art3d)
####################################################

# art3d has 3D versions of the 2D artists: Line3D, Text3D, Patch3D,
# PathPatch3D, Line3DCollection, Patch3DCollection, Path3DCollection, and
# Poly3DCollection.
fig = plt.figure()
ax = cast("Axes3D", fig.add_subplot(projection="3d"))
triangle = art3d.Poly3DCollection([[(0, 0, 0), (1, 0, 0), (0, 1, 1)]], alpha=0.5)
ax.add_collection3d(triangle)
segments = art3d.Line3DCollection([[(0, 0, 0), (1, 1, 1)]])
ax.add_collection3d(segments)
type(triangle).__name__, type(segments).__name__  # => ('Poly3DCollection',
#                                                      'Line3DCollection')

# The *_2d_to_3d() functions convert 2D artists in place: patch_2d_to_3d(),
# pathpatch_2d_to_3d(), text_2d_to_3d(), line_2d_to_3d(),
# line_collection_2d_to_3d(), patch_collection_2d_to_3d(), and
# poly_collection_2d_to_3d().
disk = Circle((0.5, 0.5), 0.3)
ax.add_patch(disk)
art3d.pathpatch_2d_to_3d(disk, z=0.5, zdir="z")
type(disk).__name__  # => 'PathPatch3D'
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/toolkits/mplot3d.html
# - Axes3D API: https://matplotlib.org/3.11.2/api/toolkits/mplot3d/axes3d.html
# - 3D plotting examples: https://matplotlib.org/3.11.2/gallery/mplot3d/index.html

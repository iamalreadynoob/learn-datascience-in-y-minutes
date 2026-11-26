"""Learn matplotlib.quiver in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.quiver

matplotlib.quiver gives Quiver, QuiverKey, and Barbs: the artists of
Axes.quiver(), Axes.quiverkey(), and Axes.barbs(). A Quiver draws an arrow
for each vector of a field, and Barbs draws wind barbs. Use them to show
wind, flows, and gradients on a grid.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import quiver

grid_x, grid_y = np.meshgrid(np.arange(3), np.arange(2))
u_values = np.ones_like(grid_x, dtype=float)
v_values = grid_x * 0.5

####################################################
## 1. Quiver
####################################################

# ax.quiver(X, Y, U, V) returns a Quiver. N is the number of arrows.
fig, ax = plt.subplots()
arrows = ax.quiver(grid_x, grid_y, u_values, v_values)
isinstance(arrows, quiver.Quiver), arrows.N  # => (True, 6)

# angles="xy" and scale_units="xy" with scale=1 draw the arrows in data
# units: an arrow from (x, y) to (x + u, y + v).
exact = ax.quiver(
    grid_x,
    grid_y,
    u_values,
    v_values,
    angles="xy",
    scale_units="xy",
    scale=1,
)
exact.scale, exact.scale_units, exact.angles  # => (1, 'xy', 'xy')

# units sets the unit of width, headwidth, headlength, and headaxislength.
# pivot is "tail" (default), "mid", or "tip".
styled = ax.quiver(
    grid_x,
    grid_y,
    u_values,
    v_values,
    units="width",
    width=0.01,
    headwidth=4,
    pivot="mid",
)
styled.units, styled.pivot  # => ('width', 'middle')

# A fifth array C colors the arrows with a colormap.
colored = ax.quiver(
    grid_x,
    grid_y,
    u_values,
    v_values,
    np.hypot(u_values, v_values),
    cmap="viridis",
)
np.asarray(colored.get_array()).size  # => 6

# set_UVC() changes the vectors and the colors.
colored.set_UVC(u_values * 2, v_values, np.zeros(6))
np.asarray(colored.U).max()  # => np.float64(2.0)
plt.close(fig)

####################################################
## 2. QuiverKey
####################################################

# ax.quiverkey(Q, X, Y, U, label) draws a reference arrow of length U at
# (X, Y). coordinates is "axes" (default), "figure", "data", or "inches".
fig, ax = plt.subplots()
arrows = ax.quiver(grid_x, grid_y, u_values, v_values)
key = ax.quiverkey(
    arrows,
    X=0.8,
    Y=1.05,
    U=1,
    label="1 m/s",
    labelpos="E",
    coordinates="axes",
)
isinstance(key, quiver.QuiverKey), key.U, key.labelpos  # => (True, 1, 'E')

# The arrow and the text of the key. QuiverKey.vector and QuiverKey.text
# replace kw, fontproperties, labelcolor, and verts (deprecated in 3.11).
fig.canvas.draw()
type(key.text).__name__, key.text.get_text()  # => ('Text', '1 m/s')
plt.close(fig)

####################################################
## 3. Barbs
####################################################

# ax.barbs(X, Y, U, V) draws wind barbs. A half barb is 5, a full barb is
# 10, and a flag is 50 units.
fig, ax = plt.subplots()
wind = ax.barbs([0, 1, 2], [0, 0, 0], [5, 15, 65], [0, 0, 0], length=7)
isinstance(wind, quiver.Barbs)  # => True

# barb_increments changes the values of the half barb, the full barb, and
# the flag. fill_empty and sizes change the look. flip_barb draws the barbs
# on the other side.
custom = ax.barbs(
    [0],
    [1],
    [20],
    [0],
    barb_increments={"half": 10, "full": 20, "flag": 100},
    fill_empty=True,
    flip_barb=True,
)
custom.barb_increments  # => {'half': 10, 'full': 20, 'flag': 100}

# set_UVC() changes the vectors. set_offsets() moves the barbs.
custom.set_UVC([50], [0])
custom.set_offsets(np.array([[2, 2]]))
custom.get_offsets()  # => array([[2., 2.]])
plt.close("all")

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/quiver_api.html
# - Quiver example: https://matplotlib.org/3.11.2/gallery/images_contours_and_fields/quiver_demo.html
# - Barbs example: https://matplotlib.org/3.11.2/gallery/images_contours_and_fields/barb_demo.html

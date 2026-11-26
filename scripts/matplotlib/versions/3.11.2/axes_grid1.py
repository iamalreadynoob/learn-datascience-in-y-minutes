"""Learn mpl_toolkits.axes_grid1 in Y minutes.

Module: matplotlib 3.11.2
Part:   mpl_toolkits.axes_grid1

mpl_toolkits.axes_grid1 places Axes with sizes in inches or as fractions.
make_axes_locatable() adds a colorbar Axes that has the height of an image.
ImageGrid makes a grid of images with a shared colorbar. The module also
gives inset Axes, scale bars, and Axes with two y-axes (host and parasite).

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import (
    AxesGrid,
    Divider,
    Grid,
    ImageGrid,
    Size,
    SubplotDivider,
    host_subplot,
    make_axes_locatable,
)
from mpl_toolkits.axes_grid1.anchored_artists import (
    AnchoredAuxTransformBox,
    AnchoredDirectionArrows,
    AnchoredDrawingArea,
    AnchoredSizeBar,
)
from mpl_toolkits.axes_grid1.axes_rgb import RGBAxes
from mpl_toolkits.axes_grid1.inset_locator import (
    inset_axes,
    mark_inset,
    zoomed_inset_axes,
)

image = np.arange(16.0).reshape(4, 4)

####################################################
## 1. make_axes_locatable(): a colorbar next to an image
####################################################

# make_axes_locatable() returns an AxesDivider. append_axes() adds an Axes
# at one side, with a size ("5%" of the Axes or inches) and a pad.
fig, ax = plt.subplots()
shown = ax.imshow(image)
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.05)
fig.colorbar(shown, cax=cax)
type(divider).__name__, len(fig.axes)  # => ('AxesDivider', 2)

# The other sides are "left", "top", and "bottom".
top = divider.append_axes("top", size=0.5, pad=0.1, sharex=ax)
top.plot(image.sum(axis=0))
len(fig.axes)  # => 3
plt.close(fig)

####################################################
## 2. Grids: ImageGrid, Grid, and AxesGrid
####################################################

# ImageGrid makes a grid of Axes with the same aspect. cbar_mode is
# "each", "single", "edge", or None. axes_pad is in inches.
fig = plt.figure()
grid = ImageGrid(
    fig,
    111,
    nrows_ncols=(2, 2),
    axes_pad=0.1,
    cbar_mode="single",
    cbar_location="right",
)
for grid_ax in grid:
    shown = grid_ax.imshow(image)
grid.cbar_axes[0].colorbar(shown)
len(grid), grid.get_geometry()  # => (4, (2, 2))

# n_axes makes fewer Axes than the grid has cells. ngrids is deprecated in
# 3.11: use n_axes.
partial = ImageGrid(fig, 111, nrows_ncols=(2, 2), n_axes=3)
partial.n_axes  # => 3
plt.close(fig)

# Grid is the base class with no images. AxesGrid is the same as ImageGrid.
fig = plt.figure()
plain = Grid(fig, 111, nrows_ncols=(1, 3), axes_pad=0.2, share_all=True)
len(plain.axes_all), AxesGrid is ImageGrid  # => (3, True)
plain.axes_row[0][0] is plain.axes_column[0][0]  # => True
plt.close(fig)

####################################################
## 3. Divider and Size
####################################################

# A Divider divides a rectangle into cells with horizontal and vertical
# sizes. Size.Fixed is in inches, and Size.Scaled takes the remaining space.
fig = plt.figure(figsize=(6, 3))
horizontal = [Size.Fixed(1.0), Size.Scaled(1.0), Size.Fixed(0.5)]
vertical = [Size.Fixed(0.5), Size.Scaled(1.0)]
grid_divider = Divider(fig, (0, 0, 1, 1), horizontal, vertical, aspect=False)
placed = fig.add_axes((0, 0, 1, 1), axes_locator=grid_divider.new_locator(nx=1, ny=1))
fig.canvas.draw()
np.round(placed.get_position().bounds, 3)  # => array([0.167, 0.167, 0.75 , 0.833])

# Other sizes: Size.Fraction, Size.AxesX, Size.AxesY, Size.MaxWidth,
# Size.MaxHeight, and Size.Add (with +).
type(Size.Fixed(1) + Size.Scaled(2)).__name__  # => 'Add'
Size.Fixed(1.5).get_size(None)  # => (0.0, 1.5)

# SubplotDivider is a Divider in a subplot position.
sub_divider = SubplotDivider(
    fig,
    1,
    1,
    1,
    horizontal=[Size.Scaled(1)],
    vertical=[Size.Scaled(1)],
)
type(sub_divider).__name__  # => 'SubplotDivider'
plt.close(fig)

####################################################
## 4. Inset Axes
####################################################

# inset_axes() adds an Axes with a size in inches or percent, at loc.
# borderpad can be (x, y) in 3.11.
fig, ax = plt.subplots()
ax.plot(np.arange(10))
small = inset_axes(ax, width="30%", height="30%", loc="upper left", borderpad=(2, 1))
type(small).__name__  # => 'AxesHostAxes'

# zoomed_inset_axes() makes an inset with a zoom factor. mark_inset() draws
# the box and the connector lines.
zoomed = zoomed_inset_axes(ax, zoom=3, loc="lower right")
zoomed.plot(np.arange(10))
zoomed.set_xlim(2, 3)
zoomed.set_ylim(2, 3)
box, line1, line2 = mark_inset(ax, zoomed, loc1=2, loc2=4, fc="none", ec="0.5")
type(box).__name__, type(line1).__name__  # => ('BboxPatch', 'BboxConnector')
plt.close(fig)

####################################################
## 5. Anchored artists and RGB Axes
####################################################

# AnchoredSizeBar draws a scale bar. AnchoredDirectionArrows draws two
# direction arrows. AnchoredDrawingArea and AnchoredAuxTransformBox hold
# artists.
fig, ax = plt.subplots()
bar = AnchoredSizeBar(ax.transData, 0.5, "0.5 m", loc="lower right", frameon=False)
ax.add_artist(bar)
arrows = AnchoredDirectionArrows(ax.transAxes, "E", "N", loc="upper left")
ax.add_artist(arrows)
area = AnchoredDrawingArea(40, 20, 0, 0, loc="upper right")
box = AnchoredAuxTransformBox(ax.transData, loc="center")
type(bar).__name__, type(area.da).__name__, type(box.drawing_area).__name__  # =>
#     ('AnchoredSizeBar', 'DrawingArea', 'AuxTransformBox')
plt.close(fig)

# RGBAxes shows the red, the green, and the blue channels next to the
# image.
fig = plt.figure()
rgb_axes = RGBAxes(fig, (0.1, 0.1, 0.8, 0.8), pad=0.05)
red = np.eye(3)
images = rgb_axes.imshow_rgb(red, red * 0, red * 0)
len(images)  # => 4
plt.close(fig)

####################################################
## 6. Host and parasite Axes
####################################################

# host_subplot() makes a host Axes. twinx() adds a parasite Axes with a
# second y-axis. host_axes() works like add_axes().
fig = plt.figure()
host = host_subplot(111, figure=fig)
parasite = host.twinx()
host.plot([0, 1], [0, 1], label="left")
parasite.plot([0, 1], [10, 0], label="right")
host.legend()
type(host).__name__, type(parasite).__name__  # => ('AxesHostAxes', 'AxesParasite')
plt.close("all")

####################################################
## 7. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/toolkits/axes_grid1.html
# - axes_grid1 user guide: https://matplotlib.org/3.11.2/users/explain/toolkits/axes_grid.html
# - Examples: https://matplotlib.org/3.11.2/gallery/axes_grid1/index.html

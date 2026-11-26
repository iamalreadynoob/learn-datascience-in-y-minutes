"""Learn the artist, twin, and position methods of matplotlib.axes in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.axes (Adding artists, Twinning and sharing, and Axes position)

These Axes methods add artists that you make yourself, such as patches,
lines, and collections. They also add twin Axes with a second y-axis or
x-axis, share the limits of two Axes, and move an Axes in the Figure.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.container import Container
from matplotlib.gridspec import GridSpec
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.table import Table
from matplotlib.text import Text
from matplotlib.transforms import Bbox

####################################################
## 1. Add artists that you make
####################################################

# add_patch() adds a Patch, add_line() adds a Line2D, and add_collection()
# adds a Collection. They update the data limits and return the artist.
fig, ax = plt.subplots()
circle = ax.add_patch(Circle((0.5, 0.5), 0.2, color="tab:red"))
line = ax.add_line(Line2D([0, 1], [0, 1]))
segments = ax.add_collection(LineCollection([[(0, 0), (2, 1)], [(0, 1), (2, 0)]]))
len(ax.patches), len(ax.lines), len(ax.collections)  # => (1, 1, 1)

# add_collection(autolim=True) also updates the view limits now. Changed in
# 3.11: you do not need autoscale_view() after it.
ax.get_xlim()  # => (np.float64(-0.1), np.float64(2.1))

# add_artist() adds any artist, but does not change the data limits.
label = ax.add_artist(Text(0.1, 0.9, "note"))
label in ax.get_children(), len(ax.texts)  # => (True, 1)

# add_image() adds an AxesImage. add_table() adds a Table.
image = AxesImage(ax)
image.set_data(np.eye(2))
type(ax.add_image(image)).__name__  # => 'AxesImage'
table = Table(ax, loc="bottom")
table.add_cell(0, 0, width=0.2, height=0.1, text="cell")
type(ax.add_table(table)).__name__  # => 'Table'

# add_container() adds a Container, such as the result of bar(). Containers
# group artists for the legend.
group = Container([circle, line], label="group")
ax.add_container(group) is group  # => True
len(ax.containers)  # => 1

# add_child_axes() adds an Axes that moves with this Axes. inset_axes() uses
# it.
child = fig.add_axes((0.6, 0.6, 0.2, 0.2))
ax.add_child_axes(child) is child  # => True
plt.close(fig)

####################################################
## 2. Twin Axes
####################################################

# twinx() adds an Axes with the same x-axis and a second y-axis on the
# right. Use it for two quantities with different units.
fig, ax = plt.subplots()
ax.plot([0, 1, 2], [10, 20, 30], color="tab:blue")
right = ax.twinx()
right.plot([0, 1, 2], [0.1, 0.5, 0.2], color="tab:red")
right.yaxis.get_ticks_position()  # => 'right'
right.get_xlim() == ax.get_xlim()  # => True

# twiny() adds a second x-axis on top. delta_zorder sets the zorder of the
# twin relative to the Axes. New in 3.11.
top = ax.twiny(delta_zorder=-1)
top.get_zorder() < ax.get_zorder()  # => True
plt.close(fig)

####################################################
## 3. Share the limits of two Axes
####################################################

# sharex() and sharey() make an Axes use the limits of another Axes. Use the
# sharex and sharey arguments of subplots() for grids.
fig, (left, right) = plt.subplots(1, 2)
left.plot([0, 10], [0, 1])
right.sharex(left)
right.get_xlim() == left.get_xlim()  # => True

# get_shared_x_axes() returns a GrouperView of the Axes that share x.
left.get_shared_x_axes().joined(left, right)  # => True
left.get_shared_y_axes().joined(left, right)  # => False
right.sharey(left)
left.get_shared_y_axes().joined(left, right)  # => True
plt.close(fig)

####################################################
## 4. Axes position
####################################################

# get_position() returns the Axes box in figure coordinates (0 to 1).
# set_position() moves it.
fig, ax = plt.subplots()
np.round(ax.get_position().bounds, 3)  # => array([0.125, 0.11 , 0.775, 0.77 ])
ax.set_position((0.2, 0.2, 0.5, 0.5))
np.round(ax.get_position().bounds, 3)  # => array([0.2, 0.2, 0.5, 0.5])

# get_position(original=True) is the position before the aspect changes it.
# reset_position() goes back to the original position.
ax.set_aspect("equal")
ax.apply_aspect()
np.round(ax.get_position(original=True).bounds, 3)  # => array([0.2, 0.2, 0.5, 0.5])
ax.reset_position()

# set_anchor() sets where the Axes goes in its box when the aspect makes it
# smaller: "C" (center, default), "SW", "N", and so on.
ax.set_anchor("SW")
ax.get_anchor()  # => 'SW'
plt.close(fig)

# get_subplotspec() returns the SubplotSpec of a subplot in a GridSpec.
# set_subplotspec() moves the subplot to other cells.
fig = plt.figure()
grid = GridSpec(2, 2, figure=fig)
ax = fig.add_subplot(grid[0, 0])
spec = ax.get_subplotspec()
spec.get_geometry() if spec else None  # => (2, 2, np.int64(0), np.int64(0))
ax.set_subplotspec(grid[1, :])
new_spec = ax.get_subplotspec()
new_spec.colspan if new_spec else None  # => range(0, 2)


# set_axes_locator() gives a function that computes the position at each
# draw. The function gets the Axes and a renderer, and returns a Bbox.
def lower_left(_axes: object, _renderer: object) -> Bbox:
    return Bbox.from_bounds(0.05, 0.05, 0.3, 0.3)


# Give the function to set_axes_locator(). The next draw uses it.
ax.set_axes_locator(lower_left)
ax.get_axes_locator() is lower_left  # => True
fig.canvas.draw()
np.round(ax.get_position().bounds, 3)  # => array([0.05, 0.05, 0.3 , 0.3 ])
plt.close("all")

####################################################
## 5. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/axes_api.html#adding-artists
# - Arranging multiple Axes: https://matplotlib.org/3.11.2/users/explain/axes/arranging_axes.html
# - Two scales example: https://matplotlib.org/3.11.2/gallery/subplots_axes_and_figures/two_scales.html

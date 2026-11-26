"""Learn matplotlib.legend_handler in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.legend_handler

A legend handler draws the small picture of one legend entry. matplotlib has
a handler for each artist type: lines, patches, collections, error bars,
stems, and tuples of artists. Use handler_map to change how an entry looks,
or subclass HandlerBase for your own entries.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import legend_handler
from matplotlib.artist import Artist
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from matplotlib.transforms import Transform

####################################################
## 1. The default handlers
####################################################

# The default handler map maps artist types to handlers.
defaults = Legend.get_default_handler_map()
type(defaults[Line2D]).__name__  # => 'HandlerLine2D'
sorted(type(handler).__name__ for handler in defaults.values())[:5]  # =>
#     ['HandlerCircleCollection', 'HandlerErrorbar', 'HandlerLine2D',
#     'HandlerLineCollection', 'HandlerPatch']

# Each plot type gets a handler: HandlerLine2D for lines (HandlerLine2DCompound
# draws the line and the markers as two artists), HandlerPatch for patches,
# HandlerErrorbar, HandlerStem,
# HandlerPathCollection (scatter), HandlerLineCollection,
# HandlerPolyCollection (fill_between), HandlerCircleCollection,
# HandlerRegularPolyCollection, HandlerStepPatch (stairs), and HandlerTuple.
fig, ax = plt.subplots()
ax.errorbar([1, 2], [1, 2], yerr=0.1, label="errors")
ax.stem([1, 2], [1, 2], label="stems")
ax.scatter([1, 2], [1, 2], label="points")
ax.stairs([1, 2], label="stairs")
ax.fill_between([1, 2], [0, 1], label="area")
legend = ax.legend()
handler_map = legend.get_legend_handler_map()
handles = ax.get_legend_handles_labels()[0]
[
    type(legend.get_legend_handler(handler_map, handle)).__name__ for handle in handles
]  # =>
#     ['HandlerPathCollection', 'HandlerStepPatch', 'HandlerPolyCollection',
#     'HandlerErrorbar', 'HandlerStem']
plt.close(fig)

####################################################
## 2. Change a handler with handler_map
####################################################

# handler_map maps an artist or a type to a handler for one legend.
# HandlerLine2D draws a plain line. numpoints sets the number of markers.
fig, ax = plt.subplots()
(line,) = ax.plot([0, 1], marker="o", label="line")
legend = ax.legend(handler_map={line: legend_handler.HandlerLine2D(numpoints=3)})
np.size(legend.get_lines()[0].get_xdata())  # => 3

# HandlerTuple draws a tuple of artists in one entry. ndivide sets the
# number of parts. pad sets the space between them.
(dots,) = ax.plot([0, 1], "ro", label="dots")
both = ax.legend(
    [(line, dots)],
    ["line and dots"],
    handler_map={tuple: legend_handler.HandlerTuple(ndivide=None, pad=0.5)},
)
both.get_texts()[0].get_text()  # => 'line and dots'


# HandlerPatch takes a function that makes the patch of the entry.
# patch_func gets the arguments by keyword: legend, orig_handle, xdescent,
# ydescent, width, height, and fontsize.
def make_circle(
    xdescent: float,
    ydescent: float,
    width: float,
    height: float,
    **_other: object,
) -> Circle:
    return Circle((width / 2 - xdescent, height / 2 - ydescent), height / 2)


# Map the patch type to the handler in handler_map.
bar = ax.bar([0.5], [0.5], label="bar")
round_legend = ax.legend(
    handles=[bar.patches[0]],
    handler_map={Rectangle: legend_handler.HandlerPatch(patch_func=make_circle)},
)
type(round_legend.get_patches()[0]).__name__  # => 'Circle'
plt.close(fig)

# update_from_first_child() is an update_func for containers: it copies the
# properties of the first child.
legend_handler.update_from_first_child.__name__  # => 'update_from_first_child'

####################################################
## 3. HandlerBase and your own handler
####################################################


# HandlerBase is the base class. legend_artist() calls create_artists().
# Override create_artists() to draw your own entry. xpad and ypad set the
# padding. update_prop() copies the properties of the original artist.
class HandlerSquare(legend_handler.HandlerBase):
    def create_artists(
        self,
        legend: Legend,
        orig_handle: Artist,
        xdescent: float,
        ydescent: float,
        _width: float,
        height: float,
        _fontsize: float,
        trans: Transform,
    ) -> list[Artist]:
        square = Rectangle((-xdescent, -ydescent), height, height, transform=trans)
        self.update_prop(square, orig_handle, legend)
        return [square]


# Use the custom handler for a type in handler_map.
fig, ax = plt.subplots()
(line,) = ax.plot([0, 1], label="line")
green_bar = ax.bar([0], [1], color="green").patches[0]
legend = ax.legend([green_bar], ["green"], handler_map={Rectangle: HandlerSquare()})
type(legend.legend_handles[0]).__name__  # => 'Rectangle'

# adjust_drawing_area() returns the position and the size of the entry.
handler = legend_handler.HandlerBase(xpad=1, ypad=1)
handler.adjust_drawing_area(legend, line, 0, 0, 20, 10, 10)  # => (-10, -10, 10, 0)

# HandlerNpoints and HandlerNpointsYoffsets give get_xdata() and get_ydata()
# for handlers with many points. They are base classes of the line and
# collection handlers.
npoints = legend_handler.HandlerNpoints(numpoints=3, marker_pad=0.3)
npoints.get_numpoints(legend), npoints.get_xdata(legend, 0, 0, 20, 10, 10)[1]  # => (3,
#     array([ 3., 10., 17.]))
yoffsets = legend_handler.HandlerNpointsYoffsets(numpoints=2, yoffsets=[0.2, 0.8])
yoffsets.get_ydata(legend, 0, 0, 20, 10, 10)  # => array([2., 8.])
issubclass(legend_handler.HandlerLine2D, legend_handler.HandlerNpoints)  # => True
plt.close(fig)

####################################################
## 4. Other handler classes
####################################################

# HandlerErrorbar.get_err_size() and HandlerStem.get_ydata() size the
# parts of the entry. The collection handlers have create_collection() and
# get_sizes().
issubclass(legend_handler.HandlerErrorbar, legend_handler.HandlerLine2D)  # => True
issubclass(legend_handler.HandlerStem, legend_handler.HandlerNpointsYoffsets)  # => True
issubclass(
    legend_handler.HandlerPathCollection,
    legend_handler.HandlerRegularPolyCollection,
)  # =>
#     True
issubclass(
    legend_handler.HandlerCircleCollection,
    legend_handler.HandlerRegularPolyCollection,
)  # =>
#     True
issubclass(legend_handler.HandlerLineCollection, legend_handler.HandlerLine2D)  # =>
#     True
issubclass(legend_handler.HandlerLine2DCompound, legend_handler.HandlerNpoints)  # =>
#     True
issubclass(legend_handler.HandlerPolyCollection, legend_handler.HandlerBase)  # => True
issubclass(legend_handler.HandlerStepPatch, legend_handler.HandlerBase)  # => True

####################################################
## 5. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/legend_handler_api.html
# - Legend guide (custom handlers): https://matplotlib.org/3.11.2/users/explain/axes/legend_guide.html

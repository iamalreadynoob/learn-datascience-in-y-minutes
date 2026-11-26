"""Learn matplotlib.lines in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.lines

matplotlib.lines gives Line2D, the artist of plot(). A Line2D has data, a
line style, a width, a color, and markers. AxLine is an infinite line, and
VertexSelector helps to select the points of a line. Use the Line2D methods
to read and change a line after you plot it.

Install:
    pip install matplotlib==3.11.2
"""

from collections.abc import Sequence
from typing import ClassVar

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import lines
from matplotlib.backend_bases import MouseEvent, PickEvent
from numpy.typing import ArrayLike

####################################################
## 1. Data
####################################################

# plot() returns Line2D objects. You can also make a Line2D and add it.
fig, ax = plt.subplots()
line = lines.Line2D([0, 1, 2], [0, 1, 4])
ax.add_line(line)
line.get_xdata(), line.get_ydata()  # => ([0, 1, 2], [0, 1, 4])

# set_data(), set_xdata(), and set_ydata() change the data. get_xydata()
# returns an (n, 2) array. get_data() returns (x, y).
line.set_data([0, 1, 2], [4, 1, 0])
line.set_ydata([1, 2, 3])
line.get_xydata()  # => array([[0., 1.],
#                              [1., 2.],
#                              [2., 3.]])
line.get_data()  # => ([0, 1, 2], [1, 2, 3])

# get_path() returns the Path of the data. get_bbox() returns the data box.
(
    np.shape(line.get_path().vertices),
    line.get_bbox().bounds,
)  # => ((3, 2), (np.float64(0.0),
#     np.float64(1.0), np.float64(2.0), np.float64(2.0)))

# recache() computes the cached path again. recache_always forces it.
line.recache_always()
plt.close(fig)

####################################################
## 2. Line style
####################################################

# set_linestyle() accepts "-", "--", "-.", ":", "None", or (offset,
# (on, off, ...)) dashes. set_dashes() sets the dash lengths.
fig, ax = plt.subplots()
(line,) = ax.plot([0, 1], [0, 1])
line.set_linestyle("--")
line.get_linestyle(), line.is_dashed()  # => ('--', True)
line.set_dashes([4, 2, 1, 2])
line.get_linestyle()  # => '--'
sorted(lines.Line2D.lineStyles)  # => ['', ' ', '-', '--', '-.', ':', 'None']

# set_gapcolor() fills the gaps of a dashed line with a color.
line.set_gapcolor("yellow")
line.get_gapcolor()  # => 'yellow'

# set_drawstyle() draws steps: "default", "steps-pre", "steps-mid", or
# "steps-post".
line.set_drawstyle("steps-post")
line.get_drawstyle(), sorted(lines.Line2D.drawStyles)  # => ('steps-post', ['default',
#                                                           'steps', 'steps-mid',
#                                                           'steps-post', 'steps-pre'])

# set_color(), set_linewidth(), and set_antialiased() set the look.
line.set_color("tab:red")
line.set_linewidth(3)
line.set_antialiased(False)
line.get_color(), line.get_linewidth(), line.get_antialiased()  # => ('tab:red', 3.0,
#     False)

# The cap style and the join style of solid and dashed lines: "butt",
# "round", "projecting" and "miter", "round", "bevel".
line.set_solid_capstyle("round")
line.set_dash_capstyle("butt")
line.set_solid_joinstyle("bevel")
line.set_dash_joinstyle("miter")
line.get_solid_capstyle(), line.get_dash_capstyle()  # => ('round', 'butt')
line.get_solid_joinstyle(), line.get_dash_joinstyle()  # => ('bevel', 'miter')

# The short aliases lw, ls, c, aa, and ds work in set() and in plot().
# Line2D also has set_lw(), get_lw(), and the other alias methods.
line.set(lw=2, ls=":", c="black", aa=True, ds="default")  # => [None, None, None, None,
#     None]
line.get_linewidth(), line.get_linestyle(), line.get_color()  # => (2.0, ':', 'black')
plt.close(fig)

####################################################
## 3. Markers
####################################################

# marker, markersize (ms), markeredgecolor (mec), markeredgewidth (mew), and
# markerfacecolor (mfc) set the markers. See markers.py.
fig, ax = plt.subplots()
(line,) = ax.plot([0, 1, 2], [0, 1, 0], marker="o", markersize=8)
line.set_markerfacecolor("white")
line.set_markeredgecolor("black")
line.set_markeredgewidth(2)
line.get_marker(), line.get_markersize(), line.get_markerfacecolor()  # => ('o', 8.0,
#     'white')
line.get_markeredgecolor(), line.get_markeredgewidth()  # => ('black', 2)
line.set_marker("s")
line.set_markersize(4)
line.set(ms=5, mec="red", mew=1, mfc="none")  # => [None, None, None, None]
line.get_markersize(), line.get_markeredgecolor(), line.get_markerfacecolor()  # =>
#     (5.0, 'red', 'none')

# fillstyle fills a part of the marker: "full", "left", "right", "bottom",
# "top", or "none". markerfacecoloralt (mfcalt) colors the other part.
line.set_fillstyle("left")
line.set_markerfacecoloralt("yellow")
line.set(mfcalt="orange")  # => [None]
line.get_fillstyle(), line.get_markerfacecoloralt()  # => ('left', 'orange')
lines.Line2D.fillStyles  # => ('full', 'left', 'right', 'bottom', 'top', 'none')

# markevery draws only some markers: an int n draws every n-th marker. A
# slice, a list of indexes, or a float also works.
line.set_markevery(2)
line.get_markevery()  # => 2

# markers lists the marker codes. filled_markers lists the markers that
# have a face.
len(lines.Line2D.markers) > 20, lines.Line2D.filled_markers[:5]  # => (True, ('.', 'o',
#     'v', '^', '<'))
plt.close(fig)

####################################################
## 4. Picking and hit tests
####################################################

# pickradius is the distance in points for a click on the line.
# contains() tests a mouse event.
fig, ax = plt.subplots()
(line,) = ax.plot([0, 1], [0, 1], pickradius=5)
line.set_pickradius(10)
line.get_pickradius(), line.pickradius  # => (10, 10)
fig.canvas.draw()
x_pixel, y_pixel = ax.transData.transform((0.5, 0.5))
click = MouseEvent("button_press_event", fig.canvas, x_pixel, y_pixel)
line.contains(click)  # => (True, {'ind': array([0])})

# segment_hits() returns the indexes of the segments near a point.
lines.segment_hits(0.5, 0.5, np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.1)  # =>
#     array([0])


# VertexSelector calls process_selected() with the picked points. Set a
# picker on the line first.
class PrintSelected(lines.VertexSelector):
    selected: ClassVar[list[tuple[float, float]]] = []

    def process_selected(
        self,
        ind: Sequence[int],
        xs: ArrayLike,
        ys: ArrayLike,
    ) -> None:
        points = np.column_stack([xs, ys])
        PrintSelected.selected = [(float(x), float(y)) for x, y in points[list(ind)]]


# Make the selector for the line. A pick event calls process_selected().
line.set_picker(True)
selector = PrintSelected(line)
selector.onpick(PickEvent("pick_event", fig.canvas, click, line, ind=[0, 1]))
PrintSelected.selected  # => [(0.0, 0.0), (1.0, 1.0)]
plt.close(fig)

####################################################
## 5. AxLine
####################################################

# AxLine is an infinite line through two points or one point and a slope.
# Axes.axline() returns one.
fig, ax = plt.subplots()
diagonal = ax.axline((0, 0), (1, 1))
isinstance(diagonal, lines.AxLine), diagonal.get_xy1(), diagonal.get_xy2()  # => (True,
#     (0, 0), (1, 1))
diagonal.set_xy2(None)  # type: ignore[arg-type]
diagonal.set_slope(2)
diagonal.get_slope()  # => 2
diagonal.set_xy1((0, 1))
diagonal.get_xy1()  # => (0, 1)
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/lines_api.html
# - Line styles: https://matplotlib.org/3.11.2/gallery/lines_bars_and_markers/linestyles.html
# - Markevery demo: https://matplotlib.org/3.11.2/gallery/lines_bars_and_markers/markevery_demo.html

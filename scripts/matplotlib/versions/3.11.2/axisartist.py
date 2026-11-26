"""Learn mpl_toolkits.axisartist in Y minutes.

Module: matplotlib 3.11.2
Part:   mpl_toolkits.axisartist

mpl_toolkits.axisartist replaces the axis lines of an Axes with AxisArtist
objects. Each side ("left", "right", "bottom", "top") and each extra axis is
one AxisArtist with a line, ticks, tick labels, and a label. Use it for axis
lines through zero, arrow tips, and curved grids such as polar grids.

Install:
    pip install matplotlib==3.11.2
"""

from typing import cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.projections.polar import PolarTransform
from matplotlib.transforms import Affine2D
from mpl_toolkits import axisartist
from mpl_toolkits.axisartist import angle_helper, floating_axes, grid_finder
from mpl_toolkits.axisartist.grid_helper_curvelinear import GridHelperCurveLinear

####################################################
## 1. axisartist.Axes and the axis dict
####################################################

# Give axes_class=axisartist.Axes. ax.axis is a dict of AxisArtist objects.
fig = plt.figure()
ax = cast("axisartist.Axes", fig.add_subplot(axes_class=axisartist.Axes))
list(ax.axis.keys())  # => ['bottom', 'top', 'left', 'right']
type(ax.axis["bottom"]).__name__  # => 'AxisArtist'

# Hide or style one side. toggle() turns parts on and off: all, ticks,
# ticklabels, and label.
ax.axis["top"].set_visible(False)
ax.axis["right"].toggle(ticklabels=False, label=False)
ax.axis["bottom"].label.set_text("time")
ax.axis["bottom"].label.get_text()  # => 'time'

# set_axisline_style() adds an arrow at the end of the axis line.
ax.axis["bottom"].set_axisline_style("-|>", size=1.5)
type(ax.axis["bottom"].get_axisline_style()).__name__  # => 'FilledArrow'

# The parts: line, major_ticks, major_ticklabels, minor_ticks,
# minor_ticklabels, label, and offsetText.
ax.axis["left"].major_ticklabels.set_color("gray")
ax.axis["left"].major_ticks.set_ticksize(6)
ax.axis["left"].major_ticks.get_ticksize()  # => 6

# set_tick_direction() is "in", "out", or "inout". It replaces set_tick_out()
# (deprecated in 3.11). Ticks now point out by default.
ax.axis["left"].major_ticks.set_tick_direction("inout")
ax.axis["left"].major_ticks.get_tick_direction()  # => 'inout'

# set_axis_direction() turns the labels and the ticks to a side. Use it for
# axes that are not at the edges.
ax.axis["left"].set_axis_direction("right")
ax.axis["left"].set_ticklabel_direction("+")
ax.axis["left"].set_axislabel_direction("-")
plt.close(fig)

####################################################
## 2. Axes through zero and floating axes
####################################################

# AxesZero adds the "xzero" and "yzero" axes at x = 0 and y = 0.
fig = plt.figure()
zero_ax = cast("axisartist.AxesZero", fig.add_subplot(axes_class=axisartist.AxesZero))
zero_ax.plot([-1, 1], [-1, 1])
zero_ax.axis["xzero"].set_visible(True)
zero_ax.axis["xzero"].set_axisline_style("->")
sorted(zero_ax.axis.keys())  # => ['bottom', 'left', 'right', 'top', 'xzero', 'yzero']

# new_floating_axis(nth_coord, value) adds an axis at a constant value.
# nth_coord=0 holds x constant; nth_coord=1 holds y constant.
# new_fixed_axis(loc) adds another axis at a side.
zero_ax.axis["y=0.5"] = zero_ax.new_floating_axis(nth_coord=1, value=0.5)
zero_ax.axis["right2"] = zero_ax.new_fixed_axis(loc="right", offset=(20, 0))
"y=0.5" in zero_ax.axis, "right2" in zero_ax.axis  # => (True, True)
plt.close(fig)

####################################################
## 3. Curvilinear grids
####################################################

# GridHelperCurveLinear draws a grid for a transform, here a polar grid.
# angle_helper gives locators and formatters for degrees (LocatorDMS,
# FormatterDMS) and hours (LocatorHMS, FormatterHMS).
polar_transform = Affine2D().scale(np.pi / 180, 1) + PolarTransform()
helper = GridHelperCurveLinear(
    polar_transform,
    extreme_finder=angle_helper.ExtremeFinderCycle(
        20,
        20,
        lon_cycle=360,
        lat_cycle=None,
        lon_minmax=None,
        lat_minmax=(0, np.inf),
    ),
    grid_locator1=angle_helper.LocatorDMS(12),
    tick_formatter1=angle_helper.FormatterDMS(),
)
fig = plt.figure()
curved = fig.add_subplot(axes_class=axisartist.HostAxes, grid_helper=helper)
curved.grid(True)
fig.canvas.draw()
type(helper.grid_finder).__name__  # => 'GridFinder'

# The angle helpers alone: a locator returns (values, count, factor).
angle_helper.LocatorDMS(4)(0, 90)  # => (array([ 0, 30, 60, 90]), 4, 1.0)
angle_helper.FormatterDMS()("left", 1, [30, 45])  # => ['$30^{\\circ}$',
#                                                      '$45^{\\circ}$']
plt.close(fig)

# grid_finder gives GridFinder and its locators and formatters: MaxNLocator,
# FixedLocator, DictFormatter, and FormatterPrettyPrint.
grid_finder.FixedLocator([1, 2, 3])(0, 10)  # => (array([1, 2, 3]), 3, 1)
grid_finder.DictFormatter({1: "one", 2: "two"})("bottom", 1, [1, 2])  # => ['one',
#     'two']

####################################################
## 4. Floating axes and parasite axes
####################################################

# FloatingAxes draws a part of a grid, such as a quarter of a circle.
# extremes are (x1, x2, y1, y2). get_aux_axes() returns a parasite Axes for
# the data in the original coordinates.
quarter = floating_axes.GridHelperCurveLinear(polar_transform, extremes=(0, 90, 0, 1))
fig = plt.figure()
floating = cast(
    "floating_axes.FloatingAxes",
    fig.add_subplot(axes_class=floating_axes.FloatingAxes, grid_helper=quarter),
)
data_ax = floating.get_aux_axes(polar_transform)
data_ax.plot([10, 80], [0.5, 0.9])
type(floating).__name__, type(data_ax).__name__  # => ('FloatingAxesHostAxes',
#                                                     'AxesParasite')
plt.close("all")

####################################################
## 5. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/toolkits/axisartist.html
# - axisartist user guide: https://matplotlib.org/3.11.2/users/explain/toolkits/axisartist.html
# - Examples: https://matplotlib.org/3.11.2/gallery/axisartist/index.html

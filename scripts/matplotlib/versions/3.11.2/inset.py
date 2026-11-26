"""Learn matplotlib.inset in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.inset

matplotlib.inset gives InsetIndicator. An InsetIndicator draws a rectangle
around a region of the data and lines from the rectangle to an inset Axes
that zooms in on that region. Axes.indicate_inset() and
Axes.indicate_inset_zoom() return one.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.inset import InsetIndicator

x = np.linspace(0, 10, 200)

####################################################
## 1. Make an InsetIndicator
####################################################

# indicate_inset_zoom() uses the limits of the inset Axes as the region.
fig, ax = plt.subplots()
ax.plot(x, np.sin(x))
inset = ax.inset_axes((0.55, 0.55, 0.4, 0.4), xlim=(1, 2), ylim=(0.8, 1.05))
inset.plot(x, np.sin(x))
indicator = ax.indicate_inset_zoom(inset, edgecolor="black")
isinstance(indicator, InsetIndicator)  # => True

# rectangle is the Rectangle of the region. connectors are the four lines
# to the corners of the inset. Only two of them are visible.
indicator.rectangle.get_xy(), indicator.rectangle.get_width()  # => ((np.float64(1.0),
#     np.float64(0.8)), np.float64(1.0))
fig.canvas.draw()
connectors = indicator.connectors or ()
len(connectors), [line.get_visible() for line in connectors]  # => (4, [True, np.False_,
#     np.False_, True])

# indicate_inset() takes the bounds (x, y, width, height) in data
# coordinates. inset_ax is optional: with no inset, it draws only the
# rectangle.
region = ax.indicate_inset((6, -1, 2, 0.5), alpha=0.5)
region.connectors  # => None
plt.close(fig)

####################################################
## 2. Style the indicator
####################################################

# set_edgecolor(), set_color(), set_linestyle(), set_linewidth(), and
# set_alpha() style the rectangle and the connectors together.
fig, ax = plt.subplots()
inset = ax.inset_axes((0.6, 0.6, 0.35, 0.35), xlim=(0, 1), ylim=(0, 1))
indicator = ax.indicate_inset_zoom(inset)
indicator.set_edgecolor("red")
indicator.set_linestyle("--")
indicator.set_linewidth(2)
indicator.set_alpha(0.8)
indicator.rectangle.get_edgecolor(), indicator.rectangle.get_linewidth()  # => ((1.0,
#     0.0, 0.0, 0.8), 2.0)
indicator.set_color("blue")
indicator.set(zorder=5)
indicator.zorder, indicator.axes is ax  # => (5, True)

# draw() draws the indicator. The Axes calls it.
fig.canvas.draw()
plt.close(fig)

####################################################
## 3. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/inset_api.html
# - Zoom region inset example: https://matplotlib.org/3.11.2/gallery/subplots_axes_and_figures/zoom_inset_axes.html

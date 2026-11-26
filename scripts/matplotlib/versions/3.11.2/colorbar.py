"""Learn matplotlib.colorbar in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.colorbar

matplotlib.colorbar draws a colorbar: a bar that shows how the colors of a
plot map to values. Figure.colorbar() makes a Colorbar for an image, a mesh,
a contour set, or a scatter plot. Use the Colorbar methods to set the label,
the ticks, and the extensions.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colorbar
from matplotlib.colors import BoundaryNorm, Normalize
from matplotlib.ticker import FormatStrFormatter

data = np.arange(12.0).reshape(3, 4)

####################################################
## 1. Make a colorbar
####################################################

# fig.colorbar(mappable, ax=ax) adds a colorbar next to the Axes. The
# mappable is the result of imshow(), pcolormesh(), contourf(), or
# scatter(). It returns a Colorbar.
fig, ax = plt.subplots()
image = ax.imshow(data, cmap="viridis")
bar = fig.colorbar(image, ax=ax, label="value")
type(bar).__name__, bar.ax.get_ylabel()  # => ('Colorbar', 'value')

# location ("left", "right", "top", "bottom") or orientation places the
# colorbar. shrink, aspect, fraction, and pad set its size and its space.
bottom_bar = fig.colorbar(
    image,
    ax=ax,
    location="bottom",
    shrink=0.8,
    aspect=30,
    pad=0.1,
)
bottom_bar.orientation, type(bottom_bar.long_axis).__name__  # => ('horizontal',
#     'XAxis')

# cax gives an Axes for the colorbar. ColorbarBase is the same class as
# Colorbar.
cax = fig.add_axes((0.92, 0.1, 0.02, 0.8))
own_bar = colorbar.Colorbar(cax, image)
colorbar.ColorbarBase is colorbar.Colorbar, own_bar.ax is cax  # => (True, True)
plt.close(fig)

####################################################
## 2. Ticks, label, and format
####################################################

# set_ticks() and set_ticklabels() set the ticks. get_ticks() returns them.
fig, ax = plt.subplots()
image = ax.imshow(data)
bar = fig.colorbar(image, ax=ax)
bar.set_ticks([0, 5, 11], labels=["low", "mid", "high"])
bar.get_ticks()  # => array([ 0, 5, 11])

# set_label() sets the label. loc moves it along the bar.
bar.set_label("temperature", loc="top")
bar.ax.get_ylabel()  # => 'temperature'

# format formats the tick labels. locator and formatter are the tick
# locator and formatter. minorticks_on() adds minor ticks.
formatted = fig.colorbar(image, ax=ax, format="%.1f °C")
type(formatted.formatter).__name__  # => 'FormatStrFormatter'
formatted.formatter = FormatStrFormatter("%d")
formatted.minorticks_on()
type(formatted.minorlocator).__name__  # => 'AutoMinorLocator'
formatted.minorticks_off()
type(formatted.locator).__name__  # => 'AutoLocator'
plt.close(fig)

####################################################
## 3. Extensions, boundaries, and lines
####################################################

# extend="both", "min", or "max" draws triangles for the values outside
# vmin and vmax. extendfrac and extendrect change their shape.
fig, ax = plt.subplots()
image = ax.imshow(data, vmin=2, vmax=9)
extended = fig.colorbar(image, ax=ax, extend="both", extendfrac=0.1, extendrect=True)
extended.extend  # => 'both'

# A BoundaryNorm makes discrete colors. spacing="proportional" sizes each
# color by its interval. drawedges=True draws lines between the colors.
norm = BoundaryNorm([0, 2, 5, 12], ncolors=256)
discrete = ax.pcolormesh(data, norm=norm, cmap="viridis")
steps = fig.colorbar(discrete, ax=ax, spacing="proportional", drawedges=True)
steps.spacing, steps.drawedges  # => ('proportional', True)
#     0., 2., 5., 12.])

# add_lines() draws the lines of a contour set on the colorbar.
filled = ax.contourf(data, levels=3)
lines = ax.contour(data, levels=3, colors="black")
contour_bar = fig.colorbar(filled, ax=ax)
contour_bar.add_lines(lines)
len(contour_bar.lines)  # => 1
plt.close(fig)

####################################################
## 4. Update and remove
####################################################

# If the norm or the colormap of the mappable changes, update_normal()
# updates the colorbar. update_ticks() draws the ticks again.
fig, ax = plt.subplots()
image = ax.imshow(data)
bar = fig.colorbar(image, ax=ax)
image.set_norm(Normalize(vmin=0, vmax=100))
bar.update_normal(image)
bar.norm.vmax  # => 100.0
bar.update_ticks()

# set_alpha() sets the transparency. remove() deletes the colorbar and gives
# the space back to the Axes.
bar.set_alpha(0.5)
bar.remove()
len(fig.axes)  # => 1

# drag_pan() pans the colorbar range interactively. n_rasterize is the
# number of colors above which the colors draw as an image.
colorbar.Colorbar.n_rasterize  # => 50
plt.close(fig)

####################################################
## 5. make_axes() and make_axes_gridspec()
####################################################

# make_axes() makes an Axes for a colorbar by taking space from the parent
# Axes. It returns the Axes and the keyword arguments for the colorbar.
fig, ax = plt.subplots()
cax, kwargs = colorbar.make_axes(ax, location="right", fraction=0.1)
type(cax).__name__, kwargs  # => ('Axes', {'orientation': 'vertical', 'ticklocation':
#                                'right'})

# make_axes_gridspec() does the same with a GridSpec. It works with
# tight_layout().
fig2, ax2 = plt.subplots()
grid_cax, grid_kwargs = colorbar.make_axes_gridspec(ax2, location="bottom")
grid_kwargs["orientation"]  # => 'horizontal'
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/colorbar_api.html
# - Colorbar placement: https://matplotlib.org/3.11.2/users/explain/axes/colorbar_placement.html
# - Customized colorbars: https://matplotlib.org/3.11.2/users/explain/colors/colorbar_only.html

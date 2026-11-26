"""Learn matplotlib in Y minutes.

Module: matplotlib 3.11.2
Part:   hello (basic usage)

matplotlib draws static, animated, and interactive charts in Python. A Figure
holds one or more Axes, and each Axes is one plot with an x-axis and a y-axis.
Use it to plot NumPy arrays and to save the charts as PNG, PDF, or SVG files.

Install:
    pip install matplotlib==3.11.2
"""

import io

import matplotlib

# Select the non-interactive "Agg" backend before you import pyplot. Then the
# script runs without a display. Remove this line to see plot windows.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

####################################################
## 1. Import and check the version
####################################################

# The convention is "import matplotlib.pyplot as plt".
matplotlib.__version__  # => '3.11.2'
matplotlib.get_backend()  # => 'Agg'

####################################################
## 2. Make a Figure and an Axes
####################################################

# plt.subplots() makes a Figure and one Axes. figsize is in inches.
fig, ax = plt.subplots(figsize=(6, 4))
type(fig).__name__, type(ax).__name__  # => ('Figure', 'Axes')
fig.get_size_inches()  # => array([6., 4.])

# Give nrows and ncols for a grid of Axes. Then axs is a NumPy array.
grid_fig, axs = plt.subplots(nrows=2, ncols=2)
axs.shape  # => (2, 2)

####################################################
## 3. Plot data on the Axes
####################################################

x = np.linspace(0, 2 * np.pi, 50)

# plot() draws lines. It returns a list of Line2D objects.
lines = ax.plot(x, np.sin(x), label="sin", color="tab:blue")
ax.plot(x, np.cos(x), "--", label="cos", linewidth=2)
len(lines), lines[0].get_label()  # => (1, 'sin')

# scatter() draws markers. bar() draws bars.
points = axs[0, 0].scatter([1, 2, 3], [3, 1, 2], s=40, c="red")
type(points).__name__  # => 'PathCollection'
axs[0, 1].bar(["a", "b", "c"], [3, 5, 2])  # => <BarContainer object of 3 artists>

# hist() draws a histogram. It returns the counts, the bin edges, and the bars.
rng = np.random.default_rng(0)
counts, edges, bars = axs[1, 0].hist(rng.normal(size=100), bins=5)
counts  # => array([ 2., 26., 31., 24., 17.])

# imshow() draws a 2D array as an image.
image = axs[1, 1].imshow(np.arange(12).reshape(3, 4), cmap="viridis")
image.get_size()  # => (3, 4)

####################################################
## 4. Labels, title, legend, and limits
####################################################

ax.set_xlabel("x (radians)")  # => Text(0.5, 0, 'x (radians)')
ax.set_ylabel("y")  # => Text(0, 0.5, 'y')
ax.set_title("Sine and cosine")  # => Text(0.5, 1.0, 'Sine and cosine')
ax.set_xlim(0, 2 * np.pi)  # => (0.0, 6.283185307179586)
ax.grid(True)

# legend() uses the label of each plotted item.
legend = ax.legend(loc="upper right")
[text.get_text() for text in legend.get_texts()]  # => ['sin', 'cos']

# layout="constrained" in plt.subplots() keeps the labels from overlapping.
# On an existing Figure, use fig.tight_layout().
grid_fig.tight_layout()

####################################################
## 5. Save and close the figure
####################################################

# savefig() writes the figure. The file extension or format selects the type.
# Here, an in-memory buffer replaces a file name such as "plot.png".
buffer = io.BytesIO()
fig.savefig(buffer, format="png", dpi=100)
buffer.getvalue()[:4]  # => b'\x89PNG'

# plt.show() opens a window with an interactive backend. With Agg, it does
# nothing. Close the figures when you do not need them any more.
plt.close("all")
plt.get_fignums()  # => []

####################################################
## 6. Next steps
####################################################

# - matplotlib_part.py: Gives the configuration: rcParams, backends, colormaps, and
#   directories.
# - animation.py: Makes animations and saves them with movie writers.
# - artist.py: Gives the Artist base class and the property functions.
# - axes_plotting_basic.py: Draws lines, markers, bars, pies, and reference lines.
# - axes_plotting_statistics.py: Draws spectra, box plots, violins, and histograms.
# - axes_plotting_arrays.py: Draws images, contours, meshes, triangles, and arrows.
# - axes_text.py: Adds text, annotations, tables, insets, and secondary axes.
# - axes_appearance.py: Sets the frame, grid, colors, labels, title, and legend.
# - axes_limits.py: Sets the limits, the direction, the scales, the margins, and the
#   aspect.
# - axes_ticks.py: Sets the tick positions, the tick labels, and the units.
# - axes_artists.py: Adds artists, twins and shares Axes, and moves Axes.
# - axes_other.py: Gives callbacks, navigation, children, drawing, and transforms.
# - axis.py: Controls one axis: ticks, labels, locators, and formatters.
# - backend_bases.py: Gives the canvas, renderer, events, and manager base classes.
# - backend_managers.py: Gives the ToolManager of the interactive tools.
# - backend_tools.py: Gives the tools of the toolbar (zoom, pan, home, save).
# - backends.py: Draws to PNG, PDF, SVG, PS, and PGF, and lists the backends.
# - bezier.py: Evaluates and splits Bezier curves.
# - category.py: Plots string categories on an axis.
# - cbook.py: Gives helper functions and the CallbackRegistry.
# - cm.py: Gives the colormap registry and ScalarMappable.
# - collections_part.py: Draws many similar shapes as one artist.
# - colorbar.py: Draws a colorbar for a colormapped artist.
# - colorizer.py: Maps data to colors with a norm and a colormap.
# - colors.py: Converts colors and gives colormaps and norms.
# - container.py: Groups the artists of bar, errorbar, and stem plots.
# - contour.py: Gives ContourSet and the contour labels.
# - dates.py: Converts dates and gives date locators and formatters.
# - dviread.py: Reads the DVI files and the font maps of TeX.
# - figure.py: Gives Figure and SubFigure: Axes, labels, size, and saving.
# - font_manager.py: Finds fonts and gives FontProperties.
# - ft2font.py: Gives the FreeType wrapper that renders the glyphs.
# - gridspec.py: Makes grids of subplots with different sizes.
# - hatch.py: Makes the hatch patterns of patches.
# - image.py: Reads, writes, and draws images.
# - inset.py: Gives InsetIndicator for zoom insets.
# - layout_engine.py: Gives the constrained, tight, and compressed layouts.
# - legend.py: Gives the Legend class and its options.
# - legend_handler.py: Draws the legend entries of each artist type.
# - lines.py: Gives Line2D and the line styles.
# - markers.py: Gives the marker styles.
# - mathtext.py: Parses and renders math expressions.
# - mlab.py: Gives the spectral functions and the window functions.
# - offsetbox.py: Places boxes of artists in points, not in data units.
# - patches.py: Draws 2D shapes: rectangles, circles, polygons, and arrows.
# - path.py: Gives Path, the series of vertices and codes of each shape.
# - patheffects.py: Adds strokes and shadows to lines and text.
# - pyplot_figures.py: Makes, selects, saves, and closes Figures and Axes.
# - pyplot_plotting.py: Plots on the current Axes.
# - pyplot_axis.py: Sets the current Axes, colormaps, rcParams, and properties.
# - projections.py: Gives the polar and geographic projections.
# - quiver.py: Gives Quiver, QuiverKey, and Barbs.
# - rcsetup.py: Validates the values of rcParams.
# - sankey.py: Draws Sankey flow diagrams.
# - scale.py: Gives the axis scales: linear, log, symlog, logit, and more.
# - spines.py: Controls the lines around the Axes.
# - style.py: Uses and lists the style sheets.
# - table.py: Draws tables on an Axes.
# - testing.py: Compares images and figures in tests.
# - text.py: Gives Text and Annotation.
# - texmanager.py: Renders text with an external LaTeX.
# - ticker.py: Gives the tick locators and the tick formatters.
# - transforms.py: Converts between data, Axes, Figure, and display coordinates.
# - tri.py: Makes and uses triangular grids.
# - typing_part.py: Gives the type aliases of the API.
# - units.py: Adds support for your own data types.
# - widgets.py: Gives sliders, buttons, selectors, and cursors.
# - mplot3d.py: Draws 3D plots.
# - axes_grid1.py: Makes grids of Axes, dividers, and anchored artists.
# - axisartist.py: Draws custom axis lines and curvilinear grids.
# - pylab_part.py: Gives the old MATLAB-style namespace. Do not use it.

####################################################
## 7. References
####################################################

# - Quick start guide: https://matplotlib.org/3.11.2/users/explain/quick_start.html
# - API reference: https://matplotlib.org/3.11.2/api/index.html
# - Tutorials: https://matplotlib.org/3.11.2/tutorials/index.html
# - Examples gallery: https://matplotlib.org/3.11.2/gallery/index.html

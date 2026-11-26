"""Learn matplotlib.figure in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.figure

matplotlib.figure gives Figure, the top container of a plot, and SubFigure,
a figure inside a figure. A Figure holds the Axes, the figure titles and
labels, the legends, and the colorbars. Use the Figure methods to add Axes,
to set the size and the layout, and to save the figure.

Install:
    pip install matplotlib==3.11.2
"""

import io
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex
from matplotlib.figure import Figure, SubFigure, figaspect
from matplotlib.patches import Rectangle

####################################################
## 1. Make a Figure
####################################################

# plt.figure() makes a Figure that pyplot manages. figsize is (width,
# height) in inches. dpi is the number of pixels for each inch.
fig = plt.figure(figsize=(6, 4), dpi=100)
fig.get_size_inches(), fig.get_dpi()  # => (array([6., 4.]), 100)

# figsize can have a unit: "in" (default), "cm", or "px". None uses the
# rcParams value for one side. Both are new in 3.11.
plt.figure(figsize=(600, 300, "px"), dpi=100).get_size_inches()  # => array([6., 3.])
half_size = plt.figure(figsize=(None, 2))  # type: ignore[arg-type]
half_size.get_size_inches()  # => array([6.4, 2. ])

# Figure() makes a Figure with no pyplot. Use it in web servers and
# libraries. It is not in plt.get_fignums().
standalone = Figure(
    figsize=(3, 2),
    facecolor="lightgray",
    edgecolor="black",
    linewidth=2,
)
to_hex(standalone.get_facecolor()), standalone.get_linewidth()  # => ('#d3d3d3', 2.0)

# figaspect() returns a figure size with an aspect ratio (height / width).
figaspect(0.5)  # => array([9.6, 4.8])
plt.close("all")

####################################################
## 2. Add Axes
####################################################

# add_subplot() adds one Axes in a grid. subplots() adds a grid of Axes.
# get_axes() and axes list them.
fig = plt.figure()
first = fig.add_subplot(2, 1, 1)
second = fig.add_subplot(212, sharex=first)
len(fig.get_axes()), fig.axes[1] is second  # => (2, True)

# subplots() returns an array of Axes. squeeze=False always returns a 2D
# array. sharex and sharey share the limits. gridspec_kw sets the ratios.
grid_fig = plt.figure()
axs = grid_fig.subplots(2, 3, sharey=True, gridspec_kw={"width_ratios": [1, 2, 1]})
axs.shape  # => (2, 3)

# add_axes() adds an Axes at (left, bottom, width, height) in figure
# coordinates (0 to 1).
inset = fig.add_axes((0.6, 0.6, 0.3, 0.3))
np.round(inset.get_position().bounds, 2)  # => array([0.6, 0.6, 0.3, 0.3])

# subplot_mosaic() makes Axes from a layout of names. It returns a dict.
# Use "." for an empty cell. A string with ";" also works.
mosaic_fig = plt.figure()
axd = mosaic_fig.subplot_mosaic([["top", "top"], ["left", "right"]])
sorted(axd)  # => ['left', 'right', 'top']
sorted(plt.figure().subplot_mosaic("AB;C.", width_ratios=[2, 1]))  # => ['A', 'B', 'C']

# add_gridspec() returns a GridSpec for more control. See gridspec.py.
spec = fig.add_gridspec(3, 3)
top_row = fig.add_subplot(spec[0, :])
spec[0, :].colspan, top_row.get_subplotspec() is not None  # => (range(0, 3), True)

# delaxes() removes an Axes. gca() returns the current Axes and sca()
# sets it.
fig.delaxes(inset)
fig.sca(first)
fig.gca() is first  # => True
plt.close("all")

####################################################
## 3. SubFigures
####################################################

# subfigures() splits a figure into SubFigures. Each SubFigure has its own
# Axes, titles, and colorbars. add_subfigure() adds one SubFigure.
fig = plt.figure(layout="constrained")
left, right = fig.subfigures(1, 2, wspace=0.05, width_ratios=[2, 1])  # type: ignore[misc]
type(left).__name__, isinstance(left, SubFigure)  # => ('SubFigure', True)
left.subplots(2, 1)
right.subplots(1, 1)
left.suptitle("Left side")
right.set_facecolor("lightyellow")
len(fig.axes), len(left.axes)  # => (3, 2)

# A SubFigure has the same methods: add_subplot(), subplot_mosaic(),
# add_gridspec(), colorbar(), legend(), and more.
nested = right.add_subfigure(right.add_gridspec(2, 1)[1])
nested.get_figure(root=True) is fig, nested.get_figure(root=False) is right  # => (True,
#     True)
nested.get_dpi() == fig.get_dpi()  # => True
plt.close("all")

####################################################
## 4. Titles, labels, legends, and text
####################################################

# suptitle() adds a title over all the Axes. supxlabel() and supylabel()
# add shared axis labels.
fig, axs = plt.subplots(1, 2)
fig.suptitle("Results", fontsize=14)
fig.supxlabel("time")
fig.supylabel("value")
fig.get_suptitle(), fig.get_supxlabel(), fig.get_supylabel()  # => ('Results', 'time',
#     'value')

# legend() makes one legend for the lines of all the Axes.
axs[0].plot([0, 1], label="a")
axs[1].plot([1, 0], label="b")
figure_legend = fig.legend(loc="outside upper center", ncols=2)
[text.get_text() for text in figure_legend.get_texts()]  # => ['a', 'b']

# text() writes text in figure coordinates.
fig.text(0.01, 0.01, "Source: data.csv", fontsize=8).get_position()  # => (0.01, 0.01)

# colorbar() adds a colorbar. ax= takes the space from these Axes.
image = axs[0].imshow(np.eye(3))
fig.colorbar(image, ax=axs, shrink=0.8).ax.get_label()  # => '<colorbar>'
plt.close(fig)

# align_labels() aligns the axis labels of the subplots. align_xlabels(),
# align_ylabels(), and align_titles() align one kind.
fig, axs = plt.subplots(2, 1)
axs[0].set_ylabel("short")
axs[1].set_ylabel("a long label")
axs[1].set_yticks([0, 1000000])
fig.align_labels()
fig.align_xlabels()
fig.align_ylabels(axs)
fig.align_titles()

# autofmt_xdate() rotates and aligns the x tick labels (for dates).
fig.autofmt_xdate(rotation=45, ha="right")
axs[1].get_xticklabels()[0].get_rotation()  # => 45.0
plt.close(fig)

####################################################
## 5. Size, dpi, and appearance
####################################################

# set_size_inches(), set_figwidth(), and set_figheight() change the size.
# set_dpi() changes the dots per inch. dpi is also an attribute.
fig = plt.figure()
fig.set_size_inches(8, 3)
fig.set_figwidth(5)
fig.set_figheight(2)
fig.set_dpi(50)
fig.get_figwidth(), fig.get_figheight(), fig.dpi  # => (np.float64(5.0),
#                                                      np.float64(2.0), 50)

# set_facecolor(), set_edgecolor(), set_linewidth(), and set_frameon()
# style the background patch.
fig.set_facecolor("white")
fig.set_edgecolor("gray")
fig.set_linewidth(1.5)
fig.set_frameon(False)
to_hex(fig.get_facecolor()), to_hex(fig.get_edgecolor())  # => ('#ffffff', '#808080')
fig.get_linewidth(), fig.get_frameon()  # => (1.5, False)
plt.close(fig)

####################################################
## 6. Layout
####################################################

# layout="constrained" (or "tight", "compressed") selects a layout engine.
# It moves the Axes so that the labels do not overlap.
fig = plt.figure(layout="constrained")
type(fig.get_layout_engine()).__name__  # => 'ConstrainedLayoutEngine'
fig.set_layout_engine("tight")
type(fig.get_layout_engine()).__name__  # => 'TightLayoutEngine'
fig.set_layout_engine("none")

# subplots_adjust() sets the space around and between the subplots in
# figure coordinates. Use it with no layout engine.
fig.subplots(2, 2)
fig.subplots_adjust(left=0.1, right=0.95, hspace=0.4, wspace=0.3)
fig.subplotpars.left, fig.subplotpars.hspace  # => (0.1, 0.4)

# tight_layout() runs the tight layout once. The set_tight_layout(),
# set_constrained_layout(), and related methods are discouraged: use
# set_layout_engine().
fig.tight_layout(pad=1.0)
fig.get_tight_layout(), fig.get_constrained_layout()  # => (False, False)
plt.close(fig)

####################################################
## 7. Save a figure
####################################################

# savefig() writes the figure. The extension selects the format. dpi,
# bbox_inches="tight", pad_inches, transparent, and facecolor change the
# output. metadata adds information.
fig, ax = plt.subplots(figsize=(3, 2))
ax.plot([0, 1], [0, 1])
with tempfile.TemporaryDirectory() as tmp:
    png_path = Path(tmp) / "plot.png"
    fig.savefig(
        png_path,
        dpi=150,
        bbox_inches="tight",
        pad_inches=0.1,
        transparent=True,
    )
    png_path.read_bytes()[:4]  # => b'\x89PNG'
    fig.savefig(Path(tmp) / "plot.svg", metadata={"Title": "Line"})
    sorted(path.suffix for path in Path(tmp).iterdir())  # => ['.png', '.svg']

# format= saves to a file object, such as a buffer.
buffer = io.BytesIO()
fig.savefig(buffer, format="pdf")
buffer.getvalue()[:5]  # => b'%PDF-'
plt.close(fig)

####################################################
## 8. Artists, drawing, and the canvas
####################################################

# add_artist() adds an artist in figure coordinates. figimage() adds an
# image in pixels. get_children() returns the child artists.
fig = plt.figure(figsize=(3, 2), dpi=100)
frame = fig.add_artist(
    Rectangle((0.05, 0.05), 0.9, 0.9, fill=False, transform=fig.transFigure),
)
type(fig.figimage(np.zeros((10, 10)), xo=5, yo=5)).__name__  # => 'FigureImage'
frame in fig.get_children()  # => True

# draw_without_rendering() computes the layout with no output. draw() and
# draw_artist() draw with a renderer.
fig.draw_without_rendering()
fig.get_window_extent().bounds  # => (np.float64(0.0), np.float64(0.0),
#                                    np.float64(300.0), np.float64(200.0))
fig.get_tightbbox() is not None  # => True

# clear() (or clf()) removes all the Axes and artists. It also resets the
# subplot parameters (new in 3.11).
fig.add_subplot()
fig.clear()
len(fig.axes)  # => 0

# The canvas draws the figure. set_canvas() changes it. show() shows the
# window with an interactive backend.
type(fig.canvas).__name__  # => 'FigureCanvasAgg'

# pick() sends pick events. add_axobserver() calls a function when the
# Axes change. ginput() and waitforbuttonpress() wait for mouse clicks.
changes: list[int] = []
fig.add_axobserver(lambda changed: changes.append(len(changed.axes)))
fig.add_subplot()
changes  # => [1]
plt.close("all")

# plt.figure(fig) attaches a Figure() to pyplot, so that plt.show() shows
# it. New in 3.11.
own = Figure()
plt.figure(own) is own, plt.get_fignums()  # => (True, [1])
plt.close("all")

####################################################
## 9. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/figure_api.html
# - Introduction to Figures: https://matplotlib.org/3.11.2/users/explain/figure/figure_intro.html
# - Arranging multiple Axes: https://matplotlib.org/3.11.2/users/explain/axes/arranging_axes.html

"""Learn the axis and configuration functions of matplotlib.pyplot in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.pyplot (Axis configuration, Colormapping, Configuration, and Other)

These pyplot functions change the current Axes: the labels, the limits, the
scales, the ticks, and the grid. Other functions set the colormap of the
current image, change the rcParams, and get or set the properties of
artists. With no arguments, most of them return the current value.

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
from matplotlib.lines import Line2D

####################################################
## 1. Labels, titles, limits, and scales
####################################################

# xlabel(), ylabel(), title(), and suptitle() set the text of the current
# Axes and Figure. They return the Text objects.
plt.figure()
plt.plot([1, 10, 100], [1, 2, 3])
plt.xlabel("x").get_text(), plt.ylabel("y").get_text()  # => ('x', 'y')
plt.title("Title", loc="left").get_text()  # => 'Title'
plt.suptitle("Figure title").get_text()  # => 'Figure title'

# xlim() and ylim() set the limits. With no arguments, they return them.
plt.xlim(1, 100)  # => (1.0, 100.0)
plt.ylim(bottom=0)  # => (0.0, 3.1)
plt.xlim()  # => (np.float64(1.0), np.float64(100.0))

# xscale() and yscale() set the scales.
plt.xscale("log")
plt.yscale("linear")
plt.gca().get_xscale()  # => 'log'
plt.close("all")

####################################################
## 2. Ticks, grid, and the axis box
####################################################

# xticks() and yticks() set the ticks and the labels. With no arguments,
# they return the ticks and the labels.
plt.figure()
plt.plot([0, 10], [0, 1])
plt.xticks([0, 5, 10], ["start", "mid", "end"], rotation=45)
locations, labels = plt.xticks()
locations, [label.get_text() for label in labels]  # => (array([ 0, 5, 10]), ['start',
#                                                       'mid', 'end'])
plt.yticks([0, 0.5, 1])
plt.yticks()[0]  # => array([0. , 0.5, 1. ])

# tick_params() styles the ticks. ticklabel_format() sets the number
# format. locator_params() changes the number of ticks.
plt.tick_params(axis="x", direction="in", length=6)
plt.ticklabel_format(axis="y", style="plain")
plt.locator_params(axis="y", nbins=3)

# minorticks_on() and minorticks_off() show and hide the minor ticks.
plt.minorticks_on()
plt.minorticks_off()

# grid() shows the grid lines. box() shows or hides the Axes frame.
plt.grid(True, linestyle=":")
plt.box(False)
plt.gca().get_frame_on()  # => False

# axis() sets the limits or a mode: "off", "equal", "tight", "square".
plt.axis((0, 10, 0, 2))  # => (np.float64(0.0), np.float64(10.0), np.float64(0.0),
#                             np.float64(2.0))
plt.axis("off")  # => (np.float64(0.0), np.float64(10.0), np.float64(0.0),
#                     np.float64(2.0))

# autoscale() turns on the autoscaling of the current Axes.
plt.autoscale(enable=True, axis="both", tight=False)
plt.close("all")

# rgrids() and thetagrids() set the grid lines of a polar Axes.
plt.figure()
plt.polar([0, np.pi], [1, 2])
radial_lines, radial_labels = plt.rgrids([0.5, 1.5], labels=["half", "1.5"])
[label.get_text() for label in radial_labels]  # => ['half', '1.5']
angle_lines, angle_labels = plt.thetagrids([0, 90, 180, 270])
[label.get_text() for label in angle_labels]  # => ['0°', '90°', '180°', '270°']
plt.close("all")

####################################################
## 3. Colormapping
####################################################

# set_cmap() and clim() change the colormap and the limits of the current
# image. gci() returns the current image.
plt.figure()
plt.imshow(np.arange(6).reshape(2, 3))
plt.set_cmap("magma")
plt.clim(0, 10)
current_image = plt.gci()
current_image.get_cmap().name if current_image else None  # => 'magma'
current_image.get_clim() if current_image else None  # => (0, 10.0)

# colorbar() adds a colorbar for the current image. sci() sets the current
# image.
type(plt.colorbar(label="value")).__name__  # => 'Colorbar'
second_image = plt.imshow(np.eye(2))
plt.sci(second_image)
plt.gci() is second_image  # => True
plt.close("all")

# get_cmap() returns a colormap by name. matplotlib.colormaps and
# matplotlib.color_sequences are the registries.
plt.get_cmap("viridis").name, plt.get_cmap("viridis", 8).N  # => ('viridis', 8)
"plasma" in plt.colormaps(), len(plt.color_sequences["tab10"])  # => (True, 10)

# imsave() and imread() save and read images. See image.py.
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "square.png"
    plt.imsave(path, np.eye(3), cmap="gray")
    plt.imread(path).shape  # => (3, 3, 4)

####################################################
## 4. Configuration: rcParams
####################################################

# rcParams holds the defaults. rc() sets a group of keys. rcdefaults()
# restores the defaults. rc_context() changes them for a with block.
plt.rcParams["lines.linewidth"]  # => 1.5
plt.rc("lines", linewidth=3)
plt.rcParams["lines.linewidth"]  # => 3.0
plt.rcdefaults()
with plt.rc_context({"axes.grid": True}):
    plt.figure()
    plt.gca().xaxis.get_gridlines()[0].get_visible()  # => True
plt.close("all")

# xkcd() makes hand-drawn plots. Use it as a context manager. It needs the
# "xkcd Script" or "Humor Sans" font for the full effect.
with plt.xkcd(scale=1, length=100, randomness=2):
    plt.rcParams["path.sketch"]  # => (1.0, 100.0, 2.0)
plt.rcParams["path.sketch"]  # => None

# set_loglevel() sets the log level of matplotlib.
plt.set_loglevel("WARNING")

####################################################
## 5. Properties and events
####################################################

# setp() sets properties of artists. getp() and get() return a property.
plt.figure()
plot_lines = plt.plot([0, 1], [0, 1], [0, 1], [1, 0])
plt.setp(plot_lines, linewidth=2, color="gray")  # => [None, None, None, None]
plt.getp(plot_lines[0], "linewidth"), plt.get(plot_lines[1], "color")  # => (2.0,
#     'gray')

# findobj() searches the artists of the current figure, or of o.
len(plt.findobj(match=Line2D)) >= 2  # => True

# connect() and disconnect() connect a function to a canvas event of the
# current figure.
events: list[str] = []
connection = plt.connect("draw_event", lambda event: events.append(event.name))
plt.gcf().canvas.draw()
events  # => ['draw_event']
plt.disconnect(connection)

# get_current_fig_manager() returns the FigureManager of the current
# figure. new_figure_manager() makes a manager for a new figure.
plt.get_current_fig_manager() is plt.gcf().canvas.manager  # => True
new_manager = plt.new_figure_manager(99)  # type: ignore[no-untyped-call]
type(new_manager).__name__  # => 'FigureManagerBase'

# ginput() waits for mouse clicks and returns their positions.
# waitforbuttonpress() waits for a click or a key. Both need an
# interactive backend.
# points = plt.ginput(n=3, timeout=30)
# plt.waitforbuttonpress()
buffer = io.BytesIO()
plt.savefig(buffer, format="svg")
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/pyplot_summary.html
# - Customizing with rcParams: https://matplotlib.org/3.11.2/users/explain/customizing.html
# - Pyplot tutorial: https://matplotlib.org/3.11.2/tutorials/pyplot.html

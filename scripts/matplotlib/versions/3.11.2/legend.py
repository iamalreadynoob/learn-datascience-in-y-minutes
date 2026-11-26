"""Learn matplotlib.legend in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.legend

matplotlib.legend gives the Legend class. Axes.legend() and Figure.legend()
make a Legend from the labeled artists. The Legend options set the position,
the columns, the frame, the title, and the size of the entries. Use the
Legend methods to change a legend after you make it.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent
from matplotlib.font_manager import FontProperties
from matplotlib.legend import DraggableLegend, Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

####################################################
## 1. Make a legend
####################################################

# ax.legend() uses the label of each artist. It returns a Legend.
fig, ax = plt.subplots()
ax.plot([0, 1], label="up")
ax.plot([1, 0], label="down")
ax.bar([0.5], [0.5], label="bar")
legend = ax.legend()
type(legend).__name__, [text.get_text() for text in legend.get_texts()]  # => ('Legend',
#     ['up', 'down', 'bar'])

# get_lines(), get_patches(), and get_texts() return the entries.
len(legend.get_lines()), len(legend.get_patches())  # => (2, 1)

# Give handles and labels to select the entries or to use your own
# artists, such as Patch and Line2D.
custom = ax.legend(
    handles=[Patch(color="red"), Line2D([], [], marker="o", linestyle="")],
    labels=["area", "points"],
)
[text.get_text() for text in custom.get_texts()]  # => ['area', 'points']

# Legend() makes a legend directly. Add it with add_artist() to keep two
# legends on one Axes.
first = ax.legend(handles=[Patch(color="blue")], labels=["first"], loc="upper left")
ax.add_artist(first)
second = Legend(ax, [Line2D([], [])], ["second"], loc="lower right")
ax.add_artist(second)
len(ax.artists) >= 2  # => True
plt.close(fig)

####################################################
## 2. Position
####################################################

# loc is "best" (default for Axes), "upper right", "upper left", "lower
# left", "lower right", "right", "center left", "center right", "lower
# center", "upper center", or "center". A number from 0 to 10 also works.
fig, ax = plt.subplots()
ax.plot([0, 1], label="line")
legend = ax.legend(loc="upper left")
fig.canvas.draw()
middle_x = ax.bbox.x0 + ax.bbox.width / 2
legend.get_window_extent().x1 < middle_x  # => np.True_

# set_loc() changes the position.
legend.set_loc("lower right")
fig.canvas.draw()
legend.get_window_extent().x0 > middle_x  # => np.True_

# bbox_to_anchor gives the box for loc, in Axes coordinates by default. Use
# it to put the legend outside the Axes.
outside = ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
outside.get_bbox_to_anchor().bounds[0] > ax.bbox.x1  # => np.True_
outside.set_bbox_to_anchor((0.5, 0.5), transform=ax.transAxes)

# For Figure.legend(), "outside upper center" puts it above the Axes with a
# constrained layout.
fig2, ax2 = plt.subplots(layout="constrained")
ax2.plot([0, 1], label="line")
fig2.legend(loc="outside upper center").get_texts()[0].get_text()  # => 'line'
plt.close("all")

####################################################
## 3. Layout and style
####################################################

# ncols sets the number of columns. title adds a title. fontsize,
# title_fontsize, and labelcolor style the text.
fig, ax = plt.subplots()
for number in range(4):
    ax.plot([0, number], label=f"line {number}")
legend = ax.legend(
    ncols=2,
    title="Lines",
    fontsize=8,
    title_fontsize=10,
    labelcolor="linecolor",
)
legend.get_title().get_text()  # => 'Lines'
legend.set_ncols(4)
legend.set_title("All lines", prop=FontProperties(weight="bold"))
legend.get_title().get_text()  # => 'All lines'

# frameon, framealpha, facecolor, edgecolor, fancybox, and shadow style the
# frame. linewidth sets the frame line width (new in 3.11).
styled = ax.legend(
    framealpha=0.5,
    facecolor="white",
    edgecolor="black",
    fancybox=False,
    linewidth=2,
)
styled.get_frame().get_linewidth(), styled.get_frame_on()  # => (2.0, True)
styled.set_frame_on(False)
styled.get_frame_on()  # => False

# markerscale, handlelength, handletextpad, labelspacing, columnspacing,
# borderpad, and numpoints set the sizes of the entries.
sized = ax.legend(markerscale=2, handlelength=3, labelspacing=0.2, numpoints=1)
sized.handlelength, sized.labelspacing  # => (3, 0.2)

# alignment aligns the title and the entries: "center", "left", or "right".
sized.set_alignment("left")
sized.get_alignment()  # => 'left'

# reverse=True reverses the order. mode="expand" fills the width.
reversed_legend = ax.legend(reverse=True, mode="expand", loc="upper center")
reversed_legend.get_texts()[0].get_text()  # => 'line 3'
plt.close(fig)

####################################################
## 4. Handlers and interaction
####################################################

# A handler draws the entry of each artist type. get_legend_handler_map()
# returns the mapping. See legend_handler.py.
fig, ax = plt.subplots()
(line,) = ax.plot([0, 1], label="line")
legend = ax.legend()
type(legend.get_legend_handler(legend.get_legend_handler_map(), line)).__name__  # =>
#     'HandlerLine2D'
len(Legend.get_default_handler_map()) > 10  # => True

# set_default_handler_map() and update_default_handler_map() change the
# handlers for all legends.
Legend.update_default_handler_map({})

# set_draggable(True) lets the user move the legend with the mouse. It
# returns a DraggableLegend.
draggable = legend.set_draggable(True, update="loc")
isinstance(draggable, DraggableLegend), legend.get_draggable()  # => (True, True)
legend.set_draggable(False)

# contains() tests a mouse event. get_window_extent() and get_tightbbox()
# return the box in pixels. get_children() returns the parts.
fig.canvas.draw()
center = legend.get_window_extent().get_points().mean(axis=0)
click = MouseEvent("button_press_event", fig.canvas, center[0], center[1])
legend.contains(click)[0]  # => True
len(legend.get_children())  # => 2

# codes maps the loc names to the numbers.
Legend.codes["upper right"], Legend.codes["center"]  # => (1, 10)
legend.zorder  # => 5
plt.close(fig)

####################################################
## 5. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/legend_api.html
# - Legend guide: https://matplotlib.org/3.11.2/users/explain/axes/legend_guide.html
# - Legend demo: https://matplotlib.org/3.11.2/gallery/text_labels_and_annotations/legend_demo.html

"""Learn the appearance methods of matplotlib.axes in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.axes (Clearing, Appearance, Property cycle, and Labels)

These Axes methods change the look of a plot. They clear the Axes, show or
hide the frame and the axes, add a grid, set the background color and the
color cycle, and add the labels, the title, and the legend.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.colors import to_hex

####################################################
## 1. Clear the Axes
####################################################

# clear() (or cla()) removes all the artists and resets the settings.
fig, ax = plt.subplots()
ax.plot([1, 2, 3])
ax.set_title("old")
ax.clear()
len(ax.lines), ax.get_title()  # => (0, '')
ax.cla()
plt.close(fig)

####################################################
## 2. Frame, axis lines, and background
####################################################

# axis("off") hides the axis lines, the ticks, and the labels. axis("on")
# shows them. set_axis_off() and set_axis_on() do the same.
fig, ax = plt.subplots()
ax.plot([0, 2], [0, 1])
ax.axis("off")  # => (np.float64(-0.1), np.float64(2.1), np.float64(-0.05),
#                    np.float64(1.05))
ax.axison  # => False
ax.set_axis_on()
ax.set_axis_off()
ax.set_axis_on()
ax.axison  # => True

# axis() with other options: "equal" uses the same unit length on x and y,
# "tight" fits the limits to the data, and "square" makes a square Axes.
# axis() also gets and sets the limits (xmin, xmax, ymin, ymax).
ax.axis("tight")  # => (np.float64(-0.1), np.float64(2.1), np.float64(-0.05),
#                      np.float64(1.05))
ax.axis((0, 4, 0, 2))  # => (np.float64(0.0), np.float64(4.0), np.float64(0.0),
#                           np.float64(2.0))
ax.axis("equal")  # => (np.float64(-0.1), np.float64(2.1), np.float64(-0.05),
#                      np.float64(1.05))

# set_frame_on(False) hides the Axes patch and the spines.
ax.set_frame_on(False)
ax.get_frame_on()  # => False

# set_facecolor() sets the background color of the Axes.
ax.set_facecolor("lightgray")
ax.get_facecolor()  # => (0.8274509803921568, 0.8274509803921568, 0.8274509803921568,
#                        1.0)
plt.close(fig)

####################################################
## 3. Grid lines
####################################################

# grid() turns on the grid lines. which is "major" (default), "minor", or
# "both". axis is "both" (default), "x", or "y".
fig, ax = plt.subplots()
ax.grid(True, which="major", axis="y", color="gray", linestyle="--", linewidth=0.5)
ax.yaxis.get_gridlines()[0].get_visible()  # => True
ax.xaxis.get_gridlines()[0].get_visible()  # => False

# set_axisbelow(True) draws the grid and the ticks below the data. "line"
# draws them above patches but below lines.
ax.set_axisbelow(True)
ax.get_axisbelow()  # => True
ax.set_axisbelow("line")
ax.get_axisbelow()  # => 'line'
plt.close(fig)

####################################################
## 4. Property cycle
####################################################

# Each new line takes the next item of the property cycle. The default cycle
# has the colors "C0" to "C9".
fig, ax = plt.subplots()
first, second = ax.plot([1, 2], [1, 2], [1, 2], [2, 1])
to_hex(first.get_color()), to_hex(second.get_color())  # => ('#1f77b4', '#ff7f0e')

# set_prop_cycle() sets a new cycle for this Axes. Give keyword lists of the
# same length, or a Cycler. Add cyclers to change many properties together.
ax.set_prop_cycle(color=["red", "blue"], linestyle=["-", "--"])
(red_line,) = ax.plot([0, 1])
red_line.get_color(), red_line.get_linestyle()  # => ('red', '-')
ax.set_prop_cycle(cycler(color=["k", "g"]) * cycler(linewidth=[1, 3]))
[line.get_linewidth() for line in ax.plot([0, 1], [0, 1], [0, 1], [1, 0])]  # => [1.0,
#     3.0]

# set_prop_cycle(None) restores the cycle of the rcParams.
ax.set_prop_cycle(None)
to_hex(ax.plot([0, 1])[0].get_color())  # => '#1f77b4'
plt.close(fig)

####################################################
## 5. Labels and title
####################################################

# set_xlabel() and set_ylabel() set the axis labels. labelpad is the space
# in points. loc moves the label to one end.
fig, axs = plt.subplots(2, 2, sharex=True, sharey=True)
ax = axs[1, 0]
ax.set_xlabel("time (s)", labelpad=4, loc="right")
ax.set_ylabel("speed", fontsize=12, loc="top")
ax.get_xlabel(), ax.get_ylabel()  # => ('time (s)', 'speed')

# set_title() sets a title. loc is "center" (default), "left", or "right".
# Each loc is a different title. pad moves it up.
ax.set_title("Main")
ax.set_title("Note", loc="right", fontsize=8, pad=10)
ax.get_title(), ax.get_title(loc="right"), ax.get_title(loc="left")  # => ('Main',
#     'Note', '')

# label_outer() hides the inner tick labels and axis labels of subplots in
# a grid. Use it with shared axes.
for each_ax in axs.flat:
    each_ax.label_outer()
axs[0, 0].xaxis.get_tick_params()["labelbottom"]  # => False
axs[1, 0].xaxis.get_tick_params()["labelbottom"]  # => True
plt.close(fig)

####################################################
## 6. Legend
####################################################

# legend() makes a legend from the artists that have a label. Labels that
# start with "_" are not in the legend.
fig, ax = plt.subplots()
ax.plot([1, 2], label="up")
ax.plot([2, 1], label="down")
ax.plot([1, 1], label="_hidden")
legend = ax.legend()
[text.get_text() for text in legend.get_texts()]  # => ['up', 'down']

# get_legend_handles_labels() returns the artists and the labels for a
# legend.
handles, labels = ax.get_legend_handles_labels()
labels  # => ['up', 'down']

# Give handles and labels to select the entries. loc places the legend.
# ncols, title, frameon, and fontsize change it.
custom = ax.legend(handles[:1], ["only up"], loc="upper left", ncols=1, title="Key")
custom.get_title().get_text()  # => 'Key'

# linewidth sets the line width of the legend frame. New in 3.11.
framed = ax.legend(linewidth=2.0, frameon=True)
framed.get_frame().get_linewidth()  # => 2.0

# get_legend() returns the current legend. Each call of legend() replaces it.
ax.get_legend() is framed  # => True

# bbox_to_anchor puts the legend outside the Axes.
outside = ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
outside.get_bbox_to_anchor().bounds[0] > ax.bbox.x1  # => np.True_
plt.close("all")

####################################################
## 7. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/axes_api.html#appearance
# - Legend guide: https://matplotlib.org/3.11.2/users/explain/axes/legend_guide.html
# - Styling with cycler: https://matplotlib.org/3.11.2/users/explain/artists/color_cycle.html

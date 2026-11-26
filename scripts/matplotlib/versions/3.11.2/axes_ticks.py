"""Learn the tick methods of matplotlib.axes in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.axes (Ticks and tick labels, and Units)

These Axes methods set the positions, the labels, and the style of the ticks
on the x-axis and the y-axis. They also turn on the minor ticks and change
the number format. The unit methods convert dates and categories to numbers.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

####################################################
## 1. Tick positions and labels
####################################################

# set_xticks() sets the tick positions. labels sets the tick labels in the
# same call. get_xticks() returns the positions.
fig, ax = plt.subplots()
ax.plot([0, 10], [0, 100])
ticks = ax.set_xticks([0, 5, 10], labels=["start", "middle", "end"])
len(ticks)  # => 3
ax.get_xticks()  # => array([ 0, 5, 10])
[label.get_text() for label in ax.get_xticklabels()]  # => ['start', 'middle', 'end']

# minor=True sets the minor ticks. Text properties go to the labels.
ax.set_xticks([2.5, 7.5], minor=True)
ax.get_xticks(minor=True)  # => array([2.5, 7.5])

# set_yticks() does the same for y. rotation and rotation_mode turn the
# labels. rotation_mode="ytick" (and "xtick") is new in 3.11.
ax.set_yticks(
    [0, 50, 100],
    labels=["0", "half", "all"],
    rotation=45,
    rotation_mode="ytick",
)
ax.get_yticklabels()[1].get_rotation()  # => 45.0

# set_xticklabels() sets only the labels of the current ticks. Set the
# ticks first, or the labels can move to other ticks.
ax.set_yticklabels(["zero", "fifty", "hundred"], fontsize=8)  # => [Text(0, 0, 'zero'),
#     Text(0, 50, 'fifty'), Text(0, 100, 'hundred')]
[label.get_text() for label in ax.get_yticklabels()]  # => ['zero', 'fifty', 'hundred']
plt.close(fig)

####################################################
## 2. Tick label, tick line, and grid line objects
####################################################

# get_xmajorticklabels() and get_xminorticklabels() return the Text objects.
# get_xticklabels(which=...) selects "major", "minor", or "both".
fig, ax = plt.subplots()
ax.set_xticks([0, 1])
ax.set_xticks([0.5], minor=True)
len(ax.get_xmajorticklabels()), len(ax.get_xminorticklabels())  # => (2, 1)
len(ax.get_xticklabels(which="both"))  # => 3
len(ax.get_ymajorticklabels()), len(ax.get_yminorticklabels())  # => (6, 0)

# get_xticklines() returns the tick marks (two Line2D for each tick: bottom
# and top). get_xgridlines() returns the grid lines.
len(ax.get_xticklines()), len(ax.get_xgridlines())  # => (4, 2)
len(ax.get_yticklines()), len(ax.get_ygridlines())  # => (12, 6)
plt.close(fig)

####################################################
## 3. Minor ticks, tick style, and the number format
####################################################

# minorticks_on() adds minor ticks. minorticks_off() removes them.
fig, ax = plt.subplots()
ax.plot([0, 1])
ax.minorticks_on()
len(ax.get_xticks(minor=True)) > 0  # => True
ax.minorticks_off()
len(ax.get_xticks(minor=True))  # => 0

# tick_params() styles the ticks and the labels. axis selects "x", "y", or
# "both". which selects "major", "minor", or "both".
ax.tick_params(axis="x", direction="in", length=6, width=2, colors="red")
ax.tick_params(axis="y", labelsize=8, labelleft=False, labelright=True, right=True)
ax.xaxis.get_tick_params()["direction"]  # => 'in'
ax.yaxis.get_tick_params()["labelright"]  # => True

# locator_params() changes the default tick locator: nbins is the maximum
# number of intervals.
ax.set_ylim(0, 100)
ax.locator_params(axis="y", nbins=4)
ax.get_yticks()  # => array([ 0., 25., 50., 75., 100.])
plt.close(fig)

# ticklabel_format() changes the ScalarFormatter of the axis. style="sci"
# uses scientific notation. scilimits sets the exponent range for it.
fig, ax = plt.subplots()
ax.plot([0, 1], [0, 50000])
ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
fig.canvas.draw()
ax.yaxis.get_offset_text().get_text()  # =>
#     '$\\times\\mathdefault{10^{4}}\\mathdefault{}$'

# useOffset=False turns off the offset (a value added to all the labels).
ax.set_xlim(1000, 1001)
ax.ticklabel_format(axis="x", useOffset=False)
fig.canvas.draw()
ax.xaxis.get_offset_text().get_text()  # => ''
plt.close(fig)

####################################################
## 4. Dates and units
####################################################

# xaxis_date() and yaxis_date() set up the axis for dates. Plotting
# datetime values does this automatically.
fig, ax = plt.subplots()
days = np.array(["2026-01-01", "2026-01-08"], dtype="datetime64[D]")
ax.plot(days, [1, 2])
ax.xaxis_date()
ax.yaxis_date()
type(ax.xaxis.get_major_formatter()).__name__  # => 'AutoDateFormatter'

# have_units() is True if an axis has a unit converter. convert_xunits()
# converts a value with the converter of the x-axis.
ax.have_units()  # => True
day_number = ax.convert_xunits(np.datetime64("2026-01-02"))  # type: ignore[no-untyped-call]
day_number  # => np.float64(20455.0)
plain = ax.convert_yunits(2.0)  # type: ignore[no-untyped-call]
plain  # => 2.0
plt.close(fig)

# String categories convert to 0, 1, 2, ... See category.py.
fig, ax = plt.subplots()
ax.bar(["apples", "pears"], [3, 5])
category_number = ax.convert_xunits("pears")  # type: ignore[no-untyped-call]
category_number  # => np.float64(1.0)
plt.close("all")

####################################################
## 5. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/axes_api.html#ticks-and-tick-labels
# - Axis ticks: https://matplotlib.org/3.11.2/users/explain/axes/axes_ticks.html
# - Ticks examples: https://matplotlib.org/3.11.2/gallery/ticks/index.html

"""Learn the basic plotting methods of matplotlib.axes in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.axes (Plotting: Basic and Spans)

The basic plotting methods of Axes draw lines, markers, bars, stems, pies,
and filled areas. The span methods draw horizontal and vertical reference
lines and bands. Use them for most charts of 1D data.

Install:
    pip install matplotlib==3.11.2
"""

# The type stubs of matplotlib 3.11.2 do not match the runtime for some
# items. mypy needs the "type: ignore" comments on the lines that use them.

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

x = np.array([1.0, 2.0, 3.0, 4.0])
y = np.array([2.0, 4.0, 3.0, 5.0])

####################################################
## 1. plot(): lines and markers
####################################################

# plot(x, y) draws a line. It returns a list of Line2D objects.
fig, ax = plt.subplots()
lines = ax.plot(x, y)
len(lines), type(lines[0]).__name__  # => (1, 'Line2D')
#                                      0.7058823529411765))

# A format string sets the color, the marker, and the line style:
# "ro--" is red, circle markers, and a dashed line.
(red_line,) = ax.plot(x, y + 1, "ro--")
red_line.get_color(), red_line.get_marker(), red_line.get_linestyle()  # => ('r', 'o',
#     '--')

# Keyword arguments set each Line2D property. label is for the legend.
(styled,) = ax.plot(
    x,
    y + 2,
    color="tab:green",
    linewidth=2,
    linestyle=":",
    marker="s",
    markersize=4,
    alpha=0.7,
    label="styled",
)
styled.get_label(), styled.get_linewidth()  # => ('styled', 2.0)

# With one array, plot() uses 0, 1, 2, ... as x. Many (x, y, fmt) groups
# draw many lines in one call.
len(ax.plot(y)), len(ax.plot(x, y, "b-", x, -y, "g^"))  # => (1, 2)

# With data=, give the column names of a dict or a DataFrame as strings.
table = {"time": x, "speed": y}
ax.plot("time", "speed", data=table)[0].get_xdata()  # => array([1., 2., 3., 4.])

# scalex=False and scaley=False do not change the limits for this line.
before = ax.get_ylim()
ax.plot([0, 1], [100, 200], scaley=False)
ax.get_ylim() == before  # => True
plt.close(fig)

####################################################
## 2. scatter(): markers with sizes and colors
####################################################

# s is the marker area in points squared. c is a color or an array of values
# that a colormap maps to colors. scatter() returns a PathCollection.
fig, ax = plt.subplots()
points = ax.scatter(x, y, s=[20, 40, 60, 80], c=y, cmap="viridis", marker="o")
type(points).__name__  # => 'PathCollection'
points.get_sizes()  # => array([20, 40, 60, 80])
points.get_array()  # => masked_array(data=[2., 4., 3., 5.],
#                                     mask=False,
#                               fill_value=1e+20)

# vmin and vmax set the color range. alpha, edgecolors, and linewidths set
# the look. plotnonfinite=True also draws the NaN values (in the "bad" color).
others = ax.scatter(
    x,
    [1.0, np.nan, 2.0, 1.0],
    c=[1.0, 2.0, np.nan, 3.0],
    vmin=0,
    vmax=4,
    alpha=0.5,
    edgecolors="black",
    linewidths=1,
    plotnonfinite=True,
)
others.get_clim()  # => (0.0, 4.0)

# hatch and hatchcolor fill the markers with a pattern. hatchcolor is new in
# 3.11.
hatched = ax.scatter(x, y, s=200, hatch="//", hatchcolor="red", facecolor="none")
hatched.get_hatch()  # => '//'
plt.close(fig)

####################################################
## 3. errorbar(), step(), and log scales
####################################################

# errorbar() draws the data with error bars. yerr and xerr can be one value,
# one value for each point, or a (2, n) array for low and high errors.
fig, ax = plt.subplots()
bars = ax.errorbar(x, y, yerr=0.5, xerr=[[0.1] * 4, [0.2] * 4], fmt="o", capsize=3)
type(bars).__name__, len(bars.lines)  # => ('ErrorbarContainer', 3)

# ecolor, elinewidth, and capthick style the bars. errorevery draws a bar on
# every n-th point. lolims and uplims draw arrows for limits.
limited = ax.errorbar(
    x,
    y,
    yerr=0.3,
    ecolor="gray",
    elinewidth=1,
    capthick=2,
    errorevery=2,
    uplims=True,
)
type(limited.lines[1][0]).__name__  # => 'Line2D'

# step() draws a step line. where is "pre" (default), "post", or "mid".
(steps,) = ax.step(x, y, where="post")
steps.get_drawstyle()  # => 'steps-post'
plt.close(fig)

# loglog(), semilogx(), and semilogy() draw a line and set log scales.
fig, ax = plt.subplots()
ax.loglog([1, 10, 100], [1, 100, 10000], base=10)
ax.get_xscale(), ax.get_yscale()  # => ('log', 'log')
fig, ax = plt.subplots()
ax.semilogx([1, 10, 100], [1, 2, 3])
ax.get_xscale(), ax.get_yscale()  # => ('log', 'linear')
fig, ax = plt.subplots()
ax.semilogy([1, 2, 3], [1, 10, 100])
ax.get_xscale(), ax.get_yscale()  # => ('linear', 'log')
plt.close("all")

####################################################
## 4. Filled areas
####################################################

# fill_between() fills the area between y1 and y2 (default 0).
fig, ax = plt.subplots()
area = ax.fill_between(x, y, alpha=0.3)
type(area).__name__  # => 'FillBetweenPolyCollection'

# where selects the x ranges to fill. interpolate=True finds the exact
# crossing points. step fills a step area.
upper = np.array([3.0, 3.0, 3.0, 3.0])
ax.fill_between(x, y, upper, where=y > upper, interpolate=True, color="red")
ax.fill_between(x, 0, 1, step="mid", color="gray")

# fill_betweenx() fills between two x curves along y.
ax.fill_betweenx(y, 0, x, color="green", alpha=0.2)

# fill() fills a polygon. It returns a list of Polygon patches.
triangle = ax.fill([0, 1, 0.5], [0, 0, 1], "orange")
type(triangle[0]).__name__, triangle[0].get_xy().shape  # => ('Polygon', (4, 2))
plt.close(fig)

####################################################
## 5. Bar charts
####################################################

# bar() draws vertical bars. width (default 0.8), bottom, and align ("center"
# or "edge") set the geometry. It returns a BarContainer.
fig, ax = plt.subplots()
container = ax.bar(["a", "b", "c"], [3, 5, 2], width=0.5, color="tab:blue")
len(container), container.patches[0].get_width()  # => (3, np.float64(0.5))

# The bottom of a stacked bar is the top of the bar below it.
lower = ax.bar(["a", "b", "c"], [1, 1, 1], bottom=[3, 5, 2], label="extra")
lower.patches[0].get_y()  # => np.int64(3)

# BarContainer has bottoms, tops, and position_centers. New in 3.11.
lower.bottoms  # => [np.int64(3), np.int64(5), np.int64(2)]
lower.tops  # => [np.int64(4), np.int64(6), np.int64(3)]
lower.position_centers  # => [np.float64(0.0), np.float64(1.0), np.float64(2.0)]

# barh() draws horizontal bars. height and left replace width and bottom.
horizontal = ax.barh([0, 1], [4, 6], height=0.4, left=1, align="edge")
horizontal.patches[1].get_x(), horizontal.patches[1].get_height()  # => (np.int64(1),
#     np.float64(0.4))
plt.close(fig)

# bar_label() writes a label on each bar. fmt formats the values.
# label_type is "edge" (default) or "center". padding moves the labels.
fig, ax = plt.subplots()
container = ax.bar(["a", "b"], [3.25, 5.5])
texts = ax.bar_label(container, fmt="%.1f", padding=3)
[text.get_text() for text in texts]  # => ['3.2', '5.5']
centered = ax.bar_label(container, labels=["low", "high"], label_type="center")
[text.get_text() for text in centered]  # => ['low', 'high']

# padding can be one value for each bar. New in 3.11.
padded = ax.bar_label(container, fmt="{:.0f}", padding=[2, 8])
[text.get_text() for text in padded]  # => ['3', '6']
plt.close(fig)

# grouped_bar() draws groups of bars side by side. Give a dict, a list of
# arrays, a 2D array, or a DataFrame. New in 3.11.
fig, ax = plt.subplots()
heights = {"2024": [1, 11], "2025": [3, 13], "2026": [5, 15]}
grouped = ax.grouped_bar(
    heights,
    tick_labels=["A", "B"],
    group_spacing=1,
    bar_spacing=0.1,
)
containers = grouped.bar_containers  # type: ignore[attr-defined]
len(containers)  # => 3
[label.get_text() for label in ax.get_xticklabels()]  # => ['A', 'B']
[handle.get_label() for handle in ax.get_legend_handles_labels()[0]]  # => ['2024',
#     '2025', '2026']
plt.close(fig)

# broken_barh() draws bars with gaps: (start, width) ranges at one y range.
# align sets the y position. New in 3.11.
fig, ax = plt.subplots()
broken = ax.broken_barh([(0, 2), (3, 1)], (10, 2), align="center")
broken.get_paths()[0].get_extents().bounds  # => (np.float64(0.0), np.float64(9.0),
#                                                np.float64(2.0), np.float64(2.0))
plt.close(fig)

####################################################
## 6. stem(), eventplot(), vlines(), and hlines()
####################################################

# stem() draws a vertical line from bottom to each point, with a marker.
fig, ax = plt.subplots()
stems = ax.stem(x, y, linefmt="C1-", markerfmt="C1o", basefmt="k-", bottom=1)
type(stems).__name__, stems.baseline.get_ydata()  # => ('StemContainer', array([1, 1]))
horizontal_stems = ax.stem(x, y, orientation="horizontal")
horizontal_stems.stemlines.get_segments()[0]  # => array([[0., 1.],
#                                                         [2., 1.]])

# eventplot() draws a short line at each event position. Give one list for
# each row. lineoffsets and linelengths set the rows.
events = ax.eventplot([[1, 2, 5], [3, 4]], lineoffsets=[1, 2], linelengths=0.5)
rows = list(events)  # type: ignore[call-overload]
len(rows), rows[0].get_positions()  # => (2, [np.float64(1.0), np.float64(2.0),
#                                        np.float64(5.0)])

# vlines() and hlines() draw lines from ymin to ymax (or xmin to xmax) in
# data coordinates.
vertical = ax.vlines([1, 2], ymin=0, ymax=[3, 4], colors="gray", linestyles="dashed")
vertical.get_segments()[1]  # => array([[2., 0.],
#                                       [2., 4.]])
horizontal_lines = ax.hlines(y=2, xmin=0, xmax=5, label="level")
horizontal_lines.get_label()  # => 'level'
plt.close(fig)

####################################################
## 7. pie() and pie_label()
####################################################

# pie() draws wedges. labels, autopct, explode, startangle, and counterclock
# change it. It returns a PieContainer.
fig, ax = plt.subplots()
pie = ax.pie(
    [30, 50, 20],
    labels=["a", "b", "c"],
    autopct="%1.0f%%",
    explode=[0, 0.1, 0],
    startangle=90,
    counterclock=False,
)
type(pie).__name__, len(pie.wedges)  # => ('PieContainer', 3)
[text.get_text() for text in pie.texts[1]]  # => ['30%', '50%', '20%']
pie.values, pie.fracs  # => (array([30, 50, 20]), array([0.3, 0.5, 0.2]))

# wedgeprops and textprops style the wedges and the text. radius and center
# move the pie. normalize=False draws a partial pie if the sum is below 1.
partial = ax.pie([0.2, 0.3], normalize=False, radius=0.5, wedgeprops={"width": 0.2})
partial.wedges[0].r, partial.wedges[0].width  # => (0.5, 0.2)

# pie_label() adds labels to the wedges of a pie. Give a list of strings, or
# a format string with {frac} or {absval}. New in 3.11.
donut = ax.pie([1, 3])
fractions = ax.pie_label(donut, "{frac:.0%}", distance=0.7)
[text.get_text() for text in fractions]  # => ['25%', '75%']
names = ax.pie_label(donut, ["one", "three"], distance=1.1, rotate=True)
[text.get_text() for text in names]  # => ['one', 'three']
plt.close(fig)

####################################################
## 8. stackplot()
####################################################

# stackplot() draws stacked areas. baseline is "zero" (default), "sym",
# "wiggle", or "weighted_wiggle". labels go to the legend.
fig, ax = plt.subplots()
stacks = ax.stackplot(x, [1, 2, 3, 4], [2, 2, 2, 2], labels=["a", "b"], baseline="zero")
len(stacks), stacks[1].get_label()  # => (2, 'b')

# facecolor, edgecolor, linestyle, and linewidth can be a list, one value for
# each area. New in 3.11.
colored = ax.stackplot(x, y, y, facecolor=["tab:orange", "tab:green"], linewidth=[1, 2])
[area.get_linewidth() for area in colored]  # => [array([1]), array([2])]
plt.close(fig)

####################################################
## 9. Spans: reference lines and bands
####################################################

# axhline() and axvline() draw a line across the Axes at y or x. xmin and
# xmax (or ymin and ymax) are fractions of the Axes width (or height).
fig, ax = plt.subplots()
ax.plot(x, y)
zero_line = ax.axhline(y=3, xmin=0, xmax=0.5, color="black", linewidth=1)
zero_line.get_xdata(), zero_line.get_ydata()  # => ([0, 0.5], [3, 3])
ax.axvline(x=2, linestyle="--").get_xdata()  # => [2, 2]

# axhspan() and axvspan() fill a band. They return a Rectangle.
band = ax.axhspan(2.5, 3.5, alpha=0.2, color="yellow")
type(band).__name__  # => 'Rectangle'
ax.axvspan(1.5, 2.5, ymin=0.1, ymax=0.9, alpha=0.2).get_xy()  # => (1.5, 0.1)

# axline() draws an infinite line through two points, or through one point
# with a slope.
ax.axline((0, 0), (1, 1), color="gray").get_xy1()  # => (0, 0)
ax.axline((0, 1), slope=2).get_slope()  # => 2
plt.close("all")

####################################################
## 10. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/axes_api.html#basic
# - Plot types: https://matplotlib.org/3.11.2/plot_types/index.html
# - Lines, bars, and markers examples: https://matplotlib.org/3.11.2/gallery/lines_bars_and_markers/index.html

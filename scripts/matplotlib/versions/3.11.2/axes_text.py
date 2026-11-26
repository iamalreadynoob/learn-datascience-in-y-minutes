"""Learn the text and annotation methods of matplotlib.axes in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.axes (Plotting: Text and annotations)

These Axes methods add text, arrows, annotations, and tables to a plot. They
also add inset Axes, zoom indicators, and secondary axes with other units.
Use them to explain the important points of a chart.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(0, 10, 50)
y = np.sin(x)

####################################################
## 1. text(): text at a position
####################################################

# text(x, y, s) writes s at the data position (x, y). It returns a Text.
fig, ax = plt.subplots()
ax.plot(x, y)
label = ax.text(2, 0.5, "peak", fontsize=12, color="red")
label.get_text(), label.get_position()  # => ('peak', (2, 0.5))

# ha (horizontalalignment) and va (verticalalignment) align the text at the
# position. rotation turns it.
centered = ax.text(5, 0, "center", ha="center", va="center", rotation=45)
centered.get_horizontalalignment(), centered.get_verticalalignment()  # => ('center',
#     'center')
centered.get_rotation()  # => 45.0
#     45.0)

# transform=ax.transAxes uses Axes coordinates: (0, 0) is the lower-left
# corner and (1, 1) is the upper-right corner.
corner = ax.text(0.02, 0.95, "A", transform=ax.transAxes, fontweight="bold")
corner.get_transform() == ax.transAxes  # => np.True_

# bbox draws a box around the text. wrap=True breaks long lines at the
# figure edge. TeX-like math goes between dollar signs.
boxed = ax.text(8, -0.5, r"$\alpha^2$", bbox={"boxstyle": "round", "fc": "wheat"})
box_patch = boxed.get_bbox_patch()
type(box_patch.get_boxstyle()).__name__ if box_patch else None  # => 'Round'
ax.text(0, -0.9, "a long note " * 5, wrap=True).get_wrap()  # => True

# fontfeatures and language control the font shaping. New in 3.11.
ligatures = ax.text(1, 0, "ffi", fontfeatures=["-liga"], language="en")
ligatures.get_fontfeatures(), ligatures.get_language()  # => (('-liga',), 'en')
plt.close(fig)

####################################################
## 2. annotate(): text with an arrow
####################################################

# annotate() writes text at xytext and draws an arrow to xy. It returns an
# Annotation.
fig, ax = plt.subplots()
ax.plot(x, y)
note = ax.annotate(
    "max",
    xy=(np.pi / 2, 1),
    xytext=(3, 1.3),
    arrowprops={"arrowstyle": "->", "color": "black"},
)
type(note).__name__, note.xy  # => ('Annotation', (1.5707963267948966, 1))

# xycoords and textcoords select the coordinates. "offset points" gives
# xytext in points from xy.
offset = ax.annotate(
    "here",
    xy=(5, np.sin(5)),
    xytext=(10, -20),
    textcoords="offset points",
    arrowprops={"arrowstyle": "fancy", "connectionstyle": "arc3,rad=0.3"},
)
offset.anncoords  # => 'offset points'

# Other coordinates: "data" (default), "axes fraction", "figure fraction",
# "figure pixels", or a Transform or an Artist.
title_note = ax.annotate("top", xy=(0.5, 1.0), xycoords="axes fraction", ha="center")
title_note.xycoords  # => 'axes fraction'

# annotation_clip=False draws the annotation also when xy is outside the Axes.
ax.annotate("outside", xy=(20, 0), annotation_clip=False).get_annotation_clip()  # =>
#     False
plt.close(fig)

####################################################
## 3. arrow() and table()
####################################################

# arrow() draws an arrow from (x, y) with the length (dx, dy). It returns a
# FancyArrow patch. Use annotate() for arrows that keep their shape.
fig, ax = plt.subplots()
arrow = ax.arrow(0, 0, 0.5, 0.5, width=0.02, head_width=0.08, color="tab:red")
type(arrow).__name__  # => 'FancyArrow'

# table() adds a table. cellText is a 2D list of strings. loc places it.
table = ax.table(
    cellText=[["1", "2"], ["3", "4"]],
    rowLabels=["row a", "row b"],
    colLabels=["col x", "col y"],
    loc="bottom",
)
type(table).__name__, table[1, 0].get_text().get_text()  # => ('Table', '1')
plt.close(fig)

####################################################
## 4. Inset Axes and zoom indicators
####################################################

# inset_axes() adds a small Axes inside the Axes. bounds are (x0, y0, width,
# height) in Axes coordinates.
fig, ax = plt.subplots()
ax.plot(x, y)
inset = ax.inset_axes((0.6, 0.6, 0.35, 0.35))
inset.plot(x, y)
inset.set_xlim(1, 2)
inset.set_ylim(0.8, 1.05)
type(inset).__name__  # => 'Axes'

# transform=ax.transData gives the bounds in data coordinates. The insets
# are child Axes of the Axes.
data_inset = ax.inset_axes((1, -1, 2, 0.5), transform=ax.transData)
len(ax.child_axes)  # => 2

# indicate_inset_zoom() draws a rectangle at the limits of the inset and
# lines to the inset. It returns an InsetIndicator.
indicator = ax.indicate_inset_zoom(inset, edgecolor="black")
type(indicator).__name__  # => 'InsetIndicator'
indicator.rectangle.get_xy(), indicator.rectangle.get_width()  # => ((np.float64(1.0),
#     np.float64(0.8)), np.float64(1.0))

# indicate_inset() draws the rectangle of any bounds in data coordinates.
box = ax.indicate_inset((6, -0.5, 2, 1), inset_ax=data_inset, alpha=0.5)
box.rectangle.get_width()  # => 2
plt.close(fig)

####################################################
## 5. Secondary axes
####################################################

# secondary_xaxis() adds an x-axis with other units. functions gives the
# conversion and its inverse.
fig, ax = plt.subplots()
ax.plot([0, 100], [0, 1])
ax.set_xlabel("degrees")
top = ax.secondary_xaxis("top", functions=(np.deg2rad, np.rad2deg))
top.set_xlabel("radians")
type(top).__name__  # => 'SecondaryAxis'

# secondary_yaxis() does the same for y. location can be a number in Axes
# coordinates. transform=ax.transData gives an offset in data units.
right = ax.secondary_yaxis(
    "right",
    functions=(lambda v: np.multiply(v, 100), lambda v: np.divide(v, 100)),
)
right.set_ylabel("percent")
right.get_ylabel()  # => 'percent'
shifted = ax.secondary_yaxis(1.2, transform=ax.transData)
shifted in ax.child_axes  # => True
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/axes_api.html#text-and-annotations
# - Text in Matplotlib: https://matplotlib.org/3.11.2/users/explain/text/text_intro.html
# - Annotations: https://matplotlib.org/3.11.2/users/explain/text/annotations.html
# - Text examples: https://matplotlib.org/3.11.2/gallery/text_labels_and_annotations/index.html

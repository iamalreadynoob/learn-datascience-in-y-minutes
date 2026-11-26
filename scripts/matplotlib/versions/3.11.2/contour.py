"""Learn matplotlib.contour in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.contour

matplotlib.contour gives ContourSet, the result of contour() and contourf().
A ContourSet holds the levels, the paths of the contour lines or areas, and
the colors. ContourLabeler adds the labels. Use them to read the contour
data, to label the lines, and to make legends.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import contour

grid_x, grid_y = np.meshgrid(np.linspace(-2, 2, 21), np.linspace(-2, 2, 21))
heights = grid_x**2 + grid_y**2

####################################################
## 1. QuadContourSet
####################################################

# contour() and contourf() return a QuadContourSet, a ContourSet subclass.
fig, ax = plt.subplots()
lines = ax.contour(grid_x, grid_y, heights, levels=[1, 2, 4])
type(lines).__name__, isinstance(lines, contour.ContourSet)  # => ('QuadContourSet',
#     True)

# levels are the contour values. filled is False for contour() and True
# for contourf(). get_paths() returns one Path for each level.
lines.levels, lines.filled  # => (array([1., 2., 4.]), False)
len(lines.get_paths())  # => 3
filled = ax.contourf(grid_x, grid_y, heights, levels=[0, 1, 2, 4, 8])
filled.filled, len(filled.get_paths())  # => (True, 4)

# allsegs and allkinds give the vertices and the codes of each level. Use
# get_paths() in new code.
len(lines.allsegs), len(lines.allkinds)  # => (3, 3)

# extend, colors, cmap, norm, alpha, and linestyles style the contours.
lines.extend, filled.cmap.name, lines.alpha  # => ('neither', 'viridis', None)
lines.linestyles  # => None

# find_nearest_contour() returns the index of the level, the index of the
# segment, the index of the vertex, the point, and the squared distance in
# pixels.
level_index, *_ = lines.find_nearest_contour(1.0, 0.0, pixel=False)
np.asarray(lines.levels)[level_index]  # => np.float64(1.0)
plt.close(fig)

####################################################
## 2. Labels (ContourLabeler)
####################################################

# clabel() labels the contour lines. ContourSet inherits it from
# ContourLabeler. It returns the Text objects. labelTexts holds them too.
fig, ax = plt.subplots()
lines = ax.contour(grid_x, grid_y, heights, levels=[1, 4])
texts = lines.clabel(fmt="%1.0f", inline=True, fontsize=8)
sorted({text.get_text() for text in texts})  # => ['1', '4']
isinstance(lines, contour.ContourLabeler), len(lines.labelTexts) == len(texts)  # =>
#     (True, True)

# fmt can also be a dict of level to label, or a function.
named = lines.clabel(levels=[1], fmt={1: "one"})
named[0].get_text()  # => '1'

# add_label_near() adds a label near a point. inline=False keeps the line
# under the label.
lines.add_label_near(0, 2, inline=False, transform=False)
lines.labelTexts[-1].get_text()  # => 'one'

# add_label(x, y, rotation, level, color_value) adds a label. pop_label()
# removes the last label. locate_label(), get_text(), print_label(), and
# too_close() are helpers for the label placement.
lines.add_label(1.0, 0.0, 0.0, 1, 1)  # type: ignore[arg-type]
lines.pop_label()
lines.get_text(4, "%1.1f")  # => '4.0'
plt.close(fig)

####################################################
## 3. Legends and other methods
####################################################

# legend_elements() returns the handles and the labels for a legend. Each
# label shows the level. Filled contours show the ranges.
fig, ax = plt.subplots()
filled = ax.contourf(grid_x, grid_y, heights, levels=[1, 4, 8])
handles, labels = filled.legend_elements(str_format="{:.0f}".format)
labels  # => ['$1 < x \\leq 4$', '$4 < x \\leq 8$']

# set() changes the properties. changed() updates the colors after a
# change of the norm or the colormap. remove() removes the contours.
filled.set(alpha=0.5)
filled.set_cmap("magma")
filled.changed()
filled.get_alpha(), filled.get_cmap().name  # => (0.5, 'magma')
filled.remove()
len(ax.collections)  # => 0
plt.close(fig)

# A ContourSet can also come from precomputed segments: give the levels
# and one list of segments for each level.
fig, ax = plt.subplots()
custom = contour.ContourSet(ax, [0.5], [[np.array([[0, 0], [1, 1], [2, 0]])]])
custom.levels, len(custom.get_paths())  # => ([0.5], 1)
plt.close("all")

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/contour_api.html
# - Contour demo: https://matplotlib.org/3.11.2/gallery/images_contours_and_fields/contour_demo.html
# - Contour label demo: https://matplotlib.org/3.11.2/gallery/images_contours_and_fields/contour_label_demo.html

"""Learn matplotlib.markers in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.markers

matplotlib.markers gives MarkerStyle and the marker codes for plot() and
scatter(). A marker is a code ("o", "s", "^"), a number for a tick or a
caret, a math string ("$x$"), a Path, or a list of vertices. Use MarkerStyle
to fill, rotate, or scale a marker.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import markers
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path
from matplotlib.transforms import Affine2D

####################################################
## 1. Marker codes
####################################################

# MarkerStyle.markers maps each code to its name.
MarkerStyle.markers["o"], MarkerStyle.markers["s"], MarkerStyle.markers["^"]  # =>
#     ('circle', 'square', 'triangle_up')
MarkerStyle.markers["*"], MarkerStyle.markers["D"], MarkerStyle.markers["x"]  # =>
#     ('star', 'diamond', 'x')

# filled_markers have a face. Unfilled markers ("x", "+", "|", "_", "1")
# are only lines.
MarkerStyle.filled_markers  # => ('.', 'o', 'v', '^', '<', '>', '8', 's', 'p', '*', 'h',
#                                'H', 'D', 'd', 'P', 'X')
MarkerStyle("x").is_filled(), MarkerStyle("o").is_filled()  # => (False, True)

# The module constants are the tick and caret markers (numbers 0 to 11).
markers.TICKLEFT, markers.TICKRIGHT, markers.TICKUP, markers.TICKDOWN  # => (0, 1, 2, 3)
markers.CARETLEFT, markers.CARETRIGHT, markers.CARETUP, markers.CARETDOWN  # => (4, 5,
#     6, 7)
markers.CARETLEFTBASE, markers.CARETRIGHTBASE  # => (8, 9)
markers.CARETUPBASE, markers.CARETDOWNBASE  # => (10, 11)

# Use a marker code in plot() and scatter().
fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1], marker=markers.CARETUP)[0].get_marker()  # => 6
plt.close(fig)

####################################################
## 2. Other kinds of markers
####################################################

# A string between "$" is a math text marker.
MarkerStyle("$\\heartsuit$").get_marker()  # => '$\\heartsuit$'

# A tuple (numsides, style, angle) is a regular polygon (style 0), a star
# (1), or an asterisk (2).
np.shape(MarkerStyle((5, 1, 0)).get_path().vertices)  # => (11, 2)

# A list of (x, y) vertices or a Path is a custom shape.
arrow = MarkerStyle([(-1, -1), (1, 0), (-1, 1)])
np.shape(arrow.get_path().vertices)  # => (3, 2)
MarkerStyle(Path.unit_rectangle()).get_marker() is not None  # => True

####################################################
## 3. Fill style and transforms
####################################################

# fillstyle fills a part of the marker: "full", "left", "right", "bottom",
# "top", or "none". fillstyles lists them.
half = MarkerStyle("o", fillstyle="left")
half.get_fillstyle(), MarkerStyle.fillstyles  # => ('left', ('full', 'left', 'right',
#                                                  'bottom', 'top', 'none'))

# get_alt_path() and get_alt_transform() give the other half of a marker
# with a fill style.
half.get_alt_path() is not None, type(half.get_alt_transform()).__name__  # => (True,
#     'Affine2D')

# rotated(), scaled(), and transformed() return new markers.
# get_user_transform() returns the added transform.
turned = MarkerStyle("^").rotated(deg=90).get_user_transform()
turned.get_matrix().round(3)[0] if turned else None  # => array([ 0., -1., 0.])
wide = MarkerStyle("s").scaled(2, 1).get_user_transform()
wide.get_matrix()[0, 0] if wide else None  # => np.float64(2.0)
moved = MarkerStyle("o", transform=Affine2D().translate(0.5, 0))
moved_twice = moved.transformed(Affine2D().scale(2)).get_user_transform()
moved_twice.get_matrix()[0, 2] if moved_twice else None  # => np.float64(1.0)

# capstyle and joinstyle set the ends and the corners of the marker lines.
# Some markers (such as "o" and "+") keep their own join style.
styled = MarkerStyle("s", capstyle="projecting", joinstyle="bevel")
styled.get_capstyle(), styled.get_joinstyle()  # => ('projecting', 'bevel')

# get_path() and get_transform() give the shape and its scale.
# get_snap_threshold() is the size below which the marker snaps to pixels.
type(styled.get_path()).__name__, type(styled.get_transform()).__name__  # => ('Path',
#     'Affine2D')
MarkerStyle("o").get_snap_threshold()  # => inf

# Use a MarkerStyle in scatter().
fig, ax = plt.subplots()
points = ax.scatter([0, 1], [0, 1], marker=MarkerStyle("o", fillstyle="top"))
type(points).__name__  # => 'PathCollection'
plt.close(fig)

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/markers_api.html
# - Marker reference: https://matplotlib.org/3.11.2/gallery/lines_bars_and_markers/marker_reference.html

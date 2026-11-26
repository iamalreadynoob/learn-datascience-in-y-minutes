"""Learn matplotlib.patches in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.patches

A patch is a 2D shape with a face and an edge: a rectangle, a circle, an
ellipse, a polygon, a wedge, or an arrow. Bars, pie wedges, and legend boxes
are patches too. Use the patch classes to draw shapes on an Axes and the
style classes to change boxes, arrows, and connection lines.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from matplotlib.path import Path

####################################################
## 1. Basic shapes
####################################################

# Rectangle((x, y), width, height) has its lower-left corner at (x, y).
# angle rotates it. add_patch() adds a patch to an Axes.
fig, ax = plt.subplots()
rect = patches.Rectangle((0.1, 0.1), 0.3, 0.2, angle=15, facecolor="tab:blue")
ax.add_patch(rect)
rect.get_xy(), rect.get_width(), rect.get_height(), rect.get_angle()  # => ((0.1, 0.1),
#     0.3, 0.2, 15.0)

# set_bounds() sets (x, y, width, height). get_bbox() returns the box.
# get_center() and get_corners() give the points.
rect.set_bounds(0, 0, 2, 1)
rect.set_angle(0)
rect.get_center(), rect.get_corners()[2]  # => (array([1. , 0.5]), array([2., 1.]))

# Circle((x, y), radius) and Ellipse((x, y), width, height, angle).
circle = patches.Circle((0.5, 0.5), radius=0.2, edgecolor="black", fill=False)
ellipse = patches.Ellipse((0.5, 0.5), width=0.4, height=0.2, angle=30)
circle.get_radius(), ellipse.get_width(), ellipse.get_angle()  # => (0.2, 0.4, 30)
np.round(ellipse.get_vertices(), 3)  # => array([[0.673, 0.6  ],
#                                                [0.327, 0.4  ]])

# Polygon draws a closed shape from vertices. closed=False draws an open
# line.
triangle = patches.Polygon(np.array([[0, 0], [1, 0], [0.5, 1]]), closed=True)
np.shape(triangle.get_xy()), triangle.get_closed()  # => ((4, 2), True)

# RegularPolygon has numVertices sides. CirclePolygon is a circle drawn as a
# polygon with resolution sides.
hexagon = patches.RegularPolygon((0, 0), numVertices=6, radius=1, orientation=0)
round_poly = patches.CirclePolygon((0, 0), radius=1, resolution=8)
(
    np.shape(hexagon.get_path().vertices)[0],
    np.shape(round_poly.get_path().vertices)[0],
)  # => (7, 9)

# Wedge is a part of a circle from theta1 to theta2 in degrees. width makes
# a ring part. Arc is the line of a part of an ellipse. Annulus is a ring.
wedge = patches.Wedge((0, 0), 1, theta1=0, theta2=90, width=0.3)
arc = patches.Arc((0, 0), 2, 1, theta1=0, theta2=180)
ring = patches.Annulus((0, 0), r=1, width=0.2)
wedge.theta1, wedge.theta2, arc.theta2, ring.get_width()  # => (0, 90, 180, 0.2)
plt.close(fig)

####################################################
## 2. Common Patch properties
####################################################

# facecolor (fc), edgecolor (ec), linewidth (lw), linestyle (ls), fill,
# alpha, and hatch style a patch.
patch = patches.Rectangle(
    (0, 0),
    1,
    1,
    fc="yellow",
    ec="black",
    lw=2,
    ls="--",
    hatch="//",
)
patch.get_facecolor(), patch.get_edgecolor()  # => ((1.0, 1.0, 0.0, 1.0), (0.0, 0.0,
#                                                  0.0, 1.0))
patch.get_linewidth(), patch.get_linestyle(), patch.get_hatch(), patch.get_fill()  # =>
#     (2.0, '--', '//', True)

# edgegapcolor fills the gaps of a dashed edge. hatchcolor colors the
# hatch. Both are new in 3.11.
patch.set_edgegapcolor("blue")
patch.set_hatchcolor("red")
patch.get_edgegapcolor(), patch.get_hatchcolor()  # => ((0.0, 0.0, 1.0, 1.0), (1.0, 0.0,
#                                                      0.0, 1.0))

# get_path() and get_patch_transform() give the shape in its own units.
# contains_point() tests a point in display coordinates.
fig, ax = plt.subplots()
ax.add_patch(patch)
ax.set_xlim(-1, 2)
ax.set_ylim(-1, 2)
fig.canvas.draw()
x_pixel, y_pixel = ax.transData.transform((0.5, 0.5))
patch.contains_point((x_pixel, y_pixel))  # => True
np.shape(patch.get_path().vertices)  # => (5, 2)

# The other common methods: set_joinstyle(), set_capstyle(),
# set_antialiased(), get_extents(), and get_verts().
patch.set_joinstyle("round")
patch.set_capstyle("butt")
patch.get_joinstyle(), patch.get_capstyle(), np.shape(patch.get_verts())  # => ('round',
#     'butt', (5, 2))
plt.close(fig)

####################################################
## 3. Arrows
####################################################

# FancyArrow and Arrow are arrow shapes from (x, y) with the length (dx,
# dy). Axes.arrow() makes a FancyArrow.
fancy = patches.FancyArrow(0, 0, 1, 0, width=0.05, head_width=0.2, head_length=0.2)
simple = patches.Arrow(0, 0, 1, 1, width=0.5)
type(fancy).__name__, type(simple).__name__  # => ('FancyArrow', 'Arrow')
fancy.set_data(dx=2)

# FancyArrowPatch draws an arrow between two points with an ArrowStyle and
# a ConnectionStyle. annotate() uses it.
arrow = patches.FancyArrowPatch(
    (0, 0),
    (1, 1),
    arrowstyle="->",
    connectionstyle="arc3,rad=0.3",
    mutation_scale=20,
)
(
    arrow.get_arrowstyle().__class__.__name__,
    arrow.get_connectionstyle().__class__.__name__,
)  # =>
#     ('CurveB', 'Arc3')
arrow.set_positions((0, 0), (2, 1))
arrow.get_mutation_scale()  # => 20

# ConnectionPatch connects points in two Axes or in two coordinate systems.
fig, (left, right) = plt.subplots(1, 2)
link = patches.ConnectionPatch(
    xyA=(0.5, 0.5),
    coordsA=left.transData,
    xyB=(0.2, 0.8),
    coordsB=right.transData,
)
fig.add_artist(link)
link.xy1, link.xy2  # => ((0.5, 0.5), (0.2, 0.8))
plt.close(fig)

####################################################
## 4. Styles: BoxStyle, ArrowStyle, ConnectionStyle
####################################################

# BoxStyle sets the shape of a FancyBboxPatch, a text box, or an
# AnnotationBbox. get_styles() lists the names.
sorted(patches.BoxStyle.get_styles())  # => ['circle', 'darrow', 'ellipse', 'larrow',
#                                           'rarrow', 'round', 'round4', 'roundtooth',
#                                           'sawtooth', 'square']
box = patches.FancyBboxPatch((0, 0), 1, 0.5, boxstyle="round,pad=0.1,rounding_size=0.2")
type(box.get_boxstyle()).__name__, box.get_width()  # => ('Round', 1)

# The arrow box styles have head_width and head_angle. New in 3.11.
arrow_box = patches.BoxStyle("rarrow", pad=0.3, head_width=1.5, head_angle=60)  # type: ignore[no-untyped-call]
type(arrow_box).__name__  # => 'RArrow'

# ArrowStyle sets the head and the tail of a FancyArrowPatch.
sorted(patches.ArrowStyle.get_styles())[:8]  # => ['-', '->', '-[', '-|>', '<-', '<->',
#                                                 '<-[', '<|-']
filled_head = patches.ArrowStyle("-|>", head_length=0.6, head_width=0.3)  # type: ignore[no-untyped-call]
type(filled_head).__name__  # => 'CurveFilledB'

# ConnectionStyle sets the path between the two points: "arc3", "angle3",
# "angle", "arc", or "bar".
sorted(patches.ConnectionStyle.get_styles())  # => ['angle', 'angle3', 'arc', 'arc3',
#                                                  'bar']
corner = patches.ConnectionStyle("angle", angleA=0, angleB=90, rad=5)  # type: ignore[no-untyped-call]
type(corner).__name__  # => 'Angle'

####################################################
## 5. PathPatch, StepPatch, and Shadow
####################################################

# PathPatch draws any Path. See path.py.
path = Path(
    [(0, 0), (1, 0), (1, 1), (0, 0)],
    [Path.MOVETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY],
)
path_patch = patches.PathPatch(path, facecolor="none")
path_patch.get_path() is path  # => True

# StepPatch draws a step line from values and edges. stairs() makes one.
steps = patches.StepPatch(values=[1, 3, 2], edges=[0, 1, 2, 3], baseline=0, fill=True)
steps.get_data()[0], steps.get_data()[1]  # => (array([1, 3, 2]), array([0, 1, 2, 3]))
steps.set_data(values=[2, 2, 2])

# Shadow draws a shadow of a patch with an offset in points.
shade = patches.Shadow(steps, ox=2, oy=-2)
type(shade).__name__  # => 'Shadow'

####################################################
## 6. Debug helpers
####################################################

# draw_bbox() and bbox_artist() draw a box on a renderer to show the
# position of an artist.
fig, ax = plt.subplots()
fig.canvas.draw()
renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
patches.draw_bbox(ax.bbox, renderer, color="red")
patches.bbox_artist(ax, renderer, props={"facecolor": "none"})
plt.close("all")

####################################################
## 7. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/patches_api.html
# - Shapes and collections examples: https://matplotlib.org/3.11.2/gallery/shapes_and_collections/index.html
# - Fancy box styles: https://matplotlib.org/3.11.2/gallery/shapes_and_collections/fancybox_demo.html

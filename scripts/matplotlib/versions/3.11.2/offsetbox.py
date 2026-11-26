"""Learn matplotlib.offsetbox in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.offsetbox

matplotlib.offsetbox places boxes of artists at a position, with a size in
points, not in data units. Use it for text boxes and images at a corner of
an Axes, for annotations with an image or a box, and for small legends that
you build yourself.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import offsetbox
from matplotlib.backend_bases import MouseEvent
from matplotlib.patches import Circle, Rectangle
from matplotlib.transforms import Affine2D

####################################################
## 1. AnchoredText: a text box at a corner
####################################################

# AnchoredText puts text in a box. loc is a legend location, such as
# "upper left". frameon draws the frame. prop sets the text properties.
fig, ax = plt.subplots()
note = offsetbox.AnchoredText(
    "n = 42",
    loc="upper left",
    frameon=True,
    prop={"size": 9},
)
ax.add_artist(note)
note.txt.get_text(), note.patch.get_visible()  # => ('n = 42', True)

# AnchoredOffsetbox anchors any OffsetBox. pad and borderpad set the space.
# bbox_to_anchor moves the anchor box.
box = offsetbox.AnchoredOffsetbox(
    loc="lower right",
    child=offsetbox.TextArea("corner"),
    pad=0.3,
    borderpad=0.5,
    frameon=False,
    bbox_to_anchor=(1, 0),
    bbox_transform=ax.transAxes,
)
ax.add_artist(box)
type(box.get_child()).__name__  # => 'TextArea'
plt.close(fig)

####################################################
## 2. Boxes with content
####################################################

# TextArea holds text. get_text() and set_text() read and change it.
area = offsetbox.TextArea("Hello", textprops={"color": "red"})
area.set_text("Hello box")
area.get_text()  # => 'Hello box'

# DrawingArea holds artists in a box of width x height points.
drawing = offsetbox.DrawingArea(40, 20, xdescent=0, ydescent=0)
drawing.add_artist(Circle((10, 10), 8, color="tab:blue"))
drawing.add_artist(Rectangle((25, 5), 10, 10, color="tab:orange"))
drawing.width, drawing.height, len(drawing.get_children())  # => (40, 20, 2)

# OffsetImage holds an image. zoom scales it.
picture = offsetbox.OffsetImage(np.arange(16).reshape(4, 4), zoom=3, cmap="gray")
picture.get_zoom(), np.shape(np.asarray(picture.get_data()))  # => (3, (4, 4))
picture.set_zoom(2)

# AuxTransformBox holds artists in data units with a transform.
aux = offsetbox.AuxTransformBox(Affine2D().scale(10))
aux.add_artist(Rectangle((0, 0), 1, 1))
len(aux.get_children())  # => 1

####################################################
## 3. Pack boxes: HPacker, VPacker, PaddedBox
####################################################

# HPacker and VPacker put boxes in a row or a column. pad, sep, and align
# set the space and the alignment. PackerBase is their base class.
row = offsetbox.HPacker(
    children=[drawing, offsetbox.TextArea("shapes")],
    pad=2,
    sep=5,
    align="center",
)
column = offsetbox.VPacker(
    children=[row, offsetbox.TextArea("caption")],
    pad=0,
    sep=3,
    align="left",
)
len(column.get_children()), isinstance(row, offsetbox.PackerBase)  # => (2, True)

# PaddedBox adds padding and a frame around a box.
padded = offsetbox.PaddedBox(column, pad=4, draw_frame=True)
padded.patch.get_visible()  # => True

# Anchor the packed box in an Axes.
fig, ax = plt.subplots()
anchored = offsetbox.AnchoredOffsetbox(loc="center", child=padded)
ax.add_artist(anchored)
fig.canvas.draw()
anchored.get_window_extent().width > 0  # => np.True_
plt.close(fig)

####################################################
## 4. AnnotationBbox: an annotation with a box
####################################################

# AnnotationBbox puts an OffsetBox at xybox and draws an arrow to xy.
fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1])
thumb = offsetbox.OffsetImage(np.eye(5), zoom=4)
annotation = offsetbox.AnnotationBbox(
    thumb,
    xy=(0.5, 0.5),
    xybox=(40, -40),
    xycoords="data",
    boxcoords="offset points",
    arrowprops={"arrowstyle": "->"},
    frameon=True,
)
ax.add_artist(annotation)
annotation.xy, annotation.xybox  # => ((0.5, 0.5), (40, -40))
annotation.offsetbox is thumb  # => True
plt.close(fig)

####################################################
## 5. Drag boxes and the OffsetBox base class
####################################################

# DraggableOffsetBox and DraggableAnnotation let the user move a box or an
# annotation with the mouse. DraggableBase is their base class.
fig, ax = plt.subplots()
anchored = offsetbox.AnchoredText("drag me", loc="center")
ax.add_artist(anchored)
dragger = offsetbox.DraggableOffsetBox(anchored, anchored.txt)
isinstance(dragger, offsetbox.DraggableBase)  # => True
text_note = ax.annotate("note", (0.5, 0.5))
type(offsetbox.DraggableAnnotation(text_note)).__name__  # => 'DraggableAnnotation'

# OffsetBox is the base class. set_offset() sets the position in pixels.
# get_bbox() returns the size. contains() tests a mouse event.
fig.canvas.draw()
text_box = offsetbox.TextArea("base")
text_box.set_offset((10, 10))
text_box.get_offset()  # => (10, 10)
isinstance(text_box, offsetbox.OffsetBox)  # => True
center = anchored.get_window_extent().get_points().mean(axis=0)
anchored.contains(MouseEvent("button_press_event", fig.canvas, *center))[0]  # =>
#     np.True_
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/offsetbox_api.html
# - Anchored artists example: https://matplotlib.org/3.11.2/gallery/misc/anchored_artists.html
# - Annotation box example: https://matplotlib.org/3.11.2/gallery/text_labels_and_annotations/demo_annotation_box.html

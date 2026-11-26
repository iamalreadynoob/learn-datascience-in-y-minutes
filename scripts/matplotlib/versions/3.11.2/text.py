"""Learn matplotlib.text in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.text

matplotlib.text gives Text and Annotation. A Text holds a string with a
position, a font, a color, an alignment, and a rotation. An Annotation is a
Text with an arrow to a point. TextPath converts a string to a Path. Use
these classes to change text after you add it.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import text
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath, TextToPath

####################################################
## 1. Text: string and position
####################################################

# ax.text() returns a Text. You can also make a Text and add it.
fig, ax = plt.subplots()
label = ax.text(0.5, 0.5, "Hello")
isinstance(label, text.Text), label.get_text(), label.get_position()  # => (True,
#     'Hello', (0.5, 0.5))

# set_text(), set_position(), set_x(), and set_y() change the string and the
# position. get_unitless_position() returns numbers.
label.set_text("Hi")
label.set_position((0.2, 0.3))
label.set_x(0.25)
label.set_y(0.35)
label.get_text(), label.get_unitless_position()  # => ('Hi', (0.25, 0.35))

# A multi-line string uses linespacing (default 1.2) and multialignment.
label.set_text("line one\nline two")
label.set_linespacing(1.5)
label.set_multialignment("right")
label.get_linespacing()  # => 1.5
plt.close(fig)

####################################################
## 2. Font
####################################################

# set_fontsize(), set_fontweight(), set_fontstyle(), set_fontfamily(),
# set_fontvariant(), and set_fontstretch() set the font. Each has a get_*.
fig, ax = plt.subplots()
title = ax.text(0, 0, "Title")
title.set_fontsize(14)
title.set_fontweight("bold")
title.set_fontstyle("italic")
title.set_fontfamily("serif")
title.set_fontvariant("small-caps")
title.set_fontstretch("condensed")
title.get_fontsize(), title.get_fontweight(), title.get_fontstyle()  # => (14.0, 'bold',
#     'italic')
title.get_fontfamily(), title.get_fontvariant(), title.get_stretch()  # => (['serif'],
#     'small-caps', 'condensed')

# set_fontproperties() takes a FontProperties. get_fontname() returns the
# name of the font in use.
title.set_fontproperties(FontProperties(family="DejaVu Sans", size=10))
title.get_fontname(), type(title.get_fontproperties()).__name__  # => ('DejaVu Sans',
#     'FontProperties')

# fontfeatures and language select OpenType features and the language of
# the shaping. New in 3.11.
title.set_fontfeatures(["-kern"])
title.set_language("en")
title.get_fontfeatures(), title.get_language()  # => (('-kern',), 'en')

# set_math_fontfamily() sets the font of math text. set_parse_math(False)
# shows the "$" signs as text. set_usetex(True) renders with LaTeX.
title.set_math_fontfamily("cm")
title.set_parse_math(False)
title.get_math_fontfamily(), title.get_parse_math(), title.get_usetex()  # => ('cm',
#     False, False)
plt.close(fig)

####################################################
## 3. Color, alignment, rotation, and box
####################################################

# set_color() sets the text color. set_backgroundcolor() adds a box with a
# color. set_bbox() adds a box with FancyBboxPatch properties.
fig, ax = plt.subplots()
note = ax.text(0.5, 0.5, "note")
note.set_color("navy")
note.set_bbox({"boxstyle": "round", "facecolor": "wheat", "alpha": 0.5})
note.get_color(), type(note.get_bbox_patch()).__name__  # => ('navy', 'FancyBboxPatch')
note.set_backgroundcolor("yellow")

# ha (horizontal) and va (vertical) align the text at the position.
note.set_horizontalalignment("right")
note.set_verticalalignment("top")
note.get_horizontalalignment(), note.get_verticalalignment()  # => ('right', 'top')

# set_rotation() turns the text (degrees, "horizontal", or "vertical").
# rotation_mode "anchor" turns around the alignment point. "xtick" and
# "ytick" are new in 3.11.
note.set_rotation(30)
note.set_rotation_mode("anchor")
note.get_rotation(), note.get_rotation_mode()  # => (30.0, 'anchor')

# transform_rotates_text=True turns the text with its transform.
note.set_transform_rotates_text(True)
note.get_transform_rotates_text()  # => True

# set_wrap(True) breaks long lines at the figure edge. set_antialiased()
# sets the smoothing.
note.set_wrap(True)
note.set_antialiased(True)
note.get_wrap(), note.get_antialiased()  # => (True, True)

# Short names: ha, va, ma, c, size, weight, style, name, family, and
# variant work in set() and in ax.text().
note.set(ha="center", va="center", c="black", size=9, weight="normal")  # => [None,
#     None, None, None, None]

# get_window_extent() and get_tightbbox() return the box in pixels.
# update_bbox_position_size() moves the box. contains() tests an event.
fig.canvas.draw()
note.get_window_extent().width > 0  # => np.True_
plt.close(fig)

####################################################
## 4. Annotation and OffsetFrom
####################################################

# Annotation is the result of annotate(). xy is the point. xyann (or the
# text position) is the text position. arrow_patch is the arrow.
fig, ax = plt.subplots()
note = ax.annotate(
    "peak",
    xy=(0.5, 1.0),
    xytext=(0.7, 0.5),
    arrowprops={"arrowstyle": "->"},
)
isinstance(note, text.Annotation), note.xy, note.xyann  # => (True, (0.5, 1.0), (0.7,
#     0.5))
type(note.arrow_patch).__name__  # => 'FancyArrowPatch'

# xycoords and anncoords (textcoords) give the coordinate systems.
note.anncoords = "axes fraction"
note.xycoords, note.get_anncoords()  # => ('data', 'axes fraction')
note.set_anncoords("data")

# set_annotation_clip() controls the drawing when xy is outside the Axes.
# draggable() lets the user move the text.
note.set_annotation_clip(False)
note.get_annotation_clip()  # => False
type(note.draggable(True)).__name__  # => 'DraggableAnnotation'

# OffsetFrom gives coordinates relative to another artist, in points.
offset = text.OffsetFrom(note, (0.5, 0), unit="points")
second = ax.annotate("below", xy=(0, -10), xycoords=offset, ha="center")
second.get_text()  # => 'below'

# update_positions() computes the positions now. A draw calls it.
fig.canvas.draw()
note.update_positions(fig.canvas.get_renderer())  # type: ignore[attr-defined]
plt.close(fig)

####################################################
## 5. TextPath
####################################################

# TextPath converts text to a Path. Use it to draw text as a shape, for
# example as a marker.
path = TextPath((0, 0), "Hi", size=10, prop=FontProperties(family="DejaVu Sans"))
type(path).__name__, path.get_size()  # => ('TextPath', 10)
np.shape(path.vertices)[1], len(path.codes) > 10  # => (2, True)

# TextToPath converts text to glyphs and paths. text_to_path is an
# instance.
converter = TextToPath()
width, height, descent = converter.get_text_width_height_descent(
    "Hi",
    FontProperties(size=12),
    ismath=False,
)
width > 0, height > 0  # => (True, True)
vertices, codes = converter.get_text_path(FontProperties(size=12), "Hi")
len(vertices) == len(codes)  # => True

####################################################
## 6. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/text_api.html
# - Text properties and layout: https://matplotlib.org/3.11.2/users/explain/text/text_props.html
# - Annotations: https://matplotlib.org/3.11.2/users/explain/text/annotations.html

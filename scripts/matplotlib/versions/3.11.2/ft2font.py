"""Learn matplotlib.ft2font in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.ft2font

matplotlib.ft2font wraps the FreeType library. An FT2Font is one font face:
it gives the font metrics, loads the glyphs, lays out text, and draws the
glyphs to a bitmap. The Agg backend uses it to draw text. Use it to measure
text or to read the information of a font file.

Install:
    pip install matplotlib==3.11.2
"""

import numpy as np
from matplotlib import font_manager, ft2font

font_path = font_manager.findfont("DejaVu Sans")

####################################################
## 1. Open a font
####################################################

# FT2Font opens a font file. font_manager.get_font() does the same with a
# cache. face_index selects a face in a TrueType collection (.ttc).
font = ft2font.FT2Font(font_path)
font.family_name, font.style_name, font.postscript_name  # => ('DejaVu Sans', 'Book',
#     'DejaVuSans')
font.num_faces, font.face_index, font.num_glyphs  # => (1, 0, 6241)
font.fname == str(font_path)  # => True

# The metrics are in font units. units_per_EM is the size of the em square.
font.units_per_EM, font.ascender, font.descender, font.height  # => (2048, 1901, -483,
#     2384)
font.bbox  # => (-2090, -948, 3673, 2524)
font.underline_position, font.underline_thickness  # => (-175, 90)
font.max_advance_width, font.max_advance_height  # => (3838, 2384)

# face_flags and style_flags are flag enums. FaceFlags.KERNING tells if the
# font has kerning data.
ft2font.FaceFlags.SCALABLE in font.face_flags, font.scalable  # => (True, True)
font.style_flags  # => <StyleFlags.NORMAL: 0>
font.num_fixed_sizes, font.num_charmaps, font.num_named_instances  # => (0, 5, 0)

####################################################
## 2. Glyphs and characters
####################################################

# set_size() sets the size in points and the dpi. FT2Font has no default
# size in 3.11: call set_size() before you load glyphs.
font.set_size(12, 72)

# get_char_index() returns the glyph index of a character. get_glyph_name()
# returns its name. get_name_index() does the opposite.
glyph_index = font.get_char_index(ord("A"))
glyph_index, font.get_glyph_name(glyph_index), font.get_name_index("A")  # => (36, 'A',
#     36)

# load_char() and load_glyph() load one glyph and return a Glyph. The
# metrics are in 26.6 fixed point (1/64 pixel).
glyph = font.load_char(ord("A"), ft2font.LoadFlags.DEFAULT)
type(glyph).__name__, glyph.horiAdvance / 64, glyph.width / 64  # => ('Glyph', 8.0, 9.0)
glyph.bbox, glyph.horiBearingX, glyph.horiBearingY  # => ((6, 0, 519, 576), 0, 576)
glyph.height, glyph.vertAdvance, glyph.linearHoriAdvance  # => (576, 768, 537984)
font.load_glyph(glyph_index).horiAdvance  # => 512

# get_path() returns the vertices and the codes of the loaded glyph.
vertices, codes = font.get_path()
vertices.shape[1], codes[0]  # => (2, np.uint8(1))

# get_kerning() returns the kerning between two glyphs. Kerning selects
# the mode.
left, right = font.get_char_index(ord("A")), font.get_char_index(ord("V"))
font.get_kerning(left, right, ft2font.Kerning.DEFAULT)  # => 0

# get_charmap() maps character codes to glyph indexes. select_charmap()
# and set_charmap() select another charmap.
font.get_charmap()[ord("A")]  # => 36
font.set_charmap(0)

####################################################
## 3. Lay out and draw text
####################################################

# set_text() lays out a string. get_width_height() returns its size and
# get_descent() its descent, in 26.6 fixed point.
font.set_text("Hello")
width, height = font.get_width_height()
(width / 64, height / 64), font.get_descent() / 64  # => ((31.0, 10.0), 0.0)

# draw_glyphs_to_bitmap() draws the text. get_image() returns a 2D uint8
# array. get_bitmap_offset() is the offset of the bitmap.
font.draw_glyphs_to_bitmap(antialiased=True)
image = font.get_image()
image.dtype, image.shape, int(np.asarray(image).max())  # => (dtype('uint8'), (12, 31),
#     255)
font.get_bitmap_offset()  # => (54, 0)

# draw_glyph_to_bitmap() draws one glyph to an array. FT2Image is
# deprecated in 3.11: use a 2D uint8 NumPy array.
canvas = np.zeros((20, 20), dtype=np.uint8)
font.clear()
font.set_size(12, 72)
one = font.load_char(ord("x"))
font.draw_glyph_to_bitmap(canvas, 2, 2, one)
int(canvas.max()) > 0  # => True

####################################################
## 4. Font tables
####################################################

# get_sfnt() returns the name table. get_sfnt_table() returns other tables
# ("head", "maxp", "OS/2", "hhea", "vhea", "post", "pclt").
# get_ps_font_info() works only for Type 1 fonts.
font.get_sfnt()[(1, 0, 0, 1)]  # => b'DejaVu Sans'
head = font.get_sfnt_table("head")
head["unitsPerEm"] if head else None  # => 2048

####################################################
## 5. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/ft2font.html
# - Fonts in Matplotlib: https://matplotlib.org/3.11.2/users/explain/text/fonts.html

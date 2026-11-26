"""Learn matplotlib.mathtext in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.mathtext

matplotlib.mathtext renders TeX-like math expressions with no LaTeX
installation. Put the expression between dollar signs in any text. The
MathTextParser parses an expression into glyphs and boxes, and
math_to_image() saves one expression as an image.

Install:
    pip install matplotlib==3.11.2
"""

import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import mathtext
from matplotlib.font_manager import FontProperties

####################################################
## 1. Math text in labels
####################################################

# Text between "$" is math. Use a raw string, so that Python keeps the
# backslashes. Superscripts (^), subscripts (_), fractions, roots, and
# Greek letters work.
fig, ax = plt.subplots()
title = ax.set_title(r"$\alpha^2 + \sqrt{\beta} = \frac{1}{2}$")
title.get_text()  # => '$\\alpha^2 + \\sqrt{\\beta} = \\frac{1}{2}$'

# \mathrm, \mathit, \mathbf, \mathsf, \mathtt, and \mathcal change the font.
# \mathnormal is new in 3.11: digits are upright, letters are italic.
ax.set_xlabel(r"$\mathrm{time}\ (\mathbf{s})$")  # => Text(0.5, 0, '$\\mathrm{time}\\
#                                                     (\\mathbf{s})$')

# \underline, \phantom, \llap, and \rlap are new in 3.11.
ax.set_ylabel(r"$\underline{v}\phantom{x}$")  # => Text(0, 0.5,
#                                                  '$\\underline{v}\\phantom{x}$')

# rcParams["mathtext.fontset"] selects the font set: "dejavusans"
# (default), "cm", "stix", "stixsans", "dejavuserif", or "custom".
matplotlib.rcParams["mathtext.fontset"]  # => 'dejavusans'
matplotlib.rcParams["mathtext.default"]  # => 'normal'
plt.close(fig)

####################################################
## 2. MathTextParser
####################################################

# MathTextParser("path") returns a VectorParse: the width, the height, the
# depth, the glyphs, and the rectangles (such as fraction lines).
vector_parser = mathtext.MathTextParser("path")
parsed = vector_parser.parse(r"$\frac{a}{b}$", dpi=72, prop=FontProperties(size=12))
type(parsed).__name__, len(parsed.glyphs), len(parsed.rects)  # => ('VectorParse', 2, 1)
round(parsed.width, 2) > 0, parsed.height > parsed.depth  # => (np.True_, np.True_)

# Each glyph is (font, size, character code, glyph index, x, y). The glyph
# index is new in 3.11.
glyph = parsed.glyphs[0]
len(glyph), chr(glyph[2])  # => (6, 'a')

# MathTextParser("agg") returns a RasterParse with a 2D uint8 image (an
# array in 3.11). ox and oy are the offsets.
raster_parser = mathtext.MathTextParser("agg")
raster = raster_parser.parse(r"$x^2$", dpi=100)
type(raster).__name__, raster.image.dtype, raster.image.ndim  # => ('RasterParse',
#     dtype('uint8'), 2)
raster.ox, raster.oy, raster.width > 0, raster.height > 0, raster.depth >= 0  # => (0,
#     0, True, True, True)

####################################################
## 3. Helpers
####################################################

# get_unicode_index() returns the code point of a TeX symbol name.
mathtext.get_unicode_index(r"\alpha"), mathtext.get_unicode_index("+")  # => (945, 43)

# math_to_image() writes one expression to an image file or a buffer.
# It returns the depth of the image.
buffer = io.BytesIO()
mathtext.math_to_image(r"$E = mc^2$", buffer, dpi=100, format="png", color="navy")  # =>
#     np.float64(1.0)
buffer.getvalue()[:4]  # => b'\x89PNG'

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/mathtext_api.html
# - Writing mathematical expressions: https://matplotlib.org/3.11.2/users/explain/text/mathtext.html

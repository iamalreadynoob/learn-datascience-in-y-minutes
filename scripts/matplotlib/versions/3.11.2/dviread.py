"""Learn matplotlib.dviread in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.dviread

matplotlib.dviread reads the DVI files that TeX writes, and the TeX font
files: font maps, TFM metrics, and virtual fonts. matplotlib uses it when
rcParams["text.usetex"] is True. Most of it needs a TeX installation, so
this cheat sheet shows the TeX parts in comments.

Install:
    pip install matplotlib==3.11.2
"""

import tempfile
from pathlib import Path

from matplotlib import dviread, font_manager

####################################################
## 1. Font maps: PsfontsMap and PsFont
####################################################

# PsfontsMap reads a font map file, such as pdftex.map. Each line maps a TeX
# font name to a PostScript font name, effects, an encoding, and a file.
# Normally, find_tex_file("pdftex.map") finds the file. Here, a small map
# file has no font files, so it needs no TeX installation.
with tempfile.TemporaryDirectory() as tmp:
    map_path = Path(tmp) / "fonts.map"
    map_path.write_text('cmr10 CMR10\ncmsl10 CMR10 " 0.167 SlantFont "\n')
    font_map = dviread.PsfontsMap(map_path)
    roman = font_map[b"cmr10"]
    slanted = font_map[b"cmsl10"]

# Index the map with a TeX font name (bytes). It returns a PsFont named
# tuple.
type(roman).__name__, roman.texname, roman.psname  # => ('PsFont', b'cmr10', b'CMR10')
slanted.effects  # => {'slant': 0.167}
roman._fields  # => ('texname', 'psname', 'effects', 'encoding', 'filename')

####################################################
## 2. Metrics: TexMetrics and TtfMetrics
####################################################

# TexMetrics holds the width, the height, and the depth of one glyph in TeX
# units (2**-20 of the font size).
metrics = dviread.TexMetrics(tex_width=2**19, tex_height=2**18, tex_depth=0)
metrics.tex_width / 2**20  # => 0.5

# TtfMetrics reads the metrics of a TrueType font for the glyph indexes of
# a DVI file from LuaTeX or XeTeX. get_metrics() takes a glyph index.
ttf = dviread.TtfMetrics(font_manager.findfont("DejaVu Sans"))
ttf.get_metrics(36).tex_width > 0  # => True

####################################################
## 3. Parts that need TeX
####################################################

# find_tex_file() finds a file in the TeX tree with kpsewhich. If TeX is
# missing, it raises FileNotFoundError.
# dviread.find_tex_file("cmr10.tfm")  # => '/usr/share/texlive/.../cmr10.tfm'

# Tfm reads a TeX font metrics file. get_metrics(char) returns TexMetrics.
# Direct access to Tfm.widths, heights, and depths is deprecated in 3.11.
# tfm = dviread.Tfm(dviread.find_tex_file("cmr10.tfm"))
# tfm.get_metrics(ord("A")).tex_width

# Dvi reads a DVI file page by page. Each page has the text (font, x, y,
# glyph) and the boxes. Use it as a context manager.
# with dviread.Dvi("file.dvi", dpi=72) as dvi:
#     for page in dvi:
#         for text in page.text:
#             print(text.font.texname, text.x, text.y, text.glyph)

# DviFont is a font in a DVI file: texname, size, and widths. DviFont.widths
# is deprecated in 3.11. Vf reads a virtual font file.
# vf = dviread.Vf(dviread.find_tex_file("ptmr8t.vf"))
issubclass(dviread.Vf, dviread.Dvi)  # => True
hasattr(dviread.DviFont, "size")  # => True

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/dviread.html
# - Text rendering with LaTeX: https://matplotlib.org/3.11.2/users/explain/text/usetex.html

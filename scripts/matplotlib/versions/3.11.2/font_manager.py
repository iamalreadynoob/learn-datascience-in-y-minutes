"""Learn matplotlib.font_manager in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.font_manager

matplotlib.font_manager finds the font files for the text of a plot.
FontProperties describes a font (family, style, weight, size), and the
FontManager finds the best font file for it. Use it to select fonts, to add
your own font files, and to list the available fonts.

Install:
    pip install matplotlib==3.11.2
"""

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

####################################################
## 1. FontProperties
####################################################

# FontProperties describes a font. family is a list of names or generic
# families ("serif", "sans-serif", "monospace", "cursive", "fantasy").
props = fm.FontProperties(family="DejaVu Sans", style="italic", weight="bold", size=12)
props.get_family(), props.get_style(), props.get_weight(), props.get_size()  # =>
#     (['DejaVu Sans'], 'italic', 'bold', 12.0)

# The set_* methods change the properties. size can be a name such as
# "large". get_size_in_points() returns the size in points.
props.set_size("large")
props.get_size_in_points()  # => 12.0
props.set_family("monospace")
props.set_style("normal")
props.set_slant("oblique")
props.set_variant("small-caps")
props.set_stretch("condensed")
props.set_weight(300)
props.get_slant(), props.get_variant(), props.get_stretch()  # => ('oblique',
#     'small-caps', 'condensed')

# get_name() returns the name of the font that matplotlib finds. get_file()
# returns the font file if you gave one. copy() makes a copy.
fm.FontProperties(family="DejaVu Sans").get_name()  # => 'DejaVu Sans'
props.copy().get_file()  # => None

# A fontconfig pattern describes a font in one string.
pattern = fm.FontProperties(family="DejaVu Serif", size=9, weight="bold")
pattern.get_fontconfig_pattern()  # => 'DejaVu
#     Serif:style=normal:variant=normal:weight=bold:stretch=normal:size=9.0'
fm.FontProperties("DejaVu Sans:italic").get_style()  # => 'italic'
pattern.set_fontconfig_pattern("monospace:size=8")
pattern.get_size()  # => 8.0

# math_fontfamily selects the font of math text ("dejavusans", "cm",
# "stix", "stixsans", "dejavuserif").
pattern.set_math_fontfamily("cm")
pattern.get_math_fontfamily()  # => 'cm'

# Use a FontProperties for one text with fontproperties=.
fig, ax = plt.subplots()
title = ax.set_title("Title", fontproperties=fm.FontProperties(family="serif", size=14))
title.get_fontsize()  # => 14.0
plt.close(fig)

####################################################
## 2. Find fonts
####################################################

# findfont() returns the best font file for a FontProperties or a family
# name. In 3.11, it returns a FontPath: a path with a face index for
# TrueType collections.
font_path = fm.findfont("DejaVu Sans")
type(font_path).__name__, Path(font_path.path).name, font_path.face_index  # =>
#     ('FontPath', 'DejaVuSans.ttf', 0)

# fallback_to_default=False raises ValueError if no font matches.
# fm.findfont("No Such Font", fallback_to_default=False)  # Raises ValueError

# get_font_names() lists the font family names. The names depend on the
# fonts of your system. matplotlib always has the DejaVu fonts.
"DejaVu Sans" in fm.get_font_names()  # => True

# get_font() returns the FT2Font object of a font file. See ft2font.py.
fm.get_font(font_path).family_name  # => 'DejaVu Sans'

# get_fontext_synonyms() lists the file extensions for a font type.
fm.get_fontext_synonyms("ttf")  # => ['otf', 'ttc', 'ttf']

# findSystemFonts() and list_fonts() list the font files of the system or
# of a directory. The result depends on your system. win32FontDirectory()
# is for Windows.
type(fm.findSystemFonts(fontext="ttf")).__name__  # => 'list'
len(
    fm.list_fonts(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf"), ["ttf"]),
) > 10  # =>
#     True
#     []

####################################################
## 3. The FontManager
####################################################

# fontManager is the FontManager of matplotlib. It holds a list of
# FontEntry objects (ttflist and afmlist).
manager = fm.fontManager
type(manager).__name__, len(manager.ttflist) > 30  # => ('FontManager', True)
entry = next(item for item in manager.ttflist if item.name == "DejaVu Sans")
type(entry).__name__, entry.style, entry.weight  # => ('FontEntry', 'normal', 700)

# The default weight and size. defaultFont maps "ttf" and "afm" to the
# default font files.
manager.get_default_weight(), manager.get_default_size()  # => ('normal', 10.0)
manager.set_default_weight("normal")

# The score_* methods compare a font with the requested properties. A lower
# score is a better match.
manager.score_family(["sans-serif"], "DejaVu Sans")  # => 0.0
manager.score_style("italic", "normal"), manager.score_variant("normal", "normal")  # =>
#     (1.0, 0.0)
manager.score_weight("bold", 700), manager.score_stretch("normal", "normal")  # =>
#     (0.05, 0.0)
manager.score_size(12, "scalable")  # => 0.0

# addfont() adds a font file. Then you can use its family name.
with tempfile.TemporaryDirectory() as tmp:
    copied = Path(tmp) / "MyFont.ttf"
    copied.write_bytes(Path(font_path.path).read_bytes())
    manager.addfont(copied)
    len(manager.ttflist) > 30  # => True

####################################################
## 4. FontEntry helpers and the cache
####################################################

# ttfFontProperty() and afmFontProperty() make a FontEntry from a font.
fm.ttfFontProperty(fm.get_font(font_path)).name  # => 'DejaVu Sans'

# json_dump() and json_load() write and read a FontManager. matplotlib
# keeps this cache in get_cachedir().
with tempfile.TemporaryDirectory() as tmp:
    cache = Path(tmp) / "fonts.json"
    fm.json_dump(manager, cache)
    type(fm.json_load(cache)).__name__  # => 'FontManager'

# is_opentype_cff_font() is deprecated in 3.11, with no replacement.
# Set MPL_IGNORE_SYSTEM_FONTS=1 to use only the fonts of matplotlib. New in
# 3.11.

####################################################
## 5. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/font_manager_api.html
# - Fonts in Matplotlib: https://matplotlib.org/3.11.2/users/explain/text/fonts.html
# - Font family example: https://matplotlib.org/3.11.2/gallery/text_labels_and_annotations/font_family_rc.html

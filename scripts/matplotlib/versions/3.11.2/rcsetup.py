"""Learn matplotlib.rcsetup in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.rcsetup

matplotlib.rcsetup holds the validators of the rcParams. When you set an
rcParams key, its validator converts the value to the correct type or raises
ValueError. Use the validators to check your own settings, and the cycler()
function to make a property cycle.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib
from matplotlib import rcsetup
from matplotlib.colors import to_hex

####################################################
## 1. Validators for simple values
####################################################

# Each validator converts a value or raises ValueError.
rcsetup.validate_bool("yes"), rcsetup.validate_bool(0)  # => (True, False)
rcsetup.validate_float("1.5"), rcsetup.validate_int("3")  # => (1.5, 3)
rcsetup.validate_float_or_None("None"), rcsetup.validate_int_or_None(None)  # => (None,
#     None)
rcsetup.validate_string("text"), rcsetup.validate_string_or_None(None)  # => ('text',
#     None)
rcsetup.validate_any([1, "a"])  # => [1, 'a']

# A bad value raises ValueError.
# rcsetup.validate_float("thick")
# Raises ValueError: Could not convert 'thick' to float

# The list validators split a string at the commas.
rcsetup.validate_floatlist("1, 2.5"), rcsetup.validate_intlist("1,2")  # => ([1.0, 2.5],
#     [1, 2])
rcsetup.validate_stringlist("a, b"), rcsetup.validate_anylist([1, 2])  # => (['a', 'b'],
#     [1, 2])

# validate_dpi() accepts a number or "figure". validate_aspect() accepts
# "auto", "equal", or a number.
rcsetup.validate_dpi("figure"), rcsetup.validate_aspect("equal")  # => ('figure',
#     'equal')

####################################################
## 2. Validators for colors and styles
####################################################

# Colors: one color, a list, "auto", or "inherit". A prop cycle cannot hold
# a cycle reference such as "C1".
rcsetup.validate_color("red"), rcsetup.validate_color("ff0000")  # => ('red', '#ff0000')
rcsetup.validate_colorlist("r, g"), rcsetup.validate_color_or_auto("auto")  # => (['r',
#     'g'], 'auto')
(
    rcsetup.validate_color_or_inherit("inherit"),
    rcsetup.validate_color_for_prop_cycle("red"),
)  # =>
#     ('inherit', 'red')
# rcsetup.validate_color_for_prop_cycle("C1")
# Raises ValueError: Cannot put cycle reference ('C1') in prop_cycler

# Fonts: sizes, weights, stretches, types, and properties.
rcsetup.validate_fontsize("large"), rcsetup.validate_fontsize(12)  # => ('large', 12.0)
rcsetup.validate_fontsize_None(None), rcsetup.validate_fontsizelist("10, small")  # =>
#     (None, [10.0, 'small'])
rcsetup.validate_fontweight("bold"), rcsetup.validate_fontstretch("condensed")  # =>
#     ('bold', 'condensed')
(
    rcsetup.validate_fonttype("truetype"),
    rcsetup.validate_font_properties("serif:bold"),
)  # =>
#     (42, 'serif:bold')

# Lines and markers: dashes, fill styles, markevery, and hatches.
rcsetup.validate_dashlist("4, 2"), rcsetup.validate_fillstylelist("full, none")  # =>
#     ([[4.0], [2.0]], ['full', 'none'])
rcsetup.validate_markevery(2), rcsetup.validate_markeverylist([None, 3])  # => (2,
#     [None, 3])
rcsetup.validate_hatch("//"), rcsetup.validate_hatchlist(["x", "o"])  # => ('//', ['x',
#     'o'])
rcsetup.validate_sketch("1, 100, 2")  # => (1.0, 100.0, 2.0)

# Other keys: axisbelow, backend, bbox, histogram bins, whiskers, and the
# PostScript distiller.
rcsetup.validate_axisbelow("line"), rcsetup.validate_backend("agg")  # => ('line',
#     'agg')
rcsetup.validate_bbox("tight"), rcsetup.validate_hist_bins("auto")  # => ('tight',
#     'auto')
rcsetup.validate_whiskers("1.5"), rcsetup.validate_ps_distiller(None)  # => (1.5, None)

####################################################
## 3. ValidateInStrings and cycler
####################################################

# ValidateInStrings makes a validator for a fixed set of strings.
# ignorecase=True accepts any case.
validate_side = rcsetup.ValidateInStrings("side", ["left", "right"], ignorecase=True)
validate_side("LEFT")  # => 'left'
# validate_side("top")  # Raises ValueError: 'top' is not a valid value for side; ...

# cycler() makes a property cycle with validated values. validate_cycler()
# parses a string. Only literals, cycler(), concat(), +, *, and slices are
# allowed in the string (more restricted in 3.11).
rcsetup.cycler(color=["r", "b"], linewidth=[1, 2])  # => (cycler('color', ['r', 'b']) +
#                                                        cycler('linewidth', [1.0,
#                                                        2.0]))
sorted(
    rcsetup.validate_cycler("cycler('color', 'rg') * cycler('lw', [1, 2])").keys,
)  # =>
#     ['color', 'linewidth']

# A named color sequence also works in axes.prop_cycle (new in 3.11).
accent = rcsetup.validate_cycler("cycler(color='Accent')")
to_hex(accent.by_key()["color"][0])  # => '#7fc97f'

####################################################
## 4. The validators of rcParams
####################################################

# rcParams uses these validators. A bad value raises ValueError.
matplotlib.rcParams.validate["lines.linewidth"].__name__  # => 'validate_float'
with matplotlib.rc_context({"lines.linewidth": "2.5"}):
    matplotlib.rcParams["lines.linewidth"]  # => 2.5

####################################################
## 5. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/rcsetup_api.html
# - Customizing with rcParams: https://matplotlib.org/3.11.2/users/explain/customizing.html

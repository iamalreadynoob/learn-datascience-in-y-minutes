"""Learn matplotlib.style in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.style

A style sheet is a file of rcParams settings. matplotlib.style uses the
built-in style sheets ("ggplot", "seaborn-v0_8", "dark_background", ...)
and your own files. Use style.context() to change the style of one figure,
and style.use() to change the style of all the next figures.

Install:
    pip install matplotlib==3.11.2
"""

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import style

####################################################
## 1. List the styles
####################################################

# available lists the style names. library maps the names to their
# settings.
len(style.available) > 20, "ggplot" in style.available  # => (True, True)
style.available[:4]  # => ['Solarize_Light2', 'bmh', 'classic', 'dark_background']
style.library["ggplot"]["axes.facecolor"]  # => '#E5E5E5'

# The color sequences "petroff6", "petroff8", and "petroff10" are also
# styles. "petroff6" and "petroff8" are new in 3.11.
"petroff8" in style.available  # => True

####################################################
## 2. Use a style
####################################################

# context() changes the style only inside the with block.
with style.context("dark_background"):
    plt.rcParams["axes.facecolor"]  # => 'black'
plt.rcParams["axes.facecolor"]  # => 'white'

# use() changes the style for the rest of the session. A list combines
# styles: later styles change earlier ones. "default" restores the
# defaults.
style.use(["ggplot", "fast"])
plt.rcParams["axes.facecolor"]  # => '#E5E5E5'
style.use("default")
plt.rcParams["axes.facecolor"]  # => 'white'

# A dict of rcParams also works as a style. after_reset=True first resets
# to the defaults.
with style.context({"lines.linewidth": 4}, after_reset=True):
    plt.rcParams["lines.linewidth"]  # => 4.0

####################################################
## 3. Your own style sheets
####################################################

# A style sheet is a text file with "key: value" lines and the extension
# ".mplstyle". Use it with its path.
with tempfile.TemporaryDirectory() as tmp:
    sheet = Path(tmp) / "big.mplstyle"
    sheet.write_text("font.size: 16\nlines.linewidth: 3\n")
    with style.context(sheet):
        plt.rcParams["font.size"], plt.rcParams["lines.linewidth"]  # => (16.0, 3.0)

# Put style sheets in <config dir>/stylelib (matplotlib.get_configdir())
# to use them by name. reload_library() reads the folders again.
style.reload_library()
"ggplot" in style.library  # => True

# A package can give styles with "package.style_name".
# style.use("mypackage.presentation")

# matplotlib.style.core is deprecated in 3.11. Use matplotlib.style.

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/style_api.html
# - Style sheets reference: https://matplotlib.org/3.11.2/gallery/style_sheets/style_sheets_reference.html
# - Customizing with style sheets: https://matplotlib.org/3.11.2/users/explain/customizing.html

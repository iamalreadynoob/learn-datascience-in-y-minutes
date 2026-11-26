"""Learn matplotlib.texmanager in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.texmanager

matplotlib.texmanager renders text with an external LaTeX installation
when rcParams["text.usetex"] is True. The TexManager writes a .tex file,
runs latex and dvipng, and caches the results. It needs LaTeX, dvipng, and
Ghostscript, so this cheat sheet shows the LaTeX calls in comments.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.texmanager import TexManager

####################################################
## 1. Turn on usetex
####################################################

# rcParams["text.usetex"] = True renders all the text with LaTeX. usetex=True
# on one Text renders only that text. The default is False.
matplotlib.rcParams["text.usetex"]  # => False
fig, ax = plt.subplots()
latex_label = ax.text(0.5, 0.5, r"$\int_0^1 x\,dx$", usetex=True)
latex_label.get_usetex()  # => True
plt.close(fig)

# rcParams["text.latex.preamble"] adds LaTeX commands to the preamble.
matplotlib.rcParams["text.latex.preamble"]  # => ''

####################################################
## 2. TexManager
####################################################

# TexManager is a singleton: each call returns the same object. A
# renderer's get_texmanager() returns it too.
TexManager() is TexManager()  # => True

# get_font_preamble() and get_custom_preamble() return the LaTeX code of
# the font settings and of rcParams["text.latex.preamble"].
manager = TexManager()
"\\usepackage" in manager.get_font_preamble()  # => True
manager.get_custom_preamble()  # => ''

# get_basefile() returns the cache path (with no extension) for a text and
# a font size. The name is a hash of the text and the settings.
manager.get_basefile("x", 12).endswith(".tex") is False  # => True

# These methods run LaTeX. They need a TeX installation:
# make_tex() writes the .tex file, make_dvi() runs latex, and make_png()
# runs dvipng. get_grey() and get_rgba() return the rendered pixels.
# get_text_width_height_descent() measures the text.
# manager.make_dvi(r"$x^2$", 12)
# manager.get_rgba(r"$x^2$", fontsize=12, dpi=100, rgb=(0, 0, 0)).shape
# manager.get_text_width_height_descent(r"$x^2$", 12)

####################################################
## 3. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/texmanager_api.html
# - Text rendering with LaTeX: https://matplotlib.org/3.11.2/users/explain/text/usetex.html

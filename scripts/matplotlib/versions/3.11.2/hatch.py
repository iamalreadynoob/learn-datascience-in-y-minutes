"""Learn matplotlib.hatch in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.hatch

matplotlib.hatch makes the hatch patterns that fill patches, bars, and
collections. A hatch is a string of characters, such as "//" or "x". Each
character adds a pattern, and repeated characters make it denser. Use
hatches for black-and-white figures or to mark areas.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import hatch

####################################################
## 1. Hatch patterns on artists
####################################################

# The hatch characters: "/" and "\\" (diagonal), "|" and "-" (vertical and
# horizontal), "+" and "x" (crossed), "o" and "O" (circles), "." (dots),
# and "*" (stars). Repeat a character to make the pattern denser.
fig, ax = plt.subplots()
bars = ax.bar(["a", "b", "c"], [3, 2, 4], hatch=["//", "xx", "o."])
[patch.get_hatch() for patch in bars]  # => [np.str_('//'), np.str_('xx'),
#                                           np.str_('o.')]

# hatchcolor sets the color of the hatch lines. It is separate from the edge
# color (new in 3.11). rcParams["hatch.color"] is "edge" by default.
colored = ax.bar([3], [1], hatch="..", hatchcolor="red", edgecolor="black")
colored.patches[0].get_hatchcolor()  # => (1.0, 0.0, 0.0, 1.0)
matplotlib.rcParams["hatch.color"]  # => 'edge'

# rcParams["hatch.linewidth"] sets the line width of the hatches.
colored.patches[0].set_hatch_linewidth(2)
colored.patches[0].get_hatch_linewidth()  # => 2
plt.close(fig)

####################################################
## 2. get_path(): the Path of a hatch
####################################################

# get_path() returns the Path of a hatch pattern in a unit square. density
# is the number of lines in each direction.
path = hatch.get_path("/", density=6)
np.shape(path.vertices)  # => (14, 2)
np.shape(hatch.get_path("//", density=6).vertices)[0]  # => 26
np.shape(hatch.get_path("x", density=4).vertices)[0]  # => 20

####################################################
## 3. The pattern classes
####################################################

# Each character has a HatchPatternBase subclass. num_lines and num_vertices
# count the lines and the vertices of one hatch string.
hatch.HorizontalHatch("--", 6).num_lines  # => 12
hatch.VerticalHatch("|", 6).num_vertices  # => 12
hatch.NorthEastHatch("/", 6).num_lines, hatch.SouthEastHatch("\\", 6).num_lines  # =>
#     (6, 6)
issubclass(hatch.HorizontalHatch, hatch.HatchPatternBase)  # => True

# Shapes is the base class of the shape patterns: SmallCircles ("o"),
# LargeCircles ("O"), SmallFilledCircles ("."), and Stars ("*"). size is
# the size of the shape. filled tells if it is filled.
hatch.SmallCircles.size, hatch.LargeCircles.size, hatch.SmallFilledCircles.size  # =>
#     (0.2, 0.35, 0.1)
hatch.SmallFilledCircles.filled, hatch.Stars.filled, hatch.Stars.size  # => (True, True,
#     0.3333333333333333)
(
    issubclass(hatch.Stars, hatch.Shapes),
    issubclass(hatch.SmallCircles, hatch.Circles),
)  # =>
#     (True, True)

# set_vertices_and_codes() fills arrays with the vertices and the codes of
# the pattern. get_path() calls it for each pattern.
stars = hatch.Stars("*", 6)
stars.num_shapes, stars.num_vertices  # => (46, 506)

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/hatch_api.html
# - Hatch style reference: https://matplotlib.org/3.11.2/gallery/shapes_and_collections/hatch_style_reference.html

"""Learn matplotlib.colors in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.colors

matplotlib.colors converts color names and values to RGBA, and gives the
colormaps and the norms. A norm maps data to the range 0 to 1, and a colormap
maps that range to colors. Use it to make your own colormaps, to use a log
or a diverging color scale, and to shade surfaces.

Install:
    pip install matplotlib==3.11.2
"""

from typing import cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.scale import LogitScale

####################################################
## 1. Color formats and conversion
####################################################

# matplotlib accepts names ("red"), hex strings ("#ff0000"), RGB and RGBA
# tuples of floats (0 to 1), gray levels as strings ("0.5"), cycle colors
# ("C0"), and xkcd names ("xkcd:sky blue").
colors.to_rgba("red")  # => (1.0, 0.0, 0.0, 1.0)
colors.to_rgba("#00ff0080")  # => (0.0, 1.0, 0.0, 0.5019607843137255)
colors.to_rgb("0.5")  # => (0.5, 0.5, 0.5)
colors.to_hex("C0"), colors.to_hex((0, 0, 1, 0.5), keep_alpha=True)  # => ('#1f77b4',
#     '#0000ff80')

# to_rgba() takes alpha. A (color, alpha) tuple also sets the alpha.
colors.to_rgba("blue", alpha=0.3), colors.to_rgba(("blue", 0.3))  # => ((0.0, 0.0, 1.0,
#     0.3), (0.0, 0.0, 1.0, 0.3))

# to_rgba_array() converts many colors to an (n, 4) array.
colors.to_rgba_array(["red", "#0000ff"])  # => array([[1., 0., 0., 1.],
#                                                     [0., 0., 1., 1.]])

# is_color_like() checks a value. same_color() compares colors.
colors.is_color_like("tab:blue"), colors.is_color_like("bluish")  # => (True, False)
colors.same_color("red", "#ff0000"), colors.same_color("red", "blue")  # => (np.True_,
#     np.False_)

# rgb_to_hsv() and hsv_to_rgb() convert arrays of colors.
colors.rgb_to_hsv([1.0, 0.0, 0.0])  # => array([0., 1., 1.])
colors.hsv_to_rgb([0.5, 1.0, 1.0])  # => array([0., 1., 1.])

####################################################
## 2. Named colors
####################################################

# BASE_COLORS has the one-letter colors. TABLEAU_COLORS has the "tab:" colors
# of the default cycle. CSS4_COLORS and XKCD_COLORS have many names.
colors.BASE_COLORS["r"]  # => (1, 0, 0)
colors.TABLEAU_COLORS["tab:blue"]  # => '#1f77b4'
colors.CSS4_COLORS["teal"]  # => '#008080'
colors.XKCD_COLORS["xkcd:sky blue"]  # => '#75bbfd'
len(colors.get_named_colors_mapping()) > 1000  # => True

####################################################
## 3. Norms: map data to 0 to 1
####################################################

# Normalize maps vmin to 0 and vmax to 1 linearly. inverse() goes back.
norm = colors.Normalize(vmin=0, vmax=10)
norm(5), norm.inverse(0.25)  # => (np.float64(0.5), np.float64(2.5))
norm.scaled()  # => True

# clip=True clips the values outside vmin and vmax to 0 and 1.
colors.Normalize(0, 10, clip=True)(np.array([-5, 15]))  # => masked_array(data=[0., 1.],
#                                                                         mask=False,
#                                                                   fill_value=1e+20)

# autoscale() sets vmin and vmax from data.
auto = colors.Normalize()
auto.autoscale(np.array([2, 4, 8]))
auto.vmin, auto.vmax  # => (2, 8)

# LogNorm uses a log scale. PowerNorm uses a power (gamma).
colors.LogNorm(vmin=1, vmax=100)(10)  # => np.float64(0.5)
colors.PowerNorm(gamma=2, vmin=0, vmax=10)(5)  # => np.float64(0.25)

# SymLogNorm is linear near 0 and log farther away. AsinhNorm is similar,
# with a smooth change.
round(float(colors.SymLogNorm(linthresh=1, vmin=-100, vmax=100)(10)), 4)  # => 0.8393
round(float(colors.AsinhNorm(linear_width=1, vmin=-100, vmax=100)(10)), 4)  # => 0.7829

# TwoSlopeNorm puts vcenter at 0.5, with a different slope on each side.
# CenteredNorm puts vcenter at 0.5 with the same slope.
colors.TwoSlopeNorm(vcenter=0, vmin=-1, vmax=10)(np.array([-1, 0, 10]))  # =>
#     masked_array(data=[0. , 0.5, 1. ],
#                  mask=False,
#            fill_value=1e+20)
colors.CenteredNorm(vcenter=0, halfrange=4)(np.array([-4, 2]))  # =>
#     masked_array(data=[0.  , 0.75],
#                  mask=False,
#            fill_value=1e+20)

# BoundaryNorm maps intervals to color indexes. ncolors is the number of
# colors of the colormap.
colors.BoundaryNorm([0, 1, 5, 10], ncolors=3)(np.array([0.5, 3, 7]))  # =>
#     masked_array(data=[0, 1, 2],
#                  mask=[False, False, False],
#            fill_value=np.int64(999999),
#                 dtype=int16)

# FuncNorm uses your own forward and inverse functions.
cube_norm = colors.FuncNorm((np.cbrt, lambda v: np.power(v, 3)), vmin=0, vmax=8)
cube_norm(1)  # => np.float64(0.5)

# NoNorm passes the values (color indexes) with no change. Norm is the
# abstract base class of the norms.
colors.NoNorm()(3), issubclass(colors.Normalize, colors.Norm)  # => (3, True)

# make_norm_from_scale() makes a norm class from a scale class and a base
# norm class.
LogitNorm = colors.make_norm_from_scale(LogitScale, colors.Normalize)
LogitNorm(vmin=0.1, vmax=0.9)(0.5)  # => np.float64(0.49999999999999994)

# MultiNorm holds one norm for each variable of a multivariate colormap.
# New in 3.11.
multi = colors.MultiNorm(["linear", "log"], vmin=[0, 1], vmax=[10, 100])
multi.n_components, multi.vmax  # => (2, (10.0, 100.0))

####################################################
## 4. Colormaps
####################################################

# A Colormap maps values 0 to 1 to RGBA colors. Integers are indexes.
cmap = matplotlib.colormaps["viridis"]
cmap(0.0)  # => (np.float64(0.267004), np.float64(0.004874), np.float64(0.329415),
#               np.float64(1.0))
cmap(255) == cmap(1.0), cmap.N  # => (True, 256)

# ListedColormap makes a colormap from a list of colors. The default name
# is "unnamed" (changed in 3.11).
traffic = colors.ListedColormap(["green", "yellow", "red"])
traffic.name, traffic.N, traffic.colors  # => ('unnamed', 3, ['green', 'yellow', 'red'])

# LinearSegmentedColormap.from_list() makes a smooth colormap between
# colors. N is the number of colors.
blue_red = colors.LinearSegmentedColormap.from_list("blue_red", ["blue", "red"], N=5)
blue_red(0.5)  # => (np.float64(0.5), np.float64(0.0), np.float64(0.5), np.float64(1.0))

# bad, under, and over set the colors for NaN, for values below 0, and for
# values above 1. These arguments are new in 3.11.
extremes = colors.ListedColormap(
    ["green", "red"],
    bad="gray",
    under="black",
    over="white",
)
[
    colors.to_hex(tuple(c)) for c in (extremes.get_bad(), extremes.get_under())
]  # => ['#808080',
#     '#000000']
colors.to_hex(tuple(extremes.get_over()))  # => '#ffffff'
colors.to_hex(extremes(np.nan)), colors.to_hex(extremes(-1.0))  # => ('#808080',
#     '#000000')

# with_extremes() returns a copy with new extreme colors. set_bad(),
# set_under(), set_over(), and set_extremes() change the colormap in place.
# They are pending deprecation in 3.11.
cmap.with_extremes(bad="red").get_bad()  # => array([1., 0., 0., 1.])

# with_alpha() returns a copy with one alpha for all the colors. New in 3.11.
cmap.with_alpha(0.5)(0.0)[3]  # => np.float64(0.5)

# reversed() reverses the colors. resampled() changes the number of colors.
# copy() makes a copy. is_gray() tests for a gray colormap.
cmap.reversed().name, cmap.resampled(8).N  # => ('viridis_r', 8)
cmap.copy() is not cmap, matplotlib.colormaps["gray"].is_gray()  # => (True, np.True_)

# from_levels_and_colors() makes a ListedColormap and a BoundaryNorm.
level_cmap, level_norm = colors.from_levels_and_colors([0, 5, 10], ["blue", "red"])
level_cmap.N, level_norm.boundaries  # => (2, array([ 0, 5, 10]))

####################################################
## 5. Bivariate and multivariate colormaps
####################################################

# A bivariate colormap maps two values to one color. BivarColormap is the
# base class. SegmentedBivarColormap interpolates a small patch of colors.
# BivarColormapFromImage uses an (N, M, 3 or 4) array.
bivar = cast("colors.BivarColormap", matplotlib.bivar_colormaps["BiOrangeBlue"])
isinstance(bivar, colors.SegmentedBivarColormap), bivar.shape  # => (True, 'square')
bivar((0.0, 1.0))  # => (np.float64(0.0), np.float64(0.5), np.float64(1.0),
#                       np.float64(1.0))
lut = np.zeros((2, 2, 3))
lut[1, 1] = [1, 1, 1]
from_image = colors.BivarColormapFromImage(lut, name="black_white")
colors.to_hex(from_image((1.0, 1.0))), from_image.lut.shape  # => ('#ffffff', (2, 2, 4))
issubclass(colors.BivarColormapFromImage, colors.BivarColormap)  # => True

# transposed() swaps the two axes of a bivariate colormap.
bivar.transposed().name  # => 'BiOrangeBlue'

# A multivariate colormap combines one colormap for each variable.
multivar = cast("colors.MultivarColormap", matplotlib.multivar_colormaps["2VarAddA"])
multivar.combination_mode, len(multivar)  # => ('sRGB_add', 2)

####################################################
## 6. ColorSequenceRegistry
####################################################

# matplotlib.color_sequences is a ColorSequenceRegistry. Get a list of
# colors by name. register() adds a sequence.
sequences = matplotlib.color_sequences
type(sequences).__name__, len(sequences["tab10"])  # => ('ColorSequenceRegistry', 10)
sequences.register("warm", ["red", "orange", "gold"])
sequences["warm"]  # => ['red', 'orange', 'gold']
sequences.unregister("warm")

# Use a sequence as the color cycle.
fig, ax = plt.subplots()
ax.set_prop_cycle(color=sequences["Dark2"])
colors.to_hex(ax.plot([0, 1])[0].get_color())  # => '#1b9e77'
plt.close(fig)

####################################################
## 7. LightSource: shaded relief
####################################################

# LightSource shades a surface as if a light shines from azdeg (azimuth) at
# altdeg (altitude). hillshade() returns the brightness of each cell.
light = colors.LightSource(azdeg=315, altdeg=45)
elevation = np.array([[0.0, 1.0], [1.0, 2.0]])
light.hillshade(elevation, vert_exag=1).round(3)  # => array([[0.986, 0.986],
#                                                             [0.986, 0.986]])
light.direction.round(3)  # => array([-0.5 , 0.5 , 0.707])

# shade() colors the data with a colormap and shades it. blend_mode is
# "overlay", "soft", or "hsv".
light.shade(
    elevation,
    cmap=matplotlib.colormaps["terrain"],
    blend_mode="soft",
).shape  # =>
#     (2, 2, 4)

# shade_rgb() shades an RGB image with an elevation array. shade_normals()
# shades with the surface normals.
rgb = np.ones((2, 2, 3)) * 0.5
light.shade_rgb(rgb, elevation, blend_mode="hsv").shape  # => (2, 2, 3)
light.shade_normals(
    np.dstack([np.zeros((2, 2)), np.zeros((2, 2)), np.ones((2, 2))]),
)  # =>
# array([[0.70710678, 0.70710678],
#        [0.70710678, 0.70710678]])

# blend_hsv(), blend_overlay(), and blend_soft_light() are the blend modes.
light.blend_overlay(rgb, np.ones((2, 2, 1)) * 0.5)[0, 0]  # => array([0.5, 0.5, 0.5])
light.blend_soft_light(rgb, np.ones((2, 2, 1)) * 0.5)[0, 0]  # => array([0.5, 0.5, 0.5])
np.asarray(light.blend_hsv(rgb, np.ones((2, 2, 1))))[0, 0].round(
    3,
)  # => array([1., 1., 1.])

####################################################
## 8. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/colors_api.html
# - Specifying colors: https://matplotlib.org/3.11.2/users/explain/colors/colors.html
# - Colormap normalization: https://matplotlib.org/3.11.2/users/explain/colors/colormapnorms.html
# - Creating colormaps: https://matplotlib.org/3.11.2/users/explain/colors/colormap-manipulation.html

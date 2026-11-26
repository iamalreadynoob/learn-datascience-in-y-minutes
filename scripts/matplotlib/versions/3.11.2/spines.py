"""Learn matplotlib.spines in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.spines

The spines are the lines around the data area of an Axes: "left", "right",
"bottom", and "top". ax.spines is a Spines object that maps the names to the
Spine artists. Use it to hide spines, to move them (for example to zero), or
to change their color and length.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import spines

####################################################
## 1. Spines: the dict of the spines
####################################################

# ax.spines is a Spines object. Get one Spine by name or by attribute.
fig, ax = plt.subplots()
ax.plot([-1, 1], [-1, 1])
type(ax.spines).__name__, list(ax.spines)  # => ('Spines', ['left', 'right', 'bottom',
#                                               'top'])
ax.spines["left"] is ax.spines.left  # => True

# Index with a list or a slice to change many spines. It returns a
# SpinesProxy that calls the method on each spine.
ax.spines[["top", "right"]].set_visible(False)
type(ax.spines[["top", "right"]]).__name__  # => 'SpinesProxy'
ax.spines[:].set_linewidth(2)
[spine.get_visible() for spine in ax.spines.values()]  # => [True, False, True, False]

# Spines.from_dict() makes a Spines object from a dict.
custom = spines.Spines.from_dict({"left": ax.spines.left})
list(custom)  # => ['left']
plt.close(fig)

####################################################
## 2. Position and bounds
####################################################

# set_position() moves a spine: ("data", value), ("axes", fraction),
# ("outward", points), or "zero" and "center".
fig, ax = plt.subplots()
ax.plot([-1, 1], [-1, 1])
ax.spines["left"].set_position("zero")
ax.spines["bottom"].set_position(("data", 0))
ax.spines["right"].set_position(("outward", 10))
ax.spines["left"].get_position(), ax.spines["bottom"].get_position()  # => ('zero',
#     ('data', 0))

# set_bounds() limits the length of the spine in data units.
ax.spines["bottom"].set_bounds(-0.5, 0.5)
ax.spines["bottom"].get_bounds()  # => (-0.5, 0.5)

# set_color() sets the edge color. The other Patch setters also work.
ax.spines["left"].set_color("red")
ax.spines["left"].get_edgecolor()  # => (1.0, 0.0, 0.0, 1.0)
ax.spines["left"].set(linestyle="--", alpha=0.5)
ax.spines["left"].get_linestyle()  # => '--'

# spine_type is the name. axis is the Axis of the spine.
ax.spines["left"].spine_type, type(ax.spines["left"].axis).__name__  # => ('left',
#     'YAxis')

# get_spine_transform(), get_path(), get_patch_transform(), and
# get_window_extent() give the geometry.
fig.canvas.draw()
ax.spines["left"].get_window_extent().height > 0  # => np.True_
type(ax.spines["left"].get_spine_transform()).__name__  # => 'BlendedGenericTransform'
plt.close(fig)

####################################################
## 3. Make spines
####################################################

# Spine.linear_spine(), arc_spine(), and circular_spine() make spines.
# register_axis() connects a spine to an Axis. Projections use them.
fig, ax = plt.subplots()
extra = spines.Spine.linear_spine(ax, "left")
extra.set_position(("axes", -0.2))
extra.register_axis(ax.yaxis)
ax.spines["extra"] = extra
"extra" in ax.spines  # => True
circle = spines.Spine.circular_spine(ax, (0.5, 0.5), 0.4)
arc = spines.Spine.arc_spine(ax, "top", (0.5, 0.5), 0.4, 0, 180)
type(circle).__name__, type(arc).__name__  # => ('Spine', 'Spine')

# set_patch_line(), set_patch_arc(), and set_patch_circle() change the kind
# of a spine. clear() resets it.
extra.set_patch_arc((0.5, 0.5), 0.3, 0, 90)
extra.set_patch_circle((0.5, 0.5), 0.3)
extra.set_patch_line()
extra.clear()
plt.close(fig)

# Polar Axes have "polar", "start", "end", and "inner" spines.
fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
sorted(ax.spines)  # => ['end', 'inner', 'polar', 'start']
plt.close("all")

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/spines_api.html
# - Spines example: https://matplotlib.org/3.11.2/gallery/spines/spines.html
# - Centered spines: https://matplotlib.org/3.11.2/gallery/spines/centered_spines_with_arrows.html

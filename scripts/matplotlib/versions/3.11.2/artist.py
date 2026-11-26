"""Learn matplotlib.artist in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.artist

Artist is the base class of each item that matplotlib draws: lines, text,
patches, images, Axes, and the Figure. Each Artist has properties such as
alpha, visible, zorder, label, and transform. Use the Artist methods and
setp() and getp() to read and change these properties.

Install:
    pip install matplotlib==3.11.2
"""

# The type stubs of matplotlib 3.11.2 do not match the runtime for some
# items. mypy needs the "type: ignore" comments on the lines that use them.

import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import artist
from matplotlib.backend_bases import MouseEvent, RendererBase
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.patheffects import withStroke
from matplotlib.transforms import Affine2D
from numpy.typing import ArrayLike

fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
(line,) = ax.plot([0, 1, 2], [0, 1, 0], label="peak")

####################################################
## 1. Common properties
####################################################

# set_alpha(), set_visible(), set_zorder(), and set_label() change the
# common properties. The get_* methods read them.
line.set_alpha(0.5)
line.set_visible(True)
line.set_zorder(3)
line.set_label("triangle")
line.get_alpha(), line.get_visible(), line.get_zorder(), line.get_label()  # => (0.5,
#     True, 3, 'triangle')

# zorder is also an attribute. Artists with a higher zorder draw on top.
line.zorder  # => 3

# set() changes many properties in one call. update() takes a dict.
line.set(color="red", linewidth=2, linestyle="--")  # => [None, None, None]
line.update({"marker": "o"})  # => [None]

# properties() returns a dict of all the properties.
sorted(line.properties())[:5]  # => ['agg_filter', 'alpha', 'animated', 'antialiased',
#                                   'bbox']

# update_from() copies the properties of another artist of the same type.
other = Line2D([0, 1], [1, 0])
other.update_from(line)
other.get_color(), other.get_linestyle()  # => ('red', '--')

####################################################
## 2. setp(), getp(), get(), and kwdoc()
####################################################

# setp() sets properties on one artist or on a list of artists.
artist.setp([line, other], linewidth=3)  # type: ignore[arg-type]

# getp() and get() return one property. getp(obj) with no name prints all.
artist.getp(line, "linewidth")  # => 3.0
artist.get(line, "color")  # => 'red'

# setp(obj, "name") with no value prints the allowed values.
artist.setp(line, "linestyle")
# prints:
#   linestyle: {'-', '--', '-.', ':', '', ...} or (offset, on-off-seq)

# kwdoc() returns the documentation of all the properties of a class.
artist.kwdoc(Line2D).splitlines()[0]  # => 'Properties:'

# ArtistInspector lists the setters and the aliases of an artist.
inspector = artist.ArtistInspector(line)
"set_color" in [f"set_{name}" for name in inspector.get_setters()]  # => True
inspector.aliasd["linewidth"]  # => {'lw'}
inspector.get_valid_values("drawstyle")  # => "{'default', 'steps', 'steps-pre',
#                                             'steps-mid', 'steps-post'}, default:
#                                             'default'"

####################################################
## 3. Transforms, clipping, and the parent objects
####################################################

fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
(line,) = ax.plot([0, 1, 2], [0, 1, 0], label="triangle")

# get_transform() maps the data of the artist to display coordinates. By
# default, a line on an Axes uses ax.transData.
line.get_transform() == ax.transData  # => True
line.is_transform_set()  # => True

# set_transform() uses other coordinates. ax.transAxes is (0, 0) at the
# lower-left corner and (1, 1) at the upper-right corner of the Axes.
corner = Circle((0.9, 0.9), 0.05, transform=ax.transAxes)
ax.add_patch(corner)
corner.get_data_transform() == ax.transAxes  # => np.True_

# Add transforms to move an artist: here, 10 points to the right.
shift = Affine2D().translate(10, 0)
corner.set_transform(ax.transAxes + shift)
corner.get_transform().transform((0, 0))[0] > ax.bbox.x0  # => np.True_

# The clip box and the clip path limit the drawn area. get_clip_on() is True
# by default, so the Axes clips the artist to the Axes area.
line.get_clip_on()  # => True
line.set_clip_path(Circle((1, 0.5), 0.6, transform=ax.transData))
line.set_clip_box(ax.bbox)
line.get_clip_box() is ax.bbox  # => True

# get_transformed_clip_path_and_affine() returns the clip path and the affine
# part of its transform. set_clip_on(False) turns the clipping off.
clip_path, clip_affine = line.get_transformed_clip_path_and_affine()
type(clip_path).__name__, type(clip_affine).__name__  # => ('Path', 'Affine2D')
line.set_clip_on(False)

# axes and figure are the parent objects. get_figure(root=True) returns the
# top Figure, also for an artist in a SubFigure.
line.axes is ax, line.figure is fig, line.get_figure(root=True) is fig  # => (True,
#     True, True)
new_line = Line2D([0, 1], [0, 1])
new_line.set_figure(fig)
new_line.get_figure() is fig  # => True

# get_children() returns the child artists. findobj() searches the tree.
len(ax.get_children()) > 10  # => True
ax.findobj(Line2D)[0] is line  # => True
fig.findobj(lambda obj: obj.get_label() == "triangle") == [line]  # => True

####################################################
## 4. Rendering options
####################################################

fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
(line,) = ax.plot([0, 1, 2], [0, 1, 0], label="triangle")

# set_rasterized(True) draws a vector artist as pixels in PDF and SVG files.
# Use it for artists with many points.
line.set_rasterized(True)
line.get_rasterized()  # => True

# set_snap() rounds the positions to pixels. set_sketch_params() draws a
# hand-drawn line. set_animated() leaves the artist out of normal draws.
line.set_snap(True)
line.set_sketch_params(scale=2, length=50, randomness=10)
line.get_snap(), line.get_sketch_params()  # => (True, (2, 50, 10))
line.set_animated(False)
line.get_animated()  # => False

# set_path_effects() adds strokes or shadows. See patheffects.py.
line.set_path_effects([withStroke(linewidth=4, foreground="white")])
len(line.get_path_effects())  # => 1


# set_agg_filter() changes the pixels of the artist with a function. The
# function gets an (n, m, 4) float array and the dpi. It returns an array
# and an offset.
def darken(image: ArrayLike, _dpi: float) -> tuple[np.ndarray, float, float]:
    return np.asarray(image) * 0.5, 0.0, 0.0


# Give the function to set_agg_filter(). None removes the filter.
line.set_agg_filter(darken)
line.get_agg_filter() is darken  # => True
line.set_agg_filter(None)

# set_gid() sets the id in SVG output. set_url() makes a link in SVG and PDF
# output. set_in_layout(False) leaves the artist out of the layout.
line.set_gid("main-line")
line.set_url("https://matplotlib.org")
line.set_in_layout(False)
line.get_gid(), line.get_url(), line.get_in_layout()  # => ('main-line',
#                                                          'https://matplotlib.org',
#                                                          False)

# sticky_edges stops the autoscale margins at these data values.
line.sticky_edges.y[:] = [0]
line.sticky_edges  # => _XYPair(x=[], y=[0])

####################################################
## 5. Size, events, and the stale flag
####################################################

fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
(line,) = ax.plot([0, 1, 2], [0, 1, 0], label="triangle")

# get_window_extent() is the bounding box in display pixels. Draw the figure
# first, so that the positions are correct.
fig.canvas.draw()
line.get_window_extent().width > 0  # => np.True_
line.get_tightbbox() is not None  # => True

# stale is True when the artist changed after the last draw. A change calls
# pchanged(), which calls the functions of add_callback().
changes: list[str] = []
callback_id = line.add_callback(
    lambda changed: changes.append(str(changed.get_label())),
)
line.set_alpha(0.8)
line.stale, changes  # => (True, ['triangle'])
line.remove_callback(callback_id)
line.pchanged()
changes  # => ['triangle']

# contains() tests a mouse event. pickable() is True if a picker is set.
line.set_picker(5)
line.get_picker(), line.pickable()  # => (5, True)
x_pixel, y_pixel = ax.transData.transform((1, 1))
event = MouseEvent("button_press_event", fig.canvas, x_pixel, y_pixel)
line.contains(event)  # => (True, {'ind': array([1])})

# pick() fires a pick event for the artist and its children.
line.pick(event)

# set_mouseover(True) shows the data under the mouse in the status bar.
# get_cursor_data() returns that data, and format_cursor_data() formats it.
image = ax.imshow([[1, 2], [3, 4]], extent=(0, 2, 0, 1), alpha=0.3)
image.set_mouseover(True)
image.get_mouseover(), image.mouseover  # => (True, True)
data_x, data_y = ax.transData.transform((0.5, 0.25))
image_event = MouseEvent("motion_notify_event", fig.canvas, data_x, data_y)
image.get_cursor_data(image_event)  # => np.int64(3)
image.format_cursor_data(3.14159)  # => '[3.142]'

# convert_xunits() and convert_yunits() convert values with the units of the
# Axes. have_units() is True if the axis has a unit converter.
converted = line.convert_xunits(2.0)  # type: ignore[no-untyped-call]
converted, line.have_units()  # => (2.0, False)

####################################################
## 6. Custom artists
####################################################


# A custom artist subclasses Artist and implements draw(). The
# allow_rasterization decorator lets the draw() method use rasterization.
class Marker(artist.Artist):
    def __init__(self, xy: tuple[float, float]) -> None:
        super().__init__()
        self.xy = xy

    @artist.allow_rasterization  # type: ignore[untyped-decorator]
    def draw(self, renderer: RendererBase) -> None:
        renderer.open_group("marker", gid=self.get_gid())
        renderer.close_group("marker")
        self.stale = False


# Add the custom artist to an Axes. Each draw calls its draw() method.
fig, ax = plt.subplots()
marker = Marker((1, 1))
added = ax.add_artist(marker)
added is marker  # => True
fig.savefig(io.BytesIO(), format="png")
marker.stale  # => False

# remove() takes the artist off its Axes.
marker.remove()
marker in ax.get_children()  # => False
plt.close("all")

####################################################
## 7. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/artist_api.html
# - Artist tutorial: https://matplotlib.org/3.11.2/users/explain/artists/artist_intro.html
# - Transforms tutorial: https://matplotlib.org/3.11.2/users/explain/artists/transforms_tutorial.html

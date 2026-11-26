"""Learn the event, drawing, and projection methods of matplotlib.axes in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.axes (Events, Interactive, Children, Drawing, Projection, and Other)

These Axes methods are for interactive tools and for low-level work. They
connect callbacks, control pan and zoom, format the coordinates under the
mouse, list the child artists, draw parts of the Axes, and give the
transforms of the axis labels.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.backend_bases import MouseButton, MouseEvent
from matplotlib.lines import Line2D

####################################################
## 1. Callbacks and the stale flag
####################################################

# stale is True if the Axes changed after the last draw.
fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1])
fig.canvas.draw()
ax.stale  # => False
ax.set_title("changed")
ax.stale  # => True

# add_callback() calls a function when pchanged() runs. remove_callback()
# removes it with the id.
calls: list[str] = []


# The callback gets the artist that changed.
def on_change(artist: Artist) -> None:
    calls.append(type(artist).__name__)


# Connect the callback, call pchanged(), and remove the callback.
callback_id = ax.add_callback(on_change)
ax.pchanged()
calls  # => ['Axes']
ax.remove_callback(callback_id)
plt.close(fig)

####################################################
## 2. Navigation: pan and zoom
####################################################

# can_pan() and can_zoom() tell if the toolbar can pan and zoom this Axes.
# set_navigate(False) turns off the pan and zoom tools for this Axes.
fig, ax = plt.subplots()
ax.plot([0, 10], [0, 10])
ax.can_pan(), ax.can_zoom()  # => (True, True)
ax.set_navigate(False)
ax.get_navigate()  # => False
ax.set_navigate(True)

# get_navigate_mode() is "PAN", "ZOOM", or None. set_navigate_mode() is
# deprecated in 3.11, with no replacement.
ax.get_navigate_mode()  # => None

# set_forward_navigation_events() sets if pan and zoom events also go to
# the Axes below this one. "auto" (default) forwards them for transparent
# Axes.
ax.set_forward_navigation_events(True)
ax.get_forward_navigation_events()  # => True

# start_pan(), drag_pan(), and end_pan() pan the Axes from code. The
# positions are in display pixels.
fig.canvas.draw()
x0, y0 = ax.transData.transform((5, 5))
ax.start_pan(x0, y0, button=MouseButton.LEFT)
ax.drag_pan(MouseButton.LEFT, None, x0 + 50, y0)
ax.end_pan()
ax.get_xlim()[0] < 0  # => np.True_
plt.close(fig)

####################################################
## 3. The data under the mouse
####################################################

# format_coord() returns the status bar text for a data position.
# format_xdata() and format_ydata() format one value.
fig, ax = plt.subplots()
image = ax.imshow(np.arange(4).reshape(2, 2))
ax.format_coord(0.25, 1.0)  # => '(x, y) = (0.250, 1.000)'
ax.format_xdata(0.25), ax.format_ydata(1.0)  # => ('0.250', '1.000')

# in_axes() and contains() test if a mouse event is in the Axes.
# contains_point() tests a point in display pixels.
fig.canvas.draw()
x_pixel, y_pixel = ax.transData.transform((1, 1))
event = MouseEvent("motion_notify_event", fig.canvas, x_pixel, y_pixel)
ax.in_axes(event), ax.contains(event)[0]  # => (True, True)
ax.contains_point((x_pixel, y_pixel))  # => True

# get_cursor_data() and format_cursor_data() of the Axes return None and
# "[]". The artists in the Axes (such as images) return the real data.
ax.mouseover  # => False
ax.get_cursor_data(event), ax.format_cursor_data(None)  # => (None, '[]')
image.get_cursor_data(event)  # => np.int64(3)
plt.close(fig)

####################################################
## 4. Children
####################################################

# get_children() returns all the child artists. get_lines() and
# get_images() return one type. findobj() searches with a class or a
# function.
fig, ax = plt.subplots()
ax.plot([0, 1])
ax.plot([1, 0])
ax.imshow([[0, 1]])
len(ax.get_lines()), len(ax.get_images())  # => (2, 1)
len(ax.findobj(Line2D)) >= 2  # => True
type(ax.get_children()[0]).__name__  # => 'Line2D'

# has_data() is True if the Axes has data artists.
ax.has_data()  # => True
plt.close(fig)

####################################################
## 5. Drawing
####################################################

# draw() draws the Axes with a renderer. Use fig.canvas.draw() to draw the
# full figure. draw_artist() draws one artist again (for blitting).
fig, ax = plt.subplots()
(line,) = ax.plot([0, 1], [0, 1])
fig.canvas.draw()
renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
ax.draw(renderer)
ax.draw_artist(line)

# redraw_in_frame() draws the Axes without the axis labels and the ticks.
ax.redraw_in_frame()

# Artists with a zorder below the rasterization zorder draw as pixels in
# vector files. None (default) turns this off.
ax.set_rasterization_zorder(1)
ax.get_rasterization_zorder()  # => 1

# get_window_extent() is the Axes box in pixels. get_tightbbox() also
# includes the labels and the ticks.
np.round(ax.get_window_extent().bounds, 1)  # => array([ 80. , 52.8, 496. , 369.6])
tight_box = ax.get_tightbbox()
tight_box is not None and tight_box.width > ax.get_window_extent().width  # => np.True_
type(ax.get_default_bbox_extra_artists()).__name__  # => 'list'
plt.close(fig)

####################################################
## 6. Projection and transforms of the axis labels
####################################################

# name is the projection name of the Axes class.
fig, ax = plt.subplots()
ax.name  # => 'rectilinear'

# get_xaxis_transform() maps x in data coordinates and y in Axes
# coordinates. Use it to draw at a data x over the full height.
ax.set_xlim(0, 10)
ax.plot([5, 5], [0, 1], transform=ax.get_xaxis_transform())[0].get_ydata()  # =>
#     array([0, 1])
type(ax.get_yaxis_transform()).__name__  # => 'BlendedGenericTransform'

# get_xaxis_text1_transform() returns the transform and the alignment of the
# bottom tick labels. text2 is for the top labels.
ax.get_xaxis_text1_transform(pad_points=3)[1:]  # => ('top', 'center')
ax.get_xaxis_text2_transform(pad_points=3)[1:]  # => ('bottom', 'center')
ax.get_yaxis_text1_transform(pad_points=3)[1:]  # => ('center_baseline', 'right')
ax.get_yaxis_text2_transform(pad_points=3)[1:]  # => ('center_baseline', 'left')

# get_data_ratio() is the ratio of the y range to the x range.
ax.set_ylim(0, 5)
ax.get_data_ratio()  # => np.float64(0.5)
plt.close(fig)

####################################################
## 7. Other methods
####################################################

# set() changes many properties in one call. It returns the results of the
# setters.
fig, ax = plt.subplots()
ax.set(xlim=(0, 1), title="Title", xlabel="x")  # => [(0.0, 1.0), Text(0.5, 1.0,
#                                                    'Title'), Text(0.5, 0, 'x')]

# zorder of the Axes sets the drawing order of the Axes in the figure.
ax.zorder  # => 0

# figure and get_figure() return the Figure of the Axes.
ax.figure is fig, ax.get_figure() is fig  # => (True, True)

# get_transformed_clip_path_and_affine() returns the clip path. An Axes has
# no clip path.
ax.get_transformed_clip_path_and_affine()  # => (None, None)

# remove() deletes the Axes from the figure.
ax.remove()
fig.axes  # => []
plt.close("all")

####################################################
## 8. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/axes_api.html#interactive
# - Event handling: https://matplotlib.org/3.11.2/users/explain/figure/event_handling.html
# - Blitting: https://matplotlib.org/3.11.2/users/explain/animations/blitting.html

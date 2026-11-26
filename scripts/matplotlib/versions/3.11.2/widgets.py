"""Learn matplotlib.widgets in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.widgets

matplotlib.widgets gives interactive controls that work with any GUI
backend: sliders, buttons, check buttons, radio buttons, text boxes,
selectors for regions, and cursors. Each widget lives in an Axes. Connect a
function to a widget to update a plot when the user changes the value.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import widgets
from matplotlib.backend_bases import MouseButton, MouseEvent

x = np.linspace(0, 2 * np.pi, 50)

####################################################
## 1. Slider and RangeSlider
####################################################

# A Slider needs its own Axes. on_changed() connects a function that gets
# the new value. set_val() changes the value from code.
fig, ax = plt.subplots()
(line,) = ax.plot(x, np.sin(x))
slider_ax = fig.add_axes((0.2, 0.02, 0.6, 0.03))
freq = widgets.Slider(slider_ax, "freq", valmin=0.5, valmax=5, valinit=1, valstep=0.5)


# The function gets the new value of the slider.
def update(value: float) -> None:
    line.set_ydata(np.sin(value * x))


# Connect the function and change the value from code.
connection = freq.on_changed(update)
freq.set_val(2)
freq.val, round(float(np.asarray(line.get_ydata())[1]), 3)  # => (2, 0.254)

# valfmt formats the value text. It can be a function (new in 3.11).
# orientation="vertical" makes a vertical slider. reset() goes back to
# valinit. disconnect() removes a function.
freq.valfmt = "%.1f Hz"
freq.set_val(3)
freq.valtext.get_text()  # => '3.0 Hz'
freq.reset()
freq.disconnect(connection)
freq.val  # => 1.0

# RangeSlider selects a (min, max) range.
range_ax = fig.add_axes((0.2, 0.06, 0.6, 0.03))
window = widgets.RangeSlider(
    range_ax,
    "range",
    valmin=0,
    valmax=10,
    valinit=(2, 8),
    valfmt=lambda value: f"{value:.0f}",
)
window.set_min(3)
window.set_max(7)
window.val  # => (np.int64(3), np.int64(7))
issubclass(widgets.RangeSlider, widgets.SliderBase)  # => True
plt.close(fig)

####################################################
## 2. Buttons
####################################################

# Button calls the functions of on_clicked() when the user clicks it.
# Here, a MouseEvent at the button center simulates a click.
fig = plt.figure()
button_ax = fig.add_axes((0.4, 0.4, 0.2, 0.1))
button = widgets.Button(button_ax, "Reset", color="0.85", hovercolor="0.95")
clicks: list[str] = []
button.on_clicked(lambda event: clicks.append(event.name))
fig.canvas.draw()
center = button_ax.transAxes.transform((0.5, 0.5))
for name in ("button_press_event", "button_release_event"):
    event = MouseEvent(name, fig.canvas, center[0], center[1], MouseButton.LEFT)
    fig.canvas.callbacks.process(name, event)
clicks  # => ['button_release_event']
button.label.get_text()  # => 'Reset'
plt.close(fig)

# CheckButtons are boxes that the user turns on and off. layout is
# "vertical", "horizontal", or (rows, cols): new in 3.11.
fig = plt.figure()
check_ax = fig.add_axes((0.1, 0.1, 0.3, 0.3))
checks = widgets.CheckButtons(
    check_ax,
    ["sin", "cos"],
    actives=[True, False],
    layout="horizontal",
)
checks.set_active(1)
checks.get_status(), checks.get_checked_labels()  # => ([True, True], ['sin', 'cos'])
checks.clear()
checks.get_status()  # => [False, False]

# RadioButtons select one label of many. value_selected is the label.
radio_ax = fig.add_axes((0.5, 0.1, 0.3, 0.3))
radio = widgets.RadioButtons(
    radio_ax,
    ["red", "green", "blue"],
    active=0,
    layout=(1, 3),
)
radio.set_active(2)
radio.value_selected, radio.index_selected  # => ('blue', 2)
plt.close(fig)

####################################################
## 3. TextBox
####################################################

# TextBox is a text field. on_submit() gets the text when the user presses
# Enter. on_text_change() gets each change. set_val() sets the text.
fig = plt.figure()
box_ax = fig.add_axes((0.2, 0.4, 0.6, 0.1))
text_box = widgets.TextBox(box_ax, "Formula ", initial="x**2", textalignment="center")
submitted: list[str] = []
text_box.on_submit(submitted.append)
text_box.set_val("x**3")
text_box.text, submitted  # => ('x**3', ['x**3'])
plt.close(fig)

####################################################
## 4. Selectors
####################################################

# SpanSelector selects a range along "horizontal" or "vertical". onselect
# gets (min, max). extents gives the range. interactive=True keeps handles.
fig, ax = plt.subplots()
ax.plot(x, np.sin(x))
spans: list[tuple[float, float]] = []
span = widgets.SpanSelector(
    ax,
    lambda low, high: spans.append((low, high)),
    "horizontal",
    interactive=True,
)
span.extents = (1, 2)
span.extents  # => (1, 2)

# RectangleSelector and EllipseSelector select a box. onselect gets the
# press and the release events. extents is (xmin, xmax, ymin, ymax).
rectangle = widgets.RectangleSelector(ax, interactive=True, minspanx=0.1)
rectangle.extents = (1, 3, -0.5, 0.5)
rectangle.extents  # => (np.float64(1.0), np.float64(3.0), np.float64(-0.5),
#                       np.float64(0.5))
rectangle.center  # => (np.float64(2.0), np.float64(0.0))
ellipse = widgets.EllipseSelector(ax, interactive=True)
ellipse.extents = (0, 2, 0, 1)
ellipse.extents  # => (0.0, 2.0, 0.0, 1.0)

# PolygonSelector selects a polygon. verts sets or gets the vertices.
# LassoSelector selects a free-hand shape. Lasso is the one-time version.
polygon = widgets.PolygonSelector(ax, onselect=None)
polygon.verts = [(0, 0), (1, 0), (1, 1)]
polygon.verts  # => [(0, 0), (1, 0), (1, 1)]
lasso = widgets.LassoSelector(ax, onselect=None)
type(lasso).__name__  # => 'LassoSelector'

# set_active(False) turns a selector off. clear() removes its shape.
rectangle.set_active(False)
rectangle.active  # => False
ellipse.clear()
plt.close(fig)

####################################################
## 5. Cursors and helpers
####################################################

# Cursor draws lines that follow the mouse in one Axes. MultiCursor does it
# in many Axes. The canvas argument of MultiCursor is deprecated in 3.11.
fig, (top, bottom) = plt.subplots(2, 1)
cursor = widgets.Cursor(top, horizOn=True, vertOn=True, color="red", linewidth=1)
multi = widgets.MultiCursor((top, bottom), color="gray")  # type: ignore[call-arg]
cursor.visible, len(multi.axes)  # => (True, 2)

# ToolHandles and ToolLineHandles draw the handles of the selectors.
handles = widgets.ToolHandles(top, [0.1, 0.5], [0.2, 0.6])
handles.x, handles.y  # => ([0.1, 0.5], [0.2, 0.6])
line_handles = widgets.ToolLineHandles(top, [0.3, 0.7], "horizontal")
line_handles.positions  # => [0.3, 0.7]

# LockDraw lets one widget lock the canvas. Widget and AxesWidget are the
# base classes. SubplotTool is the window of the subplot parameters.
lock = widgets.LockDraw()
lock(cursor)
lock.locked(), lock.isowner(cursor), lock.available(handles)  # => (True, True, False)
lock.release(cursor)
(
    issubclass(widgets.Slider, widgets.AxesWidget),
    issubclass(widgets.AxesWidget, widgets.Widget),
)  # =>
#     (True, True)
issubclass(widgets.SubplotTool, widgets.Widget)  # => True
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/widgets_api.html
# - Widgets examples: https://matplotlib.org/3.11.2/gallery/widgets/index.html

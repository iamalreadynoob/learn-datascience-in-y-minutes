"""Learn matplotlib.backend_bases in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.backend_bases

matplotlib.backend_bases gives the base classes of each backend: the canvas,
the renderer, the graphics context, the figure manager, the timer, and the
toolbar. It also gives the event classes. Use it to connect functions to
mouse and key events, and to write a new backend.

Install:
    pip install matplotlib==3.11.2
"""

import functools
import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import backend_bases
from matplotlib.backend_bases import (
    CloseEvent,
    DrawEvent,
    Event,
    KeyEvent,
    LocationEvent,
    MouseButton,
    MouseEvent,
    PickEvent,
    ResizeEvent,
)
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.font_manager import FontProperties

####################################################
## 1. The canvas
####################################################

# Each Figure has a canvas, a FigureCanvasBase subclass of the backend.
# With the Agg backend, it is FigureCanvasAgg.
fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
canvas = fig.canvas
type(canvas).__name__, isinstance(canvas, backend_bases.FigureCanvasBase)  # =>
#     ('FigureCanvasAgg', True)
canvas.get_width_height()  # => (400, 300)
canvas.device_pixel_ratio  # => 1

# draw() draws the figure now. draw_idle() draws it at the next idle time
# of the GUI event loop.
canvas.draw()
canvas.draw_idle()

# print_figure() saves the figure. Figure.savefig() calls it.
canvas.print_figure(io.BytesIO(), format="png", dpi=50)

# The file types that the canvas can save.
sorted(canvas.get_supported_filetypes())[:5]  # => ['avif', 'eps', 'gif', 'jpeg', 'jpg']
canvas.get_default_filetype()  # => 'png'
canvas.get_default_filename()  # => 'Figure_1.png'
sorted(canvas.get_supported_filetypes_grouped())[:3]  # => ['AV1 Image File Format',
#                                                          'Encapsulated Postscript',
#                                                          'Graphics Interchange
#                                                          Format']
canvas.filetypes["svg"]  # => 'Scalable Vector Graphics'

# supports_blit is True if the canvas can draw only a part of the figure.
# required_interactive_framework is the GUI toolkit (None for Agg).
canvas.supports_blit, canvas.required_interactive_framework  # => (True, None)
canvas.fixed_dpi, canvas.is_saving()  # => (None, False)

# manager_class makes the window. new_manager() makes a manager for a
# figure. pyplot does this for you.
canvas.manager_class.__name__  # => 'FigureManagerBase'
type(canvas.manager).__name__  # => 'FigureManagerBase'
plt.close(fig)

####################################################
## 2. Connect functions to events
####################################################

# mpl_connect() connects a function to an event name. It returns an id.
fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
clicks: list[tuple[float | None, float | None]] = []


# The function gets the event. Check its type before you use it.
def on_click(event: Event) -> None:
    if isinstance(event, MouseEvent):
        clicks.append((event.xdata, event.ydata))


# Connect the function to the event name. Keep the id to disconnect it.
click_id = fig.canvas.mpl_connect("button_press_event", on_click)
type(click_id).__name__  # => 'int'

# The event names of the canvas.
fig.canvas.events[:6]  # => ['resize_event', 'draw_event', 'key_press_event',
#                           'key_release_event', 'button_press_event',
#                           'button_release_event']

# A backend makes the events. Here, make a MouseEvent and process it. x and
# y are in display pixels.
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
x_pixel, y_pixel = ax.transData.transform((5, 5))
event = MouseEvent("button_press_event", fig.canvas, x_pixel, y_pixel, MouseButton.LEFT)
fig.canvas.callbacks.process("button_press_event", event)
clicks  # => [(np.float64(5.0), np.float64(5.0))]

# mpl_disconnect() removes the connection.
fig.canvas.mpl_disconnect(click_id)
fig.canvas.callbacks.process("button_press_event", event)
len(clicks)  # => 1
plt.close(fig)

####################################################
## 3. Event classes
####################################################

# MouseEvent has the pixel position (x, y), the data position (xdata,
# ydata), the Axes (inaxes), the button, and the pressed keys.
fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
fig.canvas.draw()
x_pixel, y_pixel = ax.transAxes.transform((0.5, 0.5))
move = MouseEvent("motion_notify_event", fig.canvas, x_pixel, y_pixel, key="shift")
move.inaxes is ax, move.key, move.button, move.dblclick  # => (True, 'shift', None,
#     False)
move.xdata, move.ydata  # => (np.float64(0.5), np.float64(0.5000000000000001))

# MouseButton gives the button numbers. "scroll_event" has step and button
# "up" or "down".
MouseButton.LEFT, MouseButton.RIGHT  # => (<MouseButton.LEFT: 1>, <MouseButton.RIGHT:
#                                         3>)
scroll = MouseEvent("scroll_event", fig.canvas, x_pixel, y_pixel, button="up", step=1)
scroll.step  # => 1

# LocationEvent is the base class of MouseEvent and KeyEvent.
issubclass(MouseEvent, LocationEvent), issubclass(KeyEvent, LocationEvent)  # => (True,
#     True)

# KeyEvent has the key. Modifier keys are in the key: "ctrl+a".
key = KeyEvent("key_press_event", fig.canvas, "ctrl+a", x_pixel, y_pixel)
key.key, key.inaxes is ax  # => ('ctrl+a', True)

# PickEvent has the picked artist and the mouse event. DrawEvent has the
# renderer. ResizeEvent has the new width and height. CloseEvent tells that
# the window closes.
(line,) = ax.plot([0, 1])
pick = PickEvent("pick_event", fig.canvas, move, line)
pick.artist is line, pick.mouseevent is move  # => (True, True)
agg_renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
draw = DrawEvent("draw_event", fig.canvas, agg_renderer)
type(draw.renderer).__name__  # => 'RendererAgg'
resize = ResizeEvent("resize_event", fig.canvas)
resize.width, resize.height  # => (400, 300)
CloseEvent("close_event", fig.canvas).name  # => 'close_event'
plt.close(fig)

####################################################
## 4. The default event handlers
####################################################

# key_press_handler() runs the default key bindings (for example "g" turns
# the grid on). button_press_handler() handles the "back" and "forward"
# mouse buttons. scroll_handler() is a placeholder.
fig, ax = plt.subplots()
fig.canvas.draw()
x_pixel, y_pixel = ax.transAxes.transform((0.5, 0.5))
grid_key = KeyEvent("key_press_event", fig.canvas, "g", x_pixel, y_pixel)
backend_bases.key_press_handler(grid_key)
ax.xaxis.get_gridlines()[0].get_visible()  # => True
back = MouseEvent("button_press_event", fig.canvas, x_pixel, y_pixel, MouseButton.BACK)
backend_bases.button_press_handler(back)
backend_bases.scroll_handler(back)
plt.close(fig)

####################################################
## 5. Timers
####################################################

# new_timer() makes a TimerBase subclass of the backend. interval is in
# milliseconds. add_callback() adds a function. A GUI event loop runs the
# timer. Agg has no event loop, so this timer does not run.
fig = plt.figure()
timer = fig.canvas.new_timer(interval=500)
isinstance(timer, backend_bases.TimerBase), timer.interval  # => (True, 500)
timer.single_shot = True
say_tick = functools.partial(print, "tick")
timer.add_callback(say_tick)
timer.start()
timer.stop()
timer.remove_callback(say_tick)

# flush_events() runs the pending GUI events. start_event_loop() waits for
# events for a time. With Agg, it only waits.
fig.canvas.flush_events()
fig.canvas.start_event_loop(0.01)
fig.canvas.stop_event_loop()
plt.close(fig)

####################################################
## 6. Renderer and graphics context
####################################################

# A RendererBase subclass draws paths, images, markers, and text. The
# canvas gives the renderer. Artists call it in their draw() methods.
fig = plt.figure(dpi=100)
renderer = FigureCanvasAgg(fig).get_renderer()  # type: ignore[no-untyped-call]
isinstance(renderer, backend_bases.RendererBase)  # => True
renderer.get_canvas_width_height()  # => (640, 480)
renderer.points_to_pixels(72)  # => 100.0
renderer.flipy()  # => True

# get_text_width_height_descent() measures a text in pixels.
width, height, descent = renderer.get_text_width_height_descent(
    "Hello",
    FontProperties(size=10),
    ismath=False,
)
width > 0, height > 0  # => (True, True)

# A GraphicsContextBase holds the line style and the colors for one draw
# call. new_gc() makes one.
gc = renderer.new_gc()
isinstance(gc, backend_bases.GraphicsContextBase)  # => True
gc.set_linewidth(2)
gc.set_foreground("red")
gc.set_dashes(0, [4, 2])
gc.set_capstyle("round")
gc.set_joinstyle("miter")
gc.set_alpha(0.5)
gc.get_linewidth(), gc.get_rgb(), gc.get_capstyle()  # => (2.0, (1.0, 0.0, 0.0, 0.5),
#                                                         'round')
gc.get_dashes(), gc.get_joinstyle(), gc.get_alpha()  # => ((0, [4, 2]), 'miter', 0.5)
gc.restore()
plt.close(fig)

####################################################
## 7. Managers, toolbars, and new backends
####################################################

# FigureManagerBase holds the canvas and the window of a pyplot figure.
fig = plt.figure()
manager = fig.canvas.manager
isinstance(manager, backend_bases.FigureManagerBase)  # => True
if manager is not None:
    manager.get_window_title()  # => 'Figure 1'
    manager.set_window_title("My plot")
    manager.get_window_title()  # => 'My plot'
    manager.num  # => 1
plt.close(fig)

# NavigationToolbar2 is the base class of the classic toolbar with home,
# back, forward, pan, zoom, and save. ToolContainerBase is the base class of
# the toolbars of the tool manager. ShowBase gives the show() function.
backend_bases.NavigationToolbar2.toolitems[0][0]  # => 'Home'
issubclass(backend_bases.ToolContainerBase, object)  # => True
backend_bases.ShowBase.__name__  # => 'ShowBase'

# NonGuiException means that the backend cannot show a window.
issubclass(backend_bases.NonGuiException, Exception)  # => True

# get_registered_canvas_class() returns the canvas for a file format.
# register_backend() sets the backend module for a file format.
backend_bases.get_registered_canvas_class("pdf").__name__  # => 'FigureCanvasPdf'
backend_bases.register_backend("pdf", "matplotlib.backends.backend_pdf")

# A new backend subclasses FigureCanvasBase, RendererBase, and
# FigureManagerBase. See matplotlib.backends.backend_template.
plt.close("all")

####################################################
## 8. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/backend_bases_api.html
# - Event handling and picking: https://matplotlib.org/3.11.2/users/explain/figure/event_handling.html
# - Backends: https://matplotlib.org/3.11.2/users/explain/figure/backends.html

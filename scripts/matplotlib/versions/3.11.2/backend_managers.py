"""Learn matplotlib.backend_managers in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.backend_managers

matplotlib.backend_managers gives ToolManager. A ToolManager holds the tools
of a figure window (home, zoom, pan, save, grid, and more), their keyboard
shortcuts, and the events of the tools. Use it to add, remove, and trigger
tools when rcParams["toolbar"] is "toolmanager".

Install:
    pip install matplotlib==3.11.2
"""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import backend_tools
from matplotlib.backend_bases import KeyEvent
from matplotlib.backend_managers import (
    ToolEvent,
    ToolManager,
    ToolManagerMessageEvent,
    ToolTriggerEvent,
)

####################################################
## 1. Get the ToolManager of a figure
####################################################

# Set rcParams["toolbar"] to "toolmanager" before you make the figure. The
# tool manager is experimental, so it shows a UserWarning. Here, the warning
# is hidden.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    with matplotlib.rc_context({"toolbar": "toolmanager"}):
        fig, ax = plt.subplots()
manager = fig.canvas.manager
tools = manager.toolmanager if manager else None
type(tools).__name__  # => 'ToolManager'

# You can also make a ToolManager for a figure and add the default tools.
standalone = ToolManager(fig)
backend_tools.add_tools_to_manager(standalone)
len(standalone.tools)  # => 20

# tools maps the tool names to the tool objects. figure and canvas are the
# figure and the canvas of the manager.
sorted(standalone.tools)[:6]  # => ['back', 'copy', 'cursor', 'forward', 'fullscreen',
#                                  'grid']
standalone.figure is fig, standalone.canvas is fig.canvas  # => (True, True)

####################################################
## 2. Get and trigger tools
####################################################

# get_tool() returns a tool by name. trigger_tool() runs it. The "grid" tool
# needs a key event: it turns on the grid of the Axes under the mouse.
grid_tool = standalone.get_tool("grid")
type(grid_tool).__name__  # => 'ToolGrid'
fig.canvas.draw()
x_pixel, y_pixel = ax.transAxes.transform((0.5, 0.5))
key_g = KeyEvent("key_press_event", fig.canvas, "g", x_pixel, y_pixel)
standalone.trigger_tool("grid", canvasevent=key_g)  # type: ignore[arg-type]
ax.xaxis.get_gridlines()[0].get_visible()  # => True

# active_toggle tells which toggle tool (such as zoom or pan) is on, for
# each radio group.
standalone.trigger_tool("zoom")
standalone.active_toggle  # => {'default': 'zoom', None: set()}
standalone.trigger_tool("zoom")
standalone.active_toggle["default"]  # => None

####################################################
## 3. Keyboard shortcuts
####################################################

# get_tool_keymap() returns the keys of a tool. update_keymap() sets them.
standalone.get_tool_keymap("home")  # => ['h', 'r', 'home']
standalone.update_keymap("home", ["H"])
standalone.get_tool_keymap("home")  # => ['H']

# keypresslock and messagelock lock the key presses and the messages, for
# example while a tool runs.
standalone.keypresslock.locked(), standalone.messagelock.locked()  # => (False, False)

####################################################
## 4. Add and remove tools
####################################################


# add_tool() adds a tool class with a name. Give more arguments for the
# tool after the class.
class SayHello(backend_tools.ToolBase):
    description = "Print a message"

    def trigger(self, sender: object, _event: object, _data: object = None) -> None:
        self.toolmanager.message_event(f"Hello from {sender}", sender=self)


# Add the tool with a name. update_keymap() gives it a key.
hello = standalone.add_tool("hello", SayHello)
standalone.update_keymap("hello", ["ctrl+h"])
hello.name, hello.description, standalone.get_tool_keymap("hello")  # => ('hello',
#     'Print a message', ['ctrl+h'])

# remove_tool() removes the tool and its keys.
standalone.remove_tool("hello")
"hello" in standalone.tools  # => False

####################################################
## 5. Tool events
####################################################

# toolmanager_connect() connects a function to an event: "tool_added_event",
# "tool_removed_event", "tool_message_event", or "tool_trigger_<name>".
events: list[str] = []


# The function gets a ToolEvent with the name and the tool.
def on_trigger(event: ToolEvent) -> None:
    events.append(f"{event.name} {event.tool.name}")


# Connect the function, then trigger the tool.
trigger_id = standalone.toolmanager_connect("tool_trigger_grid", on_trigger)
standalone.trigger_tool("grid", canvasevent=key_g)  # type: ignore[arg-type]
events  # => ['tool_trigger_grid grid']

# ToolTriggerEvent has the tool, the sender, the canvas event, and the data.
# ToolEvent is its base class.
issubclass(ToolTriggerEvent, ToolEvent)  # => True

# message_event() sends a ToolManagerMessageEvent. A toolbar shows the
# message in the status bar.
messages: list[str] = []


# Check the event type before you read the message.
def on_message(event: ToolEvent) -> None:
    if isinstance(event, ToolManagerMessageEvent):
        messages.append(event.message)


# Connect the function, then send a message.
message_id = standalone.toolmanager_connect("tool_message_event", on_message)
standalone.message_event("Saved", sender=None)
messages  # => ['Saved']

# toolmanager_disconnect() removes the connection.
standalone.toolmanager_disconnect(trigger_id)
standalone.toolmanager_disconnect(message_id)

# set_figure() moves the manager to another figure.
other_fig = plt.figure()
standalone.set_figure(other_fig)
standalone.figure is other_fig  # => True
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/backend_managers_api.html
# - Tool manager example: https://matplotlib.org/3.11.2/gallery/user_interfaces/toolmanager_sgskip.html

"""Learn matplotlib.backend_tools in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.backend_tools

matplotlib.backend_tools gives the tools of the ToolManager: home, back,
forward, pan, zoom, save, grid, scale, and more. Each tool is a ToolBase or a
ToolToggleBase subclass. Use these classes to add your own tools to the
toolbar of a figure window.

Install:
    pip install matplotlib==3.11.2
"""

import warnings
from typing import cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import backend_tools
from matplotlib.backend_bases import KeyEvent
from matplotlib.backend_managers import ToolManager

# The tool manager is experimental, so it shows a UserWarning. Here, the
# warning is hidden.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    fig, ax = plt.subplots()
    tools = ToolManager(fig)

####################################################
## 1. The default tools
####################################################

# default_tools maps the tool names to the tool classes.
# add_tools_to_manager() adds them to a ToolManager.
list(backend_tools.default_tools)[:6]  # => ['home', 'back', 'forward', 'zoom', 'pan',
#                                           'subplots']
backend_tools.default_tools["grid"].__name__  # => 'ToolGrid'
backend_tools.add_tools_to_manager(tools)
len(tools.tools)  # => 20

# default_toolbar_tools lists the groups of the toolbar buttons.
# add_tools_to_container() adds them to a toolbar (a ToolContainerBase).
backend_tools.default_toolbar_tools  # => [['navigation', ['home', 'back', 'forward']],
#                                         ['zoompan', ['pan', 'zoom', 'subplots']],
#                                         ['io', ['save', 'help']]]

# Each tool has a name, a description, and default keys.
home = tools.tools["home"]
home.name, home.description, home.default_keymap  # => ('home', 'Reset original view',
#                                                      ['h', 'r', 'home'])
type(home).__mro__[1].__name__  # => 'ViewsPositionsBase'

####################################################
## 2. Navigation tools
####################################################

# ToolHome, ToolBack, and ToolForward move in the list of views. They are
# ViewsPositionsBase subclasses. ToolViewsPositions ("viewpos") stores the
# views of each Axes. add_figure() starts the list for a figure.
# push_current() adds the current view.
views = cast("backend_tools.ToolViewsPositions", tools.tools["viewpos"])
type(views).__name__  # => 'ToolViewsPositions'
views.add_figure(fig)
ax.set_xlim(0, 1)
views.push_current()
ax.set_xlim(0, 10)
views.push_current()
tools.trigger_tool("back")
ax.get_xlim()  # => (np.float64(0.0), np.float64(1.0))
tools.trigger_tool("forward")
ax.get_xlim()  # => (np.float64(0.0), np.float64(10.0))
tools.trigger_tool("home")
ax.get_xlim()  # => (np.float64(0.0), np.float64(1.0))

# ToolZoom and ToolPan are ZoomPanBase toggle tools. They share the radio
# group "default", so only one of them is on.
zoom = cast("backend_tools.ToolZoom", tools.tools["zoom"])
pan = cast("backend_tools.ToolPan", tools.tools["pan"])
isinstance(zoom, backend_tools.ToolToggleBase), zoom.radio_group  # => (True, 'default')
tools.trigger_tool("pan")
pan.toggled, zoom.toggled  # => (True, False)
tools.trigger_tool("pan")

####################################################
## 3. Grid and scale tools
####################################################

# ToolGrid ("g") toggles the major grid. ToolMinorGrid ("G") toggles the
# major and minor grids. They need a key event on the Axes.
fig.canvas.draw()
x_pixel, y_pixel = ax.transAxes.transform((0.5, 0.5))
key_g = KeyEvent("key_press_event", fig.canvas, "g", x_pixel, y_pixel)
tools.trigger_tool("grid", canvasevent=key_g)  # type: ignore[arg-type]
ax.xaxis.get_gridlines()[0].get_visible()  # => True
tools.tools["grid_minor"].default_keymap  # => ['G']

# ToolXScale ("k") and ToolYScale ("l") toggle a log scale. They are
# AxisScaleBase subclasses. Set the Axes with set_figure() first.
ax.set_ylim(1, 100)
y_scale = cast("backend_tools.ToolYScale", tools.tools["yscale"])
issubclass(backend_tools.ToolYScale, backend_tools.AxisScaleBase)  # => True
y_scale.enable(key_g)  # type: ignore[arg-type]
ax.get_yscale()  # => 'log'
y_scale.disable(key_g)  # type: ignore[arg-type]
ax.get_yscale()  # => 'linear'
issubclass(backend_tools.ToolXScale, backend_tools.AxisScaleBase)  # => True

####################################################
## 4. Other tools
####################################################

# The other tools: ToolQuit ("q"), ToolQuitAll, ToolFullScreen ("f"),
# ToolCursorPosition (the status bar), ToolSetCursor (the mouse cursor),
# RubberbandBase (the zoom box), ConfigureSubplotsBase, SaveFigureBase,
# ToolHelpBase, and ToolCopyToClipboardBase.
tools.tools["quit"].default_keymap  # => ['ctrl+w', 'cmd+w', 'q']
tools.tools["fullscreen"].description  # => 'Toggle fullscreen mode'
type(tools.tools["position"]).__name__  # => 'ToolCursorPosition'
type(tools.tools["cursor"]).__name__  # => 'ToolSetCursor'
type(tools.tools["rubberband"]).__name__  # => 'RubberbandBase'
issubclass(backend_tools.ToolQuitAll, backend_tools.ToolBase)  # => True

# The GUI backends subclass the *Base tools. Agg uses the base classes.
issubclass(type(tools.tools["save"]), backend_tools.SaveFigureBase)  # => True
issubclass(type(tools.tools["subplots"]), backend_tools.ConfigureSubplotsBase)  # =>
#     True
issubclass(type(tools.tools["copy"]), backend_tools.ToolCopyToClipboardBase)  # =>
#     True

# ToolHelpBase.format_shortcut() formats a key for the help text.
backend_tools.ToolHelpBase.format_shortcut("ctrl+s")  # => 'Ctrl+S'

# Cursors gives the cursor types. cursors is the same enum.
backend_tools.Cursors.HAND, backend_tools.cursors is backend_tools.Cursors  # =>
#     (<Cursors.HAND: 2>, True)

####################################################
## 5. Your own tools
####################################################


# A ToolToggleBase subclass has enable() and disable(). toggled tells if it
# is on. radio_group puts it in a group with other toggle tools.
class Highlight(backend_tools.ToolToggleBase):
    description = "Highlight the Axes"
    default_toggled = False

    def enable(self, _event: object = None) -> None:
        ax.set_facecolor("lightyellow")

    def disable(self, _event: object = None) -> None:
        ax.set_facecolor("white")


# Add the toggle tool. Each trigger turns it on or off.
highlight = tools.add_tool("highlight", Highlight)
tools.trigger_tool("highlight")
highlight.toggled, ax.get_facecolor()[:3]  # => (True, (1.0, 1.0,
#     0.8784313725490196))
tools.trigger_tool("highlight")
highlight.toggled  # => False
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/backend_tools_api.html
# - Tool manager example: https://matplotlib.org/3.11.2/gallery/user_interfaces/toolmanager_sgskip.html
# - Interactive navigation: https://matplotlib.org/3.11.2/users/explain/figure/interactive.html

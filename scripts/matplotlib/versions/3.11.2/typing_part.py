"""Learn matplotlib.typing in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.typing

matplotlib.typing gives the type aliases of the matplotlib API, such as
ColorType, LineStyleType, and MarkerType. Use them in the type hints of
your own functions that pass values to matplotlib, so that mypy checks
them.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import typing as mpl_typing
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.typing import (
    CapStyleType,
    ColorType,
    DrawStyleType,
    FillStyleType,
    JoinStyleType,
    LegendLocType,
    LineStyleType,
    MarkerType,
    MarkEveryType,
    RGBAColorType,
    RGBColorType,
)

####################################################
## 1. Use the aliases in your functions
####################################################


# Annotate the parameters that you pass to matplotlib.
def styled_line(
    ax: Axes,
    color: ColorType = "C0",
    linestyle: LineStyleType = "-",
    marker: MarkerType = "o",
    drawstyle: DrawStyleType = "default",
    fillstyle: FillStyleType = "full",
    markevery: MarkEveryType = None,
) -> Line2D:
    (line,) = ax.plot(
        [0, 1, 2],
        [0, 1, 0],
        color=color,
        linestyle=linestyle,
        marker=marker,
        drawstyle=drawstyle,
        fillstyle=fillstyle,
        markevery=markevery,
    )
    return line


# mypy checks the arguments of the function.
fig, ax = plt.subplots()
styled_line(ax, color=(1.0, 0.0, 0.0), linestyle="--", marker="s").get_color()  # =>
#     (1.0, 0.0, 0.0)
plt.close(fig)

####################################################
## 2. The aliases
####################################################

# ColorType is any color: a name, a hex string, an RGB or RGBA tuple, or a
# (color, alpha) tuple. RGBColorType and RGBAColorType are the tuples.
red: RGBColorType = (1.0, 0.0, 0.0)
half_red: RGBAColorType = (1.0, 0.0, 0.0, 0.5)
named: ColorType = "tab:blue"
red, half_red, named  # => ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.5), 'tab:blue')

# LineStyleType is a style string or (offset, dashes). CapStyleType and
# JoinStyleType are the cap and the join styles.
dashes: LineStyleType = (0, (4, 2))
cap: CapStyleType = "round"
join: JoinStyleType = "miter"
dashes, cap, join  # => ((0, (4, 2)), 'round', 'miter')

# LegendLocType is a legend location: a string, a number, or a pair.
location: LegendLocType = "upper right"
location  # => 'upper right'

# Other aliases: ColourType (British spelling), MarkEveryType, the event
# names (EventType, MouseEventType, KeyEventType, ...), RcKeyType,
# RcGroupKeyType, RcStyleType, CoordsType, HashableList, and LogLevel.
mpl_typing.ColourType is mpl_typing.ColorType  # => True
"button_press_event" in str(mpl_typing.MouseEventType)  # => True
"DEBUG" in str(mpl_typing.LogLevel)  # => True

####################################################
## 3. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/typing_api.html

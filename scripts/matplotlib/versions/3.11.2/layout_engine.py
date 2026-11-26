"""Learn matplotlib.layout_engine in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.layout_engine

A layout engine moves the Axes of a figure, so that the titles, labels, and
colorbars do not overlap. ConstrainedLayoutEngine ("constrained") is the
best choice for most figures. TightLayoutEngine ("tight") is the older
method. Select one with layout= or Figure.set_layout_engine().

Install:
    pip install matplotlib==3.11.2
"""

from typing import cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import layout_engine

####################################################
## 1. ConstrainedLayoutEngine
####################################################

# layout="constrained" makes a ConstrainedLayoutEngine. It runs at each draw.
fig, axs = plt.subplots(2, 2, layout="constrained")
engine = cast("layout_engine.ConstrainedLayoutEngine", fig.get_layout_engine())
type(engine).__name__  # => 'ConstrainedLayoutEngine'

# get() returns the settings: the pads in inches and the spaces as fractions.
# set() changes them.
engine.get()  # => {'h_pad': 0.04167, 'w_pad': 0.04167, 'hspace': 0.02, 'wspace': 0.02,
#                  'rect': (0, 0, 1, 1)}
engine.set(w_pad=0.1, h_pad=0.1, wspace=0.05, hspace=0.05)
engine.get()["w_pad"]  # => 0.1

# adjust_compatible is False: subplots_adjust() does not work with it.
# colorbar_gridspec is False: colorbars use their own layout.
engine.adjust_compatible, engine.colorbar_gridspec  # => (False, False)

# execute() runs the layout now. A draw calls it.
engine.execute(fig)
plt.close(fig)

# layout="compressed" is a constrained layout that removes the space
# between Axes with a fixed aspect ratio (for example images).
fig, axs = plt.subplots(2, 2, layout="compressed")
type(fig.get_layout_engine()).__name__  # => 'ConstrainedLayoutEngine'
plt.close(fig)

####################################################
## 2. TightLayoutEngine
####################################################

# layout="tight" makes a TightLayoutEngine. pad, h_pad, w_pad, and rect
# change it.
fig, axs = plt.subplots(2, 2, layout="tight")
tight = cast("layout_engine.TightLayoutEngine", fig.get_layout_engine())
type(tight).__name__, tight.get()  # => ('TightLayoutEngine', {'pad': 1.08, 'h_pad':
#                                       None, 'w_pad': None, 'rect': (0, 0, 1, 1)})
tight.set(pad=0.5, rect=(0, 0, 1, 0.95))
tight.get()["rect"]  # => (0, 0, 1, 0.95)
tight.adjust_compatible, tight.colorbar_gridspec  # => (True, True)
plt.close(fig)

####################################################
## 3. Set and remove the engine
####################################################

# set_layout_engine() takes a name or an engine object. "none" removes the
# engine and leaves a PlaceHolderLayoutEngine if a colorbar needs it.
fig, ax = plt.subplots()
fig.set_layout_engine(layout_engine.ConstrainedLayoutEngine(w_pad=0.05))
type(fig.get_layout_engine()).__name__  # => 'ConstrainedLayoutEngine'
fig.set_layout_engine("none")
type(fig.get_layout_engine()).__name__  # => 'PlaceHolderLayoutEngine'

# PlaceHolderLayoutEngine does nothing. It keeps adjust_compatible and
# colorbar_gridspec of the old engine.
placeholder = layout_engine.PlaceHolderLayoutEngine(
    adjust_compatible=True,
    colorbar_gridspec=True,
)
placeholder.execute(fig)
placeholder.adjust_compatible, placeholder.colorbar_gridspec  # => (True, True)
plt.close(fig)


# LayoutEngine is the base class. Subclass it and implement execute() to
# write your own layout.
class CenterLayout(layout_engine.LayoutEngine):
    _adjust_compatible = True
    _colorbar_gridspec = False

    def execute(self, fig: matplotlib.figure.Figure) -> None:
        for each_ax in fig.axes:
            each_ax.set_position((0.25, 0.25, 0.5, 0.5))


# Give an instance of the engine to set_layout_engine().
fig, ax = plt.subplots()
fig.set_layout_engine(CenterLayout())
fig.canvas.draw()
np.round(ax.get_position().bounds, 2)  # => array([0.25, 0.25, 0.5 , 0.5 ])
plt.close("all")

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/layout_engine_api.html
# - Constrained layout guide: https://matplotlib.org/3.11.2/users/explain/axes/constrainedlayout_guide.html
# - Tight layout guide: https://matplotlib.org/3.11.2/users/explain/axes/tight_layout_guide.html

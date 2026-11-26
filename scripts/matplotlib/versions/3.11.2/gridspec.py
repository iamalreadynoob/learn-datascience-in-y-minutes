"""Learn matplotlib.gridspec in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.gridspec

matplotlib.gridspec places subplots in a grid of rows and columns. A
GridSpec sets the number of rows and columns, their size ratios, and the
space between them. A SubplotSpec selects one or more cells. Use it for
subplots that span many cells or that have different sizes.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec

####################################################
## 1. GridSpec
####################################################

# GridSpec(nrows, ncols) makes a grid. Index it like an array to get a
# SubplotSpec. Slices span many cells.
fig = plt.figure()
grid = gridspec.GridSpec(3, 3, figure=fig)
top = fig.add_subplot(grid[0, :])
left = fig.add_subplot(grid[1:, 0])
main = fig.add_subplot(grid[1:, 1:])
grid.get_geometry(), grid.nrows, grid.ncols  # => ((3, 3), 3, 3)

# fig.add_gridspec() makes a GridSpec for the figure. width_ratios and
# height_ratios set the sizes. wspace and hspace set the space.
grid2 = fig.add_gridspec(2, 2, width_ratios=[3, 1], height_ratios=[1, 2], wspace=0.1)
grid2.get_width_ratios(), grid2.get_height_ratios()  # => ([3, 1], [1, 2])

# left, right, bottom, and top set the area of the grid in the figure.
# update() changes them. get_subplot_params() returns them.
grid.update(left=0.1, right=0.9, top=0.9, bottom=0.1, hspace=0.3)
params = grid.get_subplot_params(fig)
params.left, params.hspace  # => (0.1, 0.3)

# get_grid_positions() returns the edges of the cells in figure coordinates.
bottoms, tops, lefts, rights = grid.get_grid_positions(fig)
[round(float(value), 3) for value in lefts]  # => [0.1, 0.382, 0.665]

# subplots() makes all the Axes of a GridSpec. sharex and sharey work too.
fig2 = plt.figure()
axs = fig2.add_gridspec(2, 2).subplots(sharex=True)
np.asarray(axs).shape  # => (2, 2)
plt.close("all")

####################################################
## 2. SubplotSpec
####################################################

# A SubplotSpec is a cell range of a GridSpec. rowspan and colspan are the
# ranges. get_geometry() returns (rows, columns, start, stop).
fig = plt.figure()
grid = fig.add_gridspec(3, 4)
spec = grid[1:3, 0:2]
type(spec).__name__, spec.rowspan, spec.colspan  # => ('SubplotSpec', range(1, 3),
#                                                     range(0, 2))
spec.get_geometry(), spec.num1, spec.num2  # => ((3, 4, np.int64(4), np.int64(9)),
#                                               np.int64(4), np.int64(9))

# is_first_row(), is_last_row(), is_first_col(), and is_last_col() tell
# where the cell is.
spec.is_first_row(), spec.is_last_row(), spec.is_first_col(), spec.is_last_col()  # =>
#     (False, True, True, False)

# get_position() returns the box of the cells in figure coordinates.
# get_gridspec() returns the GridSpec.
spec.get_position(fig).width > 0, spec.get_gridspec() is grid  # => (np.True_, True)

# subgridspec() makes a GridSpec inside the cells. get_topmost_subplotspec()
# returns the spec in the top GridSpec.
inner = spec.subgridspec(2, 2, wspace=0)
type(inner).__name__  # => 'GridSpecFromSubplotSpec'
inner[0, 0].get_topmost_subplotspec() == spec  # => True

# add_subplot() also accepts a SubplotSpec of an inner grid.
fig.add_subplot(inner[1, 1]).get_subplotspec() is not None  # => True
plt.close(fig)

####################################################
## 3. GridSpecFromSubplotSpec and GridSpecBase
####################################################

# GridSpecFromSubplotSpec makes a grid inside a SubplotSpec. subgridspec()
# returns one.
fig = plt.figure()
outer = fig.add_gridspec(1, 2)
nested = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[0], hspace=0.5)
rows = [fig.add_subplot(nested[index]) for index in range(3)]
len(rows), nested[0].rowspan  # => (3, range(0, 1))
nested.get_subplot_params(fig).hspace  # => 0.5

# GridSpecBase is the base class of GridSpec and GridSpecFromSubplotSpec.
issubclass(gridspec.GridSpecFromSubplotSpec, gridspec.GridSpecBase)  # => True
new_rows = nested.new_subplotspec((0, 0), rowspan=2)
new_rows.rowspan  # => range(0, 2)
plt.close(fig)

####################################################
## 4. SubplotParams
####################################################

# SubplotParams holds left, right, bottom, top, wspace, and hspace. A
# figure has one in subplotpars.
params = gridspec.SubplotParams(left=0.2, wspace=0.5)
params.left, params.wspace, params.right  # => (0.2, 0.5, 0.9)
params.update(right=0.8)
params.right  # => 0.8

# to_dict() returns the values. reset() restores the rcParams values. Both
# are new in 3.11.
sorted(params.to_dict())  # => ['bottom', 'hspace', 'left', 'right', 'top', 'wspace']
params.reset()
params.left  # => 0.125

####################################################
## 5. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/gridspec_api.html
# - Arranging multiple Axes: https://matplotlib.org/3.11.2/users/explain/axes/arranging_axes.html
# - GridSpec examples: https://matplotlib.org/3.11.2/gallery/subplots_axes_and_figures/gridspec_multicolumn.html

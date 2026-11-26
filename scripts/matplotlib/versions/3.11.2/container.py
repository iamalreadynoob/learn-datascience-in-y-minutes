"""Learn matplotlib.container in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.container

A Container groups the artists of one plot call, for example the bars of
bar() or the lines of errorbar(). The legend uses the container as one
entry. Use the containers to get, change, or remove the artists of a plot.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import container

####################################################
## 1. BarContainer
####################################################

# bar() and barh() return a BarContainer. It is a tuple of Rectangle
# patches. patches and errorbar are attributes.
fig, ax = plt.subplots()
bars = ax.bar(["a", "b"], [3, 5], yerr=[0.5, 1], label="sales")
isinstance(bars, container.BarContainer), isinstance(bars, tuple)  # => (True, True)
len(bars), type(bars[0]).__name__  # => (2, 'Rectangle')
bars.get_label(), type(bars.errorbar).__name__  # => ('sales', 'ErrorbarContainer')

# datavalues are the bar heights. orientation is "vertical" or
# "horizontal".
bars.datavalues, bars.orientation  # => (array([3, 5]), 'vertical')

# bottoms, tops, and position_centers are new in 3.11.
bars.bottoms, bars.tops  # => ([np.int64(0), np.int64(0)], [np.int64(3), np.int64(5)])
bars.position_centers  # => [np.float64(0.0), np.float64(1.0)]
bars in ax.containers  # => True
plt.close(fig)

####################################################
## 2. ErrorbarContainer and StemContainer
####################################################

# errorbar() returns an ErrorbarContainer: (data_line, caplines,
# barlinecols). has_xerr and has_yerr tell which errors it has.
fig, ax = plt.subplots()
errors = ax.errorbar([1, 2], [3, 4], yerr=0.5, capsize=2)
data_line, caplines, barlinecols = errors
type(data_line).__name__, len(caplines), len(barlinecols)  # => ('Line2D', 2, 1)
errors.has_xerr, errors.has_yerr  # => (False, True)

# stem() returns a StemContainer: (markerline, stemlines, baseline).
stems = ax.stem([1, 2], [3, 4])
type(stems.markerline).__name__, type(stems.stemlines).__name__  # => ('Line2D',
#     'LineCollection')
type(stems.baseline).__name__  # => 'Line2D'
plt.close(fig)

####################################################
## 3. PieContainer
####################################################

# pie() returns a PieContainer. wedges are the Wedge patches. texts are the
# label groups. values and fracs are the data. New in 3.11.
fig, ax = plt.subplots()
pie = ax.pie([1, 3], labels=["a", "b"])
isinstance(pie, container.PieContainer)  # => True
len(pie.wedges), pie.fracs  # => (2, array([0.25, 0.75]))
[text.get_text() for text in pie.texts[0]]  # => ['a', 'b']
plt.close(fig)

####################################################
## 4. The Container base class
####################################################

# Container is a tuple of artists with a label. set_label() changes the
# label. get_children() returns the artists.
fig, ax = plt.subplots()
bars = ax.bar([1, 2], [3, 4])
bars.set_label("units")
bars.get_label(), len(bars.get_children())  # => ('units', 2)

# add_callback() calls a function when a property changes. pchanged()
# calls the functions. remove_callback() removes one.
calls: list[str] = []
callback_id = bars.add_callback(lambda changed: calls.append(str(changed.get_label())))
bars.pchanged()
calls  # => ['units']
bars.remove_callback(callback_id)

# remove() removes all the artists of the container from the Axes.
bars.remove()
len(ax.patches), len(ax.containers)  # => (0, 0)
plt.close(fig)

####################################################
## 5. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/container_api.html
# - Bar label example: https://matplotlib.org/3.11.2/gallery/lines_bars_and_markers/bar_label_demo.html

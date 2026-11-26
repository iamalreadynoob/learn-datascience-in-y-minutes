"""Learn matplotlib.cbook in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.cbook

matplotlib.cbook is a collection of helper functions and classes. It gives
the CallbackRegistry for events, the Grouper for shared axes, the statistics
for box plots and violin plots, and functions for sequences, masks, files,
and step lines. Use it when you write your own plotting functions.

Install:
    pip install matplotlib==3.11.2
"""

import io
import tempfile
from pathlib import Path

import numpy as np
from matplotlib import cbook
from matplotlib.lines import Line2D

####################################################
## 1. CallbackRegistry
####################################################

# CallbackRegistry connects functions to signals. process() calls the
# functions of a signal with the arguments. Canvas events use it.
registry = cbook.CallbackRegistry()
received: list[int] = []
callback_id = registry.connect("changed", received.append)
registry.process("changed", 42)
received  # => [42]

# blocked() stops the calls inside a with block. disconnect() takes an id
# or a function (new in 3.11).
with registry.blocked(signal="changed"):
    registry.process("changed", 1)
registry.disconnect(callback_id)
registry.process("changed", 2)
received  # => [42]

####################################################
## 2. Grouper and GrouperView
####################################################

# Grouper joins objects into groups. Shared axes use it.
groups: "cbook.Grouper[Line2D]" = cbook.Grouper()
first, second, third = Line2D([], []), Line2D([], []), Line2D([], [])
groups.join(first, second)
groups.joined(first, second), groups.joined(first, third)  # => (True, False)
len(groups.get_siblings(first))  # => 2
groups.remove(second)
groups.joined(first, second)  # => False

# GrouperView is a read-only view. Axes.get_shared_x_axes() returns one.
view = cbook.GrouperView(groups)
view.joined(first, first), len(view.get_siblings(third))  # => (True, 1)

####################################################
## 3. Statistics for box plots and violin plots
####################################################

# boxplot_stats() returns a dict for each dataset. Axes.bxp() draws them.
data = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
stats = cbook.boxplot_stats(data, whis=1.5, labels=["a"])
stats[0]["med"], stats[0]["q1"], stats[0]["q3"]  # => (np.float64(3.0), np.float64(2.0),
#                                                     np.float64(4.0))
stats[0]["fliers"]  # => array([100.])

# violin_stats() returns the density of each dataset. Axes.violin() draws
# them. method is ("GaussianKDE", bw_method) or a function.
violin = cbook.violin_stats(data, method=("GaussianKDE", "scott"), points=5)
violin[0]["coords"]  # => array([ 1. , 25.75, 50.5 , 75.25, 100. ])

####################################################
## 4. Sequences and masks
####################################################

# flatten() makes a flat generator from nested sequences.
list(cbook.flatten([1, [2, [3, "ab"]]]))  # => [1, 2, 3, 'ab']

# is_scalar_or_string() tests one value. safe_first_element() returns the
# first element of a sequence. Generators raise RuntimeError.
cbook.is_scalar_or_string("ab"), cbook.is_scalar_or_string([1])  # => (True, False)
cbook.safe_first_element((5, 6))  # => 5

# sanitize_sequence() converts dict views to lists.
keys_list = cbook.sanitize_sequence({"a": 1}.keys())  # type: ignore[no-untyped-call]
keys_list  # => ['a']

# index_of() returns the x values (0, 1, 2, ...) and the y values.
cbook.index_of([5, 6, 7])  # => (array([0., 1., 2.]), array([5, 6, 7]))

# contiguous_regions() returns (start, stop) pairs of the True runs.
cbook.contiguous_regions([False, True, True, False, True])  # => [(1, 3), (4, 5)]

# delete_masked_points() removes the points that are masked or not finite
# in any of the arrays.
kept = cbook.delete_masked_points(np.array([1.0, np.nan, 3.0]), np.array([4, 5, 6]))  # type: ignore[no-untyped-call]
kept  # => [array([1., 3.]), array([4, 6])]

# safe_masked_invalid() masks the NaN and inf values.
cbook.safe_masked_invalid(np.array([1.0, np.inf]))  # =>
# masked_array(data=[1.0, --],
#              mask=[False,  True],
#        fill_value=1e+20)

# simple_linear_interpolation() adds steps - 1 points between the points.
cbook.simple_linear_interpolation(np.array([0.0, 1.0]), 4)  # => array([0. , 0.25, 0.5 ,
#     0.75, 1. ])

# silent_list is a list with a short repr.
cbook.silent_list("Line2D", [first, second])  # => <a list of 2 Line2D objects>

####################################################
## 5. Step lines
####################################################

# pts_to_prestep(), pts_to_poststep(), and pts_to_midstep() make the points
# of a step line. step() and stairs() use them.
cbook.pts_to_prestep(np.array([1, 2, 3]), np.array([4, 5, 6]))  # =>
#     array([[1., 1., 2., 2., 3.],
#            [4., 5., 5., 6., 6.]])
cbook.pts_to_poststep(np.array([1, 2, 3]), np.array([4, 5, 6]))  # =>
#     array([[1., 2., 2., 3., 3.],
#            [4., 4., 5., 5., 6.]])
cbook.pts_to_midstep(np.array([1, 2, 3]), np.array([4, 5, 6]))  # =>
#     array([[1. , 1.5, 1.5, 2.5, 2.5, 3. ],
#            [4. , 4. , 5. , 5. , 6. , 6. ]])

####################################################
## 6. Strings, keyword arguments, and line styles
####################################################

# is_math_text() tests for an even number of unescaped "$". strip_math()
# removes the "$" and some TeX commands.
cbook.is_math_text(r"$\alpha$"), cbook.is_math_text("5 $")  # => (True, False)
cbook.strip_math(r"$\alpha$")  # => 'alpha'

# normalize_kwargs() replaces the aliases of an artist with the full names.
# Give the artist class as the second argument.
cbook.normalize_kwargs({"lw": 2, "c": "red"}, Line2D)  # => {'linewidth': 2, 'color':
#                                                           'red'}

# ls_mapper maps the short line styles to the names. ls_mapper_r does the
# opposite.
cbook.ls_mapper["--"], cbook.ls_mapper_r["dotted"]  # => ('dashed', ':')

####################################################
## 7. Files and sample data
####################################################

# to_filehandle() opens a path or returns a file object. open_file_cm()
# does the same as a context manager.
with tempfile.TemporaryDirectory() as tmp:
    note = Path(tmp) / "note.txt"
    note.write_text("hello")
    with cbook.open_file_cm(note) as handle:
        handle.read()  # => 'hello'
    opened = cbook.to_filehandle(note)
    opened.read()  # => 'hello'
    opened.close()

# is_writable_file_like() tests for a write() method. file_requires_unicode()
# tests if a file object needs str, not bytes.
cbook.is_writable_file_like(io.BytesIO())  # => True
(
    cbook.file_requires_unicode(io.StringIO()),
    cbook.file_requires_unicode(io.BytesIO()),
)  # =>
#     (True, False)

# get_sample_data() returns a sample file of matplotlib (in
# mpl-data/sample_data). asfileobj=False returns the path. The default
# (True) opens the file, and it loads .npz files with NumPy.
Path(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False)).name  # =>
#     'grace_hopper.jpg'
prices = np.load(cbook.get_sample_data("goog.npz", asfileobj=False))["price_data"]
prices.shape  # => (1047,)

# print_cycles() prints the reference cycles of objects, for memory debugging.
cbook.print_cycles([], outstream=io.StringIO())

####################################################
## 8. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/cbook_api.html

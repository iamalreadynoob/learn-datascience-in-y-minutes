"""Learn matplotlib.category in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.category

matplotlib.category plots strings on an axis. Each new string gets the next
integer position: 0, 1, 2, and so on. The plotting methods use it when you
give strings as data. Use it for bar charts and scatter plots of categories.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import category

####################################################
## 1. Plot categories
####################################################

# Give strings as x or y. The axis uses a StrCategoryConverter, a
# StrCategoryLocator, and a StrCategoryFormatter.
fig, ax = plt.subplots()
ax.bar(["apple", "pear", "plum"], [3, 5, 2])
type(ax.xaxis.get_converter()).__name__  # => 'StrCategoryConverter'
type(ax.xaxis.get_major_locator()).__name__  # => 'StrCategoryLocator'
type(ax.xaxis.get_major_formatter()).__name__  # => 'StrCategoryFormatter'

# The positions are 0, 1, 2 in the order of the first use.
ax.xaxis.get_majorticklocs()  # => [0, 1, 2]

# New strings get the next positions. Known strings keep their position.
ax.plot(["pear", "fig"], [1, 1])
ax.xaxis.get_majorticklocs()  # => [0, 1, 2, 3]
[label.get_text() for label in ax.xaxis.get_majorticklabels()]  # => ['apple', 'pear',
#     'plum', 'fig']

# Numbers as strings are categories too. Convert them to numbers if they are
# values.
fig2, ax2 = plt.subplots()
ax2.plot(["10", "2", "33"], [1, 2, 3])
[label.get_text() for label in ax2.xaxis.get_majorticklabels()]  # => ['10', '2', '33']
plt.close("all")

####################################################
## 2. UnitData: the mapping of strings to numbers
####################################################

# UnitData holds the mapping of the strings to the numbers. update() adds
# new strings.
units = category.UnitData(["low", "high"])  # type: ignore[no-untyped-call]
units.update(["medium", "low"])  # type: ignore[no-untyped-call]

####################################################
## 3. Converter, locator, and formatter
####################################################

# StrCategoryConverter.convert() converts strings to numbers with a
# UnitData.
converter = category.StrCategoryConverter()
numbers = converter.convert(["low", "high", "medium"], units, None)  # type: ignore[no-untyped-call]
numbers  # => array([0., 1., 2.])

# StrCategoryLocator puts a tick at each category. StrCategoryFormatter
# writes the string of each tick. Both take a dict of strings to numbers.
mapping = {"low": 0, "high": 1, "medium": 2}
locator = category.StrCategoryLocator(mapping)  # type: ignore[no-untyped-call]
locator()  # => [0, 1, 2]
formatter = category.StrCategoryFormatter(mapping)  # type: ignore[no-untyped-call]
tick_labels = formatter.format_ticks([0, 1])  # type: ignore[no-untyped-call]
formatter(2), tick_labels  # => ('medium', ['low', 'high'])

# default_units() makes the UnitData for an axis. axisinfo() returns the
# locator and the formatter.
fig, ax = plt.subplots()
axis_units = converter.default_units(["a", "b"], ax.xaxis)  # type: ignore[no-untyped-call]
info = converter.axisinfo(axis_units, ax.xaxis)  # type: ignore[no-untyped-call]
type(info.majloc).__name__, type(info.majfmt).__name__  # => ('StrCategoryLocator',
#     'StrCategoryFormatter')
plt.close("all")

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/category_api.html
# - Categorical variables example: https://matplotlib.org/3.11.2/gallery/lines_bars_and_markers/categorical_variables.html

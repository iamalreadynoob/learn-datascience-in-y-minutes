"""Learn the pandas MultiIndex in Y minutes.

Module: pandas 3.1.1
Part:   Index objects (MultiIndex)

A MultiIndex has more than one level of labels. Each label is a tuple. Use
it for grouped results, for data with more than two dimensions, and with
stack() and unstack(). IndexSlice selects ranges on many levels.

Install:
    pip install pandas==3.1.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import pandas as pd

####################################################
## 1. Constructors
####################################################

# from_arrays() takes one array for each level. names names the levels.
by_arrays = pd.MultiIndex.from_arrays(
    [["a", "a", "b"], [1, 2, 1]],
    names=["key", "num"],
)
by_arrays  # => MultiIndex([('a', 1),
#                           ('a', 2),
#                           ('b', 1)],
#                          names=['key', 'num'])

# from_tuples() takes one tuple for each label.
pd.MultiIndex.from_tuples([("a", 1), ("b", 2)], names=["key", "num"]).tolist()  # =>
# [('a', 1), ('b', 2)]

# from_product() makes all the combinations of the levels.
grid = pd.MultiIndex.from_product([["x", "y"], [2023, 2024]], names=["city", "year"])
grid.tolist()  # => [('x', 2023), ('x', 2024), ('y', 2023), ('y', 2024)]

# from_frame() uses the columns of a DataFrame as the levels.
pd.MultiIndex.from_frame(pd.DataFrame({"k": ["a", "b"], "n": [1, 2]})).names  # =>
# FrozenList(['k', 'n'])

####################################################
## 2. Properties
####################################################

# names, nlevels, levels, codes, levshape, and dtypes describe the levels.
grid.names, grid.nlevels  # => (FrozenList(['city', 'year']), 2)
grid.levels  # => FrozenList([['x', 'y'], [2023, 2024]])
grid.codes  # => FrozenList([[0, 0, 1, 1], [0, 1, 0, 1]])
grid.levshape  # => (2, 2)
grid.dtypes  # => city      str
#                 year    int64
#                 dtype: object

####################################################
## 3. Change the levels
####################################################

# set_levels() replaces the labels of a level. set_codes() replaces the codes.
grid.set_levels(["X", "Y"], level="city").tolist()[:2]  # => [('X', 2023), ('X', 2024)]
grid.set_codes([0, 0, 0, 0], level="city").get_level_values("city").tolist()  # =>
# ['x', 'x', 'x', 'x']

# droplevel() removes levels. swaplevel() swaps two levels.
# reorder_levels() gives a new order.
grid.droplevel("year").tolist()  # => ['x', 'x', 'y', 'y']
grid.swaplevel().names, grid.reorder_levels(["year", "city"]).names  # =>
# (FrozenList(['year', 'city']), FrozenList(['year', 'city']))

# to_flat_index() makes an Index of tuples. to_frame() makes a DataFrame.
grid.to_flat_index()  # =>
# Index([('x', 2023), ('x', 2024), ('y', 2023), ('y', 2024)], dtype='object')
print(grid.to_frame(index=False))
# prints:
#   city  year
# 0    x  2023
# 1    x  2024
# 2    y  2023
# 3    y  2024

# sortlevel() sorts by one level. It returns the new MultiIndex and the
# positions.
sorted_index, positions = grid.sortlevel("year")
sorted_index.tolist(), positions  # =>
# ([('x', 2023), ('y', 2023), ('x', 2024), ('y', 2024)], array([0, 2, 1, 3]))

# drop() removes labels. remove_unused_levels() removes labels from the
# levels that no row uses.
smaller = grid.drop("x", level="city")
smaller.levels[0].tolist(), smaller.remove_unused_levels().levels[0].tolist()  # =>
# (['x', 'y'], ['y'])

# copy() makes a copy. append() adds labels. truncate() keeps a range of
# the outer level of a sorted MultiIndex.
grid.copy().equals(grid)  # => True
grid.append(pd.MultiIndex.from_tuples([("z", 2025)])).tolist()[-1]  # => ('z', 2025)
grid.truncate(before="y").tolist()  # => [('y', 2023), ('y', 2024)]

####################################################
## 4. Select labels
####################################################

# get_level_values() gives the labels of one level.
grid.get_level_values("year")  # =>
# Index([2023, 2024, 2023, 2024], dtype='int64', name='year')

# get_loc() gives the position (or a slice) of a label or a partial label.
grid.get_loc(("y", 2023)), grid.get_loc("x")  # =>
# (2, slice(np.int64(0), np.int64(2), None))

# get_locs() gives the positions for a list of labels on each level.
grid.get_locs([["x", "y"], [2024]])  # => array([1, 3])

# get_loc_level() gives the location and the labels that are left.
grid.get_loc_level(2024, level="year")  # =>
# (array([False,  True, False,  True]), Index(['x', 'y'], dtype='str', name='city'))

# get_indexer() gives the positions of full labels (-1 if missing).
(
    grid.get_indexer([("y", 2024), ("z", 1)])  # type: ignore[arg-type]
)  # => array([ 3, -1])

####################################################
## 5. Select data with a MultiIndex
####################################################

sales = pd.Series([1, 2, 3, 4], index=grid)

# loc with a tuple selects a full label. One label selects the outer level.
(
    sales.loc[("x", 2024)],
    sales.loc["y"].tolist(),  # type: ignore[attr-defined]
)  # => (np.int64(2), [3, 4])

# xs() selects on an inner level.
sales.xs(2024, level="year").tolist()  # => [2, 4]

# IndexSlice (pd.IndexSlice) makes slices on many levels. The index must be sorted.
idx = pd.IndexSlice
sales.loc[idx[:, 2023]].tolist()  # => [1, 3]
frame = sales.to_frame("units")
frame.loc[idx["x":"y", 2024], "units"].tolist()  # => [2, 4]

####################################################
## 6. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/indexing.html#multiindex
# - User guide (MultiIndex): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/advanced.html

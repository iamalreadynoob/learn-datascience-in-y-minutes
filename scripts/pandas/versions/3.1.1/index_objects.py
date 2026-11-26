"""Learn the pandas Index objects in Y minutes.

Module: pandas 3.1.1
Part:   Index objects (Index, RangeIndex, CategoricalIndex, IntervalIndex)

An Index holds the labels of the rows or the columns of a DataFrame. It is
immutable. It finds labels fast and aligns data in operations. RangeIndex,
CategoricalIndex, and IntervalIndex are special Index types.

Install:
    pip install pandas==3.1.1
    pip install pyarrow==26.0.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import numpy as np
import pandas as pd

index = pd.Index(["b", "a", "c", "a"], name="letter")

####################################################
## 1. Properties
####################################################

# dtype, name (names), shape, size, ndim, empty, and nbytes describe the Index.
index  # => Index(['b', 'a', 'c', 'a'], dtype='str', name='letter')
index.dtype, index.name, index.names, index.shape, index.size, index.ndim  # =>
# (<StringDtype(na_value=nan)>, 'letter', FrozenList(['letter']), (4,), 4, 1)
index.empty, index.nbytes > 0, index.memory_usage() > 0  # => (False, True, True)

# values gives the labels as an array. For NumPy dtypes, values is a
# read-only NumPy array (changed in 3.1). array gives the extension array.
# T is the same Index.
index.values  # => <ArrowStringArray>
#                  ['b', 'a', 'c', 'a']
#                  Length: 4, dtype: str
pd.Index([1, 2]).values.flags.writeable  # => False
index.array  # => <ArrowStringArray>
#                 ['b', 'a', 'c', 'a']
#                 Length: 4, dtype: str
index.T.equals(index)  # => True

# is_unique, has_duplicates, hasnans, and the monotonic tests check the labels.
index.is_unique, index.has_duplicates, index.hasnans  # => (False, True, False)
pd.Index([1, 2, 2]).is_monotonic_increasing  # => True
pd.Index([3, 1]).is_monotonic_decreasing  # => True

# inferred_type gives the kind of the labels.
index.inferred_type, pd.Index([1, 2.5]).inferred_type  # => ('string', 'floating')

####################################################
## 2. Modify and compute
####################################################

# An Index is immutable. The methods return a new Index.
# index[0] = "z"  # Raises TypeError: Index does not support mutable operations

# insert(), delete(), drop(), and append() add or remove labels.
index.insert(1, "z").tolist(), index.delete(0).tolist()  # =>
# (['b', 'z', 'a', 'c', 'a'], ['a', 'c', 'a'])
index.drop(["a"]).tolist()  # => ['b', 'c']
index.append(pd.Index(["d"])).tolist()  # => ['b', 'a', 'c', 'a', 'd']

# rename() and set_names() change the name. copy() makes a copy.
index.rename("key").name, index.set_names("code").name  # => ('key', 'code')
index.copy(name="x").name  # => 'x'

# unique(), nunique(), duplicated(), drop_duplicates(), and value_counts().
index.unique().tolist(), index.nunique(), index.duplicated().tolist()  # =>
# (['b', 'a', 'c'], 3, [False, False, False, True])
index.drop_duplicates(keep="last").tolist()  # => ['b', 'c', 'a']
index.value_counts().to_dict()  # => {'a': 2, 'b': 1, 'c': 1}

# min(), max(), argmin(), argmax(), all(), and any() reduce the labels.
index.min(), index.max(), index.argmin(), index.argmax()  # => ('a', 'c', 1, 2)
pd.Index([0, 1]).all(), pd.Index([0, 1]).any()  # => (np.False_, np.True_)

# equals() compares the values. identical() also compares the names and
# the type. is_() tests if two objects share the same data and identity.
index.equals(pd.Index(["b", "a", "c", "a"]))  # => True
index.identical(pd.Index(["b", "a", "c", "a"]))  # => False
index.is_(index), index.is_(index.copy())  # => (True, False)

# factorize() gives codes and the unique labels.
index.factorize()  # => (array([0, 1, 2, 1]), Index(['b', 'a', 'c'], dtype='str'))

# repeat(), take(), where(), and putmask() select or replace labels.
index.repeat(2)[:3].tolist(), index.take([2, 0]).tolist()  # =>
# (['b', 'b', 'a'], ['c', 'b'])
index.where(index != "a", "-").tolist()  # => ['b', '-', 'c', '-']
index.putmask(index == "a", "A").tolist()  # => ['b', 'A', 'c', 'A']

# replace() replaces labels, as Series.replace() does. New in 3.1.
(
    index.replace({"a": "alpha"}).tolist()  # type: ignore[attr-defined]
)  # => ['b', 'alpha', 'c', 'alpha']

# reindex() gives the new Index and the positions of the old labels.
pd.Index(["x", "y"]).reindex(["y", "z"])  # =>
# (Index(['y', 'z'], dtype='str'), array([ 1, -1]))

####################################################
## 3. Missing values
####################################################

holes = pd.Index([1.0, None, 3.0])

# isna(), notna(), fillna(), and dropna() handle missing labels.
holes.isna(), holes.notna()  # =>
# (array([False,  True, False]), array([ True, False,  True]))
holes.fillna(0).tolist(), holes.dropna().tolist()  # => ([1.0, 0.0, 3.0], [1.0, 3.0])

####################################################
## 4. Conversion
####################################################

# astype() changes the dtype. infer_objects() infers a better dtype.
pd.Index([1, 2]).astype("float64")  # => Index([1.0, 2.0], dtype='float64')
pd.Index([1, 2], dtype=object).infer_objects().dtype  # => dtype('int64')

# map() maps the labels with a dict, a Series, or a function.
index.map(str.upper).tolist()  # => ['B', 'A', 'C', 'A']

# to_list() (tolist), to_numpy(), ravel(), and item() give plain values.
# view() gives a new Index object of the same data.
index.to_list()  # => ['b', 'a', 'c', 'a']
index.to_numpy()  # => array(['b', 'a', 'c', 'a'], dtype=object)
index.ravel()  # => Index(['b', 'a', 'c', 'a'], dtype='str', name='letter')
pd.Index([7]).item(), pd.Index([1, 2]).view().tolist()  # => (7, [1, 2])

# to_series() gives a Series with the labels as values and index.
# to_frame() gives a DataFrame with one column.
index.to_series().tolist(), index.to_frame().columns.tolist()  # =>
# (['b', 'a', 'c', 'a'], ['letter'])

####################################################
## 5. Sorting
####################################################

# sort_values() sorts. return_indexer=True also gives the positions.
index.sort_values().tolist()  # => ['a', 'a', 'b', 'c']
index.sort_values(ascending=False, return_indexer=True)  # =>
# (Index(['c', 'b', 'a', 'a'], dtype='str', name='letter'), array([2, 0, 1, 3]))

# argsort() gives the positions that sort the labels. searchsorted() gives
# the insert position in a sorted Index.
index.argsort(), pd.Index([10, 20, 30]).searchsorted(25)  # =>
# (array([1, 3, 0, 2]), np.int64(2))

####################################################
## 6. Set operations and joins
####################################################

left = pd.Index([1, 2, 3])
right = pd.Index([2, 3, 4])

# union(), intersection(), difference(), and symmetric_difference().
# The operators |, &, and ^ work element-wise in pandas 3, not as sets.
left.union(right).tolist(), left.intersection(right).tolist()  # =>
# ([1, 2, 3, 4], [2, 3])
left.difference(right).tolist(), left.symmetric_difference(right).tolist()  # =>
# ([1], [1, 4])

# join() joins two Index objects. return_indexers=True gives the positions.
left.join(right, how="inner")  # => Index([2, 3], dtype='int64')
left.join(right, how="outer", return_indexers=True)[0]  # =>
# Index([1, 2, 3, 4], dtype='int64')

####################################################
## 7. Select labels
####################################################

ordered = pd.Index([10, 20, 30, 40])

# get_loc() gives the position of one label. get_indexer() gives the
# positions of many labels (-1 if missing). get_indexer_for() works with
# duplicate labels too. get_indexer_non_unique() also gives the missing positions.
(
    ordered.get_loc(30),
    ordered.get_indexer([20, 99]),  # type: ignore[arg-type]
)  # => (2, array([ 1, -1]))
(
    index.get_indexer_for(["a"]),  # type: ignore[arg-type]
    index.get_indexer_non_unique(["a", "q"]),  # type: ignore[arg-type]
)  # => (array([1, 3]), (array([ 1,  3, -1]), array([1])))

# isin() tests each label.
ordered.isin([20, 40])  # => array([False,  True, False,  True])

# slice_locs(), slice_indexer(), and get_slice_bound() find label ranges in
# a sorted Index.
ordered.slice_locs(15, 30), ordered.slice_indexer(20, 30)  # =>
# ((np.int64(1), 3), slice(1, 3, None))
ordered.get_slice_bound(25, side="left")  # => np.int64(2)

# asof() gives the last label <= the value. asof_locs() does it for many values.
ordered.asof(25)  # => np.int64(20)
ordered.asof_locs(
    pd.Index([25, 45]),  # type: ignore[arg-type]
    np.array([True, True, True, True]),
)  # => array([1, 3])

# get_level_values() and droplevel() work on a flat Index too.
index.get_level_values(0).equals(index), pd.Index([1, 2]).droplevel([])  # =>
# (True, Index([1, 2], dtype='int64'))

# shift() moves the labels of a numeric or datetime Index by a frequency.
pd.date_range("2024-01-01", periods=2, freq="D").shift(1)  # =>
# DatetimeIndex(['2024-01-02', '2024-01-03'], dtype='datetime64[us]', freq='D')

####################################################
## 8. RangeIndex
####################################################

# RangeIndex stores only start, stop, and step. It is the default index.
steps = pd.RangeIndex(start=0, stop=10, step=2)
steps, steps.start, steps.stop, steps.step  # =>
# (RangeIndex(start=0, stop=10, step=2), 0, 10, 2)
pd.RangeIndex.from_range(range(3))  # => RangeIndex(start=0, stop=3, step=1)
pd.DataFrame({"a": [1, 2]}).index  # => RangeIndex(start=0, stop=2, step=1)

####################################################
## 9. CategoricalIndex
####################################################

# CategoricalIndex has categorical labels. The categories and the methods
# are the same as Categorical.
sizes = pd.CategoricalIndex(["m", "s", "m"], categories=["s", "m", "l"], ordered=True)
sizes  # => CategoricalIndex(['m', 's', 'm'], categories=['s', 'm', 'l'], ordered=True,
#                            dtype='category')
sizes.codes, sizes.categories.tolist(), sizes.ordered  # =>
# (array([1, 0, 1], dtype=int8), ['s', 'm', 'l'], True)
sizes.rename_categories(str.upper).tolist()  # => ['M', 'S', 'M']
sizes.reorder_categories(["l", "m", "s"]).min()  # => 'm'
sizes.add_categories(["xl"]).categories.tolist()  # => ['s', 'm', 'l', 'xl']
sizes.remove_categories(["l"]).categories.tolist()  # => ['s', 'm']
sizes.remove_unused_categories().categories.tolist()  # => ['s', 'm']
sizes.set_categories(["m", "s"]).categories.tolist()  # => ['m', 's']
sizes.as_unordered().ordered, sizes.as_ordered().ordered  # => (False, True)
sizes.map({"s": 1, "m": 2, "l": 3}).tolist(), sizes.equals(sizes.copy())  # =>
# ([2, 1, 2], True)
sizes.append(pd.CategoricalIndex(["l"], categories=["s", "m", "l"])).tolist()  # =>
# ['m', 's', 'm', 'l']

####################################################
## 10. IntervalIndex
####################################################

# IntervalIndex has interval labels. Make one with from_breaks(),
# from_arrays(), or from_tuples().
bins = pd.IntervalIndex.from_breaks([0, 10, 20, 30])
bins  # => IntervalIndex([(0, 10], (10, 20], (20, 30]], dtype='interval[int64, right]')
pd.IntervalIndex.from_arrays([0, 5], [5, 10], closed="left")  # =>
# IntervalIndex([[0, 5), [5, 10)], dtype='interval[int64, left]')
pd.IntervalIndex.from_tuples([(0, 1), (1, 3)]).length  # => Index([1, 2], dtype='int64')

# left, right, mid, length, closed, and values describe the intervals.
bins.left  # => Index([0, 10, 20], dtype='int64')
bins.right  # => Index([10, 20, 30], dtype='int64')
bins.mid  # => Index([5.0, 15.0, 25.0], dtype='float64')
bins.closed, bins.closed_left, bins.closed_right  # => ('right', False, True)
bins.open_left, bins.open_right  # => (True, False)
bins.values  # => <IntervalArray>
#                 [(0, 10], (10, 20], (20, 30]]
#                 Length: 3, dtype: interval[int64, right]

# is_empty, is_overlapping, and is_non_overlapping_monotonic test the intervals.
(
    bins.is_empty,
    bins.is_overlapping,
    bins.is_non_overlapping_monotonic,  # type: ignore[attr-defined]
)  # => (array([False, False, False]), False, True)

# get_loc() and get_indexer() find the interval that contains a value.
(
    bins.get_loc(15),
    bins.get_indexer([5, 25, 99]),  # type: ignore[arg-type]
)  # => (np.int64(1), array([ 0,  2, -1]))

# contains() tests a value. overlaps() tests an interval.
(
    bins.contains(10),  # type: ignore[attr-defined]
    bins.overlaps(pd.Interval(12, 22)),  # type: ignore[attr-defined]
)  # => (array([ True, False, False]), array([False,  True,  True]))

# set_closed() changes the closed side. to_tuples() gives tuples.
(
    bins.set_closed("both").closed,  # type: ignore[attr-defined]
    bins.to_tuples().tolist(),
)  # =>
# ('both', [(np.int64(0), np.int64(10)), (np.int64(10), np.int64(20)), (np.int64(20),
# np.int64(30))])

####################################################
## 11. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/indexing.html
# - User guide (advanced indexing): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/advanced.html

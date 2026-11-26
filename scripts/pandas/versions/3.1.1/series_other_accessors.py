"""Learn the pandas cat, sparse, list, and struct accessors in Y minutes.

Module: pandas 3.1.1
Part:   Series.cat, Series.sparse, Series.list, Series.struct

Series.cat changes the categories of a categorical Series. Series.sparse
reads a sparse Series. Series.list and Series.struct read the nested values
of a Series with a pyarrow list or struct dtype.

Install:
    pip install pandas==3.1.1
    pip install pyarrow==26.0.1 scipy==1.18.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import pandas as pd
import pyarrow as pa

####################################################
## 1. Series.cat: read the categories
####################################################

sizes = pd.Series(["m", "s", "m", "l"], dtype="category")

# categories lists the categories. codes gives the integer code of each value.
# ordered tells if the categories have an order.
sizes.cat.categories  # => Index(['l', 'm', 's'], dtype='str')
sizes.cat.codes.tolist()  # => [1, 2, 1, 0]
sizes.cat.ordered  # => False

####################################################
## 2. Series.cat: change the categories
####################################################

# set_categories() gives new categories. Values that are not in the new
# categories become NaN. ordered=True makes an ordered categorical.
ordered = sizes.cat.set_categories(["s", "m", "l"], ordered=True)
ordered.cat.categories.tolist(), ordered.max()  # => (['s', 'm', 'l'], 'l')

# reorder_categories() changes the order. It needs the same categories.
sizes.cat.reorder_categories(["s", "m", "l"], ordered=True).min()  # => 's'

# as_ordered() and as_unordered() change only the ordered flag.
sizes.cat.as_ordered().cat.ordered, ordered.cat.as_unordered().cat.ordered  # =>
# (True, False)

# rename_categories() renames with a list, a dict, or a function.
sizes.cat.rename_categories({"s": "small"}).tolist()  # => ['m', 'small', 'm', 'l']
sizes.cat.rename_categories(str.upper).cat.categories.tolist()  # => ['L', 'M', 'S']

# add_categories() adds categories. remove_categories() removes them.
# remove_unused_categories() removes the categories that no value uses.
added = sizes.cat.add_categories(["xl"])
added.cat.categories.tolist()  # => ['l', 'm', 's', 'xl']
sizes.cat.remove_categories(["l"]).tolist()  # => ['m', 's', 'm', nan]
added.cat.remove_unused_categories().cat.categories.tolist()  # => ['l', 'm', 's']

####################################################
## 3. Series.sparse
####################################################

# A sparse Series stores only the values that are not fill_value.
sparse = pd.Series([0, 0, 1, 0, 2], dtype=pd.SparseDtype("int64", fill_value=0))
sparse.dtype  # => Sparse[int64, 0]

# npoints counts the stored values. density is npoints / length.
# fill_value is the value that it does not store. sp_values are the stored values.
(
    sparse.sparse.npoints,  # type: ignore[attr-defined]
    sparse.sparse.density,  # type: ignore[attr-defined]
    sparse.sparse.fill_value,  # type: ignore[attr-defined]
)  # => (2, 0.4, 0)
(
    sparse.sparse.sp_values  # type: ignore[attr-defined]
)  # => array([1, 2])

# to_coo() and from_coo() convert to and from a scipy.sparse COO matrix.
# The Series must have a MultiIndex. row_levels and column_levels give the axes.
index = pd.MultiIndex.from_tuples([(0, 0), (0, 2), (1, 1)])
coo_series = pd.Series([1.0, 2.0, 3.0], index=index).astype("Sparse[float]")  # type: ignore[call-overload]
matrix, rows, columns = coo_series.sparse.to_coo(row_levels=[0], column_levels=[1])
matrix.toarray()  # => array([[1., 2., 0.],
#                             [0., 0., 3.]])
rows, columns  # => ([(0,), (1,)], [(0,), (2,), (1,)])
pd.Series.sparse.from_coo(  # type: ignore[attr-defined]
    matrix,
).tolist()  # => [np.float64(1.0), np.float64(2.0), np.float64(3.0)]

####################################################
## 4. Series.list (pyarrow lists)
####################################################

lists = pd.Series([[1, 2, 3], [4], None], dtype=pd.ArrowDtype(pa.list_(pa.int64())))

# len() gives the length of each list.
lists.list.len().tolist()  # => [3, 1, <NA>]

# list[i] gets an element. A slice gets a part of each list.
lists.list[0].tolist()  # => [1, 4, <NA>]
lists.list[:2].tolist()  # => [[1, 2], [4], <NA>]

# flatten() gives all the elements in one Series.
lists.list.flatten().tolist()  # => [1, 2, 3, 4]

####################################################
## 5. Series.struct (pyarrow structs)
####################################################

point_type = pa.struct([("x", pa.int64()), ("y", pa.string())])
points = pd.Series(
    [{"x": 1, "y": "a"}, {"x": 2, "y": "b"}],
    dtype=pd.ArrowDtype(point_type),
)

# dtypes gives the dtype of each field.
points.struct.dtypes  # => x     int64[pyarrow]
#                          y    string[pyarrow]
#                          dtype: object

# field() gets one field by name or by position.
points.struct.field("x").tolist(), points.struct.field(1).tolist()  # =>
# ([1, 2], ['a', 'b'])

# explode() gives a DataFrame with one column for each field.
print(points.struct.explode())
# prints:
#    x  y
# 0  1  a
# 1  2  b

####################################################
## 6. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/series.html#accessors
# - User guide (categorical data): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/categorical.html
# - User guide (sparse data): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/sparse.html
# - User guide (PyArrow): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/pyarrow.html

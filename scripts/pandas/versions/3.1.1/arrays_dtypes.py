"""Learn the pandas arrays and extension dtypes in Y minutes.

Module: pandas 3.1.1
Part:   pandas arrays, scalars, and data types (extension arrays and dtypes)

pandas adds dtypes to NumPy: nullable integers, floats, and booleans that
use pd.NA, categoricals, intervals, sparse data, strings, and pyarrow types.
pd.array() makes an array with one of these dtypes. Use them to store
missing values without a change to float, and to save memory.

Install:
    pip install pandas==3.1.1
    pip install pyarrow==26.0.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import numpy as np
import pandas as pd
import pyarrow as pa

####################################################
## 1. pd.array and the nullable dtypes
####################################################

# pd.array() infers a pandas dtype. Integers with None give Int64, not float.
pd.array([1, None, 3])  # => <IntegerArray>
#                            [1, <NA>, 3]
#                            Length: 3, dtype: Int64
pd.array([1.5, None])  # => <FloatingArray>
#                           [1.5, <NA>]
#                           Length: 2, dtype: Float64
pd.array([True, None])  # => <BooleanArray>
#                            [True, <NA>]
#                            Length: 2, dtype: boolean

# dtype selects the array type. The nullable integer dtypes are Int8,
# Int16, Int32, Int64, UInt8, UInt16, UInt32, and UInt64.
pd.array([1, 2], dtype="UInt8").dtype, pd.Int16Dtype(), pd.UInt64Dtype()  # =>
# (UInt8Dtype(), Int16Dtype(), UInt64Dtype())
pd.Int8Dtype(), pd.Int32Dtype(), pd.Int64Dtype()  # =>
# (Int8Dtype(), Int32Dtype(), Int64Dtype())
pd.UInt16Dtype(), pd.UInt32Dtype()  # => (UInt16Dtype(), UInt32Dtype())

# Float32 and Float64 are the nullable float dtypes. boolean is the
# nullable boolean dtype.
pd.Float32Dtype(), pd.Float64Dtype(), pd.BooleanDtype()  # =>
# (Float32Dtype(), Float64Dtype(), BooleanDtype)

# The classes are IntegerArray, FloatingArray, and BooleanArray.
type(pd.array([1])).__name__, type(pd.array([0.5])).__name__  # =>
# ('IntegerArray', 'FloatingArray')
isinstance(pd.array([True]), pd.arrays.BooleanArray), pd.arrays.FloatingArray  # =>
# (True, <class 'pandas.arrays.FloatingArray'>)

# pd.NA is the missing value of these dtypes. It propagates in arithmetic and
# uses three-valued logic. See missing_values.py.
(
    pd.array([1, None]) + 1  # type: ignore[operator]
)  # => <IntegerArray>
#       [2, <NA>]
#       Length: 2, dtype: Int64
(
    pd.array([True, None]) | True  # type: ignore[operator]
)  # => <BooleanArray>
#       [True, True]
#       Length: 2, dtype: boolean

####################################################
## 2. PyArrow dtypes
####################################################

# ArrowDtype wraps a pyarrow type. A string alias "<type>[pyarrow]" also works.
arrow_ints = pd.array([1, None], dtype="int64[pyarrow]")
arrow_ints.dtype, type(arrow_ints).__name__  # =>
# (int64[pyarrow], 'ArrowExtensionArray')
pd.ArrowDtype(pa.timestamp("ms", tz="UTC"))  # => timestamp[ms, tz=UTC][pyarrow]

# pyarrow lists, structs, decimals, and dictionaries have no NumPy dtype.
pd.Series([[1, 2], [3]], dtype=pd.ArrowDtype(pa.list_(pa.int64()))).dtype  # =>
# list<item: int64>[pyarrow]
(
    pd.array([1.25], dtype=pd.ArrowDtype(pa.decimal128(5, 2)))  # type: ignore[call-overload]
)  # => <ArrowExtensionArray>
#       [Decimal('1.25')]
#       Length: 1, dtype: decimal128(5, 2)[pyarrow]

# ArrowExtensionArray is the array class. pyarrow_dtype gives the pyarrow type.
isinstance(arrow_ints, pd.arrays.ArrowExtensionArray)  # => True
(
    arrow_ints.dtype.pyarrow_dtype  # type: ignore[attr-defined]
)  # => DataType(int64)

####################################################
## 3. Strings
####################################################

# The default string dtype is "str": pyarrow storage and NaN for missing values.
pd.Series(["a", None]).dtype  # => <StringDtype(na_value=nan)>

# StringDtype() (alias "string") uses pd.NA for missing values. storage can
# be "pyarrow" or "python".
pd.StringDtype()  # => <StringDtype(na_value=<NA>)>
pd.StringDtype(storage="python")  # => <StringDtype(storage='python', na_value=<NA>)>
pd.StringDtype(na_value=np.nan)  # => <StringDtype(na_value=nan)>

# ArrowStringArray stores the text in pyarrow. StringArray stores Python strings.
type(pd.array(["a"], dtype="string")).__name__  # => 'ArrowStringArray'
type(pd.array(["a"], dtype="string[python]")).__name__  # => 'StringArray'
pd.arrays.StringArray(np.array(["x", None], dtype=object))  # =>
# <StringArray>
# ['x', <NA>]
# Length: 2, dtype: string

####################################################
## 4. Categoricals
####################################################

# Categorical stores each value as an integer code into a list of categories.
sizes = pd.Categorical(["m", "s", "m"], categories=["s", "m", "l"], ordered=True)
sizes  # => ['m', 's', 'm']
#           Categories (3, str): ['s' < 'm' < 'l']

# dtype, categories, ordered, and codes describe the Categorical.
sizes.dtype  # =>
# CategoricalDtype(categories=['s', 'm', 'l'], ordered=True, categories_dtype=str)
sizes.categories.tolist(), sizes.ordered, sizes.codes  # =>
# (['s', 'm', 'l'], True, array([1, 0, 1], dtype=int8))

# CategoricalDtype describes the categories. Use it in astype().
size_type = pd.CategoricalDtype(["s", "m", "l"], ordered=True)
size_type.categories.tolist(), size_type.ordered  # => (['s', 'm', 'l'], True)
pd.Series(["l", "s"]).astype(size_type).min()  # => 's'

# from_codes() makes a Categorical from codes and categories. -1 is missing.
(
    pd.Categorical.from_codes([0, 2, -1], categories=["a", "b", "c"])  # type: ignore[call-overload]
)  # => ['a', 'c', NaN]
#       Categories (3, str): ['a', 'b', 'c']

# __array__() (np.asarray) gives the values as a NumPy array.
np.asarray(sizes)  # => array(['m', 's', 'm'], dtype=object)

# The methods change the categories, as Series.cat does.
sizes.as_unordered().ordered, sizes.as_ordered().ordered  # => (False, True)
sizes.set_categories(["s", "m"]).categories.tolist()  # => ['s', 'm']
sizes.rename_categories({"s": "S"}).categories.tolist()  # => ['S', 'm', 'l']
sizes.reorder_categories(["l", "m", "s"]).min()  # => 'm'
sizes.add_categories(["xl"]).categories.tolist()  # => ['s', 'm', 'l', 'xl']
sizes.remove_categories(["l"]).categories.tolist()  # => ['s', 'm']
sizes.remove_unused_categories().categories.tolist()  # => ['s', 'm']

# map() maps the categories. A one-to-one map keeps the category dtype.
sizes.map({"s": "small", "m": "medium", "l": "large"})  # =>
# ['medium', 'small', 'medium']
# Categories (3, str): ['small' < 'medium' < 'large']

####################################################
## 5. Intervals
####################################################

# Interval is a range of numbers or times. closed is "right" (the
# default), "left", "both", or "neither".
interval = pd.Interval(0, 5, closed="left")
interval, interval.left, interval.right, interval.closed  # =>
# (Interval(0, 5, closed='left'), 0, 5, 'left')

# mid, length, and is_empty describe the interval.
interval.mid, interval.length, interval.is_empty  # => (2.5, 5, False)

# closed_left, closed_right, open_left, and open_right describe the ends.
interval.closed_left, interval.closed_right  # => (True, False)
interval.open_left, interval.open_right  # => (False, True)

# "in" tests a value. overlaps() tests another interval.
3 in interval, 5 in interval, interval.overlaps(pd.Interval(4, 8))  # =>
# (True, False, True)

# IntervalArray stores many intervals. IntervalDtype is its dtype.
bins = pd.arrays.IntervalArray.from_breaks([0, 1, 2])
bins  # => <IntervalArray>
#          [(0, 1], (1, 2]]
#          Length: 2, dtype: interval[int64, right]
pd.IntervalDtype("float64", closed="both")  # => interval[float64, both]

####################################################
## 6. Sparse
####################################################

# SparseArray stores only the values that are not fill_value.
# SparseDtype gives the dtype of the values and the fill_value.
sparse = pd.arrays.SparseArray([0, 0, 3, 0])
sparse  # => <SparseArray>
#            [0, 0, 3, 0]
#            Length: 4, dtype: Sparse[int64, 0]
sparse.density  # => 0.25
pd.SparseDtype("float64", fill_value=np.nan)  # => Sparse[float64, nan]

# from_indices() makes a SparseArray from the values and their positions,
# without a dense array. New in 3.1.
(
    pd.arrays.SparseArray.from_indices([1, 2], [0, 3], length=5)  # type: ignore[attr-defined]
)  # => <SparseArray>
#       [1, 0, 0, 2, 0]
#       Length: 5, dtype: Sparse[int64, 0]

####################################################
## 7. NumpyExtensionArray
####################################################

# NumpyExtensionArray wraps a NumPy array. Series.array gives it for
# NumPy dtypes.
pd.Series([1, 2]).array  # => <NumpyExtensionArray>
#                             [1, 2]
#                             Length: 2, dtype: int64
isinstance(pd.Series([1.0]).array, pd.arrays.NumpyExtensionArray)  # => True

####################################################
## 8. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/arrays.html
# - User guide (nullable integers): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/integer_na.html
# - User guide (categorical data): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/categorical.html
# - User guide (PyArrow): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/pyarrow.html

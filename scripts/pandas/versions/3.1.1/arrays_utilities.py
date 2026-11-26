"""Learn the pandas.api.types utilities in Y minutes.

Module: pandas 3.1.1
Part:   pandas arrays, scalars, and data types (Utilities: pandas.api.types)

pandas.api.types has functions that test the dtype of an array or a Series,
test the kind of a Python object, and convert dtype names. Use them in
library code that must accept many types of input.

Install:
    pip install pandas==3.1.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import io
import re

import numpy as np
import pandas as pd
from pandas.api import types

####################################################
## 1. Constructors
####################################################

# pandas_dtype() converts a name or a type to a dtype object.
types.pandas_dtype("int32"), types.pandas_dtype("Int64")  # =>
# (dtype('int32'), Int64Dtype())
types.pandas_dtype("category")  # =>
# CategoricalDtype(categories=None, ordered=None, categories_dtype=None)

# infer_dtype() gives the kind of the values. skipna=True ignores missing values.
types.infer_dtype([1, 2]), types.infer_dtype(["a", None])  # => ('integer', 'string')
types.infer_dtype([1, "a"])  # => 'mixed-integer'
types.infer_dtype([pd.Timestamp("2024-01-01")])  # => 'datetime'
types.infer_dtype([1.0, None], skipna=False)  # => 'mixed'

# union_categoricals() combines categoricals with different categories.
parts = [pd.Categorical(["b"]), pd.Categorical(["a", "c"])]
combined = types.union_categoricals(parts, sort_categories=True)
combined.categories.tolist(), combined.tolist()  # => (['a', 'b', 'c'], ['b', 'a', 'c'])

####################################################
## 2. Data type introspection
####################################################

ints = pd.Series([1, 2])
floats = pd.Series([1.5])
texts = pd.Series(["a"])
stamps = pd.Series(pd.to_datetime(["2024-01-01"]))

# The is_*_dtype() functions accept an array, a Series, a dtype, or a name.
types.is_integer_dtype(ints), types.is_float_dtype(floats)  # => (True, True)
types.is_numeric_dtype(texts)  # => False
types.is_bool_dtype(pd.Series([True])), types.is_complex_dtype(np.array([1j]))  # =>
# (True, True)
types.is_any_real_numeric_dtype(ints)  # => True
types.is_any_real_numeric_dtype(pd.Series([True]))  # => False

# Signed and unsigned integers. is_int64_dtype() is deprecated; use
# dtype == np.int64.
types.is_signed_integer_dtype("int8"), types.is_unsigned_integer_dtype("uint8")  # =>
# (True, True)
(
    types.is_int64_dtype(ints)  # type: ignore[attr-defined]
)  # => True

# is_string_dtype() and is_object_dtype() test text and object columns.
types.is_string_dtype(texts), types.is_object_dtype(texts)  # => (True, False)
types.is_object_dtype(np.array([None]))  # => True

# datetime64 and timedelta64 tests. is_datetime64_any_dtype() also accepts
# a timezone. The *_ns_dtype() functions need the "ns" unit.
types.is_datetime64_dtype(stamps)  # => True
types.is_datetime64_any_dtype(stamps.dt.tz_localize("UTC"))  # => True
types.is_datetime64_ns_dtype(stamps)  # => False
types.is_datetime64_ns_dtype(stamps.dt.as_unit("ns"))  # => True
types.is_timedelta64_dtype(pd.Series(pd.to_timedelta(["1h"])))  # => True
types.is_timedelta64_ns_dtype("m8[ns]")  # => True

# is_extension_array_dtype() tests for pandas extension dtypes.
types.is_extension_array_dtype(pd.array([1]))  # => True
types.is_extension_array_dtype(ints)  # => False

# is_dtype_equal() compares two dtypes or names.
types.is_dtype_equal("int64", np.int64), types.is_dtype_equal("int64", "Int64")  # =>
# (True, False)

# is_categorical_dtype(), is_datetime64tz_dtype(), is_interval_dtype(),
# is_period_dtype(), and is_sparse() are deprecated. They warn. Use
# isinstance(dtype, pd.CategoricalDtype) and the other dtype classes.
(
    types.is_categorical_dtype(pd.Series(["a"], dtype="category"))  # type: ignore[attr-defined]
)  # => True
(
    types.is_datetime64tz_dtype(stamps.dt.tz_localize("UTC"))  # type: ignore[attr-defined]
)  # => True
(
    types.is_interval_dtype(pd.IntervalDtype("int64", "right"))  # type: ignore[attr-defined]
)  # => True
(
    types.is_period_dtype(pd.PeriodDtype("D"))  # type: ignore[attr-defined]
)  # => True
(
    types.is_sparse(pd.arrays.SparseArray([0, 1]))  # type: ignore[attr-defined]
)  # => True
isinstance(pd.Series(["a"], dtype="category").dtype, pd.CategoricalDtype)  # => True

# The dtype classes are also in pandas.api.types.
types.CategoricalDtype is pd.CategoricalDtype, types.DatetimeTZDtype  # =>
# (True, <class 'pandas.DatetimeTZDtype'>)
types.IntervalDtype, types.PeriodDtype  # =>
# (<class 'pandas.IntervalDtype'>, <class 'pandas.PeriodDtype'>)

####################################################
## 3. Iterable introspection
####################################################

# is_list_like() is True for lists, tuples, sets, arrays, and Series, but
# False for strings. is_dict_like() tests for keys and item access.
types.is_list_like([1]), types.is_list_like("abc")  # => (True, False)
types.is_list_like(np.array([1]))  # => True
types.is_dict_like({"a": 1}), types.is_dict_like(pd.Series([1]))  # => (True, True)
types.is_dict_like([1])  # => False

# is_iterator() tests for an iterator. is_named_tuple() tests for a namedtuple.
types.is_iterator(iter([1])), types.is_iterator([1])  # => (True, False)
types.is_named_tuple(next(pd.DataFrame({"a": [1]}).itertuples()))  # => True
types.is_named_tuple((1,))  # => False

# is_file_like() tests for an object with read() or write().
types.is_file_like(io.StringIO("x")), types.is_file_like("data.csv")  # => (True, False)

####################################################
## 4. Scalar introspection
####################################################

# is_scalar() is True for one value. is_number() is True for numbers and bools.
types.is_scalar(1), types.is_scalar("a")  # => (True, True)
types.is_scalar([1]), types.is_scalar(pd.NA)  # => (False, True)
types.is_number(1.5), types.is_number(True), types.is_number("1")  # =>
# (True, True, False)

# is_integer(), is_float(), is_bool(), and is_complex() test the type.
types.is_integer(np.int8(1)), types.is_integer(1.0), types.is_float(1.0)  # =>
# (True, False, True)
types.is_bool(np.bool_(True)), types.is_bool(1), types.is_complex(1 + 2j)  # =>
# (True, False, True)

# is_hashable() tests hash(). is_re() tests for a compiled regex.
# is_re_compilable() tests that re.compile() accepts the object.
types.is_hashable((1, 2)), types.is_hashable([1, 2])  # => (True, False)
types.is_re(re.compile("a")), types.is_re("a"), types.is_re_compilable("a+")  # =>
# (True, False, True)

####################################################
## 5. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/arrays.html#utilities
# - User guide (basics, dtypes): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/basics.html#dtypes

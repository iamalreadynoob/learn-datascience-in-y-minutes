"""Learn the pandas extension API in Y minutes.

Module: pandas 3.1.1
Part:   Extensions (pandas.api.extensions)

pandas.api.extensions lets other libraries extend pandas. Accessors add a
namespace of methods to DataFrame, Series, or Index objects. ExtensionDtype
and ExtensionArray define new dtypes that a Series can hold.

Install:
    pip install pandas==3.1.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import builtins
from collections.abc import Sequence
from typing import Self

import numpy as np
import numpy.typing as npt
import pandas as pd
from pandas.api.extensions import (  # type: ignore[attr-defined]
    ExtensionArray,
    ExtensionDtype,
    ExtensionScalarOpsMixin,
    no_default,
    register_dataframe_accessor,
    register_extension_dtype,
    register_index_accessor,
    register_series_accessor,
    take,
)
from pandas.api.indexers import check_array_indexer

####################################################
## 1. Accessors
####################################################


# register_series_accessor(name) adds a namespace to each Series. The class
# gets the Series in __init__.
@register_series_accessor("units")
class UnitsAccessor:
    def __init__(self, series: pd.Series) -> None:
        self._series = series

    def to_km(self) -> pd.Series:
        return self._series / 1000


# Then each Series has the "units" namespace.
(
    pd.Series([1500, 250]).units.to_km().tolist()  # type: ignore[attr-defined]
)  # => [1.5, 0.25]


# register_dataframe_accessor() and register_index_accessor() do the same
# for DataFrame and Index objects.
@register_dataframe_accessor("shape_info")
class ShapeInfoAccessor:
    def __init__(self, frame: pd.DataFrame) -> None:
        self._frame = frame

    @property
    def cells(self) -> int:
        return self._frame.size


@register_index_accessor("labels")
class LabelsAccessor:
    def __init__(self, index: pd.Index) -> None:
        self._index = index

    def joined(self) -> str:
        return "|".join(map(str, self._index))


# The accessors work on each new object.
pd.DataFrame({"a": [1, 2], "b": [3, 4]}).shape_info.cells  # => 4
(
    pd.Index(["x", "y"]).labels.joined()  # type: ignore[attr-defined]
)  # => 'x|y'

####################################################
## 2. Use the ExtensionArray methods
####################################################

ints = pd.array([3, None, 1])

# Each ExtensionArray has the same methods. count() counts the values that
# are not missing. sort() sorts in place. round() rounds. New in 3.1.
(
    ints.count()  # type: ignore[attr-defined]
)  # => np.int64(2)
sorted_ints = ints.copy()
sorted_ints.sort()  # type: ignore[attr-defined]
(
    sorted_ints.tolist(),
    ints.round().dtype,  # type: ignore[attr-defined]
)  # => ([1, 3, <NA>], Int64Dtype())

# isna(), fillna(), dropna(), unique(), factorize(), take(), and to_numpy().
ints.isna(), ints.fillna(0).tolist(), ints.dropna().tolist()  # =>
# (array([False,  True, False]), [3, 0, 1], [3, 1])
ints.unique().tolist(), ints.factorize()[0]  # => ([3, <NA>, 1], array([ 0, -1,  1]))
ints.take([0, -1], allow_fill=True).tolist()  # => [3, <NA>]
ints.to_numpy(dtype="float64", na_value=np.nan)  # => array([ 3., nan,  1.])

####################################################
## 3. Helpers for array authors
####################################################

# take() takes positions of an array. With allow_fill=True, -1 means a
# missing value, and fill_value fills it.
take(np.array([10, 20, 30]), [0, -1], allow_fill=True, fill_value=0)  # =>
# array([10,  0])

# check_array_indexer() checks and converts an indexer for an array.
check_array_indexer(ints, [True, False, True])  # => array([ True, False,  True])
check_array_indexer(ints, pd.array([0, 2]))  # => array([0, 2])

# no_default marks a parameter that the caller did not give.
no_default  # => <no_default>

# NumpyExtensionArray wraps a NumPy array in the ExtensionArray interface.
(
    pd.arrays.NumpyExtensionArray(np.array([1.0, 2.0])) * 2  # type: ignore[operator]
)  # => <NumpyExtensionArray>
#       [2.0, 4.0]
#       Length: 2, dtype: float64

####################################################
## 4. Define a new dtype
####################################################


# register_extension_dtype registers the dtype name, so that
# astype("money") and pd.array(..., dtype="money") work.
@register_extension_dtype
class MoneyDtype(ExtensionDtype):
    name = "money"
    type = float
    na_value = np.nan

    @classmethod
    def construct_array_type(cls) -> builtins.type["MoneyArray"]:
        return MoneyArray


# ExtensionScalarOpsMixin adds the operators from the scalar operators.
# An ExtensionArray must define these methods. The pandas methods use them.
class MoneyArray(ExtensionScalarOpsMixin, ExtensionArray):  # type: ignore[misc]
    def __init__(self, values: Sequence[float] | npt.NDArray[np.float64]) -> None:
        self._data = np.asarray(values, dtype="float64")

    @classmethod
    def _from_sequence(cls, scalars: Sequence[float], **_options: object) -> Self:
        return cls(np.array(scalars, dtype="float64"))

    @classmethod
    def _from_factorized(
        cls,
        values: npt.NDArray[np.float64],
        *_original: object,
    ) -> Self:
        return cls(values)

    def __getitem__(self, item: int | slice | npt.NDArray[np.bool_]) -> float | Self:  # type: ignore[override]
        result = self._data[item]
        return float(result) if np.ndim(result) == 0 else type(self)(result)

    def __len__(self) -> int:
        return len(self._data)

    @property
    def dtype(self) -> MoneyDtype:
        return MoneyDtype()

    @property
    def nbytes(self) -> int:
        return self._data.nbytes

    def isna(self) -> npt.NDArray[np.bool_]:
        return np.isnan(self._data)

    def take(
        self,
        indices: Sequence[int],  # type: ignore[override]
        *,
        allow_fill: bool = False,
        fill_value: float | None = None,
    ) -> Self:
        if allow_fill and fill_value is None:
            fill_value = np.nan
        taken = take(self._data, indices, allow_fill=allow_fill, fill_value=fill_value)
        return type(self)(taken)  # type: ignore[arg-type]

    def copy(self) -> Self:
        return type(self)(self._data.copy())

    @classmethod
    def _concat_same_type(cls, to_concat: Sequence[Self]) -> Self:
        return cls(np.concatenate([array._data for array in to_concat]))


MoneyArray._add_arithmetic_ops()
MoneyArray._add_comparison_ops()

# A Series can hold the new dtype. The pandas methods use the array methods.
prices = pd.Series([1.5, 2.25, None], dtype="money")
str(prices.dtype), prices.isna().tolist()  # => ('money', [False, False, True])
(prices + 1).astype("float64").tolist(), (prices > 2).tolist()  # =>
# ([2.5, 3.25, nan], [False, True, False])
prices.take([1, 0]).astype("float64").tolist(), prices.dropna().size  # =>
# ([2.25, 1.5], 2)

####################################################
## 5. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/extensions.html
# - Developer guide (extending pandas): https://pandas.pydata.org/pandas-docs/version/3.1/development/extending.html

"""Learn pandera Data Synthesis Strategies in Y minutes.

Module: pandera 0.36.0
Part:   Data Synthesis Strategies (pandera.strategies)

pandera makes test data from a schema with the hypothesis library. The data
passes all the checks of the schema. Use it in unit tests, so that you do not
write test DataFrames by hand.

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1 hypothesis==6.170.17
"""

import random
import tempfile
from typing import cast

import hypothesis
import pandas as pd
import pandera.pandas as pa
import pandera.strategies.pandas_strategies as st
from hypothesis import given, settings
from hypothesis import strategies as hst
from hypothesis.configuration import set_hypothesis_home_dir
from pandera.api.synthesis import (
    FieldGenerator,
    SemanticType,
    SynthesisBackend,
    coerce_semantic,
    get_synthesis_backend,
    register_synthesis_backend,
)
from pandera.dtypes import is_string
from pandera.engines import pandas_engine
from pandera.strategies.constraints import FieldConstraints

# hypothesis keeps a cache in a .hypothesis folder in the current folder.
# Put the cache in a temporary folder. database=None also stops the example
# database.
hypothesis_home = tempfile.TemporaryDirectory()
set_hypothesis_home_dir(hypothesis_home.name)
NO_DATABASE = settings(database=None)

schema = pa.DataFrameSchema(
    {
        "id": pa.Column(int, pa.Check.in_range(1, 100), unique=True),
        "city": pa.Column(str, pa.Check.isin(["Oslo", "Rome", "Lima"])),
        "score": pa.Column(float, pa.Check.ge(0), nullable=True),
    },
)


def smallest[T](strategy: hst.SearchStrategy[T]) -> T:
    """Return the smallest example of a strategy. The result is always the same."""
    return hypothesis.find(
        strategy,
        lambda _: True,
        settings=NO_DATABASE,
        random=random.Random(0),
    )


####################################################
## 1. example(): make a DataFrame
####################################################

# example() returns random data that passes the schema. Each call gives other
# values, but the data always passes the checks.
sample = schema.example(size=3)
sample.shape  # => (3, 3)
schema.validate(sample).shape  # => (3, 3)
sample["city"].isin(["Oslo", "Rome", "Lima"]).all()  # => np.True_

# A Column, an Index, and a SeriesSchema also have example().
pa.Column(int, pa.Check.gt(0), name="n").example(size=2).shape  # => (2, 1)
pa.SeriesSchema(str, pa.Check.str_length(3, 3)).example(
    size=4,
).str.len().unique().tolist()  # => [3]


# A DataFrameModel also has example() and strategy().
class Prices(pa.DataFrameModel):
    price: float = pa.Field(gt=0, le=10)


# example() returns a DataFrame[Prices]. Its type hint has no shape, so mypy
# needs the cast.
cast("pd.DataFrame", Prices.example(size=2)).shape  # => (2, 1)

####################################################
## 2. strategy(): use hypothesis in tests
####################################################

# strategy() returns a hypothesis SearchStrategy. Use it with @given.
# hypothesis then runs the test with many DataFrames.


@settings(max_examples=5, derandomize=True, database=None)
@given(schema.strategy(size=5))
def test_scores_are_positive(df: pd.DataFrame) -> None:
    assert (df["score"].dropna() >= 0).all()  # noqa: S101


test_scores_are_positive()

# hypothesis.find() returns the smallest example. It is the same on each run.
print(smallest(schema.strategy(size=2)))
# prints:
#    id  city  score
# 0   1  Lima    0.0
# 1   2  Lima    0.0

####################################################
## 3. Strategy functions
####################################################

# pandera.strategies.pandas_strategies has one function for each kind of
# object. Each function takes a pandera data type and keyword arguments.
# Engine.dtype() returns a pandas engine DataType. Its type hint is the base
# class, so mypy needs the cast.
int64 = cast("pandas_engine.DataType", pandas_engine.Engine.dtype(int))
st.pandas_dtype_strategy(int64, min_value=0, max_value=0).example()  # => np.int64(0)
smallest(
    st.series_strategy(int64, checks=[pa.Check.gt(5)], size=2),
).tolist()  # => [6, 6]
# column_strategy() returns a hypothesis column for dataframe_strategy().
st.column_strategy(int64, name="a", unique=True).name  # => 'a'
smallest(st.index_strategy(int64, name="key", size=2)).name  # => 'key'
smallest(
    st.dataframe_strategy(columns={"a": pa.Column(int, name="a")}, size=1),
).to_dict("list")  # => {'a': [0]}
smallest(
    st.multiindex_strategy(
        indexes=[pa.Index(int, name="x"), pa.Index(str, name="y")],
        size=1,
    ),
).names  # => FrozenList(['x', 'y'])

# field_element_strategy() makes single values. The check strategies make
# values for one check: eq_strategy, ne_strategy, gt_strategy, ge_strategy,
# lt_strategy, le_strategy, in_range_strategy, isin_strategy, notin_strategy,
# str_matches_strategy, str_contains_strategy, str_startswith_strategy,
# str_endswith_strategy, and str_length_strategy.
smallest(st.field_element_strategy(int64, checks=[pa.Check.ge(3)]))  # => np.int64(3)
smallest(st.eq_strategy(int64, value=7))  # => np.int64(7)
smallest(st.isin_strategy(int64, allowed_values=[4, 5]))  # => np.int64(4)
str_type = cast("pandas_engine.DataType", pandas_engine.Engine.dtype(str))
smallest(st.str_startswith_strategy(str_type, string="ab"))  # => np.str_('ab')

# to_numpy_dtype() gives the numpy dtype of a pandera data type.
st.to_numpy_dtype(int64)  # => dtype('int64')

####################################################
## 4. Custom strategies for custom checks
####################################################

# A lambda check has no strategy. Then pandera makes values and keeps only
# the values that pass the check. This is slow, and can fail.
# Give constraint= to tell the valid values. FieldConstraints describes
# bounds, sets, and string rules.
bounds = FieldConstraints(min_value=0, max_value=5, exclude_min=True, exclude_max=True)
bounds.min_value  # => 0


def below_constraint(*, value: int) -> FieldConstraints:
    return FieldConstraints(
        min_value=0,
        max_value=value,
        exclude_min=True,
        exclude_max=True,
    )


below_five = pa.Check(
    lambda s: (s > 0) & (s < 5),
    constraint=below_constraint,
    statistics={"value": 5},
)
below_schema = pa.DataFrameSchema({"v": pa.Column(int, below_five)})
smallest(below_schema.strategy(size=2))["v"].tolist()  # => [1, 1]

# Column.strategy() and SeriesSchema.strategy() do not use constraint= in
# 0.36.0. They filter the values and give a UserWarning: "Vectorized check
# doesn't have a defined strategy. ...".


# strategy= is the old way: a function (pandera_dtype, strategy=None, **stats)
# that returns a SearchStrategy. Use constraint= for new code.
def even_strategy(
    pandera_dtype: pa.DataType,
    strategy: hst.SearchStrategy[int] | None = None,
) -> hst.SearchStrategy[int]:
    if strategy is None:
        # Map the values to the numpy type of the column.
        numpy_type = st.to_numpy_dtype(pandera_dtype).type
        return hst.integers(0, 50).map(lambda n: numpy_type(n * 2))
    return strategy.filter(lambda n: n % 2 == 0)


even = pa.Check(lambda s: s % 2 == 0, strategy=even_strategy)
# Column.strategy() has no type hints. mypy needs the ignore.
even_strategy_obj = pa.Column(int, even, name="e").strategy(size=1)  # type: ignore[no-untyped-call]
smallest(even_strategy_obj)["e"].tolist()  # => [0]

# register_check_strategy() and register_check_constraint() attach a strategy
# to a built-in check. For registered custom checks, give strategy= or
# constraint= to register_check_method() (see extensions.py).

####################################################
## 5. Pluggable synthesis backends
####################################################

# New in 0.36.0. A synthesis backend makes realistic values (names, emails)
# in place of random values. These are the first building blocks. In 0.36.0,
# example() and strategy() do not take a backend yet.
SemanticType.EMAIL  # => <SemanticType.EMAIL: 'email'>
coerce_semantic("city")  # => <SemanticType.CITY: 'city'>


class FixedCity:
    """A FieldGenerator that always gives the same city."""

    def generate(
        self,
        pandera_dtype: pa.DataType,
        constraints: FieldConstraints,
        *,
        semantic: SemanticType | None = None,
        seed: int | None = None,
    ) -> str | None:
        # The protocol has a seed argument. A fixed value does not need it.
        del seed
        # None means: use the default hypothesis values.
        if semantic is not SemanticType.CITY or not is_string(pandera_dtype):
            return None
        if constraints.isin is not None and "Oslo" not in constraints.isin:
            return None
        return "Oslo"


class CityBackend:
    """A SynthesisBackend has a name and optional capabilities."""

    name = "cities"

    def field_generator(self) -> FieldGenerator:
        return FixedCity()


# CityBackend has no synthesize(). Thus mypy needs the cast.
register_synthesis_backend("cities", cast("SynthesisBackend", CityBackend()))
backend = get_synthesis_backend("cities")
backend is not None  # => True

# isinstance() with a Protocol checks all its methods, also the optional
# synthesize(). CityBackend has no synthesize(), so the result is False.
isinstance(backend, SynthesisBackend)  # => False
isinstance(FixedCity(), FieldGenerator)  # => True
city = SemanticType.CITY
FixedCity().generate(str_type, FieldConstraints(), semantic=city)  # => 'Oslo'

# An unknown name raises SynthesisBackendNotFoundError.
try:
    get_synthesis_backend("faker")
except pa.errors.SynthesisBackendNotFoundError:
    "not installed"  # => 'not installed'

# set_config(synthesis_backend=...) and PANDERA_SYNTHESIS_BACKEND set the
# default backend name (see configuration.py).

hypothesis_home.cleanup()

####################################################
## 6. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/strategies.html
# - Data synthesis guide: https://pandera.readthedocs.io/en/v0.36.0/data_synthesis_strategies.html
# - hypothesis: https://hypothesis.readthedocs.io/

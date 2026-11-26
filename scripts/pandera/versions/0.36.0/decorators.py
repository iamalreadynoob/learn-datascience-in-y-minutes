"""Learn pandera Decorators in Y minutes.

Module: pandera 0.36.0
Part:   Decorators (pandera.decorators)

The decorators validate the inputs and the outputs of a function each time
that you call it. check_input, check_output, and check_io take schema
objects. check_types reads the DataFrame[Model] type hints of the function.

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1
"""

import asyncio

import pandas as pd
import pandera.pandas as pa
from pandera.typing import DataFrame, Series

in_schema = pa.DataFrameSchema(
    {"a": pa.Column(int, pa.Check.ge(0)), "b": pa.Column(float)},
)
out_schema = in_schema.add_columns({"total": pa.Column(float)})
numbers = pd.DataFrame({"a": [1, 2], "b": [0.5, 1.5]})
negative = pd.DataFrame({"a": [-1], "b": [0.5]})

####################################################
## 1. check_input
####################################################


# check_input validates one argument. By default it is the first argument.
@pa.check_input(in_schema)
def add_total(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(total=df["a"] + df["b"])


add_total(numbers)["total"].tolist()  # => [1.5, 3.5]
try:
    add_total(negative)
except pa.errors.SchemaError as error:
    str(error)[:52]  # => "error in check_input decorator of function 'add_tota"


# obj_getter selects the argument: a position (int) or a name (str).
@pa.check_input(in_schema, "df")
def scale(factor: float, df: pd.DataFrame) -> pd.DataFrame:
    return df * factor


scale(2.0, df=numbers)["a"].tolist()  # => [2.0, 4.0]

####################################################
## 2. check_output
####################################################


# check_output validates the return value.
@pa.check_output(out_schema)
def with_total(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(total=df["a"] + df["b"])


with_total(numbers).columns.tolist()  # => ['a', 'b', 'total']


# If the function returns a tuple, a list, or a dict, obj_getter selects the
# item: an index, a key, or a function.
@pa.check_output(out_schema, "result")
def as_dict(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"result": with_total(df)}


list(as_dict(numbers))  # => ['result']


@pa.check_output(out_schema, lambda output: output[1])
def as_pair(df: pd.DataFrame) -> tuple[int, pd.DataFrame]:
    return len(df), with_total(df)


as_pair(numbers)[0]  # => 2

####################################################
## 3. check_io
####################################################


# check_io gives the input schemas by argument name, and the output schema
# with out.
@pa.check_io(df1=in_schema, df2=in_schema, out=out_schema)
def combine(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    summed = df1 + df2
    return summed.assign(total=summed["a"] + summed["b"])


combine(numbers, numbers)["total"].tolist()  # => [3.0, 7.0]

# out can also be a list of (obj_getter, schema) pairs for many outputs.
# @pa.check_io(out=[(0, schema_a), ("key", schema_b)])

####################################################
## 4. Validation options
####################################################


# Each decorator takes the options of validate(): head, tail, sample,
# random_state, lazy, and inplace.
@pa.check_input(in_schema, lazy=True)
def lazy_input(df: pd.DataFrame) -> int:
    return len(df)


try:
    lazy_input(pd.DataFrame({"a": [-1, -2], "b": ["x", "y"]}))
except pa.errors.SchemaErrors as errors:
    len(errors.schema_errors)  # => 2


# head=1 validates only the first row. Use it to check a large DataFrame faster.
@pa.check_input(in_schema, head=1)
def first_row_only(df: pd.DataFrame) -> int:
    return len(df)


first_row_only(pd.concat([numbers, negative]))  # => 3

####################################################
## 5. check_types with DataFrame models
####################################################


class InputModel(pa.DataFrameModel):
    a: Series[int] = pa.Field(ge=0)
    b: Series[float]


class OutputModel(InputModel):
    total: Series[float]


# check_types validates each argument and the return value that has a
# DataFrame[Model] type hint.
# For mypy, a plain pd.DataFrame is not a DataFrame[Model]. Thus the calls
# below need an ignore comment.
@pa.check_types
def typed_total(df: DataFrame[InputModel]) -> DataFrame[OutputModel]:
    return df.assign(total=df["a"] + df["b"])  # type: ignore[return-value]


typed = typed_total(numbers)  # type: ignore[arg-type]
typed["total"].tolist()  # => [1.5, 3.5]
try:
    typed_total(negative)  # type: ignore[arg-type]
except pa.errors.SchemaError as error:
    error.reason_code  # => <SchemaErrorReason.DATAFRAME_CHECK: 'dataframe_check'>


# check_types also takes the validation options. lazy=True collects all the
# errors of one argument.
@pa.check_types(lazy=True)
def lazy_typed(df: DataFrame[InputModel]) -> int:
    return len(df)


lazy_typed(DataFrame[InputModel](numbers))  # => 2

####################################################
## 6. Unions and collections
####################################################


class Zeros(pa.DataFrameModel):
    a: Series[int] = pa.Field(eq=0)


class Ones(pa.DataFrameModel):
    a: Series[int] = pa.Field(eq=1)


# For a Union, the data must pass one of the schemas.
@pa.check_types
def zeros_or_ones(df: DataFrame[Zeros] | DataFrame[Ones]) -> int:
    return int(df["a"].sum())


ones_sum = zeros_or_ones(pd.DataFrame({"a": [1, 1]}))  # type: ignore[arg-type]
ones_sum  # => 2
try:
    zeros_or_ones(pd.DataFrame({"a": [0, 1]}))  # type: ignore[arg-type]
except pa.errors.SchemaErrors as errors:
    type(errors).__name__  # => 'SchemaErrors'


# Tuples, lists, and dicts of DataFrames are validated item by item.
@pa.check_types
def first_of(dfs: tuple[DataFrame[Zeros], DataFrame[Ones]]) -> DataFrame[Zeros]:
    return dfs[0]


pair = (pd.DataFrame({"a": [0]}), pd.DataFrame({"a": [1]}))
first = first_of(pair)  # type: ignore[arg-type]
first.shape  # => (1, 1)


# with_pydantic=True also validates the other arguments with pydantic.
@pa.check_types(with_pydantic=True)
def repeat(df: DataFrame[Zeros], times: int) -> int:
    return len(df) * times


# pydantic converts the string "3" to the int 3.
repeated = repeat(pd.DataFrame({"a": [0, 0]}), "3")  # type: ignore[arg-type]
repeated  # => 6

####################################################
## 7. Methods and coroutines
####################################################


# The decorators work on methods, class methods, static methods, and async
# functions.
class Pipeline:
    @pa.check_input(in_schema, "df")
    def run(self, df: pd.DataFrame) -> int:
        return len(df)

    @staticmethod
    @pa.check_io(df=in_schema, out=in_schema)
    def passthrough(df: pd.DataFrame) -> pd.DataFrame:
        return df


Pipeline().run(df=numbers)  # => 2
Pipeline.passthrough(numbers).shape  # => (2, 2)


@pa.check_types
async def load(df: DataFrame[Zeros]) -> DataFrame[Zeros]:
    return df


loaded = asyncio.run(load(pd.DataFrame({"a": [0]})))  # type: ignore[arg-type]
loaded.shape  # => (1, 1)

# The decorators also validate polars and pyspark data with the matching
# schemas (see core_polars.py and core_pyspark.py).

####################################################
## 8. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/decorators.html
# - Decorators guide: https://pandera.readthedocs.io/en/v0.36.0/decorators.html

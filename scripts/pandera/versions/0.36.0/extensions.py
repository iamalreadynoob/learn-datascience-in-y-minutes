"""Learn pandera Extensions in Y minutes.

Module: pandera 0.36.0
Part:   Extensions (pandera.extensions)

pandera.extensions adds your own check functions to the Check class. A
registered check has a name and statistics, so that you can use it in a
DataFrameModel Field, save it to YAML, and make data from it.

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1
"""

from typing import ClassVar

import pandas as pd
import pandera.pandas as pa
from pandera import extensions
from pandera.api.extensions import CheckType

####################################################
## 1. Register a vectorized check
####################################################


# pandera.extensions has no type hints. Thus mypy needs an ignore comment on
# each decorator.
# register_check_method() adds the function to the Check class. The first
# argument is the Series or the DataFrame. The statistics are keyword-only
# arguments. statistics names them, so that pandera can save the check.
@extensions.register_check_method(statistics=["min_value", "max_value"])  # type: ignore[untyped-decorator]
def is_between(pandas_obj: pd.Series, *, min_value: int, max_value: int) -> pd.Series:
    return (min_value <= pandas_obj) & (pandas_obj <= max_value)


between_check = pa.Check.is_between(min_value=1, max_value=10)
between_check  # => <Check is_between: is_between(min_value=1, max_value=10)>
between_check.statistics  # => {'min_value': 1, 'max_value': 10}

schema = pa.DataFrameSchema({"col": pa.Column(int, between_check)})
schema.validate(pd.DataFrame({"col": [1, 5, 10]})).shape  # => (3, 1)
try:
    schema.validate(pd.DataFrame({"col": [0, 5]}))
except pa.errors.SchemaError as error:
    error.failure_cases["failure_case"].tolist()  # => [0]

####################################################
## 2. Element-wise and groupby checks
####################################################


# check_type sets how pandera calls the function: "vectorized" (the
# default), "element_wise", or "groupby". CheckType has the same values.
list(CheckType)  # => [<CheckType.VECTORIZED: 1>, <CheckType.ELEMENT_WISE: 2>,
#                     <CheckType.GROUPBY: 3>]


# An element-wise check gets one value.
@extensions.register_check_method(statistics=["val"], check_type="element_wise")  # type: ignore[untyped-decorator]
def is_not(element: object, *, val: object) -> bool:
    return element != val


pa.DataFrameSchema({"col": pa.Column(int, pa.Check.is_not(val=0))}).validate(
    pd.DataFrame({"col": [1, 2]}),
).shape  # => (2, 1)


# A groupby check gets a dict of groups. Give groupby when you use the check.
@extensions.register_check_method(  # type: ignore[untyped-decorator]
    statistics=["group_a", "group_b"],
    check_type=CheckType.GROUPBY,
)
def mean_a_gt_b(groups: dict[str, pd.Series], *, group_a: str, group_b: str) -> bool:
    return bool(groups[group_a].mean() > groups[group_b].mean())


grouped = pd.DataFrame({"values": [20, 10, 1, 15], "groups": list("xxyy")})
group_schema = pa.DataFrameSchema(
    {
        "values": pa.Column(
            int,
            pa.Check.mean_a_gt_b(group_a="x", group_b="y", groupby="groups"),
        ),
        "groups": pa.Column(str),
    },
)
group_schema.validate(grouped).shape  # => (4, 2)

####################################################
## 3. supported_types and DataFrame checks
####################################################


# supported_types limits the data types that the check accepts. The default
# is a pandas Series or DataFrame.
@extensions.register_check_method(supported_types=pd.DataFrame)  # type: ignore[untyped-decorator]
def is_small(df: pd.DataFrame) -> bool:
    return sum(df.shape) < 1000


@extensions.register_check_method(statistics=["col_a", "col_b"])  # type: ignore[untyped-decorator]
def col_mean_a_gt_b(df: pd.DataFrame, *, col_a: str, col_b: str) -> bool:
    return bool(df[col_a].mean() > df[col_b].mean())


frame_schema = pa.DataFrameSchema(
    checks=[pa.Check.is_small(), pa.Check.col_mean_a_gt_b(col_a="b", col_b="a")],
)
frame_schema.validate(pd.DataFrame({"a": [1, 2], "b": [3, 4]})).shape  # => (2, 2)

####################################################
## 4. Registered checks in a DataFrameModel
####################################################


# A registered check is a Field argument. A dict gives the keyword arguments.
# In the Config class, each unknown name is a registered DataFrame check.
class Ranges(pa.DataFrameModel):
    a: int = pa.Field(is_between={"min_value": 0, "max_value": 10})
    b: int

    class Config:
        is_small = ()
        col_mean_a_gt_b: ClassVar[dict[str, str]] = {"col_a": "b", "col_b": "a"}


Ranges.validate(pd.DataFrame({"a": [1, 2], "b": [3, 4]})).shape  # => (2, 2)
[check.name for check in Ranges.to_schema().checks]  # => ['is_small',
#     'col_mean_a_gt_b']

####################################################
## 5. Strategies and constraints for data synthesis
####################################################

# strategy gives a hypothesis strategy for the check, so that example()
# can make valid data. constraint is the newer way: it returns a
# FieldConstraints value. See data_synthesis_strategies.py.
#
# @extensions.register_check_method(statistics=["value"], strategy=equals_strategy)
# def custom_equals(pandas_obj, *, value):
#     return pandas_obj == value

####################################################
## 6. Built-in checks for a new backend
####################################################

# register_builtin_check() adds the implementation of a built-in check (for
# example greater_than) for one more data type. pandera reads the data type
# from the annotation of the first argument. Use it when you write a backend
# for a new DataFrame library. register_builtin_hypothesis() does the same
# for a Hypothesis.
#
# from pandera.extensions import register_builtin_check
#
# @register_builtin_check(aliases=["gt"], error="greater_than({min_value})")
# def greater_than(data: MyFrame, min_value) -> MyFrame:
#     ...


# register_check_statistics() is a decorator for the classmethods of a Check
# subclass. It saves the arguments of the method in check.statistics.
class MyCheck(pa.Check):
    @classmethod
    @extensions.register_check_statistics(["limit"])  # type: ignore[untyped-decorator,no-untyped-call]
    def below(cls, limit: int) -> pa.Check:
        return cls(lambda s: s < limit, name="below")


MyCheck.below(5).statistics  # => {'limit': 5}

####################################################
## 7. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/extensions.html
# - Extensions guide: https://pandera.readthedocs.io/en/v0.36.0/extensions.html

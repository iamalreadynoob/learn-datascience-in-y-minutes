"""Learn pandera Core: Checks in Y minutes.

Module: pandera 0.36.0
Part:   Core (Checks)

A Check is a rule that the data must pass. pandera has built-in checks for
ranges, sets, and strings, and you can write your own check function.
Hypothesis runs a statistical test on the data.

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1 scipy==1.18.1
"""

import re
import warnings

import pandas as pd
import pandera.pandas as pa
from pandera.api.base.checks import BaseCheck
from scipy import stats

numbers = pd.DataFrame({"x": [1, 2, 3, 4]})
words = pd.DataFrame({"code": ["ab-1", "ab-2", "cd-3"]})


def passes(check: pa.Check, data: pd.DataFrame) -> bool:
    """Return True if each column of data passes the check."""
    column = data.columns[0]
    try:
        pa.DataFrameSchema({column: pa.Column(checks=check)}).validate(data)
    except pa.errors.SchemaError:
        return False
    return True


####################################################
## 1. Built-in comparison checks
####################################################

# Each built-in check is a classmethod of Check. Most have a short alias.
pa.Check.equal_to(1)  # => <Check equal_to: equal_to(1)>
pa.Check.eq(1)  # => <Check equal_to: equal_to(1)>
pa.Check.not_equal_to(0)  # => <Check not_equal_to: not_equal_to(0)>
pa.Check.ne(0)  # => <Check not_equal_to: not_equal_to(0)>
pa.Check.greater_than(0)  # => <Check greater_than: greater_than(0)>
pa.Check.gt(0)  # => <Check greater_than: greater_than(0)>
pa.Check.greater_than_or_equal_to(1)  # => <Check greater_than_or_equal_to:
#                                          greater_than_or_equal_to(1)>
pa.Check.ge(1)  # => <Check greater_than_or_equal_to: greater_than_or_equal_to(1)>
pa.Check.less_than(5)  # => <Check less_than: less_than(5)>
pa.Check.lt(5)  # => <Check less_than: less_than(5)>
pa.Check.less_than_or_equal_to(4)  # => <Check less_than_or_equal_to:
#                                       less_than_or_equal_to(4)>
pa.Check.le(4)  # => <Check less_than_or_equal_to: less_than_or_equal_to(4)>

passes(pa.Check.gt(0), numbers)  # => True
passes(pa.Check.lt(4), numbers)  # => False

####################################################
## 2. Built-in range and set checks
####################################################

# in_range() includes both ends by default. include_min and include_max
# exclude an end. between() is an alias of in_range().
passes(pa.Check.in_range(1, 4), numbers)  # => True
passes(pa.Check.in_range(1, 4, include_max=False), numbers)  # => False
pa.Check.in_range(min_value=0, max_value=10)  # => <Check in_range: in_range(0, 10)>
pa.Check.between(1, 4, include_min=False)  # => <Check in_range: in_range(1, 4)>

# isin() allows only the listed values. notin() forbids them.
passes(pa.Check.isin([1, 2, 3, 4, 5]), numbers)  # => True
passes(pa.Check.notin([4]), numbers)  # => False
pa.Check.isin(allowed_values=[1, 2])  # => <Check isin: isin([1, 2])>
pa.Check.notin(forbidden_values=[0])  # => <Check notin: notin([0])>

# unique_values_eq() passes if the set of unique values is exactly this set.
passes(pa.Check.unique_values_eq([1, 2, 3, 4]), numbers)  # => True

####################################################
## 3. Built-in string checks
####################################################

# str_matches() uses re.match (from the start). str_contains() uses
# re.search (anywhere in the string).
passes(pa.Check.str_matches(r"[a-z]{2}-\d"), words)  # => True
passes(pa.Check.str_contains("-"), words)  # => True
passes(pa.Check.str_matches(re.compile("ab")), words)  # => False

passes(pa.Check.str_startswith("ab"), words)  # => False
passes(pa.Check.str_startswith("ab"), words.head(2))  # => True
passes(pa.Check.str_endswith("-3"), words.tail(1))  # => True

# str_length() takes min_value, max_value, or exact_value.
passes(pa.Check.str_length(min_value=2, max_value=4), words)  # => True
passes(pa.Check.str_length(exact_value=4), words)  # => True
pa.Check.str_length(2, 4)  # => <Check str_length: str_length(2, 4)>

####################################################
## 4. Custom check functions
####################################################

# A custom check gets the full Series. It returns a bool or a Series of bools.
is_even = pa.Check(lambda s: s % 2 == 0, name="is_even")
passes(is_even, numbers)  # => False
is_even  # => <Check is_even>

# A check that returns one bool tests the full column.
mean_ok = pa.Check(lambda s: s.mean() > 2)
passes(mean_ok, numbers)  # => True

# element_wise=True calls the function once for each value. It is slower.
passes(pa.Check(lambda value: value > 0, element_wise=True), numbers)  # => True

# Extra keyword arguments go to the check function.
multiple_of = pa.Check(lambda s, base: s % base == 0, base=1)
passes(multiple_of, numbers)  # => True

# error sets the error message. n_failure_cases limits the reported values.
limited = pa.Check(lambda s: s < 2, error="x is too large", n_failure_cases=1)
try:
    pa.DataFrameSchema({"x": pa.Column(int, limited)}).validate(numbers)
except pa.errors.SchemaError as error:
    error.failure_cases["failure_case"].tolist()  # => [2]
    str(error)  # => "Column 'x' failed element-wise validator number 0: <Check
    #                <lambda>: x is too large> failure cases: 2"

# title and description document the check.
documented = pa.Check.gt(0, title="Positive", description="Counts are never negative.")
documented.title  # => 'Positive'

####################################################
## 5. Null values and warnings
####################################################

# ignore_na=True (the default) removes the null values before the check.
with_null = pd.DataFrame({"x": [1.0, None]})
not_null = pa.Check(lambda s: s.notna())
schema_ignore = pa.DataFrameSchema({"x": pa.Column(float, not_null, nullable=True)})
schema_ignore.validate(with_null).shape  # => (2, 1)

# ignore_na=False gives the null values to the check function.
keep_na = pa.Check(lambda s: s.notna(), ignore_na=False)
passes(keep_na, with_null)  # => False

# raise_warning=True gives a SchemaWarning, not a SchemaError.
soft = pa.Check.lt(3, raise_warning=True)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    pa.DataFrameSchema({"x": pa.Column(int, soft)}).validate(numbers)
caught[0].category  # => <class 'pandera.errors.SchemaWarning'>

####################################################
## 6. Group checks
####################################################

# groupby splits the column by the values of other columns. The check
# function then gets a dict that maps each group to a Series.
heights = pd.DataFrame({"height": [5.6, 6.4, 4.0, 7.1], "group": ["A", "B", "A", "B"]})
by_group = pa.Check(lambda g: g["A"].mean() < g["B"].mean(), groupby="group")
heights_schema = pa.DataFrameSchema(
    {"height": pa.Column(float, by_group), "group": pa.Column(str)},
)
heights_schema.validate(heights).shape  # => (4, 2)

# groups limits the dict to some groups.
only_a = pa.Check(lambda g: list(g) == ["A"], groupby="group", groups=["A"])
only_a_schema = heights_schema.update_column("height", checks=only_a)
only_a_schema.validate(heights).shape  # => (4, 2)

####################################################
## 7. DataFrame-level (wide) checks
####################################################

# A check in DataFrameSchema(checks=...) gets the full DataFrame. It returns
# a bool, a Series of bools (one for each row), or a DataFrame of bools.
ranges = pd.DataFrame({"low": [1, 2], "high": [3, 1]})
low_le_high = pa.Check(lambda df: df["low"] <= df["high"])
try:
    pa.DataFrameSchema(checks=low_le_high).validate(ranges)
except pa.errors.SchemaError as error:
    error.failure_cases.to_dict("list")  # => {'column': ['low', 'high'], 'index': [1,
    #                                         1], 'failure_case': [2, 1]}

# element_wise=True at the DataFrame level gets one row as a Series.
row_check = pa.Check(lambda row: row["low"] < 10, element_wise=True)
pa.DataFrameSchema(checks=row_check).validate(ranges).shape  # => (2, 2)

####################################################
## 8. Advanced check arguments
####################################################

# statistics are the values of a built-in check. Serialization uses them.
pa.Check.in_range(0, 10).statistics  # => {'min_value': 0, 'max_value': 10,
#                                         'include_min': True, 'include_max': True}

# determined_by_unique=True tells that only the unique values matter. Then
# pandera can check a large MultiIndex faster.
pa.Check(lambda s: s > 0, determined_by_unique=True).determined_by_unique  # => True

# native=False is only for the Narwhals backend (see narwhals_backend.py).
# strategy and constraint help to make data (see data_synthesis_strategies.py).

# BaseCheck keeps the registry of the built-in checks.
BaseCheck.is_builtin_check("str_length")  # => True
pa.Check.gt(0).registry_name  # => 'greater_than'

# Check.register_builtin_check_fn() is in extensions.py.
# The xarray checks (has_dims, dim_size, ndim, has_coords, has_attrs,
# has_encoding, is_monotonic, no_duplicates_in_coord, cf_units,
# cf_standard_name, cf_has_standard_names, cf_has_cell_methods) are in
# xarray_part.py.

####################################################
## 9. Hypothesis: statistical tests
####################################################

# two_sample_ttest() compares the means of two groups. relationship is
# "equal" (the default), "not_equal", "greater_than", or "less_than".
people = pd.DataFrame(
    {"height": [6.5, 7.0, 6.1, 5.1, 4.0, 4.5], "sex": ["M", "M", "M", "F", "F", "F"]},
)
taller = pa.Hypothesis.two_sample_ttest(
    sample1="M",
    sample2="F",
    groupby="sex",
    relationship="greater_than",
    alpha=0.05,
    equal_var=True,
)
taller  # => <Check two_sample_ttest: failed two sample ttest between 'M' and 'F'>
sex_schema = pa.DataFrameSchema(
    {"height": pa.Column(float, taller), "sex": pa.Column(str)},
)
sex_schema.validate(people).shape  # => (6, 2)

# one_sample_ttest() compares the mean with popmean.
mean_five = pa.Hypothesis.one_sample_ttest(popmean=5.5, alpha=0.05)
passes(mean_five, people[["height"]])  # => True

# Hypothesis.RELATIONSHIPS lists the relationship names.
sorted(pa.Hypothesis.RELATIONSHIPS)  # => ['equal', 'greater_than', 'less_than',
#                                         'not_equal']


# A custom Hypothesis: test returns (statistic, p-value). relationship gets
# them and returns True if the data passes. samples selects the groups.
def custom_relationship(stat: float, pvalue: float, alpha: float = 0.01) -> bool:
    return bool(pvalue / 2 < alpha and stat > 0)


custom = pa.Hypothesis(
    test=stats.ttest_ind,
    samples=["M", "F"],
    groupby="sex",
    relationship=custom_relationship,
    test_kwargs={"equal_var": True},
    relationship_kwargs={"alpha": 0.05},
    name="m_taller_than_f",
)
sex_schema.update_column("height", checks=custom).validate(people).shape  # => (6, 2)

####################################################
## 10. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/core.html
# - Checks: https://pandera.readthedocs.io/en/v0.36.0/checks.html
# - Hypothesis testing: https://pandera.readthedocs.io/en/v0.36.0/hypothesis.html

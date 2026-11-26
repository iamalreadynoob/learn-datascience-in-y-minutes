"""Learn pandera Errors in Y minutes.

Module: pandera 0.36.0
Part:   Errors (pandera.errors)

pandera.errors has the exceptions and the warning of pandera. SchemaError
tells about one failure. SchemaErrors collects all the failures of a lazy
validation. Catch them to log, report, or repair bad data.

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1
"""

import pickle
import warnings

import pandas as pd
import pandera.pandas as pa
from pandera.errors import (
    BackendNotFoundError,
    BaseStrategyOnlyError,
    FailureCaseMetadata,
    ParserError,
    ParserSourceError,
    ParserTargetError,
    PysparkSchemaError,
    ReducedPickleExceptionBase,
    SchemaDefinitionError,
    SchemaError,
    SchemaErrorReason,
    SchemaErrors,
    SchemaInitError,
    SchemaWarning,
    SynthesisBackendNotFoundError,
)

schema = pa.DataFrameSchema(
    {
        "color": pa.Column(str, pa.Check.isin(["red", "green", "blue"])),
        "length": pa.Column(int, pa.Check.gt(10)),
    },
    name="Shapes",
)
shapes = pd.DataFrame({"color": ["red", "purple", "green"], "length": [4, 15, 39]})

####################################################
## 1. SchemaError: the first failure
####################################################

# Without lazy=True, validate() raises SchemaError at the first failure.
try:
    schema.validate(shapes)
except SchemaError as error:
    first_error = error

str(first_error)  # => "Column 'color' failed element-wise validator number 0:
#                      isin(['red', 'green', 'blue']) failure cases: purple"

# The attributes tell what failed.
first_error.reason_code  # => <SchemaErrorReason.DATAFRAME_CHECK: 'dataframe_check'>
first_error.column_name  # => 'color'
first_error.check  # => <Check isin: isin(['red', 'green', 'blue'])>
first_error.check_index  # => 0
first_error.schema  # => <Schema Column(name=color, type=DataType(string[python]))>
first_error.data.shape  # => (3, 2)
first_error.check_output.tolist()  # => [True, False, True]
first_error.failure_cases.to_dict("list")  # => {'index': [1], 'failure_case':
#                                               ['purple']}

# A parser failure sets parser, parser_index, and parser_output instead.
first_error.parser is None  # => True

####################################################
## 2. SchemaErrors: all the failures
####################################################

# With lazy=True, validate() runs all the checks. Then it raises SchemaErrors.
try:
    schema.validate(shapes, lazy=True)
except SchemaErrors as errors:
    all_errors = errors

# schema_errors is the list of SchemaError objects.
[e.column_name for e in all_errors.schema_errors]  # => ['color', 'length']

# error_counts counts the errors for each reason.
dict(all_errors.error_counts)  # => {'DATAFRAME_CHECK': 2}

# failure_cases is a DataFrame with one row for each failed value. Its
# columns are schema_context, column, check, check_number, failure_case, and
# index.
print(all_errors.failure_cases[["column", "check", "failure_case", "index"]])
# prints:
#    column                           check failure_case  index
# 0   color  isin(['red', 'green', 'blue'])       purple      1
# 1  length                greater_than(10)            4      0

# message is a dict: "SCHEMA" or "DATA", then the reason, then the errors.
# str(errors) is the same report as JSON.
list(all_errors.message)  # => ['DATA']
all_errors.message["DATA"]["DATAFRAME_CHECK"][1]  # => {'schema': 'Shapes', 'column':
#                                                      'length', 'check':
#                                                      'greater_than(10)', 'error':
#                                                      "Column 'length' failed
#                                                      element-wise validator number 0:
#                                                      greater_than(10) failure cases:
#                                                      4"}

# schema and data are the schema and the data that you validated.
all_errors.schema.name  # => 'Shapes'
all_errors.data.shape  # => (3, 2)

####################################################
## 3. Reason codes
####################################################

# SchemaErrorReason has one value for each kind of failure.
len(SchemaErrorReason)  # => 21
SchemaErrorReason.WRONG_DATATYPE  # => <SchemaErrorReason.WRONG_DATATYPE: 'wrong_dtype'>
missing = "column_not_in_dataframe"
SchemaErrorReason(missing)  # => <SchemaErrorReason.COLUMN_NOT_IN_DATAFRAME:
#                                                  'column_not_in_dataframe'>

# A missing column is a SCHEMA error.
try:
    schema.validate(shapes.drop(columns="length"))
except SchemaError as error:
    error.reason_code  # => <SchemaErrorReason.COLUMN_NOT_IN_DATAFRAME:
    #                       'column_not_in_dataframe'>

####################################################
## 4. Errors in the schema definition
####################################################

# SchemaInitError: the schema arguments are not valid.
try:
    pa.DataFrameSchema({"a": pa.Column(int)}, strict="sometimes")
except SchemaInitError as error:
    str(error)  # => "strict parameter must equal either `True`, `False`, or
    #                `'filter'`."

# SchemaDefinitionError: the schema cannot validate this data.
dropper = pa.DataFrameSchema({"a": pa.Column(int)}, drop_invalid_rows=True)
try:
    dropper.validate(pd.DataFrame({"a": [1]}))
except SchemaDefinitionError as error:
    str(error)  # => 'When drop_invalid_rows is True, lazy must be set to True.'

####################################################
## 5. SchemaWarning
####################################################

# SchemaWarning is a UserWarning. A check with raise_warning=True gives it.
soft = pa.DataFrameSchema(
    {"length": pa.Column(int, pa.Check.gt(10, raise_warning=True))},
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    soft.validate(shapes)
issubclass(SchemaWarning, UserWarning)  # => True
caught[0].category  # => <class 'pandera.errors.SchemaWarning'>

# Use the warnings filter to turn the warnings into errors in tests.
# warnings.simplefilter("error", SchemaWarning)

####################################################
## 6. Pickle the errors
####################################################

# SchemaError and SchemaErrors inherit from ReducedPickleExceptionBase. Pickle
# keeps the large attributes (data, failure_cases) only as strings.
issubclass(SchemaErrors, ReducedPickleExceptionBase)  # => True
# multiprocessing and joblib pickle the errors of a worker process. This
# example must use pickle to show it. Unpickle only the data that you trust,
# because pickle can run code.
# nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle
pickled = pickle.dumps(first_error)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    restored = pickle.loads(pickled)  # noqa: S301  # nosemgrep: python.lang.security.deserialization.pickle.avoid-pickle
type(restored.failure_cases)  # => <class 'str'>

# pickle.loads() gives a UserWarning about the lost state.
str(caught[0].message)[:40]  # => 'Pickling SchemaError does not preserve s'

####################################################
## 7. Other exceptions
####################################################

# The other exceptions come from other parts of pandera:
# - ParserError, ParserSourceError, ParserTargetError: a parser failed (see
#   parsers_and_derived_columns.py and decision_parsing.py).
# - BaseStrategyOnlyError, SynthesisBackendNotFoundError: data synthesis
#   problems (see data_synthesis_strategies.py).
# - BackendNotFoundError: no backend for this type of data.
# - PysparkSchemaError: a pyspark.sql validation problem (see core_pyspark.py).
# - FailureCaseMetadata: the NamedTuple that the backends use to make
#   SchemaErrors.
issubclass(ParserSourceError, ParserError)  # => True
issubclass(ParserTargetError, ParserError)  # => True
FailureCaseMetadata._fields  # => ('failure_cases', 'message', 'error_counts')
try:
    schema.get_backend([1, 2])
except BackendNotFoundError as error:
    type(error).__name__  # => 'BackendNotFoundError'
other_errors = (
    BaseStrategyOnlyError,
    SynthesisBackendNotFoundError,
    PysparkSchemaError,
)
all(issubclass(e, Exception) for e in other_errors)  # => True

####################################################
## 8. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/errors.html
# - Error reports: https://pandera.readthedocs.io/en/v0.36.0/error_report.html
# - Lazy validation: https://pandera.readthedocs.io/en/v0.36.0/lazy_validation.html

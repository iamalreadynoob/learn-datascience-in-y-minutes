"""Learn ydata_profiling.expectations_report in Y minutes.

Module: ydata-profiling 4.18.4
Part:   ydata_profiling.expectations_report

ydata_profiling.expectations_report changes the statistics of a report into
Great Expectations rules ("expectations"), for example "the column has no
missing values". Use it to start a data validation suite from a dataset that
you trust. It needs great_expectations before 1.0.

Install:
    pip install ydata-profiling==4.18.4
    pip install "setuptools<82"
"""

import os
import warnings
from collections.abc import Callable

# Stop the anonymous usage data. Hide the DeprecationWarning of the old name.
os.environ["YDATA_PROFILING_NO_ANALYTICS"] = "True"
warnings.filterwarnings("ignore", message=r"\s*`import ydata_profiling`")

import pandas as pd
from ydata_profiling import ProfileReport
from ydata_profiling.expectations_report import ExpectationHandler, ExpectationsReport
from ydata_profiling.model import expectation_algorithms

df = pd.DataFrame(
    {
        "id": range(1, 9),
        "city": ["Oslo", "Rome", "Oslo", "Lima", "Rome", "Rome", "Oslo", "Lima"],
        "day": pd.date_range("2024-01-01", periods=8),
    },
)
profile = ProfileReport(df, title="Customer data", progress_bar=False)
description = profile.get_description()

####################################################
## 1. to_expectation_suite()
####################################################

# ProfileReport inherits to_expectation_suite() from ExpectationsReport.
issubclass(ProfileReport, ExpectationsReport)  # => True

# to_expectation_suite(suite_name=None, data_context=None, save_suite=True,
#                      run_validation=True, build_data_docs=True, handler=None)
#
# suite_name: the default is the slug of the title ("customer-data").
# data_context: the default is ge.data_context.DataContext() in the folder.
# save_suite: save the suite as JSON in the data context.
# run_validation: validate the DataFrame with the new suite.
# build_data_docs: build the HTML data docs and open them in the browser.
# handler: the ExpectationHandler that makes the expectations (see below).
#
# It uses ge.dataset.PandasDataset. great_expectations 1.0 removed it, thus
# install "great_expectations<1.0" to use this method.
#
# suite = profile.to_expectation_suite(
#     suite_name="customers",
#     run_validation=False,
#     build_data_docs=False,
# )

# Without great_expectations, the method raises an error:
# profile.to_expectation_suite()
# Raises ImportError: Please install great expectations before using the
# expectation functionality

####################################################
## 2. ExpectationHandler
####################################################

# ExpectationHandler(typeset) maps each column type to expectation functions.
# Like a summarizer, each type also gets the functions of its parent types.
handler = ExpectationHandler(profile.typeset)
categorical_steps = handler.mapping["Categorical"]
[step.__name__ for step in categorical_steps]  # => ['generic_expectations',
#                                                   'categorical_expectations']
datetime_steps = handler.mapping["DateTime"]
[step.__name__ for step in datetime_steps]  # => ['generic_expectations',
#                                                'datetime_expectations']


# A small object that records the expectation calls. It shows the rules
# without great_expectations. A real batch is a ge.dataset.PandasDataset.
class RecordingBatch:
    """Record each expectation method that the handler calls."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.arguments: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def __getattr__(self, name: str) -> Callable[..., None]:
        def record(*args: object, **kwargs: object) -> None:
            self.calls.append(name)
            self.arguments.append((args, kwargs))

        return record


# handle(dtype, name, summary, batch) calls the functions of the type.
city_batch = RecordingBatch()
city_stats = description.variables["city"]
handler.handle("Categorical", "city", city_stats, city_batch)
city_batch.calls  # => ['expect_column_to_exist',
#                       'expect_column_values_to_not_be_null',
#                       'expect_column_values_to_be_in_set']

# arguments keeps the arguments of each call: here, the column name.
city_batch.arguments[0]  # => (('city',), {})

day_batch = RecordingBatch()
handler.handle("DateTime", "day", description.variables["day"], day_batch)
day_batch.calls[-2:]  # => ['expect_column_values_to_be_unique',
#                           'expect_column_values_to_be_between']

####################################################
## 3. The expectation functions
####################################################

# ydata_profiling.model.expectation_algorithms has one function for each type.
# Each takes (name, summary, batch) and returns the same three values.

# generic_expectations: the column exists. If it has no missing values, it
# is not null. If all values are unique, it is unique.
id_batch = RecordingBatch()
id_stats = description.variables["id"]
expectation_algorithms.generic_expectations("id", id_stats, id_batch)
id_batch.calls  # => ['expect_column_to_exist',
#                     'expect_column_values_to_not_be_null',
#                     'expect_column_values_to_be_unique']

# categorical_expectations: the values are in the set of the categories, if
# there are fewer than 10 categories, or fewer than 20% distinct values.
# numeric_expectations: the type, the monotonic order, and the min and max.
# It imports great_expectations, thus it needs the package.
# datetime_expectations: the min and max dates.
# file_expectations: the file exists.
# path_expectations, url_expectations, image_expectations: no expectations.

####################################################
## 4. References
####################################################

# - Great Expectations: https://docs.profiling.ydata.ai/4.18/integrations/great_expectations/
# - Source code: https://github.com/Data-Centric-AI-Community/fg-data-profiling/blob/4.18.4/src/ydata_profiling/expectations_report.py

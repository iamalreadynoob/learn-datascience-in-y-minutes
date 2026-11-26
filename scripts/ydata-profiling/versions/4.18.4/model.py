"""Learn ydata_profiling.model in Y minutes.

Module: ydata-profiling 4.18.4
Part:   ydata_profiling.model

ydata_profiling.model calculates the statistics of a report. The result is a
BaseDescription dataclass with the table statistics, the column statistics,
the correlations, the alerts, and the samples. Use it to read the values of a
report in code, for example in a data quality check.

Install:
    pip install ydata-profiling==4.18.4
    pip install "setuptools<82"
"""

import dataclasses
import os
import warnings
from datetime import datetime

# Stop the anonymous usage data. Hide the DeprecationWarning of the old name.
os.environ["YDATA_PROFILING_NO_ANALYTICS"] = "True"
warnings.filterwarnings("ignore", message=r"\s*`import ydata_profiling`")

import pandas as pd
from ydata_profiling import ProfileReport
from ydata_profiling.config import Settings
from ydata_profiling.model import BaseAnalysis, BaseDescription
from ydata_profiling.model.dataframe import preprocess
from ydata_profiling.model.describe import describe
from ydata_profiling.model.description import TimeIndexAnalysis
from ydata_profiling.model.duplicates import get_duplicates
from ydata_profiling.model.missing import get_missing_active
from ydata_profiling.model.pairwise import get_scatter_tasks
from ydata_profiling.model.sample import Sample, get_custom_sample, get_sample
from ydata_profiling.model.summarizer import ProfilingSummarizer
from ydata_profiling.model.summary import describe_1d
from ydata_profiling.model.table import get_table_stats
from ydata_profiling.model.typeset import ProfilingTypeSet

df = pd.DataFrame(
    {
        "age": [23, 35, 31, 52, 46, 35, 28, 61],
        "city": ["Oslo", "Rome", "Oslo", "Lima", "Rome", "Rome", "Oslo", None],
        "score": [7.5, 8.1, 6.9, 9.2, 5.4, 8.1, 7.0, 8.8],
    },
)
profile = ProfileReport(df, title="Customers", progress_bar=False)

####################################################
## 1. BaseDescription: the result of a report
####################################################

# get_description() and description_set return a BaseDescription.
description = profile.get_description()
isinstance(description, BaseDescription)  # => True

# BaseDescription is a dataclass with these fields.
field_names = [field.name for field in dataclasses.fields(BaseDescription)]
field_names  # => ['analysis', 'time_index_analysis', 'table', 'variables',
#                  'scatter', 'correlations', 'missing', 'alerts', 'package',
#                  'sample', 'duplicates']

# table: the statistics of the full DataFrame.
list(description.table)  # => ['n', 'n_var', 'memory_size', 'record_size',
#   'n_cells_missing', 'n_vars_with_missing', 'n_vars_all_missing',
#   'p_cells_missing', 'types', 'n_duplicates', 'p_duplicates']
description.table["p_cells_missing"]  # => np.float64(0.041666666666666664)

# variables: one dict of statistics for each column.
age_stats = description.variables["age"]
age_stats["type"]  # => 'Numeric'
age_stats["n_distinct"]  # => 7
age_stats["mean"]  # => np.float64(38.875)
age_stats["50%"]  # => 35.0
print(description.variables["city"]["value_counts_without_nan"])
# prints:
# city
# Oslo    3
# Rome    3
# Lima    1
# Name: count, dtype: Int64

# correlations: one DataFrame for each correlation method that is on.
print(description.correlations["auto"].round(2))
# prints:
#         age  city  score
# age    1.00  0.63   0.52
# city   0.63  1.00   0.63
# score  0.52  0.63   1.00

# missing: the missing value diagrams. scatter: the scatter plots (SVG text).
list(description.missing)  # => ['bar', 'matrix']
list(description.scatter["age"])  # => ['score', 'age']

# alerts: a list of Alert objects (see model_alerts.py).
len(description.alerts)  # => 5

# package: the version and the settings (as JSON) that made the report.
description.package["ydata_profiling_version"]  # => '4.18.4'

# sample: a list of Sample objects. duplicates: a DataFrame or None.
[sample.id for sample in description.sample]  # => ['head', 'tail']
len(description.duplicates)  # => 1

# dataclasses.asdict() changes the description into nested dicts.
sorted(dataclasses.asdict(description)) == sorted(field_names)  # => True

####################################################
## 2. BaseAnalysis and TimeIndexAnalysis
####################################################

# analysis: the title and the start and end time of the calculation.
description.analysis.title  # => 'Customers'
type(description.analysis.duration).__name__  # => 'timedelta'

# BaseAnalysis(title, date_start, date_end). duration is end minus start.
analysis = BaseAnalysis(
    "Demo",
    datetime(2024, 1, 1, 10, 0, 0),  # noqa: DTZ001
    datetime(2024, 1, 1, 10, 0, 3),  # noqa: DTZ001
)
analysis.duration  # => datetime.timedelta(seconds=3)

# time_index_analysis is None, except in time-series mode (tsmode=True).
description.time_index_analysis is None  # => True
time_index = TimeIndexAnalysis(n_series=1, length=60, start=1, end=60, period=1.0)
time_index  # => TimeIndexAnalysis(n_series=1, length=60, start=1, end=60,
#                                  period=1.0, frequency=None)

####################################################
## 3. describe(): calculate without a report
####################################################

# describe(config, df, summarizer, typeset, sample=None) is the function that
# ProfileReport calls. It needs a typeset and a summarizer.
config = Settings(progress_bar=False)
typeset = ProfilingTypeSet(config)
summarizer = ProfilingSummarizer(typeset)
direct = describe(config, df, summarizer, typeset)
direct.table["n"]  # => 8

# describe_1d(config, series, summarizer, typeset) describes one column.
age_summary = describe_1d(config, df["age"], summarizer, typeset)
(age_summary["type"], age_summary["mean"])  # => ('Numeric', np.float64(38.875))

####################################################
## 4. The steps of describe()
####################################################

# preprocess(config, df) renames a column "index" to "df_index".
renamed = preprocess(config, df.rename(columns={"age": "index"}))
list(renamed.columns)  # => ['df_index', 'city', 'score']

# get_table_stats(config, df, variable_stats) makes the table statistics.
table_stats = get_table_stats(config, df, direct.variables)
table_stats["types"]  # => {'Numeric': 2, 'Categorical': 1}

# get_duplicates(config, df, supported_columns) returns the metrics and the
# duplicate rows. duplicates.head=0 in the settings turns it off.
metrics, duplicate_rows = get_duplicates(config, df, ["age", "city", "score"])
metrics  # => {'n_duplicates': 1, 'p_duplicates': 0.125}

# get_sample(config, df) uses samples.head, samples.tail, and samples.random.
samples = get_sample(config, df)
[(sample.id, sample.name) for sample in samples]  # => [('head', 'First rows'),
#                                                       ('tail', 'Last rows')]

# get_custom_sample(sample) uses the sample= dict of ProfileReport.
custom = get_custom_sample({"name": "Mock", "data": df.head(1)})
(custom[0].id, custom[0].name, custom[0].caption)  # => ('custom', 'Mock', None)

# Sample is a pydantic model: id, data, name, and caption.
my_sample = Sample(id="mine", data=df.head(1), name="Mine", caption="One row")
my_sample.caption  # => 'One row'

# get_missing_active(config, table_stats) selects the missing value diagrams.
# A diagram is active only if enough columns have missing values.
list(get_missing_active(config, direct.table))  # => ['bar', 'matrix']

# get_scatter_tasks(config, continuous_variables) lists the scatter plots.
get_scatter_tasks(config, ["age", "score"])  # => [('age', 'age'), ('score', 'age'),
#                                                ('age', 'score'), ('score', 'score')]

# The functions are multimethods. They select the pandas or Spark version
# from the type of df. The pandas versions are in ydata_profiling.model.pandas.
type(get_table_stats).__name__  # => 'multimethod'

####################################################
## 5. References
####################################################

# - Accessing profile values: https://docs.profiling.ydata.ai/4.18/features/profile_values/
# - Concepts: https://docs.profiling.ydata.ai/4.18/getting-started/concepts/
# - Source code: https://github.com/Data-Centric-AI-Community/fg-data-profiling/tree/4.18.4/src/ydata_profiling/model

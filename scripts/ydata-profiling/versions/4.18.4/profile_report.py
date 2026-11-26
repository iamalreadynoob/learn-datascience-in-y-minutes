"""Learn ydata_profiling.profile_report in Y minutes.

Module: ydata-profiling 4.18.4
Part:   ydata_profiling.profile_report

ProfileReport is the main class of ydata-profiling. It calculates the
statistics of a DataFrame, keeps them in a cache, and exports them as HTML,
JSON, or Jupyter widgets. Use its arguments to select a preset, change the
settings, set the column types, or analyze time series.

Install:
    pip install ydata-profiling==4.18.4
    pip install "setuptools<82"
"""

import os
import tempfile
import warnings
from pathlib import Path

# Stop the anonymous usage data. Hide the DeprecationWarning of the old name.
os.environ["YDATA_PROFILING_NO_ANALYTICS"] = "True"
warnings.filterwarnings("ignore", message=r"\s*`import ydata_profiling`")

import numpy as np
import pandas as pd
from ydata_profiling import ProfileReport
from ydata_profiling.config import Settings

df = pd.DataFrame(
    {
        "age": [23, 35, 31, 52, 46, 35, 28, 61],
        "city": ["Oslo", "Rome", "Oslo", "Lima", "Rome", "Rome", "Oslo", None],
        "score": [7.5, 8.1, 6.9, 9.2, 5.4, 8.1, 7.0, 8.8],
        "member": [True, False, True, True, False, False, True, True],
    },
)

####################################################
## 1. Make a report
####################################################

# ProfileReport(df=None, minimal=False, tsmode=False, sortby=None,
#               sensitive=False, explorative=False, sample=None,
#               config_file=None, lazy=True, typeset=None, summarizer=None,
#               config=None, type_schema=None, **kwargs)
profile = ProfileReport(df, title="Customers", progress_bar=False)

# Each keyword argument that is not in the signature changes one setting.
# Thus title= and progress_bar= change profile.config.
profile.config.title  # => 'Customers'
profile.config.progress_bar  # => False

# lazy=True (the default) calculates nothing until you ask for a result.
# lazy=False builds the report structure immediately.
eager = ProfileReport(df, lazy=False, progress_bar=False)
eager.description_set.table["n"]  # => 8

# ProfileReport(None, lazy=False)  # Raises ValueError: Can init a not-lazy ...
# ProfileReport(df.iloc[0:0])  # Raises ValueError: DataFrame is empty. Please...

####################################################
## 2. Presets: minimal, explorative, sensitive
####################################################

# minimal=True loads config_minimal.yaml. It turns off the correlations, the
# missing value diagrams, the interactions, the samples, and the duplicates.
# Use it for large datasets.
minimal = ProfileReport(df, minimal=True, progress_bar=False)
minimal.config.missing_diagrams  # => {'bar': False, 'matrix': False, 'heatmap': False}
minimal.config.interactions.continuous  # => False

# explorative=True adds the analysis of URLs, paths, files, and images.
explorative = ProfileReport(df, explorative=True, progress_bar=False)
explorative.config.vars.url.active  # => True
explorative.config.memory_deep  # => True

# sensitive=True hides the samples and the duplicates. It also redacts the
# values of the categorical and text columns. Use it for private data.
sensitive = ProfileReport(df, sensitive=True, progress_bar=False)
sensitive.config.samples.head  # => 0
sensitive.config.vars.cat.redact  # => True

# config_file= loads the settings from a YAML file (see config.py).
# ProfileReport(df, minimal=True, config_file="my.yml")
# Raises ValueError: Arguments `config_file` and `minimal` are mutually exclusive.

# config= uses a Settings object that you made before.
custom = ProfileReport(df, config=Settings(title="From Settings", progress_bar=False))
custom.config.title  # => 'From Settings'

####################################################
## 3. Change the settings with keyword arguments
####################################################

# A dict changes only the keys that you give. The other keys keep the default.
# The quantiles must include 0.25 and 0.75, because the IQR uses them.
tuned = ProfileReport(
    df,
    progress_bar=False,
    vars={"num": {"quantiles": [0.25, 0.5, 0.75, 0.9]}},
    dataset={"description": "Demo data", "author": "Data team"},
    variables={"descriptions": {"age": "Age in years"}},
)
tuned_age = tuned.get_description().variables["age"]
[key for key in tuned_age if key.endswith("%")]  # => ['25%', '50%', '75%', '90%']
tuned.config.dataset.author  # => 'Data team'

# None turns off a group of settings ("shorthand").
# The groups are samples, correlations, missing_diagrams, duplicates, and
# interactions.
fast = ProfileReport(
    df,
    progress_bar=False,
    samples=None,
    correlations=None,
    missing_diagrams=None,
    duplicates=None,
    interactions=None,
)
fast_description = fast.get_description()
fast_description.correlations  # => {}
fast_description.missing  # => {}

# You can also change profile.config before the first result.
# Without a DataFrame, ProfileReport uses SparkSettings. Thus give config=.
later = ProfileReport(config=Settings(progress_bar=False))
later.config.interactions.targets = ["age"]
later.df = df[["age", "score"]].copy()
later.get_description().scatter["age"].keys()  # => dict_keys(['score', 'age'])

####################################################
## 4. Column types and custom samples
####################################################

# ProfileReport infers the type of each column with the visions package.
variables = profile.get_description().variables
column_types = {name: stats["type"] for name, stats in variables.items()}
column_types  # => {'age': 'Numeric', 'city': 'Categorical', 'score': 'Numeric',
#                   'member': 'Boolean'}

# type_schema= sets the type of some columns. The type names are not case
# sensitive: "numeric", "categorical", "boolean", "text", "datetime", ...
typed = ProfileReport(df, type_schema={"age": "categorical"}, progress_bar=False)
typed.get_description().variables["age"]["type"]  # => 'Categorical'

# sample= replaces the head and tail samples with your own rows.
# Use it to show synthetic rows instead of private rows.
mocked = ProfileReport(
    df,
    progress_bar=False,
    sample={"name": "Mock data", "caption": "Synthetic rows", "data": df.head(2)},
)
mocked_sample = mocked.description_set.sample[0]
(mocked_sample.id, mocked_sample.name)  # => ('custom', 'Mock data')

# typeset= and summarizer= replace the type inference and the statistics.
# See model_typeset.py and model_summarizer.py.

####################################################
## 5. Time series: tsmode and sortby
####################################################

# statsmodels 0.15 shows a FutureWarning in the stationarity test. Hide it.
warnings.filterwarnings("ignore", message="adfuller currently returns")

rng = np.random.default_rng(0)
steps = np.arange(60)
sales_df = pd.DataFrame(
    {
        "date": pd.date_range("2024-01-01", periods=60, freq="D")[::-1],
        "sales": (10 + 0.5 * steps + rng.normal(0, 0.5, 60))[::-1],
    },
)

# tsmode=True finds the numeric columns with autocorrelation and gives them
# the type "TimeSeries". sortby= sorts the rows by a column and makes it the
# index. Without sortby, the report sorts by the index.
ts_profile = ProfileReport(sales_df, tsmode=True, sortby="date", progress_bar=False)
ts_description = ts_profile.get_description()
ts_description.variables["sales"]["type"]  # => 'TimeSeries'
ts_description.variables["sales"]["stationary"]  # => False
ts_description.time_index_analysis.length  # => 60
ts_description.time_index_analysis.period  # => Timedelta('1 days 00:00:00')
ts_profile.df.index[0]  # => Timestamp('2024-01-01 00:00:00')

# type_schema={"sales": "timeseries"} sets the type without autocorrelation.

####################################################
## 6. Read the results
####################################################

# get_description() returns a BaseDescription (see model.py).
description = profile.get_description()
type(description).__name__  # => 'BaseDescription'
description.table["n_cells_missing"]  # => np.int64(1)

# get_duplicates() returns the duplicate rows and a count column.
print(profile.get_duplicates())
# prints:
#    age  city  score  member  # duplicates
# 0   35  Rome    8.1   False             2

# get_sample() has a bug in 4.18.4. Use description_set.sample.
# profile.get_sample()  # Raises TypeCheckError: the return value (list) is not a dict
sample_names = [sample.name for sample in profile.description_set.sample]
sample_names  # => ['First rows', 'Last rows']

# get_rejected_variables() returns the columns with an unsupported type.
mixed = df.assign(mixed=pd.Series([1, "a", 2.0, None, "b", 3, 4, 5]))
ProfileReport(mixed, progress_bar=False).get_rejected_variables()  # => {'mixed'}

# df_hash identifies the DataFrame. It starts with the hash version "2@".
profile.df_hash[:2]  # => '2@'

####################################################
## 7. Export the report
####################################################

# to_html() returns one HTML page. The html property is the same value.
profile.to_html()[:15]  # => '<!doctype html>'
profile.to_html() == profile.html  # => True

# to_json() returns the statistics as JSON. The json property is the same.
profile.to_json()[:15]  # => '{\n    "analysis'

with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)

    # to_file(output_file, silent=True) writes HTML or JSON.
    # silent=False also opens the file in the web browser.
    profile.to_file(folder / "report.html")
    profile.to_file(folder / "report.json")

    # Other extensions show a UserWarning and write HTML to a .html file.
    # profile.to_file(folder / "report.txt")  # Warns: Extension .txt not supported. ...

    # html={"inline": False} writes the CSS, JS, and images to a folder.
    web = ProfileReport(df, progress_bar=False, html={"inline": False})
    web.to_file(folder / "web.html")
    file_names = sorted(path.name for path in folder.iterdir())
    file_names  # => ['report.html', 'report.json', 'web.html', 'web_assets']

# In Jupyter, show the report in a cell. These need IPython and ipywidgets.
# profile.to_notebook_iframe()  # An iframe with the HTML report.
# profile.to_widgets()  # An interactive widget report.
# profile  # The last expression of a cell calls to_notebook_iframe().

####################################################
## 8. The cache
####################################################

# ProfileReport keeps the description, the report structure, and the
# rendered outputs. If you change the settings, clear the cache.
first_html = profile.to_html()
profile.config.html.navbar_show = False
profile.to_html() == first_html  # => True

# invalidate_cache(subset=None):
# "rendering" clears the HTML, JSON, and widgets.
# "report" also clears the report structure.
# None clears all, also the description.
profile.invalidate_cache("rendering")
profile.to_html() == first_html  # => False
# profile.invalidate_cache("all")  # Raises ValueError: 'subset' parameter ...

# The properties calculate their value once, then use the cache.
type(profile.description_set).__name__  # => 'BaseDescription'
type(profile.report).__name__  # => 'Root'
type(profile.typeset).__name__  # => 'ProfilingTypeSet'
type(profile.summarizer).__name__  # => 'ProfilingSummarizer'

####################################################
## 9. Methods from other parts
####################################################

# compare() makes one report from two reports (see compare_reports.py).
other = ProfileReport(df.tail(4), title="Tail", progress_bar=False)
comparison = profile.compare(other)
comparison.get_description().table["n"]  # => [8, 4]

# dumps(), loads(), dump(), and load() save the results (see serialize_report.py).
# to_expectation_suite() makes Great Expectations rules (see expectations_report.py).
# df.profile_report() is the same as ProfileReport(df) (see controller.py).

####################################################
## 10. References
####################################################

# - Source code: https://github.com/Data-Centric-AI-Community/fg-data-profiling/blob/4.18.4/src/ydata_profiling/profile_report.py
# - Quickstart: https://docs.profiling.ydata.ai/4.18/getting-started/quickstart/
# - Big data: https://docs.profiling.ydata.ai/4.18/features/big_data/
# - Sensitive data: https://docs.profiling.ydata.ai/4.18/features/sensitive_data/
# - Metadata: https://docs.profiling.ydata.ai/4.18/features/metadata/
# - Time series: https://docs.profiling.ydata.ai/4.18/features/time_series_datasets/
# - Caching: https://docs.profiling.ydata.ai/4.18/advanced_settings/caching/

"""Learn ydata-profiling in Y minutes.

Module: ydata-profiling 4.18.4
Part:   hello (basic usage)

ydata-profiling makes an exploratory data analysis report from a pandas
DataFrame with one line of code. The report shows the statistics, the alerts,
the correlations, and the missing values of each column. Use it to examine a
new dataset before you clean it or train a model.

Install:
    pip install ydata-profiling==4.18.4
    pip install "setuptools<82"
"""

import os
import tempfile
import warnings
from pathlib import Path

# ydata-profiling sends anonymous usage data when it makes a report.
# Set this environment variable to stop it.
os.environ["YDATA_PROFILING_NO_ANALYTICS"] = "True"

# 4.18.4 is the last release with the name ydata-profiling. The import shows a
# DeprecationWarning: "`import ydata_profiling` is deprecated ... install
# fg-data-profiling ... and use `import data_profiling` instead." Hide it here.
warnings.filterwarnings("ignore", message=r"\s*`import ydata_profiling`")

import pandas as pd
import ydata_profiling
from ydata_profiling import ProfileReport

####################################################
## 1. Install and import
####################################################

# The PyPI name is "ydata-profiling". The import name is "ydata_profiling".
ydata_profiling.__version__  # => '4.18.4'

# ydata_profiling 4.18.4 imports pkg_resources. setuptools 82 removed it.
# If the import raises ModuleNotFoundError: No module named 'pkg_resources',
# install "setuptools<82".

####################################################
## 2. Make a report
####################################################

df = pd.DataFrame(
    {
        "age": [23, 35, 31, 52, 46, 35, 28, 61],
        "city": ["Oslo", "Rome", "Oslo", "Lima", "Rome", "Rome", "Oslo", None],
        "score": [7.5, 8.1, 6.9, 9.2, 5.4, 8.1, 7.0, 8.8],
        "member": [True, False, True, True, False, False, True, True],
    },
)

# ProfileReport is the main class. It is lazy: it calculates nothing yet.
# progress_bar=False hides most of the progress bars.
profile = ProfileReport(df, title="Customers", progress_bar=False)

# The repr is empty, so that Jupyter does not print the object.
repr(profile)  # => ''

####################################################
## 3. Read the results
####################################################

# get_description() calculates the statistics and returns a BaseDescription.
description = profile.get_description()
description.table["n"]  # => 8
description.table["n_var"]  # => 4
description.table["types"]  # => {'Numeric': 2, 'Categorical': 1, 'Boolean': 1}

# Each column has a dict of statistics. "type" is the inferred type.
description.variables["age"]["type"]  # => 'Numeric'
description.variables["age"]["mean"]  # => np.float64(38.875)
description.variables["city"]["n_missing"]  # => np.int64(1)

# Alerts tell you about possible problems in the data.
alert_names = [alert.alert_type.name for alert in description.alerts]
alert_names  # => ['DUPLICATES', 'HIGH_CORRELATION', 'HIGH_CORRELATION',
#                  'HIGH_CORRELATION', 'HIGH_CORRELATION', 'MISSING']

# get_duplicates() returns the duplicate rows and their counts.
print(profile.get_duplicates())
# prints:
#    age  city  score  member  # duplicates
# 0   35  Rome    8.1   False             2

####################################################
## 4. Export the report
####################################################

# to_html() returns the full HTML page as a str.
profile.to_html()[:15]  # => '<!doctype html>'

# to_json() returns the statistics as a JSON str.
profile.to_json()[:15]  # => '{\n    "analysis'

# to_file() writes HTML or JSON. The file extension selects the format.
with tempfile.TemporaryDirectory() as tmp:
    report_path = Path(tmp) / "report.html"
    profile.to_file(report_path)
    report_path.exists()  # => True

# In Jupyter, show the report in the notebook:
# profile.to_notebook_iframe()
# profile.to_widgets()

####################################################
## 5. Next steps
####################################################

# - profile_report.py: ProfileReport options, presets, time series, export, cache.
# - controller.py: df.profile_report() and the ydata_profiling command.
# - compare_reports.py: Compare two or more reports (train and test data).
# - config.py: Settings, YAML files, environment variables, presets.
# - model.py: BaseDescription and the steps that calculate it.
# - model_alerts.py: The alerts (data quality problems) and their thresholds.
# - model_correlations.py: The correlation methods and matrices.
# - model_typeset.py: The type inference and type_schema.
# - model_summarizer.py: Add your own statistics with a summarizer.
# - report.py: The report structure, custom sections, and formatters.
# - visualisation.py: The plot functions and the plot settings.
# - serialize_report.py: Save and load the results of a report.
# - expectations_report.py: Make Great Expectations rules from a report.
# - utils.py: Read files, hash DataFrames, paths, and usage data.

####################################################
## 6. References
####################################################

# - Quickstart: https://docs.profiling.ydata.ai/4.18/getting-started/quickstart/
# - Concepts: https://docs.profiling.ydata.ai/4.18/getting-started/concepts/
# - Installation: https://docs.profiling.ydata.ai/4.18/getting-started/installation/
# - Analytics: https://docs.profiling.ydata.ai/4.18/advanced_settings/analytics/
# - Migration guide: https://github.com/Data-Centric-AI-Community/fg-data-profiling/blob/4.18.4/README.md#migration-guide

"""Learn ydata_profiling.compare_reports in Y minutes.

Module: ydata-profiling 4.18.4
Part:   ydata_profiling.compare_reports

ydata_profiling.compare_reports puts two or more reports into one comparison
report. Use it to compare the train set with the test set, or the data of two
time periods. Each statistic of the comparison has one value for each report.

Install:
    pip install ydata-profiling==4.18.4
    pip install "setuptools<82"
"""

import os
import warnings

# Stop the anonymous usage data. Hide the DeprecationWarning of the old name.
os.environ["YDATA_PROFILING_NO_ANALYTICS"] = "True"
warnings.filterwarnings("ignore", message=r"\s*`import ydata_profiling`")

import pandas as pd
from ydata_profiling import ProfileReport, compare
from ydata_profiling.compare_reports import validate_reports
from ydata_profiling.config import Settings

train_df = pd.DataFrame(
    {
        "age": [23, 35, 31, 52, 46, 39, 28, 61],
        "city": ["Oslo", "Rome", "Oslo", "Lima", "Rome", "Rome", "Oslo", "Lima"],
    },
)
test_df = pd.DataFrame(
    {
        "age": [27, 44, 58, 33, 49, 36],
        "city": ["Oslo", "Lima", "Lima", None, "Rome", "Oslo"],
    },
)

####################################################
## 1. Compare two reports
####################################################

# The title of each report becomes its label in the comparison.
train_report = ProfileReport(train_df, title="Train", progress_bar=False)
test_report = ProfileReport(test_df, title="Test", progress_bar=False)

# ProfileReport.compare(other, config=None) is a short form of
# compare([self, other], config). The result is a new ProfileReport.
comparison = train_report.compare(test_report)
type(comparison).__name__  # => 'ProfileReport'
comparison.config.html.style._labels  # => ['Train', 'Test']

# The result has no DataFrame. It has only the merged description.
comparison.df is None  # => True

# Each statistic that is different is a list with one value for each report.
merged = comparison.get_description()
merged.table["n"]  # => [8, 6]
merged.variables["city"]["n_missing"]  # => [0, np.int64(1)]
merged.analysis.title  # => '<em>Comparing</em> Train <em>and</em> Test'

# Export the comparison as usual (see profile_report.py).
comparison.to_html()[:15]  # => '<!doctype html>'

# The colors of the reports come from html.style.primary_colors.
comparison.config.html.style.primary_colors  # => ['#0d6efd', '#dc3545', '#198754']

####################################################
## 2. compare(reports, config=None, compute=False)
####################################################

# compare() accepts a list of ProfileReport objects. It also accepts a list of
# BaseDescription objects from get_description(). Do not mix the two.
valid_report = ProfileReport(test_df.head(3), title="Valid", progress_bar=False)

# More than two reports work, but the HTML layout can have problems.
# compare() shows a UserWarning: Comparison of more than two reports is not
# supported. ...
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    three = compare([train_report, valid_report, test_report])
three.get_description().table["n"]  # => [8, 3, 6]

# Compare the descriptions when you do not keep the DataFrames.
train_description = ProfileReport(train_df, title="A", progress_bar=False)
test_description = ProfileReport(test_df, title="B", progress_bar=False)
from_descriptions = compare(
    [train_description.get_description(), test_description.get_description()],
)
from_descriptions.get_description().table["n"]  # => [8, 6]

# config= sets the settings of the comparison. The default is the settings of
# the first report. compute=True calculates the descriptions again with
# config. Use it when the reports have different settings.
compare_config = Settings(progress_bar=False)
compare_config.report.precision = 10
recomputed = compare(
    [
        ProfileReport(train_df, title="Train", minimal=True, progress_bar=False),
        ProfileReport(test_df, title="Test", progress_bar=False),
    ],
    config=compare_config,
    compute=True,
)
recomputed.config.report.precision  # => 10
recomputed.config.correlations["auto"].calculate  # => True

####################################################
## 3. Rules and errors
####################################################

# If the columns are different, compare() keeps only the columns of the first
# report. It shows a UserWarning: The datasets being profiled have a different
# set of columns. Only the left side profile will be calculated.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    extra_report = ProfileReport(
        test_df.assign(extra=1),
        title="Extra",
        progress_bar=False,
    )
    left_only = ProfileReport(train_df, title="Left", progress_bar=False).compare(
        extra_report,
    )
list(left_only.get_description().variables)  # => ['age', 'city']

# compare([])  # Raises ValueError: No reports available for comparison.
# compare([train_report, test_description.get_description()])
# Raises TypeError: The input must have the same data type for all reports. ...

# validate_reports(reports, configs) does the checks of compare().
# validate_reports([train_report], [train_report.config])
# Raises ValueError: At least two reports are required for this comparison
validate_reports([train_report, test_report], [Settings(), Settings()])

# You cannot compare a time-series report with a tabular report.
# compare([train_report, ProfileReport(train_df, tsmode=True)])
# Raises ValueError: Comparison between timeseries and tabular reports is not supported.

####################################################
## 4. References
####################################################

# - Comparing datasets: https://docs.profiling.ydata.ai/4.18/features/comparing_datasets/
# - Source code: https://github.com/Data-Centric-AI-Community/fg-data-profiling/blob/4.18.4/src/ydata_profiling/compare_reports.py

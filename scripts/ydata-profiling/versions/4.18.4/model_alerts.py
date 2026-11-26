"""Learn ydata_profiling.model.alerts in Y minutes.

Module: ydata-profiling 4.18.4
Part:   ydata_profiling.model.alerts

ydata_profiling.model.alerts finds possible data quality problems: constant
columns, missing values, zeros, skewness, high correlations, and more. Each
problem is an Alert with an AlertType and a column name. Use the alerts to
find the columns that need cleaning before you train a model.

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
from ydata_profiling import ProfileReport
from ydata_profiling.config import Settings
from ydata_profiling.model.alerts import (
    Alert,
    AlertType,
    ConstantAlert,
    DuplicatesAlert,
    HighCorrelationAlert,
    MissingAlert,
    alert_value,
    boolean_alerts,
    categorical_alerts,
    check_correlation_alerts,
    check_table_alerts,
    check_variable_alerts,
    fmt_percent,
    generic_alerts,
    get_alerts,
    numeric_alerts,
    skewness_alert,
    supported_alerts,
    type_date_alert,
    unsupported_alerts,
)

df = pd.DataFrame(
    {
        "id": range(1, 21),
        "plan": ["basic"] * 18 + ["pro"] * 2,
        "country": ["NO"] * 20,
        "visits": [0] * 10 + [1, 2, 3, 4, 5, 6, 7, 8, 9, 500],
        "rating": [4.0, None] * 10,
    },
)
profile = ProfileReport(df, progress_bar=False)
description = profile.get_description()


def alert_names(alerts: list[Alert]) -> list[str]:
    """Return the type name of each alert."""
    return [alert.alert_type.name for alert in alerts]


####################################################
## 1. Read the alerts of a report
####################################################

# description.alerts is a list of Alert objects, sorted by the alert type.
for alert in description.alerts:
    print(alert)
# prints:
# [country] has a constant value
# [rating] has a constant value
# [id] is highly overall correlated with [plan] and 1 other fields
# [plan] is highly overall correlated with [id]
# [visits] is highly overall correlated with [id]
# [plan] is highly imbalanced (0.5310044064107189)
# [rating] 10 (50.0%) missing values
# [id] has unique values
# [visits] has 10 (50.0%) zeros

# Each alert has a type, a column name, and the statistics of the column.
zeros = description.alerts[-1]
zeros.alert_type  # => <AlertType.ZEROS: 2>
zeros.alert_type_name  # => 'Zeros'
zeros.column_name  # => 'visits'
zeros.values["n_zeros"]  # => np.int64(10)

# fields: the statistics that caused the alert.
sorted(zeros.fields)  # => ['n_zeros', 'p_zeros']

# Select the columns with one type of alert.
missing_columns = [
    alert.column_name
    for alert in description.alerts
    if alert.alert_type == AlertType.MISSING
]
missing_columns  # => ['rating']

# REJECTED alerts mark the columns with an unsupported type.
profile.get_rejected_variables()  # => set()

####################################################
## 2. AlertType
####################################################

# AlertType is an Enum with 20 members.
len(AlertType)  # => 20
type_names = [member.name for member in AlertType]
type_names  # => ['CONSTANT', 'ZEROS', 'HIGH_CORRELATION', 'HIGH_CARDINALITY',
#                 'UNSUPPORTED', 'DUPLICATES', 'NEAR_DUPLICATES', 'SKEWED',
#                 'IMBALANCE', 'MISSING', 'INFINITE', 'TYPE_DATE', 'UNIQUE',
#                 'DIRTY_CATEGORY', 'CONSTANT_LENGTH', 'REJECTED', 'UNIFORM',
#                 'NON_STATIONARY', 'SEASONAL', 'EMPTY']

####################################################
## 3. Alert classes
####################################################

# Alert(alert_type, values=None, column_name=None, fields=None, is_empty=False)
# is the base class. Its repr names the type and the column.
Alert(AlertType.ZEROS, column_name="visits")  # => [ZEROS] alert on column visits

# Each AlertType has a subclass with a better text. Some texts use values.
ConstantAlert(column_name="country")  # => [country] has a constant value
missing_values = {"n_missing": 2, "p_missing": 0.1}
missing_alert = MissingAlert(column_name="rating", values=missing_values)
missing_alert  # => [rating] 2 (10.0%) missing values
duplicate_values = {"n_duplicates": 3, "p_duplicates": 0.15}
DuplicatesAlert(values=duplicate_values)  # => Dataset has 3 (15.0%) duplicate rows
correlated = {"corr": "overall", "fields": ["b"]}
correlation_alert = HighCorrelationAlert(column_name="a", values=correlated)
correlation_alert  # => [a] is highly overall correlated with [b]

# The other subclasses: ConstantLengthAlert, DirtyCategoryAlert, EmptyAlert,
# HighCardinalityAlert, ImbalanceAlert, InfiniteAlert, NearDuplicatesAlert,
# NonStationaryAlert, RejectedAlert, SeasonalAlert, SkewedAlert,
# TypeDateAlert, UniformAlert, UniqueAlert, UnsupportedAlert, ZerosAlert.
len(Alert.__subclasses__())  # => 20

# fmt() returns the HTML badge of the report.
zeros.fmt()  # => '<span class="badge text-bg-info" >Zeros</span>'

####################################################
## 4. Change when an alert shows
####################################################

# The settings set the thresholds. Examples:
# vars.num.skewness_threshold=20: SKEWED if the skewness is above it.
# vars.cat.cardinality_threshold=50: HIGH_CARDINALITY above it.
# vars.cat.imbalance_threshold=0.5: IMBALANCE above it.
# correlations[name].threshold=0.5: HIGH_CORRELATION above it.
description.variables["visits"]["skewness"]  # => np.float64(4.466509932257799)

# A lower skewness threshold adds a SKEWED alert for "visits".
strict = ProfileReport(df, progress_bar=False, vars={"num": {"skewness_threshold": 2}})
skewed = [
    alert.column_name
    for alert in strict.get_description().alerts
    if alert.alert_type == AlertType.SKEWED
]
skewed  # => ['visits']

# Set warn_high_correlations=0 to turn off the HIGH_CORRELATION alerts.
quiet = ProfileReport(
    df,
    progress_bar=False,
    correlations={"auto": {"warn_high_correlations": 0}},
)
quiet_names = alert_names(quiet.get_description().alerts)
quiet_names[:3]  # => ['CONSTANT', 'CONSTANT', 'IMBALANCE']

####################################################
## 5. The check functions
####################################################

config = Settings()

# get_alerts(config, table_stats, series_description, correlations) makes the
# full list. It calls the three check functions below.
all_alerts = get_alerts(
    config,
    description.table,
    description.variables,
    description.correlations,
)
len(all_alerts)  # => 9

# check_table_alerts(table) checks the full DataFrame (DUPLICATES, EMPTY).
check_table_alerts({"n": 0, "n_duplicates": 0})  # => [Dataset is empty]

# check_variable_alerts(config, col, description) checks one column.
visits_stats = description.variables["visits"]
visits_alerts = check_variable_alerts(config, "visits", visits_stats)
visits_alerts  # => [[visits] has 10 (50.0%) zeros]

# check_correlation_alerts(config, correlations) checks the correlations.
len(check_correlation_alerts(config, description.correlations))  # => 3

# One function for each column type. Each returns a list of alerts.
alert_names(numeric_alerts(config, visits_stats))  # => ['ZEROS']
plan_stats = description.variables["plan"]
alert_names(categorical_alerts(config, plan_stats))  # => ['IMBALANCE']
alert_names(boolean_alerts(config, {"imbalance": 0.9}))  # => ['IMBALANCE']
alert_names(generic_alerts({"p_missing": 0.5}))  # => ['MISSING']
alert_names(supported_alerts({"n_distinct": 5, "n": 5}))  # => ['UNIQUE']
alert_names(unsupported_alerts())  # => ['UNSUPPORTED', 'REJECTED']
# timeseries_alerts(config, summary) adds NON_STATIONARY and SEASONAL.

# Helpers. alert_value() is True above 1%.
alert_value(0.02)  # => True
alert_value(0.01)  # => False
skewness_alert(25.0, 20)  # => True
type_date_alert(pd.Series(["2024-01-01", "2024-02-03"]))  # => True
fmt_percent(0.125)  # => '12.5%'
fmt_percent(0.0004)  # => '< 0.1%'

####################################################
## 6. References
####################################################

# - Concepts (alerts): https://docs.profiling.ydata.ai/4.18/getting-started/concepts/
# - Time series (alerts): https://docs.profiling.ydata.ai/4.18/features/time_series_datasets/
# - Source code: https://github.com/Data-Centric-AI-Community/fg-data-profiling/blob/4.18.4/src/ydata_profiling/model/alerts.py

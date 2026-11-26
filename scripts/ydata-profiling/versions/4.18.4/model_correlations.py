"""Learn ydata_profiling.model.correlations in Y minutes.

Module: ydata-profiling 4.18.4
Part:   ydata_profiling.model.correlations

ydata_profiling.model.correlations calculates the correlation matrices of a
report: auto, pearson, spearman, kendall, phi_k, and cramers. The settings
turn each method on or off. High values in a matrix make HIGH_CORRELATION
alerts. Use it to find columns that carry the same information.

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
from ydata_profiling.model.correlations import (
    Auto,
    Correlation,
    CorrelationBackend,
    Cramers,
    Kendall,
    Pearson,
    PhiK,
    Spearman,
    calculate_correlation,
    get_active_correlations,
    perform_check_correlation,
    warn_correlation,
)

df = pd.DataFrame(
    {
        "height": [150, 155, 160, 165, 170, 175, 180, 185, 190, 195],
        "weight": [52, 60, 55, 68, 64, 75, 70, 85, 80, 88],
        "age": [30, 25, 41, 35, 28, 50, 33, 45, 29, 38],
        "team": ["A", "A", "A", "B", "A", "B", "B", "B", "B", "B"],
        "color": ["red", "blue", "red", "blue", "green"] * 2,
    },
)

####################################################
## 1. Select the correlation methods
####################################################

# Only "auto" is on by default.
get_active_correlations(Settings())  # => ['auto']

# Turn on more methods with correlations={name: {"calculate": True}}.
all_methods = ["auto", "pearson", "spearman", "kendall", "phi_k", "cramers"]
profile = ProfileReport(
    df,
    progress_bar=False,
    correlations={name: {"calculate": True} for name in all_methods},
)
config = profile.config
active = get_active_correlations(config)
active  # => ['auto', 'pearson', 'spearman', 'kendall', 'phi_k', 'cramers']

# correlations=None turns off all the methods.
ProfileReport(df, correlations=None).config.correlations["auto"].calculate  # => False

####################################################
## 2. Read the matrices
####################################################

# description.correlations maps each method name to a DataFrame.
description = profile.get_description()
list(description.correlations) == active  # => True

# pearson, spearman, and kendall use only the numeric columns.
# pearson finds linear relations. spearman and kendall use the ranks.
print(description.correlations["pearson"].round(2))
# prints:
#         height  weight   age
# height    1.00    0.94  0.31
# weight    0.94    1.00  0.41
# age       0.31    0.41  1.00

# cramers uses only the categorical columns (Cramer's V).
print(description.correlations["cramers"])
# prints:
#        color  team
# color    1.0   0.0
# team     0.0   1.0

# phi_k (from the phik package) uses all the column types.
phi_k = description.correlations["phi_k"]
list(phi_k.columns)  # => ['height', 'weight', 'age', 'team', 'color']

# auto selects a method for each pair of columns: spearman for two numeric
# columns, Cramer's V for the other pairs. Before Cramer's V, it puts the
# numeric column in bins (n_bins=10). It sorts the columns by name.
print(description.correlations["auto"].round(2))
# prints:
#          age  color  height  team  weight
# age     1.00   0.00    0.31  0.25    0.41
# color   0.00   1.00    1.00  0.00    0.43
# height  0.31   1.00    1.00  1.00    0.95
# team    0.25   0.00    1.00  1.00    0.61
# weight  0.41   0.43    0.95  0.61    1.00

####################################################
## 3. High correlation alerts
####################################################

# perform_check_correlation(matrix, threshold) returns the pairs with an
# absolute value at or above the threshold.
pearson_matrix = description.correlations["pearson"]
perform_check_correlation(pearson_matrix, 0.9)  # => {'height': ['weight'],
#                                                    'weight': ['height']}

# The report uses correlations[name].threshold (default 0.5).
# warn_high_correlations=0 turns off the alerts of that method.
config.correlations["auto"].threshold  # => 0.5
high = [a.column_name for a in description.alerts if "correlated" in repr(a)]
high  # => ['color', 'height', 'team', 'weight', 'age']

####################################################
## 4. Calculate one matrix
####################################################

# calculate_correlation(config, df, correlation_name, summary) returns one
# matrix, or None if the matrix is empty.
summary = description.variables
pearson = calculate_correlation(config, df, "pearson", summary)
pearson.loc["height", "weight"].round(3)  # => np.float64(0.941)

# cramers needs two categorical columns. summary selects the columns.
one_category = {name: summary[name] for name in ["height", "team"]}
calculate_correlation(config, df, "cramers", one_category) is None  # => True

# If a method fails, calculate_correlation() calls warn_correlation() and
# returns None. warn_correlation(correlation_name, error) shows a UserWarning:
# "There was an attempt to calculate the kendall correlation, but this
# failed. ..."
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    warn_correlation("kendall", "an error")
caught[0].category.__name__  # => 'UserWarning'

####################################################
## 5. Correlation classes and backends
####################################################

# One Correlation subclass for each method. compute() calls the backend.
classes = [Auto, Pearson, Spearman, Kendall, Cramers, PhiK]
[cls._method_name for cls in classes]  # => ['auto_compute', 'pearson_compute',
#   'spearman_compute', 'kendall_compute', 'cramers_compute', 'phik_compute']
issubclass(PhiK, Correlation)  # => True

# CorrelationBackend(df) selects the pandas or the Spark functions.
backend = CorrelationBackend(df)
backend.backend.__name__  # => 'ydata_profiling.model.pandas.correlations_pandas'
backend.get_method("spearman_compute").__name__  # => 'spearman_compute'
# backend.get_method("x")  # Raises AttributeError: Correlation method 'x' is not ...

# compute(config, df, summary, backend) returns the matrix.
spearman = Spearman().compute(config, df, summary, backend)
spearman.loc["height", "weight"].round(2)  # => np.float64(0.95)

####################################################
## 6. References
####################################################

# - Available settings (correlations): https://docs.profiling.ydata.ai/4.18/advanced_settings/available_settings/
# - Concepts: https://docs.profiling.ydata.ai/4.18/getting-started/concepts/
# - Source code: https://github.com/Data-Centric-AI-Community/fg-data-profiling/blob/4.18.4/src/ydata_profiling/model/correlations.py

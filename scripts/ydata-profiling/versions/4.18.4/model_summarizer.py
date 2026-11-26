"""Learn ydata_profiling.model.summarizer in Y minutes.

Module: ydata-profiling 4.18.4
Part:   ydata_profiling.model.summarizer

ydata_profiling.model.summarizer calculates the statistics of each column. A
summarizer maps each column type to a list of functions, and runs them in
order. Use your own summarizer to add a statistic to the report, or to
remove a statistic that is slow.

Install:
    pip install ydata-profiling==4.18.4
    pip install "setuptools<82"
"""

import os
import warnings
from typing import Any

# Stop the anonymous usage data. Hide the DeprecationWarning of the old name.
os.environ["YDATA_PROFILING_NO_ANALYTICS"] = "True"
warnings.filterwarnings("ignore", message=r"\s*`import ydata_profiling`")

import pandas as pd
from ydata_profiling import ProfileReport
from ydata_profiling.config import Settings
from ydata_profiling.model.handler import Handler, compose, get_render_map
from ydata_profiling.model.summarizer import (
    BaseSummarizer,
    ProfilingSummarizer,
    format_summary,
    redact_summary,
)
from ydata_profiling.model.summary_algorithms import chi_square, histogram_compute
from ydata_profiling.model.typeset import ProfilingTypeSet

ages = pd.Series([23, 35, 31, 52, 46, 35, 28, 61], name="age")
config = Settings()
typeset = ProfilingTypeSet(config)

####################################################
## 1. ProfilingSummarizer
####################################################

# ProfilingSummarizer(typeset, use_spark=False) is the default summarizer.
summarizer = ProfilingSummarizer(typeset)
summarizer.use_spark  # => False

# summary_map maps each type name to a list of functions.
list(summarizer.summary_map)  # => ['Unsupported', 'Numeric', 'DateTime', 'Text',
#   'Categorical', 'Boolean', 'URL', 'Path', 'File', 'Image', 'TimeSeries']

# Each type also runs the functions of its parent types first.
# Numeric is a child of Unsupported, thus it counts the values first.
numeric_steps = summarizer.summary_map["Numeric"]
[step.__name__ for step in numeric_steps]  # => ['pandas_describe_counts',
#   'pandas_describe_generic', 'pandas_describe_supported',
#   'pandas_describe_numeric_1d']

# summarize(config, series, dtype) runs the functions of one type.
age_type = typeset.infer_type(ages)
str(age_type)  # => 'Numeric'
age_summary = summarizer.summarize(config, ages, dtype=age_type)
age_summary["type"]  # => 'Numeric'
age_summary["mean"]  # => np.float64(38.875)
age_summary["n_distinct"]  # => 7

####################################################
## 2. Add a statistic to the report
####################################################


# A summary function takes (config, series, summary). It returns the same
# three values. Add your keys to the summary dict.
def max_over_min(
    config: Settings,
    series: pd.Series,
    summary: dict[str, Any],
) -> tuple[Settings, pd.Series, dict[str, Any]]:
    """Add the ratio of the maximum and the minimum."""
    summary["max_over_min"] = summary["max"] / summary["min"]
    return config, series, summary


# Append the function to the list of a type. Then give the summarizer to
# ProfileReport.
custom_summarizer = ProfilingSummarizer(typeset)
custom_summarizer.summary_map["Numeric"].append(max_over_min)
profile = ProfileReport(
    ages.to_frame(),
    progress_bar=False,
    summarizer=custom_summarizer,
)
age_stats = profile.get_description().variables["age"]
age_stats["max_over_min"]  # => np.float64(2.652173913043478)

####################################################
## 3. BaseSummarizer and Handler
####################################################


def count_values(
    config: Settings,
    series: pd.Series,
    summary: dict[str, Any],
) -> tuple[Settings, pd.Series, dict[str, Any]]:
    """Add the number of values."""
    summary["n"] = len(series)
    return config, series, summary


# BaseSummarizer(mapping, typeset) is the base class for a new summarizer.
# The mapping needs a key for each type of the typeset. Here, all the types
# get count_values() from "Unsupported", the root type.
mapping: dict[str, list[Any]] = {str(vtype): [] for vtype in typeset.types}
mapping["Unsupported"] = [count_values]
small_summarizer = BaseSummarizer(mapping, typeset)
small_summary = small_summarizer.summarize(config, ages, dtype=age_type)
small_summary  # => {'type': 'Numeric', 'n': 8}

# Handler(mapping, typeset) is the base class of BaseSummarizer.
# handle(dtype, *args) runs the functions of dtype and returns the last value.
handler = Handler({str(vtype): [] for vtype in typeset.types}, typeset)
handler.handle("Numeric", config, ages, {})  # => {}

# compose(functions) chains the functions. A tuple result becomes the
# arguments of the next function.
add_then_double = compose([lambda x: x + 1, lambda x: x * 2])
add_then_double(3)  # => 8

# get_render_map() maps each type to its HTML render function (see report.py).
list(get_render_map())[:4]  # => ['Boolean', 'Numeric', 'Complex', 'Text']

####################################################
## 4. Prepare the summary for JSON
####################################################

frame = pd.DataFrame({"age": ages, "city": list("ABABCABC")})
description = ProfileReport(frame, progress_bar=False).get_description()

# format_summary(summary) changes a BaseDescription into dicts. It changes
# each Series into a dict, and each histogram into counts and bin_edges.
summary_dict = format_summary(description)
list(summary_dict)[:3]  # => ['analysis', 'time_index_analysis', 'table']
histogram = summary_dict["variables"]["age"]["histogram"]
histogram.keys()  # => dict_keys(['counts', 'bin_edges'])

# redact_summary(summary, config) hides the categories if vars.cat.redact is
# True (or vars.text.redact for text). to_json() uses both functions.
redact_config = Settings(vars={"cat": {"redact": True}})
redacted = redact_summary(summary_dict, redact_config)
city_counts = redacted["variables"]["city"]["value_counts_without_nan"]
city_counts  # => {'REDACTED_0': 3, 'REDACTED_1': 3, 'REDACTED_2': 2}

####################################################
## 5. Helpers in summary_algorithms
####################################################

# ydata_profiling.model.summary_algorithms has the generic describe_*
# functions and some helpers. The pandas versions are in
# ydata_profiling.model.pandas (for example pandas_describe_numeric_1d).

# chi_square(values) tests if the values are uniform. A high p-value makes a
# UNIFORM alert (vars.num.chi_squared_threshold=0.999).
uniform_test = chi_square(ages.to_numpy())
uniform_test["pvalue"]  # => np.float64(0.8012519569012009)

# histogram_compute(config, values, n_unique, name="histogram") makes the
# counts and the bin edges of the histogram.
counts, bin_edges = histogram_compute(config, ages.to_numpy(), 6)["histogram"]
counts.tolist()  # => [2, 3, 0, 1, 1, 1]
len(bin_edges)  # => 7

####################################################
## 6. References
####################################################

# - Source code (summarizer): https://github.com/Data-Centric-AI-Community/fg-data-profiling/blob/4.18.4/src/ydata_profiling/model/summarizer.py
# - Source code (handler): https://github.com/Data-Centric-AI-Community/fg-data-profiling/blob/4.18.4/src/ydata_profiling/model/handler.py
# - Accessing profile values: https://docs.profiling.ydata.ai/4.18/features/profile_values/

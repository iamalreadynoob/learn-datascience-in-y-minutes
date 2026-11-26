"""Learn ydata_profiling.model.typeset in Y minutes.

Module: ydata-profiling 4.18.4
Part:   ydata_profiling.model.typeset

ydata_profiling.model.typeset infers the type of each column with the visions
package. The type selects the statistics and the plots of the column. The
settings change the rules, and type_schema sets a type by hand. Use it when
the report shows a column with the wrong type.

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
from ydata_profiling.model.typeset import ProfilingTypeSet, typeset_types
from ydata_profiling.model.typeset_relations import (
    numeric_is_category,
    string_is_bool,
    string_is_datetime,
    string_is_numeric,
    string_to_bool,
)

df = pd.DataFrame(
    {
        "price": [1.5, 2.0, 3.25, 4.0, 5.5, 6.0, 7.0],
        "rooms": [1, 2, 1, 2, 1, 2, 3],
        "garden": ["yes", "no", "yes", "yes", "no", "no", "yes"],
        "sold": [f"2024-01-0{day}" for day in range(1, 8)],
        "code": ["1", "2", "3", "4", "5", "6", "7"],
        "note": ["big room", "old roof", "new door", "nice view", "no car", "a", "b"],
        "link": [f"https://example.com/{n}" for n in range(7)],
        "mixed": [1, "a", 2.0, None, "b", 3, 4],
    },
)


def type_names(types: dict[str, object]) -> dict[str, str]:
    """Return the name of the type of each column."""
    return {column: str(vtype) for column, vtype in types.items()}


####################################################
## 1. ProfilingTypeSet
####################################################

# ProfilingTypeSet(config, type_schema=None) is a visions VisionsTypeset.
# The settings select the types.
config = Settings()
typeset = ProfilingTypeSet(config)
sorted(str(vtype) for vtype in typeset.types)  # => ['Boolean', 'Categorical',
#                         'DateTime', 'Numeric', 'Text', 'Unsupported']

# typeset_types(config) makes the set of types for the settings.
len(typeset_types(config))  # => 6

# The explorative settings add URL, Path, File, and Image.
# vars.timeseries.active=True (tsmode=True) adds TimeSeries.
more = Settings(vars={"url": {"active": True}, "timeseries": {"active": True}})
more_types = sorted(str(vtype) for vtype in ProfilingTypeSet(more).types)
more_types  # => ['Boolean', 'Categorical', 'DateTime', 'Numeric', 'Text',
#                 'TimeSeries', 'URL', 'Unsupported']

####################################################
## 2. Infer the types
####################################################

# infer_type() also converts the values: strings to numbers, booleans, and
# dates. This is what the report uses (infer_dtypes=True).
type_names(typeset.infer_type(df))  # => {'price': 'Numeric',
#   'rooms': 'Categorical', 'garden': 'Boolean', 'sold': 'DateTime',
#   'code': 'Numeric', 'note': 'Text', 'link': 'Text', 'mixed': 'Unsupported'}

# detect_type() uses only the pandas dtype. It does not convert the values.
type_names(typeset.detect_type(df))  # => {'price': 'Numeric',
#   'rooms': 'Numeric', 'garden': 'Text', 'sold': 'Text', 'code': 'Text',
#   'note': 'Text', 'link': 'Text', 'mixed': 'Unsupported'}

# Both also accept one Series.
str(typeset.infer_type(df["garden"]))  # => 'Boolean'

# cast_to_inferred() returns a DataFrame with the inferred dtypes.
cast = typeset.cast_to_inferred(df)
cast["garden"].dtype  # => dtype('bool')
cast["sold"].dtype  # => dtype('<M8[ns]')
cast["code"].dtype  # => dtype('int64')

####################################################
## 3. The rules of the types
####################################################

# "rooms" has 3 distinct values. If a numeric column has
# vars.num.low_categorical_threshold (5) or fewer distinct values, it is
# Categorical.
config.vars.num.low_categorical_threshold  # => 5

# A string column is Text, not Categorical, if it has more than
# vars.cat.cardinality_threshold (50) distinct values, or more than
# vars.cat.percentage_cat_threshold (50%) distinct values.
config.vars.cat.percentage_cat_threshold  # => 0.5

# vars.bool.mappings selects the strings that are booleans.
bool_strings = sorted(config.vars.bool.mappings)
bool_strings  # => ['f', 'false', 'n', 'no', 't', 'true', 'y', 'yes']

# The relations in ydata_profiling.model.typeset_relations do the checks.
# Each takes the series, a state dict, and the settings (or the mappings).
garden = df["garden"]
mappings = config.vars.bool.mappings
string_is_bool(garden, {}, mappings)  # => np.True_
string_to_bool(garden, {}, mappings).tolist()[:3]  # => [True, False, True]
string_is_numeric(df["code"], {}, config)  # => True
string_is_datetime(df["sold"], {})  # => True
numeric_is_category(df["rooms"], {}, config)  # => True

####################################################
## 4. Change the types in a report
####################################################


def report_types(profile: ProfileReport) -> dict[str, str]:
    """Return the type of each column in a report."""
    variables = profile.get_description().variables
    return {column: stats["type"] for column, stats in variables.items()}


# type_schema={column: type_name} sets the type of some columns.
# The type names are not case sensitive.
schema_profile = ProfileReport(
    df,
    progress_bar=False,
    type_schema={"rooms": "numeric", "price": "Categorical"},
)
report_types(schema_profile)["rooms"]  # => 'Numeric'
report_types(schema_profile)["price"]  # => 'Categorical'

# The typeset keeps the schema with the visions types.
schema_typeset = ProfilingTypeSet(config, type_schema={"rooms": "numeric"})
schema_typeset.type_schema  # => {'rooms': Numeric}
# ProfilingTypeSet(config, type_schema={"rooms": "money"})
# Raises ValueError: Type [money] not found.

# low_categorical_threshold=0 keeps all numeric columns Numeric.
no_low = ProfileReport(
    df,
    progress_bar=False,
    vars={"num": {"low_categorical_threshold": 0}},
)
report_types(no_low)["rooms"]  # => 'Numeric'

# infer_dtypes=False uses detect_type(). Then the strings stay Text.
pandas_types = ProfileReport(df, progress_bar=False, infer_dtypes=False)
report_types(pandas_types)["garden"]  # => 'Text'

# explorative=True turns on the URL type.
explorative = ProfileReport(df, progress_bar=False, explorative=True)
report_types(explorative)["link"]  # => 'URL'

# typeset= replaces the typeset of the report. Use a ProfilingTypeSet with
# other settings, or your own VisionsTypeset.
url_settings = Settings(vars={"url": {"active": True}})
custom = ProfileReport(df, progress_bar=False, typeset=ProfilingTypeSet(url_settings))
report_types(custom)["link"]  # => 'URL'

####################################################
## 5. References
####################################################

# - Metadata (dataset schema): https://docs.profiling.ydata.ai/4.18/features/metadata/
# - Available settings: https://docs.profiling.ydata.ai/4.18/advanced_settings/available_settings/
# - Source code: https://github.com/Data-Centric-AI-Community/fg-data-profiling/blob/4.18.4/src/ydata_profiling/model/typeset.py

"""Learn ydata_profiling.config in Y minutes.

Module: ydata-profiling 4.18.4
Part:   ydata_profiling.config

ydata_profiling.config holds all the settings of a report in one Settings
object. The settings select the statistics, the plots, the alerts, and the
HTML style. Change them with keyword arguments, a YAML file, environment
variables, or the attributes of profile.config.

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

import pandas as pd
from ydata_profiling import ProfileReport
from ydata_profiling.config import (
    Config,
    Correlation,
    IframeAttribute,
    ImageType,
    Settings,
    SparkSettings,
    Theme,
)
from ydata_profiling.utils.paths import get_config

####################################################
## 1. Settings
####################################################

# Settings is a pydantic (v1 API) model. Each argument is optional.
settings = Settings(title="Sales", pool_size=2)
settings.title  # => 'Sales'

# The general settings and their defaults:
# pool_size=0 uses all the CPU cores. progress_bar=True shows progress bars.
# infer_dtypes=True lets visions infer the types. sort=None keeps the column
# order ("ascending" and "descending" sort the columns by name).
default = Settings()
default.pool_size  # => 0
default.infer_dtypes  # => True
default.sort is None  # => True
default.reject_variables  # => True
default.memory_deep  # => False

# The number of rows in the tables of each column.
table_sizes = (default.n_obs_unique, default.n_freq_table_max, default.n_extreme_obs)
table_sizes  # => (10, 10, 10)

# A wrong type raises a pydantic ValidationError.
# Settings(pool_size="many")  # Raises ValidationError: ... value is not a valid integer

####################################################
## 2. The settings of each column type: vars
####################################################

# vars.num: the numeric columns. If a numeric column has 5 or fewer distinct
# values (low_categorical_threshold), the report treats it as categorical.
default.vars.num  # => NumVars(quantiles=[0.05, 0.25, 0.5, 0.75, 0.95],
#   skewness_threshold=20, low_categorical_threshold=5,
#   chi_squared_threshold=0.999)

# vars.cat: the categorical columns. Above cardinality_threshold distinct
# values, the report shows a HIGH_CARDINALITY alert.
default.vars.cat.cardinality_threshold  # => 50
default.vars.cat.imbalance_threshold  # => 0.5
default.vars.cat.redact  # => False

# dirty_categories=True finds categories that are almost the same ("Oslo",
# "oslo "). It is off by default.
default.vars.cat.dirty_categories  # => False

# vars.bool: the boolean columns. mappings converts strings to booleans.
default.vars.bool.mappings["yes"]  # => True

# vars.text: the text columns.
default.vars.text  # => TextVars(length=True, words=True, characters=True, redact=False)

# vars.timeseries: the time-series analysis (see profile_report.py).
default.vars.timeseries.lags  # => [1, 7, 12, 24, 30]
default.vars.timeseries.autocorrelation  # => 0.7

# vars.url, vars.path, vars.file, vars.image: off by default.
# explorative=True turns them on.
default.vars.image  # => ImageVars(active=False, exif=True, hash=True)

####################################################
## 3. Correlations, missing values, interactions
####################################################

# correlations maps a name to a Correlation. Only "auto" is on by default.
calculated = {name: corr.calculate for name, corr in default.correlations.items()}
calculated  # => {'auto': True, 'spearman': False, 'pearson': False,
#                 'phi_k': False, 'cramers': False, 'kendall': False}

# threshold is the value for the HIGH_CORRELATION alert.
default.correlations["auto"]  # => Correlation(key='auto', calculate=True,
#   warn_high_correlations=10, threshold=0.5, n_bins=10)
Correlation(key="kendall", calculate=True, threshold=0.8).threshold  # => 0.8

# correlation_table=True shows the correlation values as a table.
default.correlation_table  # => True

# missing_diagrams selects the diagrams of the missing values.
default.missing_diagrams  # => {'bar': True, 'matrix': True, 'heatmap': True}

# interactions makes scatter plots of the numeric columns.
# targets=[] uses all the numeric columns as targets.
default.interactions  # => Interactions(continuous=True, targets=[])

# samples and duplicates set the number of rows to show.
default.samples  # => Samples(head=10, tail=10, random=0)
default.duplicates  # => Duplicates(head=10, key='# duplicates')

####################################################
## 4. Plots and HTML
####################################################

# plot.image_format is svg (small, sharp) or png (with plot.dpi).
default.plot.image_format  # => <ImageType.svg: 'svg'>
list(ImageType)  # => [<ImageType.svg: 'svg'>, <ImageType.png: 'png'>]
default.plot.histogram  # => Histogram(bins=50, max_bins=250, x_axis_labels=True,
#                                        density=False)

# plot.cat_freq: the frequency plot of the categories ("bar" or "pie").
default.plot.cat_freq  # => CatFrequencyPlot(show=True, type='bar', max_unique=10,
#                                              colors=None)

# plot.correlation and plot.missing: the matplotlib color maps.
default.plot.correlation.cmap  # => 'RdBu'

# html: the HTML page. inline=True puts all the assets in one file.
# minify_html=True makes the file smaller.
html_flags = (default.html.inline, default.html.minify_html, default.html.navbar_show)
html_flags  # => (True, True, True)

# html.style: the colors, the logo (base64), and the Bootswatch theme.
default.html.style.primary_colors  # => ['#0d6efd', '#dc3545', '#198754']
list(Theme)  # => [<Theme.united: 'united'>, <Theme.flatly: 'flatly'>,
#                  <Theme.cosmo: 'cosmo'>, <Theme.simplex: 'simplex'>]

# report.precision: the number of digits in the HTML statistics.
default.report.precision  # => 8

# notebook.iframe: the size of the report in Jupyter.
default.notebook.iframe.height  # => '800px'
list(IframeAttribute)  # => [<IframeAttribute.src: 'src'>,
#                            <IframeAttribute.srcdoc: 'srcdoc'>]

####################################################
## 5. Metadata: dataset and variables
####################################################

# dataset adds an "About" box to the overview of the report.
default.dataset  # => Dataset(description='', creator='', author='',
#                     copyright_holder='', copyright_year='', url='')

# variables.descriptions adds a description to each column.
# show_variable_description=True also shows it next to each column.
described = Settings(variables={"descriptions": {"age": "Age in years"}})
described.variables.descriptions  # => {'age': 'Age in years'}

####################################################
## 6. Change the settings
####################################################

# update(dict) returns a new Settings. It merges the nested dicts.
updated = default.update({"title": "New", "vars": {"cat": {"n_obs": 3}}})
updated.vars.cat.n_obs  # => 3
default.title  # => 'YData Profiling Report'

# dict() and json() export the settings. exclude_defaults=True keeps only the
# changed keys.
changed = updated.dict(exclude_defaults=True)
changed  # => {'title': 'New', 'vars': {'cat': {'n_obs': 3}}}
default.json()[:30]  # => '{"title": "YData Profiling Rep'

# A ProfileReport has its own Settings in profile.config.
df = pd.DataFrame({"age": [23, 35, 31, 52, 46, 39], "city": list("ABABCA")})
profile = ProfileReport(df, title="Ages", progress_bar=False)
profile.config.vars.num.skewness_threshold = 10
profile.config.vars.num.skewness_threshold  # => 10

# Settings read environment variables with the prefix "PROFILE_".
# Nested settings take a JSON value.
os.environ["PROFILE_TITLE"] = "From the environment"
os.environ["PROFILE_SAMPLES"] = '{"head": 3, "tail": 0}'
from_env = Settings()
from_env.title  # => 'From the environment'
from_env.samples  # => Samples(head=3, tail=0, random=0)
del os.environ["PROFILE_TITLE"], os.environ["PROFILE_SAMPLES"]

####################################################
## 7. YAML files
####################################################

# from_file(config_file) reads the settings from a YAML file.
with tempfile.TemporaryDirectory() as tmp:
    yaml_path = Path(tmp) / "my_config.yml"
    yaml_path.write_text("title: From YAML\nsamples:\n  head: 5\n", encoding="utf-8")
    from_yaml = Settings.from_file(yaml_path)
    from_yaml.title  # => 'From YAML'

    # ProfileReport(df, config_file=...) does the same.
    yaml_profile = ProfileReport(df, config_file=yaml_path, progress_bar=False)
    yaml_profile.config.samples.head  # => 5

# The package has two YAML files. Copy one to start your own file.
get_config("config_default.yaml").name  # => 'config_default.yaml'
minimal_settings = Settings.from_file(get_config("config_minimal.yaml"))
minimal_settings.interactions.continuous  # => False

####################################################
## 8. SparkSettings and Config
####################################################

# SparkSettings are the defaults for Spark DataFrames. ProfileReport also uses
# them when you do not give a DataFrame and do not give config=.
spark = SparkSettings()
spark_values = (spark.infer_dtypes, list(spark.correlations), spark.interactions)
spark_values  # => (False, ['spearman', 'pearson'],
#                   Interactions(continuous=False, targets=[]))

# Config.arg_groups holds the presets that ProfileReport arguments use.
group_names = list(Config.arg_groups)
group_names  # => ['sensitive', 'flatly_theme', 'united_theme', 'explorative']
sensitive_vars = Config.get_arg_groups("sensitive")["vars"]
sensitive_vars  # => {'cat': {'redact': True}, 'text': {'redact': True}}

# Config.shorthands(kwargs) changes "name=None" into the settings that turn off
# that group. It returns the shorthand dict and the other keyword arguments.
shorthand, other = Config.shorthands({"duplicates": None, "title": "T"})
shorthand  # => {'duplicates': {'head': 0}}
other  # => {'title': 'T'}

####################################################
## 9. References
####################################################

# - Available settings: https://docs.profiling.ydata.ai/4.18/advanced_settings/available_settings/
# - Changing settings: https://docs.profiling.ydata.ai/4.18/advanced_settings/changing_settings/
# - Customize reports: https://docs.profiling.ydata.ai/4.18/features/custom_reports/
# - Metadata: https://docs.profiling.ydata.ai/4.18/features/metadata/
# - Default YAML file: https://github.com/Data-Centric-AI-Community/fg-data-profiling/blob/4.18.4/src/ydata_profiling/config_default.yaml
# - Source code: https://github.com/Data-Centric-AI-Community/fg-data-profiling/blob/4.18.4/src/ydata_profiling/config.py

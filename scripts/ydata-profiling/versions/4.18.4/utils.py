"""Learn ydata_profiling.utils in Y minutes.

Module: ydata-profiling 4.18.4
Part:   ydata_profiling.utils

ydata_profiling.utils has the helper functions of the package: read a data
file, hash a DataFrame, find the package files, download example datasets,
and send the usage data. Use them when you build a tool around
ydata-profiling, for example a command or a cache.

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
from ydata_profiling.utils import backend, common, compat, paths, styles, versions
from ydata_profiling.utils.dataframe import (
    expand_mixed,
    hash_dataframe,
    is_supported_compression,
    read_pandas,
    remove_suffix,
    rename_index,
    slugify,
    sort_column_names,
    uncompressed_extension,
)
from ydata_profiling.utils.logger import ProfilingLogger

df = pd.DataFrame({"age": [23, 35, 31], "city": ["Oslo", "Rome", "Lima"]})

####################################################
## 1. Read a data file: utils.dataframe
####################################################

# read_pandas(file_name) selects the pandas reader from the file extension:
# .csv, .json, .jsonl, .tsv, .xls, .xlsx, .parquet, .dta, .sas7bdat, .xpt,
# .h5, .pkl. The ydata_profiling command uses it.
# Other extensions show a UserWarning and use read_csv().
with tempfile.TemporaryDirectory() as tmp:
    tsv_path = Path(tmp) / "people.tsv"
    df.to_csv(tsv_path, sep="\t", index=False)
    read_pandas(tsv_path).shape  # => (3, 2)

    # pandas decompresses .gz, .bz2, .xz, and .zip files.
    gz_path = Path(tmp) / "people.csv.gz"
    df.to_csv(gz_path, index=False)
    read_pandas(gz_path).equals(df)  # => True

# Warning: read_pandas() reads .pkl files with pandas.read_pickle().
# Read pickle files only from a source that you trust.

# The helpers of read_pandas().
uncompressed_extension(Path("people.csv.gz"))  # => '.csv'
is_supported_compression(".zip")  # => True
remove_suffix("people.csv", ".csv")  # => 'people'

####################################################
## 2. Change a DataFrame: utils.dataframe
####################################################

# rename_index(df) renames a column "index" to "df_index", in place.
rename_index(pd.DataFrame({"index": [1, 2]})).columns.tolist()  # => ['df_index']

# expand_mixed(df) changes columns of dicts, lists, or tuples to columns.
nested = pd.DataFrame({"point": [{"x": 1, "y": 2}, {"x": 3, "y": 4}]})
expand_mixed(nested).columns.tolist()  # => ['point_x', 'point_y']

# hash_dataframe(df) returns the hash that ProfileReport.df_hash uses.
# The prefix "2@" is the version of the hash function.
hash_dataframe(df)[:2]  # => '2@'
hash_dataframe(df) == hash_dataframe(df.copy())  # => True

# slugify(value, allow_unicode=False) makes a name for a file or a URL.
slugify("Customer Data (2024)!")  # => 'customer-data-2024'

# sort_column_names(dct, sort) sorts dict keys: "ascending", "descending",
# or None. The setting sort= of ProfileReport uses it.
sort_column_names({"b": 1, "a": 2}, "ascending")  # => {'a': 2, 'b': 1}
# sort_column_names({}, "random")  # Raises ValueError: "sort" should be ...

####################################################
## 3. Package files: utils.paths
####################################################

# get_config(file_name) returns the path of a file in the package.
paths.get_config("config_minimal.yaml").exists()  # => True

# get_html_template_path() returns the folder of the HTML templates.
paths.get_html_template_path().name  # => 'templates'

# get_data_path() is the cache folder of the example datasets:
# get_project_root() / "data". get_project_root() goes four levels up from
# paths.py. In an installed package, that is a folder of the Python install.
paths.get_data_path().name  # => 'data'
paths.get_project_root() == Path(paths.__file__).parents[3]  # => True

####################################################
## 4. Example datasets: utils.cache
####################################################

# cache_file(file_name, url) downloads a file to get_data_path() once.
# cache_zipped_file(file_name, url) downloads a zip file and extracts one
# file. Both use the network, thus this cheat sheet does not run them:
#
# from ydata_profiling.utils.cache import cache_file
# titanic_path = cache_file(
#     "titanic.csv",
#     "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv",
# )

####################################################
## 5. Usage data and environment: utils.common
####################################################

# analytics_features(...) sends anonymous usage data (versions, number of
# rows and columns, OS, GPU) to ydata.ai. ProfileReport calls it through
# ProfilingLogger. Any non-empty value of YDATA_PROFILING_NO_ANALYTICS
# stops it. This file sets it at the top.
os.environ["YDATA_PROFILING_NO_ANALYTICS"]  # => 'True'

# ProfilingLogger is a logging.Logger with info_def_report().
ProfilingLogger(name="ReportLogger").name  # => 'ReportLogger'

# calculate_nrows(df) counts the rows of a pandas or Spark DataFrame.
common.calculate_nrows(df)  # => 3

# is_running_in_databricks() returns the Databricks version, or "False".
common.is_running_in_databricks()  # => 'False'

# convert_timestamp_to_datetime(timestamp) changes seconds after 1970-01-01
# to a datetime. A positive timestamp gives the local time of the computer.
common.convert_timestamp_to_datetime(-86400)  # => datetime.datetime(1969, 12, 31, 0, 0)

# update(d, u) merges nested dicts.
common.update({"a": {"b": 1}}, {"a": {"c": 2}})  # => {'a': {'b': 1, 'c': 2}}

# extract_zip(outfile, effective_path) extracts a zip file. Importing
# utils.common also adds Path.copy(target) to pathlib.Path.

####################################################
## 6. Versions, backend, styles
####################################################

# is_pyspark_installed() is True if PySpark is installed. Then
# "import ydata_profiling" also imports the Spark backend.
backend.is_pyspark_installed()  # => False

# The pandas version as a list or a tuple.
versions.is_pandas_1()  # => False
versions.pandas_major_version()  # => 2
compat.pandas_version_info()[:2] == tuple(versions.pandas_version()[:2])  # => True

# optional_option_context(key, value) sets a pandas option only if it exists.
with compat.optional_option_context("display.max_rows", 5):
    pd.get_option("display.max_rows")  # => 5

# get_alert_styles() maps each alert type to a Bootstrap color class.
styles.get_alert_styles()["missing"]  # => 'info'

# In Jupyter, notebook.full_width() makes the notebook use the full width.
# progress_bar.progress(fn, bar, message) updates a tqdm bar after fn.

####################################################
## 7. References
####################################################

# - Source code: https://github.com/Data-Centric-AI-Community/fg-data-profiling/tree/4.18.4/src/ydata_profiling/utils
# - Analytics: https://docs.profiling.ydata.ai/4.18/advanced_settings/analytics/
# - Metadata (cache_file example): https://docs.profiling.ydata.ai/4.18/features/metadata/

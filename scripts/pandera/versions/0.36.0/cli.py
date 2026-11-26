"""Learn the pandera CLI in Y minutes.

Module: pandera 0.36.0
Part:   CLI (pandera.cli)

The pandera command validates a data file against a saved schema, infers a
schema from a data file, and generates test data from a schema. Use it in
shell scripts and CI jobs, where you do not want to write Python code.

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1 typer==0.29.2 rich==15.0.0 pyyaml==6.0.3
    pip install hypothesis==6.170.17 black==26.10.1
"""

import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
from pandera.cli import main

# In a shell, the commands are:
#
#   pandera infer -d data.csv -o schema.yaml
#   pandera validate -s schema.yaml -d data.csv
#   pandera generate -s schema.yaml -o sample.csv --size 5
#
# "python -m pandera" does the same. pandera.cli.main() is the Python entry
# point of the command. This file calls it to show the results.


def run_cli(*args: str) -> tuple[int, str]:
    """Run the pandera command with args. Return the exit code and the output."""
    output = io.StringIO()
    sys.argv = ["pandera", *args]
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        try:
            main()
        except SystemExit as exit_info:
            return int(exit_info.code or 0), output.getvalue()
    return 0, output.getvalue()


folder = tempfile.TemporaryDirectory()
work = Path(folder.name)
# "generate" uses hypothesis. Keep its cache out of the current folder.
os.environ["HYPOTHESIS_STORAGE_DIRECTORY"] = folder.name

data_csv = work / "data.csv"
pd.DataFrame({"id": [1, 2, 3], "name": ["alice", "bob", "carol"]}).to_csv(
    data_csv,
    index=False,
)
schema_yaml = work / "schema.yaml"

####################################################
## 1. pandera infer
####################################################

# infer reads a data file (-d) and writes a draft schema (-o). The suffix of
# the output selects YAML, JSON, or Python. --format (-f) sets it directly.
exit_code, output = run_cli("infer", "-d", str(data_csv), "-o", str(schema_yaml))
exit_code  # => 0
output.splitlines()[-1].startswith("Wrote inferred schema to")  # => True
print(schema_yaml.read_text())
# prints:
# schema_type: dataframe
# api: pandas
# columns:
#   id:
#     dtype: int64
#     greater_than_or_equal_to: 1.0
#     less_than_or_equal_to: 3.0
#   name:
#     dtype: string[python]
#     str_length:
#       min_value: 3
#       max_value: 5
#       exact_value: null
# index:
# - dtype: int64
# coerce: true
#

# The "api" field tells the dataframe library of the data: pandas, modin,
# dask, pyspark.pandas, polars, ibis, or pyspark.sql. --backend (-b) selects
# the library that reads the data. The default is pandas.

# --format py writes Python code. --script-type model writes a
# DataFrameModel class in place of a DataFrameSchema. It needs black.
model_py = work / "model.py"
exit_code, output = run_cli(
    "infer",
    "-d",
    str(data_csv),
    "-o",
    str(model_py),
    "--script-type",
    "model",
)
exit_code  # => 0
"class" in model_py.read_text()  # => True

# Edit the draft before you use it. For example, the inferred checks of "id"
# allow only the values 1 to 3.

####################################################
## 2. pandera validate
####################################################

# validate reads a schema (-s) and a data file (-d). It prints a report of
# each check. The exit code is 0 if the data is valid.
exit_code, output = run_cli("validate", "-s", str(schema_yaml), "-d", str(data_csv))
exit_code  # => 0
"Validation succeeded" in output  # => True

# If the data is not valid, the exit code is 1. The report also shows the
# failure cases. A CI job stops at a non-zero exit code.
bad_csv = work / "bad.csv"
bad_csv.write_text("id,name\nx,bob\n2,carol\n")
exit_code, output = run_cli("validate", "-s", str(schema_yaml), "-d", str(bad_csv))
exit_code  # => 1
output.splitlines()[0]  # => 'Validation failed.'
"wrong_dtype" in output  # => True

# --backend narwhals validates through the Narwhals backend (see
# narwhals_backend.py). It is the same as PANDERA_USE_NARWHALS_BACKEND=True.
#   pandera validate -s schema.yaml -d data.csv --backend narwhals

####################################################
## 3. pandera generate
####################################################

# generate makes random data that passes the schema (see
# data_synthesis_strategies.py). --size (-n) sets the number of rows. The
# suffix of the output selects CSV, JSON, Parquet, or Feather (or NetCDF for
# xarray schemas). Only pandas and xarray schemas work.
sample_csv = work / "sample.csv"
exit_code, output = run_cli(
    "generate",
    "-s",
    str(schema_yaml),
    "-o",
    str(sample_csv),
    "--size",
    "5",
)
exit_code  # => 0
pd.read_csv(sample_csv).shape  # => (5, 2)

####################################################
## 4. Help
####################################################

# --help shows the commands and the options of each command.
exit_code, output = run_cli("--help")
"validate" in output and "infer" in output and "generate" in output  # => True

folder.cleanup()

####################################################
## 5. References
####################################################

# - CLI reference: https://pandera.readthedocs.io/en/v0.36.0/cli.html
# - CLI guide: https://pandera.readthedocs.io/en/v0.36.0/cli_guide.html

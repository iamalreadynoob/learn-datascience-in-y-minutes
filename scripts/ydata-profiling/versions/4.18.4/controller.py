"""Learn ydata_profiling.controller in Y minutes.

Module: ydata-profiling 4.18.4
Part:   ydata_profiling.controller

ydata_profiling.controller connects the user to ProfileReport. The
pandas_decorator module adds the profile_report() method to each pandas
DataFrame. The console module is the ydata_profiling command, which makes a
report from a data file without Python code.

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
import ydata_profiling
from ydata_profiling import ProfileReport
from ydata_profiling.controller import console, pandas_decorator

df = pd.DataFrame(
    {
        "age": [23, 35, 31, 52, 46, 35, 28, 61],
        "city": ["Oslo", "Rome", "Oslo", "Lima", "Rome", "Rome", "Oslo", "Lima"],
    },
)

####################################################
## 1. DataFrame.profile_report()
####################################################

# "import ydata_profiling" imports pandas_decorator. It adds the method
# profile_report() to pandas.DataFrame at run time. pandas-stubs does not
# know this method, thus mypy needs the ignore comments below.
ydata_profiling.pandas_decorator is pandas_decorator  # => True
profile_method = pd.DataFrame.profile_report  # type: ignore[attr-defined]
profile_method is pandas_decorator.profile_report  # => True

# df.profile_report(**kwargs) is the same as ProfileReport(df, **kwargs).
profile = df.profile_report(title="From pandas", progress_bar=False)  # type: ignore[operator]
isinstance(profile, ProfileReport)  # => True
profile.config.title  # => 'From pandas'

# The same keyword arguments work, for example the presets.
minimal = df.profile_report(minimal=True, progress_bar=False)  # type: ignore[operator]
minimal.config.correlations["auto"].calculate  # => False

####################################################
## 2. The ydata_profiling command
####################################################

# The package installs two commands: ydata_profiling and pandas_profiling.
# Both run ydata_profiling.controller.console:main.
#
#   ydata_profiling [-h] [--version] [-s] [-m] [-e] [--pool_size POOL_SIZE]
#                   [--title TITLE] [--infer_dtypes] [--no-infer_dtypes]
#                   [--config_file CONFIG_FILE] input_file [output_file]
#
# Examples in a shell:
#   ydata_profiling data.csv                      # Writes data.html, opens it.
#   ydata_profiling -s -m data.csv report.html    # Silent, minimal preset.
#   ydata_profiling --config_file my.yml data.csv report.html
#   ydata_profiling --version                     # Prints ydata_profiling 4.18.4.

# parse_args(args=None) reads the arguments. None reads sys.argv.
console.parse_args(["data.csv"])  # => Namespace(silent=False, minimal=False,
#   explorative=False, pool_size=0, title='YData Profiling Report',
#   infer_dtypes=False, config_file=None, input_file='data.csv', output_file=None)

# The command sets infer_dtypes=False. Then the report uses the pandas dtypes.
# --infer_dtypes lets visions infer the types, as ProfileReport does.
args = console.parse_args(["-s", "-m", "--title", "Demo", "data.csv", "out.html"])
selected = (args.silent, args.minimal, args.title, args.output_file)
selected  # => (True, True, 'Demo', 'out.html')

####################################################
## 3. Run the command from Python
####################################################

# main(args=None) reads the file with read_pandas() (see utils.py), makes a
# ProfileReport, and calls to_file(). --silent does not open the browser.
# If you do not give output_file, main() writes <input_file>.html.
with tempfile.TemporaryDirectory() as tmp:
    csv_path = Path(tmp) / "data.csv"
    df.to_csv(csv_path, index=False)
    console.main(["--silent", "--minimal", "--title", "CLI", str(csv_path)])
    sorted(path.name for path in Path(tmp).iterdir())  # => ['data.csv', 'data.html']

####################################################
## 4. References
####################################################

# - Source code: https://github.com/Data-Centric-AI-Community/fg-data-profiling/tree/4.18.4/src/ydata_profiling/controller
# - Quickstart (command line usage): https://docs.profiling.ydata.ai/4.18/getting-started/quickstart/
# - Changing settings: https://docs.profiling.ydata.ai/4.18/advanced_settings/changing_settings/

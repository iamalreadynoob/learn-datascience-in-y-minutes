"""Learn ydata_profiling.serialize_report in Y minutes.

Module: ydata-profiling 4.18.4
Part:   ydata_profiling.serialize_report

ydata_profiling.serialize_report saves the calculated results of a
ProfileReport as bytes or as a file, and loads them again. Use it to cache a
slow report, or to render the report later without the data. The format is
pickle, thus load only files from a source that you trust.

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
from ydata_profiling.serialize_report import SerializeReport

df = pd.DataFrame(
    {
        "age": [23, 35, 31, 52, 46, 35, 28, 61],
        "score": [7.5, 8.1, 6.9, 9.2, 5.4, 8.1, 7.0, 8.8],
    },
)
profile = ProfileReport(df, title="Scores", progress_bar=False)

####################################################
## 1. SerializeReport
####################################################

# ProfileReport inherits dumps(), loads(), dump(), and load() from
# SerializeReport.
issubclass(ProfileReport, SerializeReport)  # => True

####################################################
## 2. dumps() and loads(): bytes
####################################################

# dumps() returns pickle bytes with four items: the DataFrame hash, the
# settings, the description, and the report structure. Calculate the
# description first, or dumps() saves None for it.
profile.get_description()
data = profile.dumps()
type(data).__name__  # => 'bytes'

# loads(data) fills an empty ProfileReport and returns it. The result has no
# DataFrame, but it can render the report.
# Warning: loads() uses pickle. Load only bytes from a source that you trust.
restored = ProfileReport(progress_bar=False).loads(data)
restored.df is None  # => True
restored.config.title  # => 'Scores'
restored.get_description().table["n"]  # => 8
restored.to_html()[:15]  # => '<!doctype html>'

# The hash of the DataFrame comes with the data.
restored.df_hash == profile.df_hash  # => True

# loads() also works on a report with the same DataFrame.
same_data = ProfileReport(df, progress_bar=False).loads(data)
same_data.config.title  # => 'Scores'

# A different DataFrame or bad bytes raise ValueError.
# ProfileReport(df.head(3)).loads(data)
# Raises ValueError: DataFrame does not match with the current ProfileReport.
# ProfileReport().loads(b"bad")  # Raises ValueError: Failed to load data

# If the report has a description already, loads() keeps it and shows a
# UserWarning: The description set of current ProfileReport is not None. ...
# If the data is from another version of ydata-profiling, loads() shows a
# UserWarning about the version.

####################################################
## 3. dump() and load(): files
####################################################

with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)

    # dump(output_file) writes the bytes. It always uses the suffix ".pp".
    profile.dump(folder / "scores.pkl")
    [path.name for path in folder.iterdir()]  # => ['scores.pp']

    # load(load_file) reads the file into a ProfileReport.
    # Warning: load() uses pickle. Load only files from a source that you trust.
    from_file = ProfileReport(progress_bar=False).load(folder / "scores.pp")
    from_file.config.title  # => 'Scores'

####################################################
## 4. References
####################################################

# - Source code: https://github.com/Data-Centric-AI-Community/fg-data-profiling/blob/4.18.4/src/ydata_profiling/serialize_report.py
# - Caching: https://docs.profiling.ydata.ai/4.18/advanced_settings/caching/

"""Learn ydata_profiling.visualisation in Y minutes.

Module: ydata-profiling 4.18.4
Part:   ydata_profiling.visualisation

ydata_profiling.visualisation draws the plots of a report with matplotlib and
seaborn. Each function returns the image as text: SVG, or PNG as a base64
data URL. Use the functions in your own HTML, or change the plot settings of
a report with config.plot.

Install:
    pip install ydata-profiling==4.18.4
    pip install "setuptools<82"
"""

import os
import warnings

# Stop the anonymous usage data. Hide the DeprecationWarning of the old name.
os.environ["YDATA_PROFILING_NO_ANALYTICS"] = "True"
warnings.filterwarnings("ignore", message=r"\s*`import ydata_profiling`")

import matplotlib

# Use a backend that does not open windows.
matplotlib.use("Agg")

import numpy as np
import pandas as pd
from ydata_profiling import ProfileReport
from ydata_profiling.config import Settings
from ydata_profiling.visualisation import missing, plot, utils
from ydata_profiling.visualisation.context import manage_matplotlib_context

config = Settings()
ages = np.array([23, 35, 31, 52, 46, 35, 28, 61])

####################################################
## 1. Plots of one column
####################################################

# histogram(config, series, bins, date=False) takes the counts and the bin
# edges (the result of np.histogram). It returns SVG text.
counts, bin_edges = np.histogram(ages, bins=5)
histogram_svg = plot.histogram(config, counts, bin_edges)
histogram_svg[:19]  # => '<?xml version="1.0"'

# mini_histogram() is the small version in the overview of each column.
plot.mini_histogram(config, counts, bin_edges)[:5]  # => '<?xml'

# cat_frequency_plot(config, data) draws the counts of the categories.
# plot.cat_freq.type selects "bar" or "pie".
city_counts = pd.Series({"Oslo": 3, "Rome": 3, "Lima": 1})
plot.cat_frequency_plot(config, city_counts)[:5]  # => '<?xml'

# plot_word_cloud(config, word_counts) draws the words of a text column.
word_counts = pd.Series({"data": 5, "profile": 3, "report": 2})
plot.plot_word_cloud(config, word_counts)[:5]  # => '<?xml'

# scatter_complex(config, series) plots complex numbers (a NumPy array).
# scatter_series(config, series, x_label, y_label) plots (x, y) tuples.
complex_values = np.array([complex(1, 3), complex(3, 1)])
plot.scatter_complex(config, complex_values)[:5]  # => '<?xml'
plot.scatter_series(config, pd.Series([(1, 2), (3, 4)]))[:5]  # => '<?xml'

####################################################
## 2. Plots of two or more columns
####################################################

# scatter_pairwise(config, series1, series2, x_label, y_label) is one plot of
# the "Interactions" section. Above plot.scatter_threshold (1000) points, it
# draws a hexbin plot.
weights = pd.Series([52, 60, 55, 68, 64, 75, 70, 85])
scatter_svg = plot.scatter_pairwise(config, pd.Series(ages), weights, "age", "weight")
scatter_svg[:5]  # => '<?xml'

# correlation_matrix(config, data, vmin=-1) draws a correlation DataFrame.
# vmin=0 uses only the upper half of the color map.
matrix = pd.DataFrame(
    [[1.0, 0.5], [0.5, 1.0]],
    columns=["age", "weight"],
    index=["age", "weight"],
)
plot.correlation_matrix(config, matrix)[:5]  # => '<?xml'

# get_correlation_font_size(n_labels) makes the labels smaller above 40.
plot.get_correlation_font_size(10) is None  # => True
plot.get_correlation_font_size(120)  # => 4

####################################################
## 3. Missing values
####################################################

frame = pd.DataFrame({"a": [1, None, 3], "b": [1, 2, None]})
notnull = frame.notnull()

# plot_missing_bar(config, notnull_counts, nrows, columns): one bar for each
# column.
bar_svg = missing.plot_missing_bar(config, notnull.sum(), len(frame), ["a", "b"])
bar_svg[:5]  # => '<?xml'

# plot_missing_matrix(config, notnull, columns, nrows): one row for each row.
matrix_svg = missing.plot_missing_matrix(config, notnull.values, ["a", "b"], 3)
matrix_svg[:5]  # => '<?xml'

# plot_missing_heatmap(config, corr_mat, mask, columns) shows the
# correlation of the missing values. The report draws it only if 2 or more
# columns have missing values.
# get_font_size(columns) selects the font size for the labels.
missing.get_font_size(["a", "b"])  # => 13.0

####################################################
## 4. Time-series plots
####################################################

steps = pd.Series(np.sin(np.arange(60) / 3))

# mini_ts_plot(config, series) is the small line plot of a time series.
plot.mini_ts_plot(config, steps)[:5]  # => '<?xml'

# plot_acf_pacf(config, series) draws the autocorrelation (ACF) and the
# partial autocorrelation (PACF). vars.timeseries.pacf_acf_lag sets the lags.
plot.plot_acf_pacf(config, steps)[:5]  # => '<?xml'

# The report also uses plot_overview_timeseries(), plot_timeseries_gap_analysis(),
# and timeseries_heatmap() (see profile_report.py, tsmode=True).

####################################################
## 5. Image format and helpers
####################################################

# plot.image_format="png" returns a base64 data URL. plot.dpi sets the size.
png_config = Settings(plot={"image_format": "png", "dpi": 100})
plot.histogram(png_config, counts, bin_edges)[:22]  # => 'data:image/png;base64,'

# plot_360_n0sc0pe(config, image_format=None) saves the current matplotlib
# figure as SVG or PNG text. Each plot function calls it at the end.
# base64_image(image, mime_type) makes a data URL from bytes.
utils.base64_image(b"abc", "image/png")  # => 'data:image/png;base64,YWJj'

# hex_to_rgb(hex) changes a color to RGB values from 0 to 1.
utils.hex_to_rgb("#FF8000")  # => (1.0, 0.5019607843137255, 0.0)

# manage_matplotlib_context() sets the style of the report, then restores
# the matplotlib settings. Each plot function uses it.
with manage_matplotlib_context():
    matplotlib.rcParams["figure.figsize"]  # => [8.0, 5.5]
matplotlib.rcParams["figure.figsize"]  # => [6.4, 4.8]

####################################################
## 6. Change the plots of a report
####################################################

# Use the plot settings (see config.py).
styled = ProfileReport(
    pd.DataFrame({"age": ages, "weight": weights}),
    progress_bar=False,
    plot={"correlation": {"cmap": "RdBu_r"}, "histogram": {"bins": 10}},
)
styled.config.plot.correlation.cmap  # => 'RdBu_r'
styled.to_html()[:15]  # => '<!doctype html>'

####################################################
## 7. References
####################################################

# - Customize reports: https://docs.profiling.ydata.ai/4.18/features/custom_reports/
# - Source code: https://github.com/Data-Centric-AI-Community/fg-data-profiling/tree/4.18.4/src/ydata_profiling/visualisation

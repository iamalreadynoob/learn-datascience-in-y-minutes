"""Learn pandas plotting in Y minutes.

Module: pandas 3.1.1
Part:   Plotting (DataFrame.plot, Series.plot, pandas.plotting)

DataFrame.plot and Series.plot draw charts with matplotlib and return the
matplotlib Axes. pandas.plotting has more charts for data exploration, such
as scatter matrices and parallel coordinates. Use them for quick charts of
your data.

Install:
    pip install pandas==3.1.1
    pip install matplotlib==3.11.2 scipy==1.18.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas import plotting

rng = np.random.default_rng(0)
df = pd.DataFrame(
    {
        "x": rng.normal(size=30).round(2),
        "y": rng.normal(size=30).round(2),
        "kind": ["a", "b", "c"] * 10,
    },
)
sales = pd.Series([3, 5, 2, 6], index=pd.date_range("2024-01-01", periods=4, freq="MS"))

####################################################
## 1. DataFrame.plot and Series.plot
####################################################

# plot() draws a line chart by default. kind selects the chart. It
# returns a matplotlib Axes. title, xlabel, ylabel, and figsize change it.
axes = sales.plot(title="Sales", xlabel="month", ylabel="units", figsize=(4, 3))
type(axes).__name__, axes.get_title(), axes.get_xlabel(), axes.get_ylabel()  # =>
# ('Axes', 'Sales', 'month', 'units')
plt.close("all")

# x and y select the columns. subplots=True draws one Axes for each column.
df.plot(x="x", y="y", kind="scatter").get_xlabel()  # => 'x'
df[["x", "y"]].plot(subplots=True, layout=(1, 2)).shape  # => (1, 2)
plt.close("all")

####################################################
## 2. Chart kinds: DataFrame.plot.<kind>()
####################################################

numbers = df[["x", "y"]]

# line(), bar(), barh(), and area() draw one series for each column.
len(numbers.plot.line().get_lines())  # => 2
len(numbers.head(3).plot.bar(stacked=True).patches)  # => 6
len(numbers.head(3).plot.barh().patches)  # => 6
numbers.abs().plot.area().get_legend_handles_labels()[1]  # => ['x', 'y']
plt.close("all")

# hist() draws histograms. bins sets the number of bins.
len(numbers.plot.hist(bins=5, alpha=0.5).patches)  # => 10
plt.close("all")

# box() draws box plots. kde() and density() draw density curves (they need SciPy).
len(numbers.plot.box().get_xticklabels())  # => 2
len(numbers.plot.kde().get_lines()), len(numbers.plot.density().get_lines())  # =>
# (2, 2)
plt.close("all")

# scatter() needs x and y. c colors the points. hexbin() bins the points.
numbers.plot.scatter(x="x", y="y", c="y", colormap="viridis").get_ylabel()  # => 'y'
numbers.plot.hexbin(x="x", y="y", gridsize=5).get_xlabel()  # => 'x'
plt.close("all")

# pie() draws a pie chart of one column (y=...) or of a Series.
(
    len(sales.plot.pie().patches)  # type: ignore[call-overload]
)  # => 4
len(pd.DataFrame({"n": [1, 2]}, index=["a", "b"]).plot.pie(y="n").patches)  # => 2
plt.close("all")

# The Series.plot accessor has the same kinds, except scatter and hexbin.
len(sales.plot.bar().patches)  # => 4
sales.plot.barh()
sales.plot.area()
sales.plot.box()
sales.plot.hist()
sales.plot.kde()
plt.close("all")

####################################################
## 3. DataFrame.boxplot and DataFrame.hist
####################################################

# boxplot() draws box plots. by groups the rows.
type(df.boxplot(column=["x", "y"])).__name__  # => 'Axes'
df.boxplot(column="x", by="kind").get_title()  # => 'x'
plt.close("all")

# hist() draws one histogram for each column in a grid of Axes.
(
    df.hist(column=["x", "y"], bins=4).shape,
    sales.hist(bins=3).get_ylabel(),  # type: ignore[attr-defined]
)  # => ((1, 2), '')
plt.close("all")

####################################################
## 4. pandas.plotting functions
####################################################

# scatter_matrix() draws a scatter plot for each pair of columns and a
# histogram (or "kde") on the diagonal.
plotting.scatter_matrix(numbers, diagonal="hist").shape  # => (2, 2)
plt.close("all")

# parallel_coordinates(), andrews_curves(), and radviz() draw many columns
# at once. class_column gives the color groups. parallel_coordinates() and
# andrews_curves() draw one line for each row.
len(plotting.parallel_coordinates(df, class_column="kind").get_lines())  # => 32
plt.close("all")
len(plotting.andrews_curves(df, class_column="kind").get_lines())  # => 30
plt.close("all")
radviz_labels = plotting.radviz(df, class_column="kind").get_legend_handles_labels()[1]
sorted(set(radviz_labels))  # => ['a', 'b', 'c']
plt.close("all")

# lag_plot() draws value(t) against value(t + lag). autocorrelation_plot()
# draws the autocorrelation for each lag.
plotting.lag_plot(df["x"], lag=1).get_xlabel()  # => 'y(t)'
plotting.autocorrelation_plot(df["x"]).get_ylabel()  # => 'Autocorrelation'
plt.close("all")

# bootstrap_plot() draws the distributions of the mean, the median, and
# the midrange of random samples.
type(plotting.bootstrap_plot(df["x"], size=10, samples=50)).__name__  # => 'Figure'
plt.close("all")

# boxplot() is the function form of DataFrame.boxplot().
type(plotting.boxplot(df, column="x")).__name__  # => 'Axes'
plt.close("all")

# table() adds a table of the data to an Axes.
figure, table_axes = plt.subplots()
type(plotting.table(table_axes, numbers.head(2).round(1))).__name__  # => 'Table'
plt.close("all")

####################################################
## 5. Settings and converters
####################################################

# plot_params holds options for the pandas plots. Use it as a context manager.
with plotting.plot_params.use("x_compat", True):  # type: ignore[attr-defined]
    plotting.plot_params["x_compat"]  # => True

# register_matplotlib_converters() lets matplotlib plot pandas dates.
# deregister_matplotlib_converters() removes the converters.
plotting.register_matplotlib_converters()
plotting.deregister_matplotlib_converters()

# The "plotting.backend" option selects a plotting library, for example
# "matplotlib" (the default) or "plotly" (if installed).
pd.get_option("plotting.backend")  # => 'matplotlib'

####################################################
## 6. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/plotting.html
# - User guide (chart visualization): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/visualization.html

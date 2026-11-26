# pandas

## Overview

pandas is the standard Python library for tabular data. It gives the DataFrame, a table with labeled rows and columns, and the Series, one labeled column. Use it to read, clean, select, reshape, group, join, and summarize data, and to work with time series.

- Install: `pip install pandas`
- Import: `import pandas as pd`
- Documentation: https://pandas.pydata.org/pandas-docs/version/3.1/

## Architecture

The top-level `pandas` namespace has the two main objects, `Series` and
`DataFrame`, the `Index` classes that label them, the scalars and dtypes
(`Timestamp`, `NA`, `ArrowDtype`, ...), and the functions that read data and
combine tables (`read_csv`, `merge`, `concat`, ...). Most work is a chain of
DataFrame and Series methods that return new objects, and Copy-on-Write (always
on in pandas 3) makes sure that a change to one object never changes another.
`groupby()`, `rolling()`, and `resample()` return
helper objects (the classes in `pandas.api.typing`) that aggregate or transform
the groups. Accessors add namespaces for one kind of data: `.str`, `.dt`, `.cat`,
`.sparse`, `.list`, `.struct`, `.plot`, and `.style`. The `pandas.api`
subpackages give the tools for other libraries: dtype tests, extension arrays,
accessors, indexers, and type aliases.

```
pandas/
├── DataFrame, Series, Index         # The main objects and their methods
├── read_*, ExcelWriter, HDFStore    # Readers and writers (pandas.io)
├── merge, concat, pivot_table, ...  # Functions that reshape and combine data
├── Timestamp, Period, NA, *Dtype    # Scalars and data types
├── arrays                           # Extension arrays (IntegerArray, ...)
├── tseries.offsets, tseries.holiday # Date offsets and holiday calendars
├── plotting                         # Plots with matplotlib
├── io.formats.style                 # Styler for formatted output
├── api.types, api.extensions        # Dtype tests and the extension API
├── api.indexers, api.typing         # Window indexers, typing classes and aliases
├── get_option, set_option, ...      # Global options and settings
├── testing, errors                  # Assert functions, exceptions, and warnings
└── util                             # Hashing functions
```

## Parts

| Part | What it does | Cheat sheet |
| ---- | ------------ | ----------- |
| Input/output (pickle, flat file, clipboard, JSON, HTML, XML, LaTeX) | Reads and writes pickle and text formats. | `input_output_text.py` |
| Input/output (Excel, HDF5, Feather, Parquet, ORC, Iceberg, SAS, SPSS, STATA) | Reads and writes binary file formats. | `input_output_binary.py` |
| Input/output (SQL) | Reads query results and writes tables in databases. | `input_output_sql.py` |
| General functions (data manipulations) | Reshapes, merges, concatenates, bins, and encodes data. | `general_functions_manipulations.py` |
| General functions (missing data, conversion, ranges, evaluation, hashing) | Converts values, makes date ranges, and evaluates expressions. | `general_functions_conversions.py` |
| Series (constructor, attributes, conversion, indexing, operators) | Makes a Series, selects values, and does arithmetic. | `series_basics.py` |
| Series (computations / descriptive stats) | Computes statistics, cumulative values, ranks, and counts. | `series_computations.py` |
| Series (selection, label manipulation, missing data) | Selects values, changes labels, and fills missing values. | `series_selection.py` |
| Series (reshaping, sorting, combining, time series, serialization) | Sorts, reshapes, compares, and converts a Series. | `series_reshaping.py` |
| Series.dt (datetimelike properties) | Gives the parts and methods of dates, durations, and periods. | `series_dt_accessor.py` |
| Series.str (string handling) | Gives vectorized string methods. | `series_str_accessor.py` |
| Series.cat, Series.sparse, Series.list, Series.struct | Works with categorical, sparse, and nested pyarrow data. | `series_other_accessors.py` |
| DataFrame (constructor, attributes, conversion, indexing, iteration) | Makes a DataFrame and selects and changes rows and columns. | `dataframe_basics.py` |
| DataFrame (operators, function application, descriptive stats) | Does arithmetic, applies functions, and computes statistics. | `dataframe_computations.py` |
| DataFrame (selection, label manipulation, missing data) | Selects columns and rows, changes labels, and handles missing data. | `dataframe_selection.py` |
| DataFrame (reshaping, combining, time series, serialization) | Sorts, pivots, joins, shifts in time, and converts a DataFrame. | `dataframe_reshaping.py` |
| pandas arrays, scalars, and data types (extension arrays and dtypes) | Gives the nullable, pyarrow, categorical, interval, sparse, and string dtypes. | `arrays_dtypes.py` |
| pandas arrays, scalars, and data types (datetimes, timedeltas, periods) | Gives Timestamp, Timedelta, Period, and their arrays and dtypes. | `arrays_datetimelike.py` |
| pandas arrays, scalars, and data types (Utilities: pandas.api.types) | Tests the dtypes and the kinds of objects. | `arrays_utilities.py` |
| Index objects (Index, RangeIndex, CategoricalIndex, IntervalIndex) | Holds and finds the labels of rows and columns. | `index_objects.py` |
| Index objects (MultiIndex) | Holds labels with many levels. | `index_objects_multiindex.py` |
| Index objects (DatetimeIndex, TimedeltaIndex, PeriodIndex) | Holds time labels for time series. | `index_objects_datetimelike.py` |
| Date offsets (pandas.tseries.offsets and frequencies) | Gives calendar steps such as business days and month ends. | `date_offsets.py` |
| Date offsets (Holiday calendars, pandas.tseries.holiday) | Defines holidays and holiday calendars. | `date_offsets_holidays.py` |
| Window (Rolling, Window, Expanding, ExponentialMovingWindow, indexers) | Computes moving statistics. | `window.py` |
| GroupBy (DataFrameGroupBy, SeriesGroupBy, Grouper, NamedAgg, NamedFunc) | Splits rows into groups, then aggregates, transforms, or filters them. | `groupby.py` |
| Resampling (Resampler) | Groups time series by time bins. | `resampling.py` |
| Style (pandas.io.formats.style.Styler) | Formats and styles tables for HTML, LaTeX, and Excel. | `style.py` |
| Plotting (DataFrame.plot, Series.plot, pandas.plotting) | Draws charts with matplotlib. | `plotting.py` |
| Options and settings | Reads and changes the global options. | `options_and_settings.py` |
| Extensions (pandas.api.extensions) | Adds accessors and new dtypes to pandas. | `extensions.py` |
| Testing (pandas.testing, pandas.errors, show_versions, test) | Compares objects in tests and gives the exceptions and warnings. | `testing.py` |
| Missing values (pandas.NA, pandas.NaT) | Explains the missing values of each dtype. | `missing_values.py` |
| pandas typing aliases (pandas.api.typing.aliases, pandas.api.typing) | Gives the type aliases and the classes for type hints. | `pandas_typing_aliases.py` |

## Versions

| Version | Python | Released | Summary | Updates |
| ------- | ------ | -------- | ------- | ------- |
| [3.1.1](versions/3.1.1/) | >=3.11 | 2026-11-04 | First documented version. | [UPDATES.md](versions/3.1.1/UPDATES.md) |

## References

- Official documentation: https://pandas.pydata.org/pandas-docs/version/3.1/
- API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/index.html
- User guide or tutorials: https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/index.html
- Release notes: https://pandas.pydata.org/pandas-docs/version/3.1/whatsnew/index.html
- Source code: https://github.com/pandas-dev/pandas
- PyPI: https://pypi.org/project/pandas/
- Type stubs (pandas-stubs): https://github.com/pandas-dev/pandas-stubs

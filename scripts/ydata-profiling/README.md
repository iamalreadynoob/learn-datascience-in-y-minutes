# ydata-profiling

## Overview

ydata-profiling makes an exploratory data analysis report from a pandas
DataFrame with one line of code. The report shows the type, the statistics,
the alerts, the correlations, and the missing values of each column, as HTML,
JSON, or Jupyter widgets. Use it to examine a new dataset before you clean it
or train a model. Version 4.18.4 is the last release with this name, because
the project continues as `fg-data-profiling` (import `data_profiling`).

- Install: `pip install ydata-profiling`
- Import: `import ydata_profiling`
- Documentation: https://docs.profiling.ydata.ai/4.18/

## Architecture

`ProfileReport` is the entry point: it keeps the DataFrame and a `Settings`
object, and calculates each result once, then keeps it in a cache. The model
infers the type of each column with a visions typeset, then a summarizer runs
the statistics functions of that type. The model also adds the correlations,
the missing value diagrams, the samples, the duplicates, and the alerts, and
returns one `BaseDescription`. The report part changes the description into
a tree of renderable items. An HTML or widget flavour renders the tree with
the plots of the visualisation part. The functions of the model are
multimethods, so that pandas and Spark DataFrames use different backends.

```
ydata_profiling/
├── profile_report       # ProfileReport: make, cache, and export a report
├── controller           # df.profile_report() and the ydata_profiling command
├── compare_reports      # compare(): one report from two or more reports
├── config               # Settings, SparkSettings, presets (YAML files)
├── model                # BaseDescription and the calculation of the statistics
│   ├── alerts           # Alert, AlertType, and the alert checks
│   ├── correlations     # auto, pearson, spearman, kendall, phi_k, cramers
│   ├── typeset          # ProfilingTypeSet: type inference with visions
│   ├── summarizer       # ProfilingSummarizer: statistics for each type
│   ├── pandas           # The pandas backend of the model functions
│   └── spark            # The Spark backend (needs pyspark)
├── report               # Report structure, presentation items, flavours, formatters
├── visualisation        # matplotlib plots as SVG or PNG text
├── serialize_report     # dumps(), loads(), dump(), load()
├── expectations_report  # to_expectation_suite() for Great Expectations
└── utils                # File reading, hashing, paths, cache, usage data
```

## Parts

| Part | What it does | Cheat sheet |
| ---- | ------------ | ----------- |
| `ydata_profiling.profile_report` | Makes, caches, and exports a report. | `profile_report.py` |
| `ydata_profiling.controller` | Adds `df.profile_report()` and the `ydata_profiling` command. | `controller.py` |
| `ydata_profiling.compare_reports` | Compares two or more reports in one report. | `compare_reports.py` |
| `ydata_profiling.config` | Holds the settings of a report. | `config.py` |
| `ydata_profiling.model` | Calculates the description of a DataFrame. | `model.py` |
| `ydata_profiling.model.alerts` | Finds data quality problems. | `model_alerts.py` |
| `ydata_profiling.model.correlations` | Calculates the correlation matrices. | `model_correlations.py` |
| `ydata_profiling.model.typeset` | Infers the type of each column. | `model_typeset.py` |
| `ydata_profiling.model.summarizer` | Calculates the statistics of each column type. | `model_summarizer.py` |
| `ydata_profiling.report` | Builds and renders the report structure. | `report.py` |
| `ydata_profiling.visualisation` | Draws the plots of a report. | `visualisation.py` |
| `ydata_profiling.serialize_report` | Saves and loads the results of a report. | `serialize_report.py` |
| `ydata_profiling.expectations_report` | Makes Great Expectations rules from a report. | `expectations_report.py` |
| `ydata_profiling.utils` | Gives helpers for files, hashes, paths, and usage data. | `utils.py` |

## Versions

| Version | Python | Released | Summary | Updates |
| ------- | ------ | -------- | ------- | ------- |
| [4.18.4](versions/4.18.4/) | <3.14,>=3.10 | 2026-04-22 | First documented version. | [UPDATES.md](versions/4.18.4/UPDATES.md) |

## References

- Official documentation: https://docs.profiling.ydata.ai/4.18/
- API reference: Not available.
- User guide or tutorials: https://docs.profiling.ydata.ai/4.18/getting-started/quickstart/
- Release notes: https://github.com/Data-Centric-AI-Community/fg-data-profiling/releases/tag/4.18.4
- Source code: https://github.com/Data-Centric-AI-Community/fg-data-profiling/tree/4.18.4
- PyPI: https://pypi.org/project/ydata-profiling/
- Concepts: https://docs.profiling.ydata.ai/4.18/getting-started/concepts/
- Available settings: https://docs.profiling.ydata.ai/4.18/advanced_settings/available_settings/
- Migration guide (to fg-data-profiling): https://github.com/Data-Centric-AI-Community/fg-data-profiling/blob/4.18.4/README.md#migration-guide

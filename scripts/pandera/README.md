# pandera

## Overview

pandera validates dataframes and other data containers. A schema tells the
columns, the data types, and the checks that the data must pass. pandera
supports pandas, polars, PySpark, Ibis, GeoPandas, xarray, and PyTorch
TensorDict objects. Use it to find bad data at the boundaries of a pipeline,
and to make test data from the same schema.

- Install: `pip install pandera`
- Import: `import pandera.pandas as pa`
- Documentation: https://pandera.readthedocs.io/

## Architecture

Each data library has its own entry module (`pandera.pandas`,
`pandera.polars`, `pandera.pyspark`, `pandera.ibis`, `pandera.geopandas`,
`pandera.xarray`, `pandera.tensordict`) with the same building blocks. A
schema (`DataFrameSchema`, or the class-based `DataFrameModel`) holds
components (`Column`, `Index`), `Check` objects, and `Parser` objects. An
engine maps the data types of the library to pandera data types, and a
backend runs the validation for one type of data. The opt-in Narwhals
backend runs the polars, Ibis, PySpark SQL, and pandas validation through one
code path. The decorators, the IO functions, schema inference, and the data
synthesis strategies all work on the same schema objects.

```
pandera/
├── pandas, polars, pyspark,   # Entry modules: schemas, components, checks for each library
│   ibis, geopandas
├── api                        # Schema, component, check, parser, and model classes
├── backends                   # Validation backends (pandas, polars, pyspark, narwhals, ...)
├── engines                    # Data type engines (numpy, pandas, polars, pyspark, xarray, ...)
├── dtypes                     # Library-agnostic data types and helper functions
├── typing                     # DataFrame[Model], Series, Index, and other type hints
├── decorators                 # check_input, check_output, check_io, check_types
├── schema_inference           # infer_schema() for each library
├── io                         # Schema serialization (YAML, JSON, Python code)
├── strategies                 # hypothesis strategies for data synthesis
├── decisions                  # Decision parsing with decision models
├── extensions                 # Registration of custom checks
├── errors                     # SchemaError, SchemaErrors, and other exceptions
├── config                     # Global and context configuration
├── xarray, tensordict         # Multi-dimensional arrays and PyTorch TensorDicts
└── cli                        # The pandera command (validate, infer, generate)
```

## Parts

| Part | What it does | Cheat sheet |
| ---- | ------------ | ----------- |
| CLI | Validates, infers, and generates data from the command line. | `cli.py` |
| Core (Schemas) | Validates pandas DataFrames and Series with DataFrameSchema and SeriesSchema. | `core_schemas.py` |
| Core (Schema Components) | Validates one Column, the Index, or a MultiIndex. | `core_schema_components.py` |
| Core (Checks) | Gives the built-in checks, custom checks, and Hypothesis tests. | `core_checks.py` |
| Core (polars schemas and PolarsData) | Validates polars DataFrames and LazyFrames. | `core_polars.py` |
| Core (pyspark schemas and PysparkDataframeColumnObject) | Validates pyspark.sql and pyspark.pandas DataFrames. | `core_pyspark.py` |
| GeoPandas | Validates GeoDataFrames with GeoDataFrameSchema and GeoDataFrameModel. | `geopandas_part.py` |
| Data Types | Gives the pandera data types and the engines of each library. | `data_types.py` |
| DataFrame Models | Defines schemas as classes with type hints and Field(). | `dataframe_models.py` |
| Decorators | Validates the inputs and outputs of functions. | `decorators.py` |
| Schema Inference | Makes a draft schema from data. | `schema_inference.py` |
| IO Utilities | Saves and loads schemas as YAML, JSON, or Python code. | `io_utilities.py` |
| Data Synthesis Strategies | Makes test data from a schema with hypothesis. | `data_synthesis_strategies.py` |
| Narwhals Backend | Runs the validation through the opt-in Narwhals backend. | `narwhals_backend.py` |
| Parsers and Derived Columns | Changes data before the checks and computes derived columns. | `parsers_and_derived_columns.py` |
| Decision Parsing | Fills columns with the answers of a decision model. | `decision_parsing.py` |
| Extensions | Registers custom checks in the Check class. | `extensions.py` |
| Errors | Gives the exceptions and the warning of pandera. | `errors.py` |
| Xarray | Validates xarray DataArray, Dataset, and DataTree objects. | `xarray_part.py` |
| PyTorch | Validates TensorDict and tensorclass objects. | `pytorch.py` |
| Configuration | Turns validation on or off and sets the validation depth. | `configuration.py` |

## Versions

| Version | Python | Released | Summary | Updates |
| ------- | ------ | -------- | ------- | ------- |
| [0.36.0](versions/0.36.0/) | >=3.10 | 2026-11-10 | First documented version. | [UPDATES.md](versions/0.36.0/UPDATES.md) |

## References

- Official documentation: https://pandera.readthedocs.io/en/v0.36.0/
- API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/index.html
- User guide or tutorials: https://pandera.readthedocs.io/en/v0.36.0/dataframe_schemas.html
- Release notes: https://github.com/pandera-dev/pandera/releases
- Source code: https://github.com/pandera-dev/pandera
- PyPI: https://pypi.org/project/pandera/
- CLI reference: https://pandera.readthedocs.io/en/v0.36.0/cli.html
- Supported libraries: https://pandera.readthedocs.io/en/v0.36.0/supported_libraries.html

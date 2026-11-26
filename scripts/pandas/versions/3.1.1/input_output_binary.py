"""Learn pandas input/output for binary formats in Y minutes.

Module: pandas 3.1.1
Part:   Input/output (Excel, HDF5, Feather, Parquet, ORC, Iceberg, SAS, SPSS, STATA)

pandas reads and writes binary file formats with read_* functions and
DataFrame.to_* methods. Use Parquet or Feather for fast columnar files, Excel
for spreadsheets, HDF5 for large local stores, and STATA, SAS, or SPSS for
files of statistics programs. Most formats need an optional package.

Install:
    pip install pandas==3.1.1
    pip install openpyxl==3.1.5 pyarrow==26.0.1 tables==3.11.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import tempfile
from pathlib import Path

import pandas as pd
from pandas.io.stata import StataReader, StataWriter

folder = tempfile.TemporaryDirectory()
work = Path(folder.name)
df = pd.DataFrame(
    {"id": [1, 2, 3], "name": ["Ann", "Bob", "Cy"], "score": [9.5, 7.0, 8.0]},
)

####################################################
## 1. Excel
####################################################

# to_excel() writes one sheet. It needs openpyxl for ".xlsx" files.
# sheet_name names the sheet. index=False does not write the index.
xlsx_path = work / "scores.xlsx"
df.to_excel(xlsx_path, sheet_name="scores", index=False)

# read_excel() reads the first sheet by default. sheet_name selects a sheet by
# name or by position. usecols and nrows select columns and rows.
print(pd.read_excel(xlsx_path, sheet_name="scores", usecols="A:B", nrows=2))
# prints:
#    id name
# 0   1  Ann
# 1   2  Bob

# ExcelWriter writes many sheets to one file. startrow moves the table down.
with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
    df.to_excel(writer, sheet_name="all", index=False)
    df.head(1).to_excel(writer, sheet_name="top", index=False, startrow=2)

# mode="a" adds sheets to a file. if_sheet_exists says what to do if the
# sheet exists: "error" (the default), "new", "replace", or "overlay".
with pd.ExcelWriter(xlsx_path, mode="a", if_sheet_exists="replace") as writer:
    df.tail(1).to_excel(writer, sheet_name="top", index=False)

# sheet_name=None reads all the sheets into a dict of DataFrames.
sheets = pd.read_excel(xlsx_path, sheet_name=None)
{name: frame.shape for name, frame in sheets.items()}  # =>
# {'all': (3, 3), 'top': (1, 3)}

# ExcelFile opens the file once. Use it to read many sheets.
# sheet_names lists the sheets. book is the workbook of the engine.
with pd.ExcelFile(xlsx_path) as excel:
    excel.sheet_names  # => ['all', 'top']
    type(excel.book).__name__  # => 'Workbook'
    pd.read_excel(excel, sheet_name="top")["name"].tolist()  # => ['Cy']

# ExcelFile.parse() is deprecated in 3.1. Use read_excel(excel_file).
# The "xlrd" and "pyxlsb" engines are also deprecated. Use engine="calamine".

# Styler.to_excel() writes the styles too. See style.py.

####################################################
## 2. HDFStore: PyTables (HDF5)
####################################################

# to_hdf() writes to an HDF5 file. It needs the "tables" package.
# format="fixed" (the default) is fast. format="table" supports queries
# and appends.
h5_path = work / "store.h5"
df.to_hdf(h5_path, key="scores", format="table", data_columns=["score"])

# read_hdf() reads one key. where selects rows in a "table" format.
pd.read_hdf(h5_path, "scores", where="score > 7.5")["name"].tolist()  # => ['Ann', 'Cy']

# HDFStore opens the file. put() writes, get() reads, and store[key] does both.
# The default track_times=True of put() is deprecated in 3.1. Give it.
store = pd.HDFStore(work / "many.h5", mode="w")
store.put("fixed", df, track_times=False)
store["fixed"].shape  # => (3, 3)
(
    store.get("fixed").equals(df)  # type: ignore[arg-type]
)  # => True

# append() adds rows to a "table" key. data_columns makes columns that
# select() can query. create_table_index() makes an index for the queries.
store.append("table", df.head(2), data_columns=["score"])
store.append("table", df.tail(1))
store.create_table_index("table", columns=["score"], optlevel=9, kind="full")  # type: ignore[operator]
store.select("table", where="score >= 8")["name"].tolist()  # => ['Ann', 'Cy']

# select_column() reads one column. select_as_coordinates() gives the row
# numbers that match the query.
(
    store.select_column("table", "score").tolist()  # type: ignore[operator]
)  # => [9.5, 7.0, 8.0]
(
    store.select_as_coordinates("table", "score < 9").tolist()  # type: ignore[operator]
)  # => [1, 2]

# append_to_multiple() splits the columns over many tables. The selector
# table holds the query columns. select_as_multiple() joins them again.
store.append_to_multiple(  # type: ignore[operator]
    {"left": ["id", "score"], "right": None},
    df,
    selector="left",
    data_columns=["score"],
)
both = store.select_as_multiple(["left", "right"], where="score > 7", selector="left")  # type: ignore[operator]
both.shape  # => (2, 3)

# keys() lists the keys. groups() and walk() list the HDF5 groups.
# get_storer() gives the storage object of one key.
store.keys()  # => ['/', '/fixed', '/left', '/right', '/table']
len(store.groups())  # => 5
[(path, len(leaves)) for path, _, leaves in store.walk()]  # => [('', 4)]
(
    store.get_storer("table").nrows  # type: ignore[operator]
)  # => np.int64(3)

# remove() deletes a key, or the rows that a where query selects.
(
    store.remove("table", where="score < 8")  # type: ignore[operator]
)  # => 1
store.select("table").shape  # => (2, 3)

# flush() writes the buffers to disk. copy() copies keys to a new file.
# info() describes the store. is_open tells if the file is open.
store.flush()  # type: ignore[operator]
backup = store.copy(str(work / "backup.h5"), keys=["/fixed", "/table"])  # type: ignore[operator]
backup.keys()  # => ['/', '/fixed', '/table']
backup.close()
store.info().splitlines()[0]  # => "<class 'pandas.HDFStore'>"
store.close()
store.is_open  # => False

####################################################
## 3. Feather, Parquet, and ORC
####################################################

# Feather keeps the dtypes and is fast to read. It needs pyarrow.
df.to_feather(work / "scores.feather")
pd.read_feather(work / "scores.feather", columns=["name"])["name"].tolist()  # =>
# ['Ann', 'Bob', 'Cy']

# to_parquet() writes Parquet. compression="snappy" is the default.
# index=False does not write the index.
parquet_path = work / "scores.parquet"
df.to_parquet(parquet_path, compression="zstd", index=False)

# read_parquet() reads columns and filters rows with the pyarrow engine.
print(
    pd.read_parquet(
        parquet_path,
        columns=["name", "score"],
        filters=[("score", ">", 7.5)],
    ),
)
# prints:
#   name  score
# 0  Ann    9.5
# 1   Cy    8.0

# partition_cols writes one folder for each value of the columns.
df.to_parquet(work / "parts", partition_cols=["name"], index=False)
sorted(path.name for path in (work / "parts").iterdir())  # =>
# ['name=Ann', 'name=Bob', 'name=Cy']

# engine="fastparquet" and engine="auto" are deprecated in 3.1. Use
# engine="pyarrow", or do not give engine.

# ORC is a columnar format from the Hadoop ecosystem. It needs pyarrow.
df.to_orc(work / "scores.orc", index=False)
pd.read_orc(work / "scores.orc").shape  # => (3, 3)

####################################################
## 4. Iceberg
####################################################

# read_iceberg() reads an Apache Iceberg table from a catalog. to_iceberg()
# writes one. Both need pyiceberg and a catalog configuration:
#   pd.read_iceberg("db.scores", catalog_name="default",
#                   row_filter="score > 7", selected_fields=("name",))
#   df.to_iceberg("db.scores", catalog_name="default")

####################################################
## 5. SAS and SPSS
####################################################

# read_sas() reads SAS XPORT (".xpt") and SAS7BDAT (".sas7bdat") files.
# format selects the type if the suffix does not. chunksize or iterator=True
# returns a reader object. pandas cannot write SAS files.
#   pd.read_sas("data.sas7bdat", encoding="infer")
# The default encoding=None is deprecated in 3.1. Give encoding.

# read_spss() reads SPSS ".sav" files. It needs pyreadstat. usecols selects
# columns. convert_categoricals=True makes categorical columns from the labels.
#   pd.read_spss("survey.sav", usecols=["age"], convert_categoricals=True)

####################################################
## 6. STATA
####################################################

# to_stata() writes a ".dta" file. data_label labels the file.
# variable_labels labels the columns. write_index=False drops the index.
dta_path = work / "scores.dta"
df.to_stata(
    dta_path,
    write_index=False,
    data_label="Test scores",
    variable_labels={"score": "Score from 0 to 10"},
)

# read_stata() reads the file.
pd.read_stata(dta_path).dtypes  # => id         int32
#                                    name         str
#                                    score    float64
#                                    dtype: object

# With iterator=True, read_stata() returns a StataReader. It gives the labels.
with pd.read_stata(dta_path, iterator=True) as reader:
    isinstance(reader, StataReader)  # => True
    reader.data_label  # => 'Test scores'
    reader.variable_labels()  # => {'id': '', 'name': '', 'score': 'Score from 0 to 10'}
    reader.value_labels()  # => {}

# StataWriter writes the file when you call write_file(). to_stata() uses it.
# value_labels stores a label for each integer code.
labeled = pd.DataFrame({"grade": [1, 2, 1]})
grade_labels = {"grade": {1: "pass", 2: "fail"}}
stata_writer = StataWriter(
    work / "grades.dta",
    labeled,
    write_index=False,
    value_labels=grade_labels,  # type: ignore[arg-type]
)
stata_writer.write_file()
pd.read_stata(work / "grades.dta")["grade"].tolist()  # => ['pass', 'fail', 'pass']

####################################################
## 7. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/io.html
# - User guide (IO tools): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/io.html

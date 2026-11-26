"""Learn pandas input/output for text formats in Y minutes.

Module: pandas 3.1.1
Part:   Input/output (pickle, flat file, clipboard, JSON, HTML, XML, LaTeX)

The pandas readers (read_*) make a DataFrame from a file, a buffer, or a URL.
The writers (DataFrame.to_*) save a DataFrame. This file shows pickle and the
text formats: CSV, fixed-width, JSON, HTML, XML, and LaTeX.

Install:
    pip install pandas==3.1.1
    pip install lxml==6.1.3 jinja2==3.1.6
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import tempfile
from io import StringIO
from pathlib import Path

import pandas as pd
from pandas.api.typing import JsonReader
from pandas.io.json import build_table_schema
from pandas.io.parsers import TextFileReader

folder = tempfile.TemporaryDirectory()
work = Path(folder.name)
df = pd.DataFrame(
    {"id": [1, 2, 3], "name": ["Ann", "Bob", "Cy"], "score": [9.5, 7.0, None]},
)

####################################################
## 1. Pickling
####################################################

# to_pickle() saves the full object, with the index and the dtypes.
# compression="infer" (the default) uses the file suffix, for example ".gz".
pickle_path = work / "scores.pkl.gz"
df.to_pickle(pickle_path)

# read_pickle() loads the object again. Load pickle files only from a source
# that you trust, because a pickle file can run code.
loaded = pd.read_pickle(pickle_path)  # noqa: S301
loaded.equals(df)  # => True

####################################################
## 2. Flat files: read_csv
####################################################

# read_csv() reads comma-separated values. It infers the dtypes and the header.
csv_text = "id,name,score\n1,Ann,9.5\n2,Bob,7.0\n3,Cy,\n"
print(pd.read_csv(StringIO(csv_text)))
# prints:
#    id name  score
# 0   1  Ann    9.5
# 1   2  Bob    7.0
# 2   3   Cy    NaN

# index_col sets the index. usecols selects columns. dtype sets the dtypes.
print(pd.read_csv(StringIO(csv_text), index_col="id", usecols=["id", "score"]))
# prints:
#     score
# id
# 1     9.5
# 2     7.0
# 3     NaN
pd.read_csv(StringIO(csv_text), dtype={"id": "int32"}).dtypes  # => id         int32
#                                                                   name         str
#                                                                   score    float64
#                                                                   dtype: object

# header=None reads a file with no header row. names gives the column names.
# nrows reads only some rows. skiprows skips lines (a count or a list).
no_header = "1,Ann\n2,Bob\n3,Cy\n"
print(pd.read_csv(StringIO(no_header), header=None, names=["id", "name"], nrows=2))
# prints:
#    id name
# 0   1  Ann
# 1   2  Bob
pd.read_csv(StringIO(csv_text), skiprows=[1, 2])["name"].tolist()  # => ['Cy']

# na_values gives more strings to read as missing values.
# keep_default_na=False keeps the default strings (such as "NA") as text.
odd_text = "x,y\nNA,-\n1,2\n"
pd.read_csv(StringIO(odd_text), na_values=["-"]).isna().sum().tolist()  # => [1, 1]
pd.read_csv(StringIO(odd_text), keep_default_na=False)["x"].tolist()  # => ['NA', '1']

# parse_dates converts columns to datetime64. date_format gives the format.
dates_text = "day,sales\n01/02/2024,5\n02/02/2024,7\n"
dated = pd.read_csv(StringIO(dates_text), parse_dates=["day"], date_format="%d/%m/%Y")
dated["day"]  # => 0   2024-02-01
#                  1   2024-02-02
#                  Name: day, dtype: datetime64[us]

# sep sets the delimiter. thousands and decimal read numbers in other locales.
euro_text = "item;price\npen;1.234,50\n"
print(pd.read_csv(StringIO(euro_text), sep=";", thousands=".", decimal=","))
# prints:
#   item   price
# 0  pen  1234.5

# dtype_backend="pyarrow" or "numpy_nullable" gives nullable dtypes.
pd.read_csv(StringIO(csv_text), dtype_backend="numpy_nullable").dtypes  # =>
# id         Int64
# name      string
# score    Float64
# dtype: object

# chunksize returns a TextFileReader. It reads the file in parts.
with pd.read_csv(StringIO(csv_text), chunksize=2) as reader:
    [len(chunk) for chunk in reader]  # => [2, 1]

# iterator=True also returns a TextFileReader. get_chunk(n) and read(n)
# read the next n rows. close() closes the file.
reader = pd.read_csv(StringIO(csv_text), iterator=True)
isinstance(reader, TextFileReader)  # => True
reader.get_chunk(1)["name"].tolist()  # => ['Ann']
reader.read(5)["name"].tolist()  # => ['Bob', 'Cy']
reader.close()

# The C engine reads large local files with many threads. The
# "mode.max_threads" option sets the maximum. The default None means
# min(number of CPUs, 6). Set it to 1 to read with one thread. New in 3.1.
pd.get_option("mode.max_threads")  # => None
with pd.option_context("mode.max_threads", 1):
    pd.read_csv(StringIO(csv_text)).shape  # => (3, 3)

# engine selects the parser: "c" (the default), "python", or "pyarrow".
pd.read_csv(StringIO(csv_text), engine="python").shape  # => (3, 3)

####################################################
## 3. Flat files: read_table, read_fwf, and to_csv
####################################################

# read_table() is read_csv() with sep="\t".
print(pd.read_table(StringIO("a\tb\n1\t2\n")))
# prints:
#    a  b
# 0  1  2

# read_fwf() reads fixed-width columns. colspecs gives the (start, end) of
# each column. The default "infer" finds them from the first rows.
fixed_text = "id  name\n1   Ann\n22  Bob\n"
print(pd.read_fwf(StringIO(fixed_text)))
# prints:
#    id name
# 0   1  Ann
# 1  22  Bob
print(pd.read_fwf(StringIO(fixed_text), colspecs=[(0, 2), (4, 8)]))
# prints:
#    id name
# 0   1  Ann
# 1  22  Bob

# to_csv() writes CSV. With no path, it returns a string.
df.to_csv(index=False)  # => 'id,name,score\n1,Ann,9.5\n2,Bob,7.0\n3,Cy,\n'

# na_rep writes missing values. float_format formats the floats. columns
# selects columns. sep sets the delimiter. header=False drops the header.
df.to_csv(index=False, na_rep="-", float_format="%.2f", columns=["name", "score"])  # =>
# 'name,score\nAnn,9.50\nBob,7.00\nCy,-\n'
df.to_csv(index=False, sep="|", header=False)  # => '1|Ann|9.5\n2|Bob|7.0\n3|Cy|\n'

# A path ending in ".zip", ".gz", ".bz2", ".xz", ".zst", or ".tar" compresses
# the file. read_csv() reads it back.
csv_path = work / "scores.csv.gz"
df.to_csv(csv_path, index=False)
pd.read_csv(csv_path).shape  # => (3, 3)

# mode="a" appends to a file.
df.head(1).to_csv(work / "log.csv", index=False)
df.tail(1).to_csv(work / "log.csv", index=False, mode="a", header=False)
pd.read_csv(work / "log.csv")["id"].tolist()  # => [1, 3]

####################################################
## 4. Clipboard
####################################################

# read_clipboard() reads the system clipboard with read_csv(sep=r"\s+").
# to_clipboard() writes to it. Both need a clipboard program on the system:
#   df.to_clipboard(index=False)
#   pd.read_clipboard()

####################################################
## 5. JSON
####################################################

# to_json() writes JSON. orient sets the layout: "columns" (the default),
# "records", "index", "split", "values", or "table".
two_rows = df.head(2)
two_rows.to_json(orient="records")  # =>
# '[{"id":1,"name":"Ann","score":9.5},{"id":2,"name":"Bob","score":7.0}]'
two_rows.to_json(orient="split", index=False)  # =>
# '{"columns":["id","name","score"],"data":[[1,"Ann",9.5],[2,"Bob",7.0]]}'

# lines=True writes one JSON object on each line (JSON Lines).
print(two_rows.to_json(orient="records", lines=True))
# prints:
# {"id":1,"name":"Ann","score":9.5}
# {"id":2,"name":"Bob","score":7.0}

# read_json() reads JSON. Give text in a StringIO, or give a path.
print(pd.read_json(StringIO('[{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]')))
# prints:
#    a  b
# 0  1  x
# 1  2  y

# orient must match the layout of the text.
pd.read_json(StringIO(df.to_json(orient="split")), orient="split").shape  # => (3, 3)

# lines=True with chunksize returns a JsonReader. It reads the lines in parts.
lines_text = df.to_json(orient="records", lines=True)
with pd.read_json(StringIO(lines_text), lines=True, chunksize=2) as json_reader:  # type: ignore[call-overload]
    isinstance(json_reader, JsonReader)  # => True
    [len(part) for part in json_reader]  # => [2, 1]

# orient="table" adds a schema. build_table_schema() gives that schema.
schema = build_table_schema(df, index=False)
(
    [field["type"] for field in schema["fields"]]  # type: ignore[index,union-attr]
)  # => ['integer', 'string', 'number']

# json_normalize() makes flat columns from nested dicts. record_path
# expands a list. meta keeps the outer keys.
orders = [
    {"id": 1, "customer": {"name": "Ann"}, "items": [{"sku": "a"}, {"sku": "b"}]},
    {"id": 2, "customer": {"name": "Bob"}, "items": [{"sku": "c"}]},
]
pd.json_normalize(orders, max_level=1).columns.tolist()  # =>
# ['id', 'items', 'customer.name']
print(pd.json_normalize(orders, record_path="items", meta=["id"]))
# prints:
#   sku id
# 0   a  1
# 1   b  1
# 2   c  2

####################################################
## 6. HTML
####################################################

# to_html() writes an HTML table. With no path, it returns a string.
html = df.to_html(index=False, na_rep="-")
html.splitlines()[0]  # => '<table border="1" class="dataframe">'

# read_html() returns a list with one DataFrame for each <table>. match
# selects the tables that contain the text. It needs lxml (or
# beautifulsoup4 with html5lib).
tables = pd.read_html(StringIO(html), match="Bob")
len(tables), tables[0].shape  # => (1, (3, 3))

# Styler.to_html() writes styled HTML. See style.py.

####################################################
## 7. XML
####################################################

# to_xml() writes XML. root_name and row_name set the element names.
xml = df.to_xml(index=False, root_name="scores", row_name="row")
xml.splitlines()[:4]  # =>
# ["<?xml version='1.0' encoding='utf-8'?>", '<scores>', '  <row>', '    <id>1</id>']

# read_xml() reads the elements that xpath selects. parser="etree" uses
# the standard library. The default parser "lxml" also supports XSLT.
print(pd.read_xml(StringIO(xml), xpath=".//row", parser="etree"))
# prints:
#    id name  score
# 0   1  Ann    9.5
# 1   2  Bob    7.0
# 2   3   Cy    NaN

# read_xml() also reads the attributes of the elements.
attr_xml = '<data><row id="1" name="Ann"/><row id="2" name="Bob"/></data>'
print(pd.read_xml(StringIO(attr_xml)))
# prints:
#    id name
# 0   1  Ann
# 1   2  Bob

####################################################
## 8. LaTeX
####################################################

# to_latex() writes a LaTeX tabular. It uses Styler, so it needs jinja2.
latex = df.to_latex(index=False, na_rep="-", float_format="%.1f")
print(latex)
# prints:
# \begin{tabular}{rlr}
# \toprule
# id & name & score \\
# \midrule
# 1 & Ann & 9.5 \\
# 2 & Bob & 7.0 \\
# 3 & Cy & - \\
# \bottomrule
# \end{tabular}

# caption and label make a table environment.
df.to_latex(index=False, caption="Scores", label="tab:scores").splitlines()[:3]  # =>
# ['\\begin{table}', '\\caption{Scores}', '\\label{tab:scores}']

####################################################
## 9. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/io.html
# - User guide (IO tools): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/io.html

"""Learn pandas input/output for SQL in Y minutes.

Module: pandas 3.1.1
Part:   Input/output (SQL)

pandas reads the result of a SQL query into a DataFrame and writes a
DataFrame to a database table. Give a SQLAlchemy engine or connection, an
ADBC connection, or a sqlite3 connection. Use it to move data between pandas
and a database.

Install:
    pip install pandas==3.1.1
    pip install sqlalchemy==2.1.9
"""

import sqlite3

import pandas as pd
import sqlalchemy

df = pd.DataFrame(
    {"id": [1, 2, 3], "name": ["Ann", "Bob", "Cy"], "score": [9.5, 7.0, 8.0]},
)

####################################################
## 1. Write a table with to_sql
####################################################

# A sqlite3 connection works without SQLAlchemy. to_sql() returns the
# number of rows that it wrote.
connection = sqlite3.connect(":memory:")
df.to_sql("scores", connection, index=False)  # => 3

# if_exists says what to do if the table exists: "fail" (the default),
# "replace", "append", or "delete_rows".
df.head(1).to_sql("scores", connection, index=False, if_exists="append")  # => 1

# dtype sets the SQL type of columns. chunksize writes the rows in batches.
# method="multi" puts many rows in one INSERT statement.
df.to_sql(
    "typed",
    connection,
    index=False,
    dtype={"score": "REAL"},
    chunksize=2,
    method="multi",
)  # => 3

####################################################
## 2. Read with read_sql_query and read_sql
####################################################

# read_sql_query() runs a query and returns a DataFrame.
print(pd.read_sql_query("SELECT name, score FROM scores WHERE score > 8", connection))
# prints:
#   name  score
# 0  Ann    9.5
# 1  Ann    9.5

# params gives the query parameters. Use them, not string formatting, to
# keep the query safe from SQL injection.
query = "SELECT name FROM scores WHERE id = ?"
pd.read_sql_query(query, connection, params=(2,))["name"].tolist()  # => ['Bob']

# index_col sets the index. dtype sets the column dtypes.
read = pd.read_sql_query(
    "SELECT * FROM typed",
    connection,
    index_col="id",
    dtype={"score": "float32"},
)
read.dtypes  # => name         str
#                 score    float32
#                 dtype: object

# chunksize returns an iterator of DataFrames.
chunks = pd.read_sql_query("SELECT * FROM scores", connection, chunksize=2)
[len(chunk) for chunk in chunks]  # => [2, 2]

# read_sql() calls read_sql_query() for a query, or read_sql_table() for a
# table name (with SQLAlchemy only).
pd.read_sql("SELECT COUNT(*) AS n FROM scores", connection)["n"].tolist()  # => [4]
connection.close()

####################################################
## 3. Use a SQLAlchemy engine
####################################################

# create_engine() makes an engine from a URL. Other databases use URLs
# such as "postgresql+psycopg://user@host/db".
engine = sqlalchemy.create_engine("sqlite://")
df.to_sql("scores", engine, index=False)  # => 3

# read_sql_table() reads a full table. It needs SQLAlchemy.
# columns selects columns.
pd.read_sql_table("scores", engine, columns=["name"])["name"].tolist()  # =>
# ['Ann', 'Bob', 'Cy']

# parse_dates converts columns to datetime64.
events = pd.DataFrame({"day": ["2024-01-02", "2024-01-03"]})
events.to_sql("events", engine, index=False)  # => 2
pd.read_sql_table("events", engine, parse_dates=["day"])["day"].dtype  # =>
# dtype('<M8[us]')

# A SQLAlchemy text() query with named parameters.
with engine.connect() as engine_connection:
    statement = sqlalchemy.text("SELECT name FROM scores WHERE score >= :low")
    pd.read_sql(statement, engine_connection, params={"low": 8})["name"].tolist()  # =>
    # ['Ann', 'Cy']
engine.dispose()

####################################################
## 4. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/io.html#sql
# - User guide (SQL queries): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/io.html#sql-queries

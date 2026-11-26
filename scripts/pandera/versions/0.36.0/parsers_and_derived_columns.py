"""Learn pandera Parsers and Derived Columns in Y minutes.

Module: pandera 0.36.0
Part:   Parsers and Derived Columns (pandera.api.parsers)

A Parser changes the data before the checks run, for example to clip or
clean values. A derived column (ParsedColumn, ParsedField) is a column that a
parser computes from other columns. Parsers work only with pandas.

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1
"""

from collections.abc import Callable, Hashable

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.api.dataframe.model_components import ParsedFieldInfo
from pandera.api.parsers import ColumnParser, ParseContext

####################################################
## 1. Column parsers
####################################################

# A Parser takes a function. For a Column, the function gets a Series and
# returns a Series. The checks then run on the result.
clip_schema = pa.DataFrameSchema(
    {
        "a": pa.Column(
            int,
            parsers=pa.Parser(lambda s: s.clip(lower=0)),
            checks=pa.Check.ge(0),
        ),
    },
)
clip_schema.validate(pd.DataFrame({"a": [1, 2, -1]}))["a"].tolist()  # => [1, 2, 0]

# Many parsers run in the order of the list.
padded = pa.DataFrameSchema(
    {
        "code": pa.Column(
            str,
            parsers=[
                pa.Parser(lambda s: s.str.zfill(6)),
                pa.Parser(lambda s: s.str[2:]),
            ],
        ),
    },
)
padded.validate(pd.DataFrame({"code": ["123", "45"]}))["code"].tolist()  # => ['0123',
#     '0045']

# element_wise=True calls the function once for each value.
# ignore_na=False (the default) also gives the null values to the function.
upper = pa.Parser(lambda value: value.upper(), element_wise=True, name="upper")
upper  # => <Parser upper>
pa.SeriesSchema(str, parsers=upper).validate(
    pd.Series(["a", "b"]),
).tolist()  # => ['A', 'B']

# Extra keyword arguments go to the parser function.
scale = pa.Parser(lambda s, factor: s * factor, factor=10)
pa.SeriesSchema(int, parsers=scale).validate(pd.Series([1, 2])).tolist()  # => [10, 20]

####################################################
## 2. DataFrame parsers and the order of the steps
####################################################

# A DataFrame-level parser gets the full DataFrame.
# pandera runs the steps in this order:
# 1. the DataFrame parsers,
# 2. for each column: the column parsers, the coercion, then the checks,
# 3. the index parsers, then the index checks,
# 4. the DataFrame checks.
sqrt_schema = pa.DataFrameSchema(
    {
        "a": pa.Column(float),
        "b": pa.Column(float, parsers=pa.Parser(lambda s: s * -1)),
    },
    parsers=pa.Parser(lambda df: df.transform(np.sqrt)),
)
squares = pd.DataFrame({"a": [4.0, 9.0], "b": [4.0, 9.0]})
sqrt_schema.validate(squares).to_dict("list")  # => {'a': [2.0, 3.0], 'b': [-2.0, -3.0]}

####################################################
## 3. Derived columns with source and target
####################################################

# source and target tell which columns the parser reads and writes.
# With one source and one target, the function maps a Series to a Series.
words = pa.DataFrameSchema(
    {"body": pa.Column(str), "n_words": pa.Column(int)},
    parsers=[
        pa.Parser(lambda s: s.str.split().str.len(), source="body", target="n_words"),
    ],
)
words.validate(pd.DataFrame({"body": ["a b c", "d e"]}))[
    "n_words"
].tolist()  # => [3, 2]
words.parsers[0].derives_columns  # => True

# pandera sorts the parsers by their sources and targets. The list order does
# not matter. A cycle raises SchemaInitError.
chain = pa.DataFrameSchema(
    {"body": pa.Column(str), "a": pa.Column(int), "b": pa.Column(int)},
    parsers=[
        pa.Parser(lambda s: s * 2, source="a", target="b"),
        pa.Parser(lambda s: s.str.len(), source="body", target="a"),
    ],
)
chain.validate(pd.DataFrame({"body": ["abc"]})).to_dict("list")  # => {'body': ['abc'],
#     'a': [3], 'b': [6]}

# A missing source raises ParserSourceError (see errors.py).
try:
    words.validate(pd.DataFrame({"text": ["a b"]}))
except pa.errors.ParserSourceError as error:
    str(error)  # => "parser '<lambda>' declares source column(s) ['body'] which are not
    #                in the dataframe. Columns in dataframe: ['text']"

# With many sources or targets, the function gets a DataFrame of the sources
# and returns a DataFrame of the targets. frame_input=True always gives a
# DataFrame.
full_name = pa.Parser(
    lambda df: (df["first"] + " " + df["last"]).to_frame("name"),
    source=["first", "last"],
    target="name",
)
names = pa.DataFrameSchema(
    {"first": pa.Column(str), "last": pa.Column(str), "name": pa.Column(str)},
    parsers=full_name,
)
names.validate(pd.DataFrame({"first": ["Ada"], "last": ["Lovelace"]}))[
    "name"
].tolist()  # => ['Ada Lovelace']

####################################################
## 4. ParsedColumn and ParsedField
####################################################

# New in 0.36.0. ParsedColumn puts the derivation on the column. parser gets
# the source column. The other arguments are the Column arguments.
tickets = pa.DataFrameSchema(
    {
        "body": pa.Column(str),
        "n_words": pa.ParsedColumn(
            int,
            source="body",
            parser=lambda s: s.str.split().str.len(),
            checks=pa.Check.ge(1),
        ),
    },
)
tickets.validate(pd.DataFrame({"body": ["a b c", "d e"]}))[
    "n_words"
].tolist()  # => [3, 2]

# on_error tells what to do if the parser fails: "raise" (the default),
# "null", or "drop".
tickets.columns["n_words"].on_error  # => 'raise'


# New in 0.36.0. ParsedField is the DataFrameModel form. Config.parser_source
# (or DataFrameSchema(parser_source=...)) is the default source.
class Tickets(pa.DataFrameModel):
    body: str
    n_words: int = pa.ParsedField(parser=lambda s: s.str.split().str.len(), ge=1)

    class Config:
        parser_source = "body"


Tickets.validate(pd.DataFrame({"body": ["a b c"]}))["n_words"].tolist()  # => [3]

# ParsedField returns a ParsedFieldInfo. It keeps the parser and the source.
field_info = pa.ParsedField(parser=str.upper, source="body")
isinstance(field_info, ParsedFieldInfo)  # => True
field_info.source  # => 'body'

####################################################
## 5. Parsers in a DataFrameModel
####################################################


# @pa.parser changes one or more columns. @pa.dataframe_parser changes the
# full DataFrame. With source=, @pa.parser makes the named columns.
class Clean(pa.DataFrameModel):
    a: float
    b: float
    total: float

    @pa.dataframe_parser
    @classmethod
    def fill_nulls(cls, df: pd.DataFrame) -> pd.DataFrame:
        return df.fillna(0.0)

    @pa.parser("b")
    @classmethod
    def negate(cls, series: "pd.Series[float]") -> "pd.Series[float]":
        return series * -1

    @pa.parser("total", source=["a", "b"])
    @classmethod
    def add(cls, df: pd.DataFrame) -> pd.DataFrame:
        return (df["a"] + df["b"]).to_frame("total")


# The derived column runs before the column parsers. Thus total uses the
# value of b before negate().
raw = pd.DataFrame({"a": [1.0, None], "b": [2.0, 3.0]})
Clean.validate(raw).to_dict("list")  # => {'a': [1.0, 0.0], 'b': [-2.0, -3.0], 'total':
#                                         [3.0, 3.0]}

####################################################
## 6. Parser objects: ColumnParser and ParseContext
####################################################


# parser= also takes an object with bind() and batch_key() (the
# ColumnParser protocol). bind() gets a ParseContext: the target column, its
# data type, nullable, checks, source, and the schema. pandera calls bind()
# on a copy of the object, at the first validation.
bound_targets: list[str] = []


class TypedLength:
    def bind(self, ctx: ParseContext) -> Callable[["pd.Series[str]"], "pd.Series[int]"]:
        bound_targets.append(ctx.target)
        return lambda s: s.str.len()

    def batch_key(self, ctx: ParseContext) -> Hashable:
        # Columns with the same key share one call of a batch() classmethod.
        # None: do not share. This parser does not read ctx here.
        del ctx
        return None


length_parser = TypedLength()
isinstance(length_parser, ColumnParser)  # => True
lengths = pa.DataFrameSchema(
    {
        "word": pa.Column(str),
        "size": pa.ParsedColumn(int, source="word", parser=length_parser),
    },
)
lengths.validate(pd.DataFrame({"word": ["hi", "hello"]}))["size"].tolist()  # => [2, 5]
bound_targets  # => ['size']

# ParsedColumn.build_parse_context() makes the ParseContext. compile_parser()
# turns a plain function into a Parser.
context = lengths.columns["size"].build_parse_context("size", lengths)
context.source  # => ('word',)
context.on_error  # => 'raise'

# The decision parsers (Choice, Score, Noul) are ColumnParser objects that ask
# a model (see decision_parsing.py).

####################################################
## 7. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/parsers.html
# - Parsers guide: https://pandera.readthedocs.io/en/v0.36.0/parsers.html

"""Learn the pandas Series.str accessor in Y minutes.

Module: pandas 3.1.1
Part:   Series.str (string handling)

Series.str gives vectorized string methods for a Series of text. The methods
skip missing values. Most methods work as the Python str methods do, and
many accept regular expressions. Index.str gives the same methods for an
Index.

Install:
    pip install pandas==3.1.1
    pip install pyarrow==26.0.1
"""

# pandas-stubs does not know some parts of the pandas 3.1 API, and it types
# some dynamic parts in a stricter way. mypy needs the "type: ignore" comments
# on the lines that use these parts.

import pandas as pd

words = pd.Series(["Apple pie", "banana", None, "Cherry tart"])

####################################################
## 1. Case and length
####################################################

# lower(), upper(), title(), capitalize(), swapcase(), and casefold()
# change the case. Missing values stay missing.
words.str.lower().tolist()  # => ['apple pie', 'banana', nan, 'cherry tart']
words.str.upper().tolist()  # => ['APPLE PIE', 'BANANA', nan, 'CHERRY TART']
words.str.title()[0], words.str.capitalize()[1], words.str.swapcase()[0]  # =>
# ('Apple Pie', 'Banana', 'aPPLE PIE')
pd.Series(["Straße"]).str.casefold()[0]  # => 'strasse'

# len() gives the length of each string.
words.str.len().tolist()  # => [9.0, 6.0, nan, 11.0]

####################################################
## 2. Test the text
####################################################

# contains() tests for a pattern. regex=True (the default) uses a regular
# expression. case=False ignores the case. na fills the missing values.
words.str.contains("an", na=False).tolist()  # => [False, True, False, False]
words.str.contains("^c", case=False, regex=True, na=False).tolist()  # =>
# [False, False, False, True]

# startswith() and endswith() accept a string or a tuple of strings.
words.str.startswith(("A", "b")).tolist()  # => [True, True, False, False]
words.str.endswith("tart").tolist()  # => [False, False, False, True]

# match() tests a regex at the start. fullmatch() tests the whole string.
words.str.match(r"[A-Z]").tolist()  # => [True, False, False, True]
words.str.fullmatch(r"[a-z]+").tolist()  # => [False, True, False, False]

# The is* methods test the characters, as the Python str methods do.
mixed = pd.Series(["abc", "123", "  ", "Abc", "ABC", "½"])
mixed.str.isalpha().tolist(), mixed.str.isdigit().tolist()  # =>
# ([True, False, False, True, True, False], [False, True, False, False, False, True])
mixed.str.isalnum().tolist(), mixed.str.isspace().tolist()  # =>
# ([True, True, False, True, True, True], [False, False, True, False, False, False])
mixed.str.islower().tolist(), mixed.str.isupper().tolist()  # =>
# ([True, False, False, False, False, False], [False, False, False, False, True, False])
mixed.str.istitle().tolist(), mixed.str.isnumeric().tolist()  # =>
# ([False, False, False, True, False, False], [False, True, False, False, False, True])
mixed.str.isdecimal().tolist(), mixed.str.isascii().tolist()  # =>
# ([False, True, False, False, False, False], [True, True, True, True, True, False])

# count() counts the matches of a pattern.
words.str.count("a").tolist()  # => [0.0, 3.0, nan, 1.0]

####################################################
## 3. Find and extract
####################################################

# find() and rfind() give the lowest and highest position, or -1.
# index() and rindex() raise ValueError if the text is not there.
words.str.find("a").tolist(), words.str.rfind("a").tolist()  # =>
# ([-1.0, 1.0, nan, 8.0], [-1.0, 5.0, nan, 8.0])
pd.Series(["banana"]).str.index("an")[0]  # => np.int64(1)
pd.Series(["banana"]).str.rindex("an")[0]  # => np.int64(3)

# findall() gives a list of all the matches.
(
    words.str.findall(r"[aeiou]").str.len().tolist()  # type: ignore[misc]
)  # => [3.0, 3.0, nan, 2.0]

# extract() gives the groups of the first match as columns. Named groups
# name the columns. expand=False gives a Series for one group.
codes = pd.Series(["a1-x", "b22-y", "c3"])
print(codes.str.extract(r"(?P<letter>[a-z])(?P<number>\d+)"))
# prints:
#   letter number
# 0      a      1
# 1      b     22
# 2      c      3
codes.str.extract(r"(\d+)", expand=False).tolist()  # => ['1', '22', '3']

# extractall() gives one row for each match, with a "match" index level.
print(pd.Series(["a1b2", "c3"]).str.extractall(r"(?P<letter>[a-z])(?P<digit>\d)"))
# prints:
#         letter digit
#   match
# 0 0          a     1
#   1          b     2
# 1 0          c     3

####################################################
## 4. Change the text
####################################################

# replace() replaces a pattern. regex=False (the default) replaces plain
# text. n sets the maximum number of replacements.
words.str.replace("a", "4", n=1).tolist()  # =>
# ['Apple pie', 'b4nana', nan, 'Cherry t4rt']
words.str.replace(r"\s\w+$", "", regex=True).tolist()  # =>
# ['Apple', 'banana', nan, 'Cherry']

# replace() with a dict replaces many strings at once.
pd.Series(["a-b", "c"]).str.replace({"-": "+", "c": "C"}).tolist()  # => ['a+b', 'C']

# strip(), lstrip(), and rstrip() remove characters (whitespace by default).
padded = pd.Series(["  hi  ", "xxhixx"])
padded.str.strip().tolist(), padded.str.lstrip("x ").tolist()  # =>
# (['hi', 'xxhixx'], ['hi  ', 'hixx'])
padded.str.rstrip("x ").tolist()  # => ['  hi', 'xxhi']

# removeprefix() and removesuffix() remove text at the ends.
pd.Series(["id_1", "id_2"]).str.removeprefix("id_").tolist()  # => ['1', '2']
pd.Series(["a.csv", "b.txt"]).str.removesuffix(".csv").tolist()  # => ['a', 'b.txt']

# pad() pads to a width. side is "left" (the default), "right", or "both".
# center(), ljust(), rjust(), and zfill() are short forms.
short = pd.Series(["7", "42"])
short.str.pad(4, side="right", fillchar=".").tolist()  # => ['7...', '42..']
short.str.center(4, "*").tolist(), short.str.ljust(3, "-").tolist()  # =>
# (['*7**', '*42*'], ['7--', '42-'])
short.str.rjust(3, "0").tolist(), short.str.zfill(4).tolist()  # =>
# (['007', '042'], ['0007', '0042'])

# slice() and str[] select characters. slice_replace() replaces them.
words.str.slice(0, 3).tolist()  # => ['App', 'ban', nan, 'Che']
words.str[-1].tolist()  # => ['e', 'a', nan, 't']
words.str.slice_replace(1, 3, "__").tolist()  # =>
# ['A__le pie', 'b__ana', nan, 'C__rry tart']

# get() gets one element of each string or list.
words.str.get(0).tolist()  # => ['A', 'b', nan, 'C']

# repeat() repeats each string. translate() maps characters with a table.
short.str.repeat(2).tolist()  # => ['77', '4242']
pd.Series(["abc"]).str.translate(str.maketrans("ab", "AB")).tolist()  # => ['ABc']

# wrap() breaks long strings into lines with width characters or fewer.
pd.Series(["one two three"]).str.wrap(7).tolist()  # => ['one two\nthree']

# normalize() applies a Unicode normal form: "NFC", "NFKC", "NFD", or "NFKD".
pd.Series(["Ⅸ"]).str.normalize("NFKC").tolist()  # => ['IX']

# encode() gives bytes. decode() gives text again.
encoded = pd.Series(["é"]).str.encode("utf-8")
encoded.tolist(), encoded.str.decode("utf-8").tolist()  # => ([b'\xc3\xa9'], ['é'])

####################################################
## 5. Split and join
####################################################

# split() splits on a pattern. rsplit() starts at the end. n limits the
# splits. expand=True gives a DataFrame.
pairs = pd.Series(["a,b,c", "d,e"])
pairs.str.split(",").tolist()  # => [['a', 'b', 'c'], ['d', 'e']]
pairs.str.rsplit(",", n=1).tolist()  # => [['a,b', 'c'], ['d', 'e']]
print(pairs.str.split(",", expand=True))
# prints:
#    0  1    2
# 0  a  b    c
# 1  d  e  NaN

# partition() and rpartition() split once into three parts.
print(pairs.str.partition(","))
# prints:
#    0  1    2
# 0  a  ,  b,c
# 1  d  ,    e
pairs.str.rpartition(",", expand=False).tolist()  # =>
# [('a,b', ',', 'c'), ('d', ',', 'e')]

# join() joins the elements of each list with a separator.
pairs.str.split(",").str.join("-").tolist()  # => ['a-b-c', 'd-e']

# cat() joins the strings of a Series. others joins element-wise.
# na_rep replaces missing values.
words.str.cat(sep="|", na_rep="?")  # => 'Apple pie|banana|?|Cherry tart'
short.str.cat(others=["a", "b"], sep=":").tolist()  # => ['7:a', '42:b']

# get_dummies() makes indicator columns from strings with a separator.
print(pd.Series(["a|b", "b", None]).str.get_dummies(sep="|"))
# prints:
#    a  b
# 0  1  1
# 1  0  1
# 2  0  0

####################################################
## 6. Index.str
####################################################

# Index.str has the same methods. Use it to clean column names.
columns = pd.Index([" First Name", "AGE "])
columns.str.strip().str.lower().str.replace(" ", "_")  # =>
# Index(['first_name', 'age'], dtype='str')

####################################################
## 7. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/series.html#string-handling
# - User guide (text data): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/text.html

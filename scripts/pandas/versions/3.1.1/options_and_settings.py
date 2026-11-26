"""Learn the pandas options and settings in Y minutes.

Module: pandas 3.1.1
Part:   Options and settings

pandas has global options that change the display, the computation, and
some behaviors. get_option(), set_option(), and reset_option() read and
change them. option_context() changes them only in a with block. Use it to
keep the changes local.

Install:
    pip install pandas==3.1.1
"""

import pandas as pd

numbers = pd.Series([1234.5678, 0.000123, 98765.4321])

####################################################
## 1. Read and set options
####################################################

# get_option() reads an option by its full name, or by a unique part of it.
pd.get_option("display.max_rows"), pd.get_option("display.precision")  # => (60, 6)

# pd.options gives the same options as attributes.
pd.options.display.max_rows, pd.options.mode.string_storage  # => (60, 'auto')

# set_option() changes options. Give pairs of names and values.
pd.set_option("display.precision", 2, "display.max_rows", 10)
numbers  # => 0    1.23e+03
#             1    1.23e-04
#             2    9.88e+04
#             dtype: float64

# reset_option() sets an option back to its default. "all" resets all options.
pd.reset_option("display.precision")
pd.reset_option("display.max_rows")
pd.get_option("display.precision")  # => 6

# An unknown or a not unique name raises OptionError.
# pd.get_option("display.no_such_option")  # Raises OptionError: No such keys(s) ...

####################################################
## 2. Change options in a block
####################################################

# option_context() sets options in a with block and restores them at the end.
with pd.option_context("display.precision", 1, "display.float_format", None):
    numbers  # => 0    1.2e+03
    #             1    1.2e-04
    #             2    9.9e+04
    #             dtype: float64
pd.get_option("display.precision")  # => 6

# display.float_format takes a function that formats each float.
with pd.option_context("display.float_format", "{:,.1f}".format):
    print(numbers)
    # prints:
    # 0    1,234.6
    # 1        0.0
    # 2   98,765.4
    # dtype: float64

# display.max_rows truncates long output. display.max_columns does the
# same for columns.
with pd.option_context("display.max_rows", 4, "display.min_rows", 2):
    print(pd.Series(range(10)))
    # prints:
    # 0    0
    #     ..
    # 9    9
    # Length: 10, dtype: int64

####################################################
## 3. Describe the options
####################################################

# describe_option() prints the help of options. A part of the name selects
# all the options that match.
pd.describe_option("display.precision")
# prints:
# display.precision : int
#     Floating point output precision in terms of number of places after the
#     decimal, for regular formatting as well as scientific notation. Similar
#     to ``precision`` in :meth:`numpy.set_printoptions`.
#     [default: 6] [currently: 6]

# The options are in groups: compute, display, future, io, mode, plotting,
# and styler.
[group for group in dir(pd.options) if not group.startswith("_")]  # =>
# ['compute', 'display', 'future', 'io', 'mode', 'plotting', 'styler']
dir(pd.options.compute)  # => ['use_bottleneck', 'use_numba', 'use_numexpr']

# mode.max_threads limits the threads of parallel work. New in 3.1.
# The options mode.copy_on_write and future.infer_string are deprecated in
# 3.1. They warn, because pandas 3 always uses Copy-on-Write and "str".
pd.get_option("mode.max_threads")  # => None

####################################################
## 4. Numeric formatting
####################################################

# set_eng_float_format() shows floats in engineering notation. It is
# deprecated in 3.1. It warns. Use display.precision or display.float_format.
pd.set_eng_float_format(accuracy=1, use_eng_prefix=True)
numbers  # => 0      1.2k
#             1    123.0u
#             2     98.8k
#             dtype: float64
pd.reset_option("display.float_format")

####################################################
## 5. References
####################################################

# - API reference: https://pandas.pydata.org/pandas-docs/version/3.1/reference/options.html
# - User guide (options and settings): https://pandas.pydata.org/pandas-docs/version/3.1/user_guide/options.html

"""Learn pandera Configuration in Y minutes.

Module: pandera 0.36.0
Part:   Configuration (pandera.config)

The pandera configuration turns validation on or off, and sets the validation
depth: schema checks, data checks, or both. Set it with environment variables,
with set_config(), or for one block of code with config_context().

Install:
    pip install pandera==0.36.0
    pip install pandas==3.1.1
"""

import pandas as pd
import pandera
import pandera.pandas as pa
from pandera.config import (
    CONFIG,
    PanderaConfig,
    ValidationDepth,
    ValidationScope,
    config_context,
    get_config_context,
    get_config_global,
    reset_config_context,
    set_config,
)

schema = pa.DataFrameSchema({"x": pa.Column(int, pa.Check.gt(0))})
bad_values = pd.DataFrame({"x": [-1]})
bad_type = pd.DataFrame({"x": ["a"]})


def is_valid(data: pd.DataFrame) -> bool:
    """Return True if the schema accepts the data."""
    try:
        schema.validate(data)
    except pa.errors.SchemaError:
        return False
    return True


####################################################
## 1. The configuration object
####################################################

# PanderaConfig is a dataclass. get_config_global() returns the global
# configuration. pandera.config.CONFIG is the same object.
get_config_global()  # => PanderaConfig(validation_enabled=True, validation_depth=None,
#                         cache_dataframe=False, keep_cached_dataframe=False,
#                         use_narwhals_backend=False, synthesis_backend=None,
#                         silenced_warnings=[])
get_config_global() is CONFIG  # => True

# validation_depth=None means SCHEMA_AND_DATA.
# get_config_context() returns a copy of the configuration of the current
# context, with the default depth filled in.
get_config_context().validation_depth  # => <ValidationDepth.SCHEMA_AND_DATA:
#                                           'SCHEMA_AND_DATA'>

# You can make your own PanderaConfig. All the fields have defaults.
PanderaConfig(validation_enabled=False).validation_enabled  # => False

####################################################
## 2. Validation depth
####################################################

# ValidationDepth has three values.
list(ValidationDepth)  # => [<ValidationDepth.SCHEMA_ONLY: 'SCHEMA_ONLY'>,
#                           <ValidationDepth.DATA_ONLY: 'DATA_ONLY'>,
#                           <ValidationDepth.SCHEMA_AND_DATA: 'SCHEMA_AND_DATA'>]

# ValidationScope tells if a check is a schema check (names, data types) or
# a data check (the values).
list(ValidationScope)  # => [<ValidationScope.SCHEMA: 'schema'>, <ValidationScope.DATA:
#                           'data'>]

# The default depth runs both kinds of checks.
is_valid(bad_values)  # => False
is_valid(bad_type)  # => False

# config_context() changes the configuration only inside the with block.
# SCHEMA_ONLY skips the data checks. Use it when the data checks are too slow.
with config_context(validation_depth=ValidationDepth.SCHEMA_ONLY):
    is_valid(bad_values)  # => True
    is_valid(bad_type)  # => False

# DATA_ONLY skips the schema checks. The depth can also be a string.
with config_context(validation_depth="DATA_ONLY"):
    get_config_context().validation_depth  # => <ValidationDepth.DATA_ONLY: 'DATA_ONLY'>
    is_valid(bad_values)  # => False

# Outside the block, the old configuration is back.
get_config_context().validation_depth  # => <ValidationDepth.SCHEMA_AND_DATA:
#                                           'SCHEMA_AND_DATA'>

####################################################
## 3. Turn validation off
####################################################

# validation_enabled=False makes validate() return the data with no checks.
# Use it to remove the cost of validation in production.
with config_context(validation_enabled=False):
    is_valid(bad_values)  # => True

####################################################
## 4. Set the global configuration
####################################################

# set_config() changes the global configuration. pandera.set_config is the
# same function.
pandera.set_config is set_config  # => True
set_config(validation_depth=ValidationDepth.SCHEMA_ONLY)
CONFIG.validation_depth  # => <ValidationDepth.SCHEMA_ONLY: 'SCHEMA_ONLY'>

# validate() reads the context configuration. The context of this module
# was copied at import, so the data checks still run.
is_valid(bad_values)  # => False

# reset_config_context() copies the global configuration into the
# current context.
reset_config_context()
is_valid(bad_values)  # => True

# Give a PanderaConfig to reset the context to that configuration.
reset_config_context(PanderaConfig())
is_valid(bad_values)  # => False

# Set the global configuration back to the default.
set_config(validation_depth=ValidationDepth.SCHEMA_AND_DATA)

# Other settings:
# - cache_dataframe, keep_cached_dataframe: cache a PySpark DataFrame during
#   the validation (see core_pyspark.py).
# - use_narwhals_backend: use the Narwhals backend (see narwhals_backend.py).
# - synthesis_backend: the default data synthesis backend (see
#   data_synthesis_strategies.py).
# - silenced_warnings: a list of warning names to hide, for example
#   "SILENCE_WARNING_PYDANTIC_MODEL".
CONFIG.cache_dataframe  # => False

####################################################
## 5. Environment variables
####################################################

# pandera reads these environment variables when you import it:
#
# export PANDERA_VALIDATION_ENABLED=False
# export PANDERA_VALIDATION_DEPTH=SCHEMA_ONLY    # or DATA_ONLY, SCHEMA_AND_DATA
# export PANDERA_CACHE_DATAFRAME=True
# export PANDERA_KEEP_CACHED_DATAFRAME=True
# export PANDERA_USE_NARWHALS_BACKEND=True
# export PANDERA_SYNTHESIS_BACKEND=faker
# export SILENCE_WARNING_PYDANTIC_MODEL=true

####################################################
## 6. References
####################################################

# - API reference: https://pandera.readthedocs.io/en/v0.36.0/reference/index.html#configuration
# - Configuration guide: https://pandera.readthedocs.io/en/v0.36.0/configuration.html

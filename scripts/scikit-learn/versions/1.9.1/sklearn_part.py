"""Learn sklearn in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn

The top-level sklearn package holds the global configuration. Use it to change
the output type of transformers, the estimator display, metadata routing, and
the sparse output type. Use config_context() to change a setting only for a
block of code.

Install:
    pip install scikit-learn==1.9.1
    pip install pandas
"""

import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

####################################################
## 1. Read the configuration
####################################################

# get_config() returns a dict with each global setting and its current value.
config = sklearn.get_config()
len(config)  # => 11

# These are the defaults.
config["transform_output"]  # => 'default'
config["display"]  # => 'diagram'
config["print_changed_only"]  # => True
config["sparse_interface"]  # => 'spmatrix'

####################################################
## 2. Change a setting for a block of code
####################################################

# config_context() changes the settings only inside the "with" block.
# Use it instead of set_config() when possible.
# transform_output can be "default" (NumPy), "pandas", or "polars".
X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
with sklearn.config_context(transform_output="pandas"):
    scaled = StandardScaler().fit_transform(X)
type(scaled).__name__  # => 'DataFrame'
list(scaled.columns)  # => ['x0', 'x1']

# After the block, the old value comes back.
sklearn.get_config()["transform_output"]  # => 'default'

####################################################
## 3. Change a setting globally
####################################################

# set_config() changes a setting until you change it again.
# print_changed_only=False shows all the parameters in the repr.
sklearn.set_config(print_changed_only=False)
"C=1.0" in repr(LogisticRegression())  # => True

# Set the old value again.
sklearn.set_config(print_changed_only=True)
LogisticRegression()  # => LogisticRegression()

####################################################
## 4. All the settings
####################################################

# assume_finite=True skips the check for NaN and inf. It is faster, but it is
# not safe if the data can have missing values.
with sklearn.config_context(assume_finite=True):
    sklearn.get_config()["assume_finite"]  # => True

# working_memory is the memory limit in MiB for chunked operations.
with sklearn.config_context(working_memory=128):
    sklearn.get_config()["working_memory"]  # => 128

# display="text" shows a text repr in Jupyter. The default is "diagram" (HTML).
with sklearn.config_context(display="text"):
    sklearn.get_config()["display"]  # => 'text'

# enable_metadata_routing=True lets meta-estimators send metadata, for
# example sample_weight, to the steps that request it.
with sklearn.config_context(enable_metadata_routing=True):
    sklearn.get_config()["enable_metadata_routing"]  # => True

# skip_parameter_validation=True skips the check of the parameter types.
# Use it only if the code is slow and the parameters are correct.
with sklearn.config_context(skip_parameter_validation=True):
    sklearn.get_config()["skip_parameter_validation"]  # => True

# sparse_interface selects scipy sparse matrices or sparse arrays.
# New in 1.9. The default "spmatrix" can change to "sparray" in the future.
encoder = OneHotEncoder()
colors = np.array([["red"], ["blue"], ["red"]])
type(encoder.fit_transform(colors)).__name__  # => 'csr_matrix'
with sklearn.config_context(sparse_interface="sparray"):
    encoded = encoder.fit_transform(colors)
type(encoded).__name__  # => 'csr_array'
sparse.issparse(encoded)  # => True

# pairwise_dist_chunk_size and enable_cython_pairwise_dist tune the speed of
# the distance computations. Usually, keep the defaults.
config["pairwise_dist_chunk_size"]  # => 256
config["enable_cython_pairwise_dist"]  # => True

# array_api_dispatch=True lets some estimators use other array libraries,
# for example PyTorch or CuPy. It needs the SCIPY_ARRAY_API=1 environment
# variable before you import scipy.
config["array_api_dispatch"]  # => False

####################################################
## 5. Use pandas output
####################################################

# With transform_output="pandas", the column names go through the transform.
frame = pd.DataFrame({"height": [1.5, 1.7, 1.9], "weight": [50.0, 70.0, 90.0]})
with sklearn.config_context(transform_output="pandas"):
    scaled_frame = StandardScaler().fit_transform(frame)
print(scaled_frame.round(3))
# prints:
#    height  weight
# 0  -1.225  -1.225
# 1   0.000   0.000
# 2   1.225   1.225

####################################################
## 6. Show the versions
####################################################

# show_versions() prints the versions of Python, scikit-learn, and the
# dependencies. Add this output to each bug report.
sklearn.show_versions()

####################################################
## 7. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.html
# - Global configuration: https://scikit-learn.org/1.9/developers/global_configuration.html
# - set_output: https://scikit-learn.org/1.9/modules/df_output_transform.html
# - Array API support: https://scikit-learn.org/1.9/modules/array_api.html

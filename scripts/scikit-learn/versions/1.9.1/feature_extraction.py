"""Learn sklearn.feature_extraction in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.feature_extraction

sklearn.feature_extraction makes numeric features from data that is not a
number matrix, for example dicts, text, and images. DictVectorizer and
FeatureHasher change dicts of features into a matrix. The text and image
tools are in two subpackages.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.feature_extraction import (
    DictVectorizer,
    FeatureHasher,
    grid_to_graph,
    img_to_graph,
)
from sklearn.feature_extraction.image import extract_patches_2d
from sklearn.feature_extraction.text import CountVectorizer

records = [
    {"city": "Paris", "temperature": 18.0},
    {"city": "Rome", "temperature": 25.0},
    {"city": "Paris", "humidity": 0.7},
]

####################################################
## 1. DictVectorizer
####################################################

# DictVectorizer one-hot encodes the string values and keeps the numbers.
# A missing key gives 0. sparse=True (default) gives a scipy sparse matrix.
vectorizer = DictVectorizer(sparse=False)
vectorizer.fit_transform(records)  # => array([[ 1. ,  0. ,  0. , 18. ],
#                                              [ 0. ,  1. ,  0. , 25. ],
#                                              [ 1. ,  0. ,  0.7,  0. ]])
vectorizer.get_feature_names_out()  # =>
# array(['city=Paris', 'city=Rome', 'humidity', 'temperature'], dtype=object)

# vocabulary_ maps each feature name to its column.
vectorizer.vocabulary_["city=Rome"]  # => 1

# transform() ignores the keys that fit() did not see.
vectorizer.transform([{"city": "Oslo", "temperature": 5.0}])  # =>
# array([[0., 0., 0., 5.]])

# inverse_transform() gives the dicts back.
vectorizer.inverse_transform(vectorizer.transform(records[:1]))  # => [{'city=Paris':
#      np.float64(1.0), 'temperature': np.float64(18.0)}]

# separator changes "=" in the names. sort=False keeps the order of the keys.
DictVectorizer(separator="_", sort=False).fit(records).feature_names_  # =>
# ['city_Paris', 'temperature', 'city_Rome', 'humidity']

# restrict() keeps only the selected features.
vectorizer.restrict([True, False, False, True]).get_feature_names_out()  # =>
# array(['city=Paris', 'temperature'], dtype=object)

# A list of strings as a value gives one column for each string.
tags = DictVectorizer(sparse=False).fit([{"tags": ["red", "big"]}, {"tags": ["red"]}])
tags.get_feature_names_out()  # => array(['tags=big', 'tags=red'], dtype=object)

####################################################
## 2. FeatureHasher
####################################################

# FeatureHasher hashes the feature names to n_features columns. It needs no
# fit() and no vocabulary. Use it for very large or streaming data.
hasher = FeatureHasher(n_features=8)
hashed = hasher.transform([{"dog": 1, "cat": 2}, {"dog": 2, "run": 5}])
hashed.shape  # => (2, 8)
hashed.toarray()  # => array([[ 0.,  0.,  0.,  0.,  0., -1.,  0.,  2.],
#                             [-5.,  0.,  0.,  0.,  0., -2.,  0.,  0.]])

# alternate_sign=False keeps all the values positive.
# input_type="string" takes lists of strings. Each string counts 1.
string_hasher = FeatureHasher(n_features=8, input_type="string", alternate_sign=False)
string_hasher.transform([["dog", "cat", "dog"]]).toarray()  # =>
# array([[0., 0., 0., 0., 0., 2., 0., 1.]])

# input_type="pair" takes lists of (name, value) pairs.
pair_hasher = FeatureHasher(n_features=4, input_type="pair")
pair_hasher.fit_transform([[("dog", 1.0), ("cat", 3.0)]]).toarray()  # =>
# array([[ 0., -1.,  0.,  3.]])

####################################################
## 3. Other tools
####################################################

# The text and image tools have their own cheat sheets.
# See feature_extraction_text.py and feature_extraction_image.py.
CountVectorizer().fit(["a red car"]).get_feature_names_out()  # =>
# array(['car', 'red'], dtype=object)
extract_patches_2d(np.array([[0, 1], [2, 3]]), (1, 1)).shape  # => (4, 1, 1)

# grid_to_graph() and img_to_graph() are also in this package.
grid_to_graph(2, 2).shape  # => (4, 4)
img_to_graph([[0.0, 1.0], [2.0, 3.0]]).shape  # => (4, 4)

####################################################
## 4. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.feature_extraction.html
# - User guide: https://scikit-learn.org/1.9/modules/feature_extraction.html

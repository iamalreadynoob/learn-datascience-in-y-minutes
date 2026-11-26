"""Learn imblearn.datasets in Y minutes.

Module: imbalanced-learn 0.14.2
Part:   imblearn.datasets

imblearn.datasets makes imbalanced datasets for tests and examples.
make_imbalance() removes samples from a balanced dataset. fetch_datasets()
downloads 27 imbalanced benchmark datasets from Zenodo.

Install:
    pip install imbalanced-learn==0.14.2
"""

from collections import Counter

import numpy as np
from imblearn.datasets import make_imbalance
from sklearn.datasets import load_iris

# The iris dataset is balanced: 50 samples in each class.
X, y = load_iris(return_X_y=True)
np.bincount(y)  # => array([50, 50, 50])

####################################################
## 1. make_imbalance
####################################################

# make_imbalance() keeps a number of random samples in each class.
# sampling_strategy is a dict: class -> number of samples to keep.
# The classes that are not in the dict keep all their samples.
X_imb, y_imb = make_imbalance(
    X,
    y,
    sampling_strategy={0: 10, 1: 20},
    random_state=0,
)
X_imb.shape  # => (80, 4)
np.bincount(y_imb)  # => array([10, 20, 50])

# A dict value cannot be more than the number of samples in the class.
# make_imbalance(X, y, sampling_strategy={0: 60})
# Raises ValueError: With under-sampling methods, the number of samples in a
# class should be less or equal to the original number of samples. ...


# sampling_strategy can also be a callable that returns the dict. The extra
# keyword arguments (**kwargs) of make_imbalance() go to the callable.
def shrink_class(
    target: np.ndarray,
    multiplier: float,
    minority_class: int,
) -> dict[int, int]:
    counts = Counter(target.tolist())
    counts[minority_class] = int(counts[minority_class] * multiplier)
    return dict(counts)


X_small, y_small = make_imbalance(
    X,
    y,
    sampling_strategy=shrink_class,
    multiplier=0.1,
    minority_class=1,
    random_state=0,
)
np.bincount(y_small)  # => array([50,  5, 50])

# verbose=True prints the class counts before and after, as two lines:
# "The original target distribution in the dataset is: Counter({...})" and
# "Make the dataset imbalanced: Counter({...})".

####################################################
## 2. fetch_datasets
####################################################

# fetch_datasets() downloads the benchmark datasets one time and keeps them
# in data_home (default ~/scikit_learn_data). It needs the network, so the
# example is in comments.
#
# from imblearn.datasets import fetch_datasets
# datasets = fetch_datasets(filter_data=("ecoli", "abalone_19"))
# list(datasets)  # => ['ecoli', 'abalone_19']
#
# Each dataset is a Bunch with data, target, and DESCR. The target is
# binary: -1 for the majority class and 1 for the minority class.
# ecoli = datasets["ecoli"]
# ecoli.data.shape  # => (336, 7)
# np.unique(ecoli.target, return_counts=True)
# # => (array([-1,  1]), array([301,  35]))

# Parameters of fetch_datasets():
# - filter_data: a tuple of names or IDs (1 to 27). None gives all of them.
# - data_home: the folder for the files.
# - download_if_missing=True: if False, raise an error when the files are
#   not in data_home.
# - shuffle=False and random_state: shuffle the samples of each dataset.
# - verbose=False: print the download progress.

# The names of the 27 datasets: ecoli, optical_digits, satimage, pen_digits,
# abalone, sick_euthyroid, spectrometer, car_eval_34, isolet, us_crime,
# yeast_ml8, scene, libras_move, thyroid_sick, coil_2000, arrhythmia,
# solar_flare_m0, oil, car_eval_4, wine_quality, letter_img, yeast_me2,
# webpage, ozone_level, mammography, protein_homo, abalone_19.

####################################################
## 3. References
####################################################

# - API reference: https://imbalanced-learn.org/0.14/references/datasets.html
# - User guide: https://imbalanced-learn.org/0.14/datasets/index.html

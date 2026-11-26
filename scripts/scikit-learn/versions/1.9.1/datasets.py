"""Learn sklearn.datasets in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.datasets

sklearn.datasets gives data to learn and test with. The load_* functions
read small datasets that come with the package. The make_* functions make
random data with a known structure. The fetch_* functions download larger
datasets and keep them in a local folder.

Install:
    pip install scikit-learn==1.9.1
    pip install pandas pillow
"""

import tempfile
from pathlib import Path

import numpy as np
from sklearn.datasets import (
    clear_data_home,
    dump_svmlight_file,
    get_data_home,
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_files,
    load_iris,
    load_linnerud,
    load_sample_image,
    load_sample_images,
    load_svmlight_file,
    load_svmlight_files,
    load_wine,
    make_biclusters,
    make_blobs,
    make_checkerboard,
    make_circles,
    make_classification,
    make_friedman1,
    make_friedman2,
    make_friedman3,
    make_gaussian_quantiles,
    make_hastie_10_2,
    make_low_rank_matrix,
    make_moons,
    make_multilabel_classification,
    make_regression,
    make_s_curve,
    make_sparse_coded_signal,
    make_sparse_spd_matrix,
    make_sparse_uncorrelated,
    make_spd_matrix,
    make_swiss_roll,
)

####################################################
## 1. Toy datasets (load_*)
####################################################

# A load_* function returns a Bunch: a dict with attribute access.
iris = load_iris()
sorted(iris.keys())  # => ['DESCR', 'data', 'data_module', 'feature_names', 'filename',
#                         'frame', 'target', 'target_names']
iris.data.shape  # => (150, 4)
iris.target_names  # => array(['setosa', 'versicolor', 'virginica'], dtype='<U10')
iris.feature_names[:2]  # => ['sepal length (cm)', 'sepal width (cm)']

# return_X_y=True returns only (X, y).
X, y = load_iris(return_X_y=True)
X[0]  # => array([5.1, 3.5, 1.4, 0.2])

# as_frame=True gives pandas objects. frame has the features and the target.
iris_frame = load_iris(as_frame=True)
iris_frame.frame.shape  # => (150, 5)
iris_frame.target.name  # => 'target'

# The other toy datasets.
load_wine(return_X_y=True)[0].shape  # => (178, 13)
load_breast_cancer(return_X_y=True)[0].shape  # => (569, 30)
load_digits(return_X_y=True)[0].shape  # => (1797, 64)
load_diabetes(return_X_y=True)[0].shape  # => (442, 10)

# load_digits(n_class=2) keeps only the digits 0 and 1.
np.unique(load_digits(n_class=2).target)  # => array([0, 1])

# load_diabetes(scaled=False) gives the original feature values.
load_diabetes(scaled=False).data[0, :2]  # => array([59.,  2.])

# load_linnerud() has 3 targets for each sample (multi-output).
linnerud = load_linnerud()
linnerud.data.shape, linnerud.target.shape  # => ((20, 3), (20, 3))

# The two sample images need the pillow package.
load_sample_image("china.jpg").shape  # => (427, 640, 3)
len(load_sample_images().images)  # => 2

####################################################
## 2. Generators for classification and clustering
####################################################

# make_classification() makes n_informative useful features.
X, y = make_classification(
    n_samples=100,
    n_features=5,
    n_informative=3,
    n_redundant=1,
    n_classes=3,
    random_state=0,
)
X.shape, np.bincount(y)  # => ((100, 5), array([34, 33, 33]))

# weights gives the fraction of samples in each class.
X, y = make_classification(n_samples=100, weights=[0.9], random_state=0)
np.bincount(y)  # => array([91,  9])

# make_blobs() makes Gaussian clusters. Use it to test clustering.
X, y, centers = make_blobs(
    n_samples=6,
    centers=2,
    cluster_std=0.5,
    random_state=0,
    return_centers=True,
)
y  # => array([1, 1, 0, 0, 1, 0])
centers.round(2)  # => array([[0.98, 4.3 ],
#                             [2.06, 0.9 ]])

# make_moons() and make_circles() make shapes that are not linear.
X, y = make_moons(n_samples=6, noise=0.1, random_state=0)
X.shape  # => (6, 2)
X, y = make_circles(n_samples=6, factor=0.5, random_state=0)
np.hypot(X[:, 0], X[:, 1]).round(2)  # => array([0.5, 1. , 1. , 0.5, 1. , 0.5])

# make_gaussian_quantiles() makes classes from the quantiles of a Gaussian.
X, y = make_gaussian_quantiles(n_samples=9, n_classes=3, random_state=0)
np.bincount(y)  # => array([3, 3, 3])

# make_hastie_10_2() makes the binary problem from Hastie et al. (labels -1, 1).
X, y = make_hastie_10_2(n_samples=10, random_state=0)
np.unique(y)  # => array([-1.,  1.])

# make_multilabel_classification() gives a label indicator matrix.
X, Y = make_multilabel_classification(n_samples=3, n_classes=4, random_state=0)
Y  # => array([[1, 0, 1, 0],
#              [0, 0, 0, 0],
#              [1, 0, 1, 0]])

####################################################
## 3. Generators for regression
####################################################

# make_regression() makes a linear target. coef=True also returns the
# true coefficients.
X, y, coef = make_regression(
    n_samples=10,
    n_features=3,
    n_informative=2,
    noise=0.0,
    coef=True,
    random_state=0,
)
coef.round(2)  # => array([68.18,  0.  , 94.37])
np.allclose(X @ coef, y)  # => True

# n_targets makes more than one target.
make_regression(n_samples=10, n_targets=2, random_state=0)[1].shape  # => (10, 2)

# The Friedman problems have a known non-linear target.
make_friedman1(n_samples=5, random_state=0)[0].shape  # => (5, 10)
make_friedman2(n_samples=5, random_state=0)[0].shape  # => (5, 4)
make_friedman3(n_samples=5, random_state=0)[0].shape  # => (5, 4)

# make_sparse_uncorrelated() uses only 4 of the features.
X, y = make_sparse_uncorrelated(n_samples=5, n_features=6, random_state=0)
X.shape  # => (5, 6)

####################################################
## 4. Generators for manifolds and matrices
####################################################

# make_s_curve() and make_swiss_roll() make 3D points on a 2D surface.
# t is the position on the surface.
X, t = make_s_curve(n_samples=5, random_state=0)
X.shape  # => (5, 3)
X, t = make_swiss_roll(n_samples=5, hole=True, random_state=0)
X.shape  # => (5, 3)

# make_low_rank_matrix() has singular values that go down fast.
low_rank = make_low_rank_matrix(
    n_samples=6,
    n_features=4,
    effective_rank=1,
    random_state=0,
)
singular_values = np.linalg.svd(low_rank, compute_uv=False)
singular_values.round(3)  # => array([1.   , 0.636, 0.419, 0.37 ])

# make_spd_matrix() makes a symmetric positive-definite matrix.
spd = make_spd_matrix(n_dim=3, random_state=0)
bool(np.all(np.linalg.eigvalsh(spd) > 0))  # => True

# make_sparse_spd_matrix() makes a sparse one. alpha is the sparsity.
sparse_spd = make_sparse_spd_matrix(n_dim=4, alpha=0.9, random_state=0)
int((sparse_spd == 0).sum())  # => 8

# make_sparse_coded_signal() makes Y = X @ D with a sparse X.
Y, D, codes = make_sparse_coded_signal(
    n_samples=5,
    n_components=6,
    n_features=4,
    n_nonzero_coefs=2,
    random_state=0,
)
Y.shape, D.shape, codes.shape  # => ((5, 4), (6, 4), (5, 6))
(codes != 0).sum(axis=1)  # => array([2, 2, 2, 2, 2])

# make_biclusters() and make_checkerboard() make data for biclustering.
data, rows, columns = make_biclusters((4, 6), n_clusters=2, random_state=0)
data.shape, rows.shape, columns.shape  # => ((4, 6), (2, 4), (2, 6))
data, rows, columns = make_checkerboard((4, 6), n_clusters=(2, 3), random_state=0)
rows.shape, columns.shape  # => ((6, 4), (6, 6))

####################################################
## 5. Files on disk
####################################################

with tempfile.TemporaryDirectory() as folder:
    # dump_svmlight_file() writes the sparse svmlight / libsvm format.
    # f is a file name (str) or an open file.
    path = Path(folder) / "data.svm"
    dump_svmlight_file(np.array([[1.0, 0.0], [0.0, 2.0]]), np.array([0, 1]), str(path))
    path.read_text().splitlines()  # => ['0 0:1', '1 1:2']

    # load_svmlight_file() reads it back. X is a sparse matrix.
    X_sparse, y_loaded = load_svmlight_file(path)
    X_sparse.toarray()  # => array([[1., 0.],
    #                               [0., 2.]])

    # load_svmlight_files() reads many files with the same number of features.
    X1, y1, X2, y2 = load_svmlight_files([path, path])
    X2.shape  # => (2, 2)

    # load_files() reads text files. Each subfolder is one category.
    for category, text in [("pos", "good"), ("neg", "bad")]:
        (Path(folder) / "texts" / category).mkdir(parents=True)
        (Path(folder) / "texts" / category / "1.txt").write_text(text)
    texts = load_files(Path(folder) / "texts", encoding="utf-8", random_state=0)
    texts.target_names  # => ['neg', 'pos']
    sorted(texts.data)  # => ['bad', 'good']

    # get_data_home() gives the folder of the fetched datasets.
    # The default is ~/scikit_learn_data or $SCIKIT_LEARN_DATA.
    data_home = get_data_home(data_home=Path(folder) / "cache")
    Path(data_home).name  # => 'cache'

    # clear_data_home() deletes that folder and all the data in it.
    clear_data_home(data_home=data_home)
    Path(data_home).exists()  # => False

####################################################
## 6. Download datasets (fetch_*)
####################################################

# The fetch_* functions download the data one time, then use the local copy.
# They need the network. Thus this file shows them only in comments.
# fetch_california_housing(as_frame=True)  # Regression, 20640 samples.
# fetch_covtype()  # Forest cover type, 581012 samples.
# fetch_kddcup99(subset="SA")  # Network intrusion detection.
# fetch_20newsgroups(subset="train", categories=["sci.space"])  # Text.
# fetch_20newsgroups_vectorized(subset="test")  # Text as TF-IDF features.
# fetch_lfw_people(min_faces_per_person=70)  # Face images with names.
# fetch_lfw_pairs(subset="test")  # Pairs of face images.
# fetch_olivetti_faces()  # 400 face images.
# fetch_rcv1(subset="train")  # Reuters news, multilabel.
# fetch_species_distributions()  # Species presence data.

# fetch_openml() downloads any dataset from openml.org by name or by data_id.
# fetch_openml("titanic", version=1, as_frame=True)

# fetch_file() downloads one file to a folder, with an optional sha256 check.
# fetch_file("https://example.com/data.csv", folder="data")

####################################################
## 7. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.datasets.html
# - User guide: https://scikit-learn.org/1.9/datasets.html
# - Toy datasets: https://scikit-learn.org/1.9/datasets/toy_dataset.html
# - Generated datasets: https://scikit-learn.org/1.9/datasets/sample_generators.html

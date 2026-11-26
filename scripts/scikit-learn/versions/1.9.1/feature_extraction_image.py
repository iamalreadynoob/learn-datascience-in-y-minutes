"""Learn sklearn.feature_extraction.image in Y minutes.

Module: scikit-learn 1.9.1
Part:   sklearn.feature_extraction.image

sklearn.feature_extraction.image cuts images into small patches and builds
graphs of the pixels. Use the patches to learn image features, for example
with dictionary learning. Use the pixel graph as the connectivity for
clustering.

Install:
    pip install scikit-learn==1.9.1
"""

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.image import (
    PatchExtractor,
    extract_patches_2d,
    grid_to_graph,
    img_to_graph,
    reconstruct_from_patches_2d,
)

image = np.arange(16, dtype=float).reshape(4, 4)

####################################################
## 1. Extract patches
####################################################

# extract_patches_2d() gives all the patches of patch_size from one image.
patches = extract_patches_2d(image, patch_size=(2, 2))
patches.shape  # => (9, 2, 2)
patches[0]  # => array([[0., 1.],
#                       [4., 5.]])

# max_patches gives a random subset. An int is a count, a float a fraction.
extract_patches_2d(image, (2, 2), max_patches=3, random_state=0).shape  # => (3, 2, 2)

# The image can have color channels: (height, width, n_channels).
color = np.zeros((4, 4, 3))
extract_patches_2d(color, (2, 2)).shape  # => (9, 2, 2, 3)

# reconstruct_from_patches_2d() puts all the patches back. It uses the mean
# of the overlapping pixels.
reconstruct_from_patches_2d(patches, (4, 4))  # => array([[ 0.,  1.,  2.,  3.],
#                                                         [ 4.,  5.,  6.,  7.],
#                                                         [ 8.,  9., 10., 11.],
#                                                         [12., 13., 14., 15.]])

# PatchExtractor does the same for many images (a 3D array).
images = np.stack([image, image * 2])
extractor = PatchExtractor(patch_size=(3, 3), max_patches=2, random_state=0)
extractor.fit_transform(images).shape  # => (4, 3, 3)
extractor.transform(images[:1]).shape  # => (2, 3, 3)

####################################################
## 2. Pixel graphs
####################################################

# grid_to_graph() connects each pixel to its neighbors.
# The result is a sparse adjacency matrix (n_pixels, n_pixels).
graph = grid_to_graph(2, 3)
graph.shape  # => (6, 6)
graph.toarray()  # => array([[1, 1, 0, 1, 0, 0],
#                            [1, 1, 1, 0, 1, 0],
#                            [0, 1, 1, 0, 0, 1],
#                            [1, 0, 0, 1, 1, 0],
#                            [0, 1, 0, 1, 1, 1],
#                            [0, 0, 1, 0, 1, 1]])

# n_z adds a third dimension. mask keeps only some pixels.
mask = np.array([[True, True, False], [True, True, True]])
grid_to_graph(2, 3, mask=mask).shape  # => (5, 5)

# img_to_graph() also stores the gradient between the neighbors.
small = np.array([[0.0, 1.0], [5.0, 3.0]])
img_to_graph(small).toarray()  # => array([[0., 1., 5., 0.],
#                                          [1., 1., 0., 2.],
#                                          [5., 0., 5., 2.],
#                                          [0., 2., 2., 3.]])

# return_as=np.ndarray gives a dense array.
type(img_to_graph(small, return_as=np.ndarray)).__name__  # => 'ndarray'

# Use the graph as connectivity. Then only neighbor pixels join a cluster.
pixels = np.array([[0.0, 0.0, 9.0], [0.0, 9.0, 9.0]])
connectivity = grid_to_graph(*pixels.shape)
ward = AgglomerativeClustering(n_clusters=2, connectivity=connectivity)
ward.fit(pixels.reshape(-1, 1)).labels_.reshape(pixels.shape)  # => array([[1, 1, 0],
#                                                                          [1, 0, 0]])

####################################################
## 3. References
####################################################

# - API reference: https://scikit-learn.org/1.9/api/sklearn.feature_extraction.html#module-sklearn.feature_extraction.image
# - User guide: https://scikit-learn.org/1.9/modules/feature_extraction.html#image-feature-extraction

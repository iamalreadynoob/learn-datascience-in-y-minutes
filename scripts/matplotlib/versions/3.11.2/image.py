"""Learn matplotlib.image in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.image

matplotlib.image reads and writes image files and gives the image artists.
imread() and imsave() load and save PNG files and other formats.
AxesImage (the result of imshow()) draws an array on an Axes. Use the other
image classes for images on a figure, in a box, or on a nonuniform grid.

Install:
    pip install matplotlib==3.11.2
"""

import io
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import image
from matplotlib.transforms import Bbox, TransformedBbox
from PIL import Image

pixels = np.arange(12, dtype=float).reshape(3, 4)

####################################################
## 1. Read and write image files
####################################################

# imsave() writes an array as an image. A 2D array uses a colormap. vmin,
# vmax, cmap, and origin change the result. The extension selects the
# format.
with tempfile.TemporaryDirectory() as tmp:
    png_path = Path(tmp) / "pixels.png"
    image.imsave(png_path, pixels, cmap="gray")

    # imread() reads a PNG file into a float array (0 to 1) with RGBA
    # channels. Other formats need Pillow and give uint8 arrays.
    loaded = image.imread(png_path)
    loaded.shape, loaded.dtype  # => ((3, 4, 4), dtype('float32'))

# imsave() also writes to a file object. Give format.
buffer = io.BytesIO()
image.imsave(buffer, np.zeros((2, 2, 3)), format="png")
buffer.getvalue()[:4]  # => b'\x89PNG'

# pil_to_array() converts a Pillow image to an array.
image.pil_to_array(Image.new("RGB", (4, 2), "red")).shape  # => (2, 4, 3)

# thumbnail() is deprecated in 3.11. Use Image.thumbnail() of Pillow.

####################################################
## 2. AxesImage
####################################################

# imshow() returns an AxesImage. get_extent() returns (left, right, bottom,
# top). set_extent() changes it.
fig, ax = plt.subplots()
axes_image = ax.imshow(pixels, cmap="viridis", interpolation="nearest")
type(axes_image).__name__, axes_image.get_extent()  # => ('AxesImage', [-0.5, 3.5, 2.5,
#                                                        -0.5])
axes_image.set_extent((0, 4, 0, 3))
axes_image.get_extent()  # => [0, 4, 0, 3]

# set_data() replaces the array. get_size() returns (rows, columns).
axes_image.set_data(np.ones((2, 2)))
axes_image.get_size()  # => (2, 2)

# set_interpolation() selects the resampling: "nearest", "bilinear",
# "bicubic", "antialiased", and more. set_interpolation_stage() selects the
# data or the RGBA stage. set_resample() turns on full resampling.
axes_image.set_interpolation("bilinear")
axes_image.set_interpolation_stage("rgba")
axes_image.set_resample(True)
axes_image.get_interpolation(), axes_image.get_interpolation_stage()  # => ('bilinear',
#     'rgba')
axes_image.get_resample()  # => True

# set_filternorm() and set_filterrad() set the filter of the
# interpolation.
axes_image.set_filternorm(False)
axes_image.set_filterrad(2.0)
axes_image.get_filternorm(), axes_image.get_filterrad()  # => (False, 2.0)

# get_cursor_data() returns the value under the mouse. make_image() makes
# the RGBA image for a renderer. get_window_extent() is the box in pixels.
fig.canvas.draw()
axes_image.get_window_extent().width > 0  # => np.True_

# alpha can be an array: one alpha for each pixel. For an RGBA image,
# imshow() multiplies the alpha channel by it (changed in 3.11).
faded = ax.imshow(np.ones((2, 2, 4)), alpha=np.array([[1.0, 0.5], [0.5, 0.0]]))
np.asarray(faded.get_alpha()).shape  # => (2, 2)
plt.close(fig)

####################################################
## 3. FigureImage, BboxImage, NonUniformImage, PcolorImage
####################################################

# FigureImage draws an array in pixels on the figure. Figure.figimage()
# makes one. xo and yo are the offset in pixels.
fig = plt.figure(figsize=(2, 2), dpi=50)
figure_image = fig.figimage(pixels, xo=10, yo=10, cmap="gray")
type(figure_image).__name__, figure_image.get_extent()  # => ('FigureImage', (9.5, 13.5,
#     9.5, 12.5))
figure_image.set_data(np.zeros((5, 5)))
figure_image.get_extent()  # => (9.5, 14.5, 9.5, 14.5)
figure_image.zorder  # => 0
plt.close(fig)

# BboxImage draws an array in a Bbox, for example in figure coordinates.
fig, ax = plt.subplots()
box = Bbox.from_bounds(0.1, 0.1, 0.3, 0.3)
boxed = image.BboxImage(TransformedBbox(box, ax.transAxes), cmap="magma")
boxed.set_data(pixels)
ax.add_artist(boxed)
type(boxed).__name__, boxed.get_window_extent().width > 0  # => ('BboxImage', np.True_)

# NonUniformImage draws data on a grid with uneven x and y positions.
# Only "nearest" and "bilinear" interpolation work. Set the colormap
# before set_data(): later changes raise RuntimeError.
uneven = image.NonUniformImage(ax, interpolation="nearest")
uneven.set_cmap("magma")
uneven.set_data([0, 1, 4], [0, 2], np.arange(6.0).reshape(2, 3))
ax.add_image(uneven)
uneven.get_extent()  # => (np.float32(0.0), np.float32(4.0), np.float32(0.0),
#                         np.float32(2.0))
uneven.set_interpolation("bilinear")

# PcolorImage draws a grid with cell edges. Axes.pcolorfast() uses it for
# uneven rectangular grids.
cells = image.PcolorImage(ax, [0, 1, 3], [0, 1, 2], np.array([[1.0, 2.0], [3.0, 4.0]]))
ax.add_image(cells)
cells.set_data([0, 2, 3], [0, 1, 2], np.array([[4.0, 3.0], [2.0, 1.0]]))
np.asarray(cells.get_array()).ravel()  # => array([4., 3., 2., 1.])
plt.close(fig)

####################################################
## 4. composite_images()
####################################################

# composite_images() combines many images into one image for a renderer.
# The vector backends use it when rcParams["image.composite_image"] is True.
fig, ax = plt.subplots()
first = ax.imshow(pixels, extent=(0, 1, 0, 1))
second = ax.imshow(pixels, extent=(1, 2, 0, 1))
fig.canvas.draw()
renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
combined, offset_x, offset_y = image.composite_images([first, second], renderer)
combined.ndim, combined.shape[2]  # => (3, 4)
plt.close("all")

####################################################
## 5. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/image_api.html
# - Image tutorial: https://matplotlib.org/3.11.2/tutorials/images.html
# - Interpolations for imshow: https://matplotlib.org/3.11.2/gallery/images_contours_and_fields/interpolation_methods.html

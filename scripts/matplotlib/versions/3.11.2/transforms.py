"""Learn matplotlib.transforms in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.transforms

matplotlib.transforms converts coordinates between systems: data, Axes
(0 to 1), Figure (0 to 1), and display (pixels). Each artist has a
transform. Bbox objects hold boxes. Use transforms to place artists in
Axes or Figure coordinates, to mix two systems, or to offset an artist in
points.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import transforms
from matplotlib.patches import Circle
from matplotlib.path import Path
from matplotlib.transforms import Affine2D, Bbox

fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
ax.set_xlim(0, 10)
ax.set_ylim(0, 100)

####################################################
## 1. The coordinate systems
####################################################

# transData maps data to pixels. transAxes maps Axes coordinates (0 to 1).
# transFigure maps Figure coordinates. dpi_scale_trans maps inches.
ax.transData.transform((5, 50))  # => array([205. , 148.5])
ax.transAxes.transform((0.5, 0.5))  # => array([205. , 148.5])
fig.transFigure.transform((1, 1))  # => array([400., 300.])
fig.dpi_scale_trans.transform((1, 1))  # => array([100., 100.])

# inverted() maps the other way: from pixels to data.
ax.transData.inverted().transform((205.0, 148.5))  # => array([ 5., 50.])

# Add transforms to chain them: first the left one, then the right one.
data_to_axes = ax.transData + ax.transAxes.inverted()
data_to_axes.transform((5, 50))  # => array([0.5, 0.5])

####################################################
## 2. Affine2D
####################################################

# Affine2D is a 2D affine transform. Chain translate(), scale(), rotate(),
# rotate_deg(), rotate_around(), skew(), and skew_deg().
move = Affine2D().scale(2).translate(1, 0)
move.transform([[1, 1]])  # => array([[3., 2.]])
Affine2D().rotate_deg(90).transform([[1, 0]]).round(6)  # => array([[0., 1.]])
Affine2D().rotate_deg_around(1, 1, 180).transform([[0, 0]]).round(6)  # => array([[2.,
#     2.]])
Affine2D().skew_deg(45, 0).transform([[0, 1]]).round(6)  # => array([[1., 1.]])

# get_matrix() returns the 3 x 3 matrix. set_matrix() and clear() set it.
# from_values() makes one from (a, b, c, d, e, f).
move.get_matrix()  # => array([[2., 0., 1.],
#                              [0., 2., 0.],
#                              [0., 0., 1.]])
Affine2D.from_values(1, 0, 0, 1, 5, 5).transform([[0, 0]])  # => array([[5., 5.]])
Affine2D().set_matrix(np.eye(3))
Affine2D().is_affine, Affine2D().clear().get_matrix()[0, 2]  # => (True,
#     np.float64(0.0))

# transform_path() and transform_affine() work on Path objects and points.
Affine2D().scale(3).transform_path(Path([(0, 0), (1, 1)])).vertices  # =>
#     array([[0., 0.],
#            [3., 3.]])

# The other affine classes: IdentityTransform, BlendedAffine2D,
# CompositeAffine2D, AffineDeltaTransform (ignores the translation), and
# ScaledTranslation (a translation in inches, scaled by a transform).
transforms.IdentityTransform().transform([[3, 4]])  # => array([[3, 4]])
transforms.AffineDeltaTransform(move).transform([[1, 1]])  # => array([[2., 2.]])
transforms.ScaledTranslation(1, 0, fig.dpi_scale_trans).transform([[0, 0]])  # =>
#     array([[100., 0.]])
type(Affine2D() + Affine2D()).__name__  # => 'CompositeAffine2D'
(
    issubclass(Affine2D, transforms.Affine2DBase),
    issubclass(transforms.Affine2DBase, transforms.AffineBase),
)  # =>
#     (True, True)

####################################################
## 3. Blended transforms and offsets
####################################################

# blended_transform_factory() uses one transform for x and another for y.
# Use it to place an artist at a data x over the full Axes height.
blend = transforms.blended_transform_factory(ax.transData, ax.transAxes)
type(blend).__name__, blend.transform((5, 1))  # => ('BlendedGenericTransform',
#                                                   array([205., 264.]))
type(transforms.BlendedGenericTransform(ax.transData, ax.transAxes)).__name__  # =>
#     'BlendedGenericTransform'

# composite_transform_factory() chains two transforms, like +.
# CompositeGenericTransform is the result for non-affine transforms.
type(transforms.composite_transform_factory(Affine2D(), Affine2D())).__name__  # =>
#     'CompositeAffine2D'
type(transforms.CompositeGenericTransform(ax.transData, Affine2D())).__name__  # =>
#     'CompositeGenericTransform'

# offset_copy() returns a transform that moves an artist by x and y points.
shifted = transforms.offset_copy(ax.transData, fig=fig, x=10, y=0, units="points")
shifted.transform((5, 50)) - ax.transData.transform((5, 50))  # => array([13.88888889,
#     0. ])

# TransformWrapper holds a transform that you can replace later.
wrapper = transforms.TransformWrapper(Affine2D())
wrapper.set(Affine2D().scale(2))
wrapper.transform([[1, 1]])  # => array([[2., 2.]])

####################################################
## 4. Bbox
####################################################

# Bbox holds a box as [[x0, y0], [x1, y1]]. from_bounds() takes (x, y,
# width, height). from_extents() takes (x0, y0, x1, y1).
box = Bbox.from_bounds(1, 2, 3, 4)
np.round(box.bounds, 2), box.extents  # => (array([1., 2., 3., 4.]), array([1., 2., 4.,
#                                          6.]))
box.x0, box.y1, box.width, box.height  # => (np.float64(1.0), np.float64(6.0),
#                                           np.float64(3.0), np.float64(4.0))
Bbox.from_extents(0, 0, 1, 1).size  # => array([1., 1.])

# contains(), overlaps(), union(), intersection(), expanded(), padded(),
# shrunk(), and translated() test and change boxes.
box.contains(2, 3), box.overlaps(Bbox.from_bounds(0, 0, 1.5, 2.5))  # => (np.True_,
#     np.True_)
np.round(Bbox.union([box, Bbox.from_bounds(0, 0, 1, 1)]).bounds, 2)  # => array([0., 0.,
#     4., 6.])
Bbox.intersection(box, Bbox.from_bounds(0, 0, 2, 3))  # => Bbox([[1.0, 2.0], [2.0,
#                                                          3.0]])
np.round(box.padded(1).bounds, 2), np.round(box.translated(1, 1).bounds, 2)  # =>
#     (array([0., 1., 5., 6.]), array([2., 3., 3., 4.]))

# Bbox.unit() is the unit box. Bbox.null() is an empty box. update_from_data_xy()
# grows a box to hold points.
grow = Bbox.null()
grow.update_from_data_xy(np.array([[1, 2], [5, 0]]))
np.round(grow.bounds, 2), np.round(Bbox.unit().bounds, 2)  # => (array([1., 0., 4.,
#     2.]), array([0., 0., 1., 1.]))

# count_bboxes_overlapping_bbox() counts the boxes that overlap one box.
transforms.count_bboxes_overlapping_bbox(  # type: ignore[attr-defined]
    box,
    [Bbox.from_bounds(2, 3, 1, 1), Bbox.unit()],
)  # =>
#     1

# TransformedBbox follows a box through a transform. LockableBbox locks some
# of its edges. BboxTransform, BboxTransformTo, and BboxTransformFrom map
# boxes to boxes.
pixels = transforms.TransformedBbox(Bbox.unit(), ax.transAxes)
np.round(pixels.bounds, 2)  # => array([ 50., 33., 310., 231.])
np.round(transforms.LockableBbox(box, x0=0).bounds, 2)  # => array([0., 2., 4., 4.])
transforms.BboxTransform(Bbox.unit(), box).transform([[1, 1]])  # => array([[4., 6.]])
transforms.BboxTransformTo(box).transform([[0, 0]])  # => array([[1., 2.]])
transforms.BboxTransformFrom(box).transform([[4, 6]])  # => array([[1., 1.]])
(
    issubclass(Bbox, transforms.BboxBase),
    issubclass(transforms.BboxBase, transforms.TransformNode),
)  # =>
#     (True, True)

####################################################
## 5. Transformed paths and the Transform base class
####################################################

# TransformedPath and TransformedPatchPath cache a path with a transform.
cached = transforms.TransformedPath(Path([(0, 0), (1, 1)]), Affine2D().scale(2))
cached.get_fully_transformed_path().vertices  # => array([[0., 0.],
#                                                         [2., 2.]])
type(transforms.TransformedPatchPath(Circle((0, 0), 1))).__name__  # =>
#     'TransformedPatchPath'

# Transform is the base class. input_dims, output_dims, is_affine, and
# is_separable describe a transform.
ax.transData.input_dims, ax.transData.is_affine, ax.transData.is_separable  # => (2,
#     True, True)
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/transformations.html
# - Transformations tutorial: https://matplotlib.org/3.11.2/users/explain/artists/transforms_tutorial.html

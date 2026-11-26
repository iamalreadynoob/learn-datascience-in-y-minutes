"""Learn matplotlib.bezier in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.bezier

matplotlib.bezier evaluates and splits Bezier curves. matplotlib uses these
functions to draw arrows, to cut a path at the edge of a patch, and to draw
curves with a width. Use them when you draw your own curved shapes.

Install:
    pip install matplotlib==3.11.2
"""

import numpy as np
from matplotlib import bezier
from matplotlib.path import Path

# The control points of a quadratic Bezier curve (degree 2).
control = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]])

####################################################
## 1. BezierSegment
####################################################

# BezierSegment is one Bezier curve. Call it with values of t (0 to 1) to
# get the points on the curve.
segment = bezier.BezierSegment(control)
segment.degree, segment.dimension  # => (2, 2)
segment([0.0, 0.5, 1.0])  # => array([[0., 0.],
#                                     [1., 1.],
#                                     [2., 0.]])

# control_points returns the points. polynomial_coefficients gives the
# polynomial form of the curve.
segment.control_points  # => array([[0., 0.],
#                                   [1., 2.],
#                                   [2., 0.]])
segment.polynomial_coefficients  # => array([[ 0.,  0.],
#                                            [ 2.,  4.],
#                                            [ 0., -4.]])

# axis_aligned_extrema() returns the dimensions and the t values of the
# minimums and the maximums of the curve.
segment.axis_aligned_extrema()  # => (array([1]), array([0.5]))

# point_at_t() is deprecated in 3.11. Call the segment with t.
segment(0.25)  # => array([0.5 , 0.75])

####################################################
## 2. Split a curve
####################################################

# split_de_casteljau() splits a curve at t into two curves.
left, right = bezier.split_de_casteljau(control, 0.5)
left  # => [array([0., 0.]), array([0.5, 1. ]), array([1., 1.])]
right  # => [array([1., 1.]), array([1.5, 1. ]), array([2., 0.])]

# inside_circle() returns a function that tests if a point is in a circle.
inside = bezier.inside_circle(0.0, 0.0, 0.5)
inside((0.1, 0.1)), inside((1.0, 1.0))  # => (True, False)

# find_bezier_t_intersecting_with_closedpath() finds the t values around the
# point where the curve leaves a closed area. split_bezier_intersecting_with
# _closedpath() splits the curve there.
t0, t1 = bezier.find_bezier_t_intersecting_with_closedpath(
    lambda t: tuple(segment(t)),
    inside,
)
round(t0, 2), round(t1, 2)  # => (0.12, 0.12)
inner, outer = bezier.split_bezier_intersecting_with_closedpath(control, inside)
len(inner), len(outer)  # => (3, 3)

# split_path_inout() splits a Path at the edge of the area. Arrows use it to
# stop at the edge of a patch.
path = Path(control, [Path.MOVETO, Path.CURVE3, Path.CURVE3])
path_in, path_out = bezier.split_path_inout(path, inside)
path_in.codes, path_out.codes  # => (array([1, 3, 3], dtype=uint8), array([1, 3, 3],
#                                   dtype=uint8))

# NonIntersectingPathException means that the curve does not cross the edge.
issubclass(bezier.NonIntersectingPathException, ValueError)  # => True

####################################################
## 3. Lines, normals, and parallel curves
####################################################

# get_cos_sin() returns the direction of a line from (x0, y0) to (x1, y1).
bezier.get_cos_sin(0, 0, 1, 1)  # => (0.7071067811865475, 0.7071067811865475)

# check_if_parallel() returns 1 for the same direction, -1 for the opposite
# direction, and False if the lines are not parallel.
bezier.check_if_parallel(1, 0, 2, 0), bezier.check_if_parallel(1, 0, 0, 1)  # => (1,
#     False)

# get_intersection() finds the point where two lines cross. Each line is a
# point and a direction (cos, sin).
bezier.get_intersection(0, 0, 1, 0, 1, -1, 0, 1)  # => (1.0, 0.0)

# get_normal_points() returns two points at a distance on the normal line.
bezier.get_normal_points(0, 0, 1, 0, 1)  # => (0, -1, 0, 1)

# find_control_points() finds the control points of a quadratic curve
# through three points (start, middle at t=0.5, end).
bezier.find_control_points(0, 0, 1, 1, 2, 0)  # => [(0, 0), (1.0, 2.0), (2, 0)]

# get_parallels() returns two quadratic curves at a distance width/2 on each
# side. make_wedged_bezier2() makes a curve whose width changes (w1 at the
# start, wm in the middle, w2 at the end).
left_side, right_side = bezier.get_parallels(control.tolist(), 0.2)
np.round(left_side, 3)  # => array([[ 0.179, -0.089],
#                                   [ 1.   ,  1.553],
#                                   [ 1.821, -0.089]])
wedge_left, wedge_right = bezier.make_wedged_bezier2(
    control.tolist(),
    0.2,
    w1=1,
    wm=0.5,
    w2=0,
)
len(wedge_left), len(wedge_right)  # => (3, 3)

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/bezier_api.html
# - Path tutorial: https://matplotlib.org/3.11.2/users/explain/artists/paths.html

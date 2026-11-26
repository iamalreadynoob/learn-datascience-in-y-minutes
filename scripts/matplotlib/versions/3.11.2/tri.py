"""Learn matplotlib.tri in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.tri

matplotlib.tri works with unstructured triangular grids. A Triangulation
connects points into triangles (Delaunay by default). The interpolators,
the refiners, and the analyzer use it, and the triplot(), tripcolor(), and
tricontour() functions draw it. Use it for data at scattered points.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import tri

x = np.array([0.0, 1.0, 0.0, 1.0, 0.5])
y = np.array([0.0, 0.0, 1.0, 1.0, 0.5])
z = x**2 + y

####################################################
## 1. Triangulation
####################################################

# Triangulation(x, y) makes a Delaunay triangulation. triangles is an
# (ntri, 3) array of point indexes.
triangulation = tri.Triangulation(x, y)
triangulation.triangles.shape  # => (4, 3)

# Give triangles to use your own triangles.
own = tri.Triangulation(x, y, triangles=[[0, 1, 4], [1, 3, 4], [3, 2, 4], [2, 0, 4]])
own.edges.shape, own.neighbors[0]  # => ((8, 2), array([-1, 1, 3], dtype=int32))

# set_mask() hides triangles. get_masked_triangles() returns the others.
own.set_mask([True, False, False, False])
own.get_masked_triangles().shape  # => (3, 3)

# calculate_plane_coefficients() returns the plane (a, b, c) of z = ax + by
# + c on each triangle.
own.calculate_plane_coefficients(z).shape  # => (4, 3)

# get_from_args_and_kwargs() reads the arguments of the tri* functions.
# get_cpp_triangulation() returns the C++ object.
found, args, kwargs = tri.Triangulation.get_from_args_and_kwargs(x, y, z)
type(found).__name__, len(args)  # => ('Triangulation', 1)
type(triangulation.get_cpp_triangulation()).__name__  # => 'Triangulation'

####################################################
## 2. Find triangles and interpolate
####################################################

# get_trifinder() returns a TrapezoidMapTriFinder. Call it with points to
# get the index of the triangle of each point (-1 if outside).
finder = triangulation.get_trifinder()
type(finder).__name__, isinstance(finder, tri.TriFinder)  # => ('TrapezoidMapTriFinder',
#     True)
finder([0.1, 2.0], [0.05, 2.0])  # => array([ 0, -1], dtype=int32)
type(tri.TrapezoidMapTriFinder(triangulation)).__name__  # => 'TrapezoidMapTriFinder'

# LinearTriInterpolator interpolates z linearly in each triangle.
# CubicTriInterpolator gives a smooth surface (kind "min_E" or "geom").
linear = tri.LinearTriInterpolator(triangulation, z)
cubic = tri.CubicTriInterpolator(triangulation, z, kind="geom")
float(linear(0.25, 0.25)), round(float(cubic(0.25, 0.25)), 4)  # => (0.375, 0.3438)
isinstance(linear, tri.TriInterpolator)  # => True

# gradient() returns dz/dx and dz/dy at points.
[float(value[0]) for value in linear.gradient([0.25], [0.25])]  # => [0.5, 1.0]

####################################################
## 3. Refine and analyze
####################################################

# UniformTriRefiner splits each triangle into 4**subdiv triangles.
# refine_field() also interpolates z on the new points.
refiner = tri.UniformTriRefiner(triangulation)
fine = refiner.refine_triangulation(subdiv=2)
fine.triangles.shape  # => (64, 3)
fine_tri, fine_z = refiner.refine_field(z, subdiv=1)
fine_z.shape, isinstance(refiner, tri.TriRefiner)  # => ((13,), True)

# TriAnalyzer finds flat triangles at the border. get_flat_tri_mask() makes
# a mask. circle_ratios() and scale_factors() give the shape values.
analyzer = tri.TriAnalyzer(triangulation)
analyzer.get_flat_tri_mask(min_circle_ratio=0.01)  # => array([False, False, False,
#                                                       False])
np.asarray(analyzer.circle_ratios()).round(3)  # => array([0.414, 0.414, 0.414, 0.414])
analyzer.scale_factors  # => (np.float64(1.0), np.float64(1.0))

####################################################
## 4. Plot
####################################################

# triplot(), tripcolor(), tricontour(), and tricontourf() take a
# Triangulation or x and y. They are in matplotlib.tri and on Axes.
fig, ax = plt.subplots()
len(tri.triplot(ax, triangulation, "k-"))  # => 2
type(tri.tripcolor(ax, triangulation, z, shading="gouraud")).__name__  # => 'TriMesh'
contour = tri.tricontour(ax, triangulation, z, levels=3)
isinstance(contour, tri.TriContourSet)  # => True
type(tri.tricontourf(ax, triangulation, z, levels=3)).__name__  # => 'TriContourSet'
plt.close("all")

####################################################
## 5. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/tri_api.html
# - Triangulation examples: https://matplotlib.org/3.11.2/gallery/images_contours_and_fields/triinterp_demo.html

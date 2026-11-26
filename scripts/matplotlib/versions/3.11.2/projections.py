"""Learn matplotlib.projections in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.projections

A projection is an Axes class with its own coordinate system. matplotlib
has "rectilinear" (the default), "polar", and the geographic projections
"aitoff", "hammer", "lambert", and "mollweide". mpl_toolkits.mplot3d adds
"3d". Select one with projection= in add_subplot() or subplots().

Install:
    pip install matplotlib==3.11.2
"""

from typing import cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import projections
from matplotlib.axes import Axes
from matplotlib.projections import geo, polar
from matplotlib.ticker import Locator

####################################################
## 1. The projection registry
####################################################

# get_projection_names() lists the projections. get_projection_class()
# returns the Axes class of a name.
projections.get_projection_names()  # => ['3d', 'aitoff', 'hammer', 'lambert',
#                                        'mollweide', 'polar', 'rectilinear']
projections.get_projection_class("polar").__name__  # => 'PolarAxes'

# projection_registry is the ProjectionRegistry. register_projection()
# adds an Axes class with a name attribute.
type(projections.projection_registry).__name__  # => 'ProjectionRegistry'


# A projection is an Axes subclass with a name attribute.
class SquareAxes(Axes):
    name = "square"

    def clear(self) -> None:
        super().clear()
        self.set_aspect("equal")


# register_projection() adds the class. Then use its name in projection=.
projections.register_projection(SquareAxes)
fig = plt.figure()
square = fig.add_subplot(projection="square")
type(square).__name__, square.get_aspect()  # => ('SquareAxes', 1.0)
plt.close(fig)

####################################################
## 2. Polar Axes
####################################################

# projection="polar" makes a PolarAxes. x is the angle (theta) in radians
# and y is the radius (r).
fig = plt.figure()
ax = cast("polar.PolarAxes", fig.add_subplot(projection="polar"))
theta = np.linspace(0, 2 * np.pi, 50)
ax.plot(theta, 1 + np.cos(theta))
type(ax).__name__, isinstance(ax, polar.PolarAxes)  # => ('PolarAxes', True)

# set_theta_zero_location() and set_theta_direction() set where 0 is and
# the direction. set_thetalim() and set_rlim() set the limits.
ax.set_theta_zero_location("N")
ax.set_theta_direction(-1)
ax.set_thetamin(0)
ax.set_thetamax(180)
ax.set_rlim(0, 2)
ax.get_theta_offset(), ax.get_theta_direction()  # => (np.float64(1.5707963267948966),
#                                                     np.float64(-1.0))
ax.get_thetamax(), ax.get_rmax()  # => (np.float64(180.0), np.float64(2.0))
#                                                  np.float64(2.0))

# set_rorigin() moves the center. set_rlabel_position() moves the radius
# labels. set_rgrids() and set_thetagrids() set the grid lines.
ax.set_rorigin(-0.5)
ax.set_rlabel_position(45)
ax.set_rgrids([0.5, 1.0, 1.5])
ax.set_thetagrids([0, 45, 90, 135, 180])
ax.get_rlabel_position(), ax.get_rorigin()  # => (np.float64(45.0), np.float64(-0.5))

# The axes of a polar plot: ThetaAxis (xaxis) and RadialAxis (yaxis), with
# ThetaTick and RadialTick, ThetaLocator, RadialLocator, and ThetaFormatter.
type(ax.xaxis).__name__, type(ax.yaxis).__name__  # => ('ThetaAxis', 'RadialAxis')
(
    type(ax.xaxis.get_major_ticks()[0]).__name__,
    type(ax.yaxis.get_major_ticks()[0]).__name__,
)  # =>
#     ('ThetaTick', 'RadialTick')
(
    issubclass(polar.ThetaLocator, Locator),
    type(ax.yaxis.get_major_locator()).__name__,
)  # =>
#     (True, 'RadialLocator')
#     ('FixedLocator', 'RadialLocator')
(
    type(ax.xaxis.get_major_formatter()).__name__,
    ax.xaxis.get_major_formatter()(np.pi / 2),
)  # =>
#     ('ThetaFormatter', '90°')
plt.close(fig)

# PolarTransform maps (theta, r) to (x, y). PolarAffine scales the result.
# InvertedPolarTransform does the opposite.
transform = polar.PolarTransform()
transform.transform([[np.pi / 2, 1.0]]).round(6)  # => array([[0., 1.]])
polar.InvertedPolarTransform().transform([[0.0, 1.0]]).round(6)  # => array([[1.570796,
#     1. ]])
issubclass(polar.PolarAffine, matplotlib.transforms.Affine2DBase)  # => True

####################################################
## 3. Geographic projections
####################################################

# "aitoff", "hammer", "lambert", and "mollweide" show the whole sphere.
# x is the longitude and y the latitude, in radians.
fig = plt.figure()
world = cast("geo.MollweideAxes", fig.add_subplot(projection="mollweide"))
world.plot(np.radians([-90, 0, 90]), np.radians([0, 30, 0]))
type(world).__name__, isinstance(world, geo.GeoAxes)  # => ('MollweideAxes', True)
world.grid(True)
world.get_xlim()  # => (np.float64(-3.141592653589793), np.float64(3.141592653589793))
#                                        np.float64(3.141592653589793)), None)

# set_longitude_grid() and set_latitude_grid() set the grid in degrees.
world.set_longitude_grid(60)
world.set_latitude_grid(30)
world.set_longitude_grid_ends(75)

# The other geographic Axes.
issubclass(geo.AitoffAxes, geo.GeoAxes), issubclass(geo.HammerAxes, geo.GeoAxes)  # =>
#     (True, True)
lambert = fig.add_subplot(projection="lambert")
type(lambert).__name__, type(lambert).__mro__[1].__name__  # => ('LambertAxes',
#     'GeoAxes')
issubclass(geo.MollweideAxes, geo.GeoAxes)  # => True
plt.close("all")

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/projections_api.html
# - Polar API: https://matplotlib.org/3.11.2/api/projections/polar.html
# - Geographic projections example: https://matplotlib.org/3.11.2/gallery/subplots_axes_and_figures/geo_demo.html

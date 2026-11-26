"""Learn matplotlib.scale in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.scale

A scale maps the data values of an axis to positions: linear, log, symlog,
logit, asinh, or your own functions. Each scale has a transform and sets the
default tick locators and formatters. Use ax.set_xscale() and
ax.set_yscale() with a scale name, or register your own scale class.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import scale
from matplotlib.axis import Axis
from matplotlib.transforms import Transform

####################################################
## 1. Scale names and classes
####################################################

# get_scale_names() lists the names for set_xscale() and set_yscale().
scale.get_scale_names()  # => ['asinh', 'function', 'functionlog', 'linear', 'log',
#                             'logit', 'symlog']

# set_xscale() makes the scale object. Keyword arguments go to the class.
fig, ax = plt.subplots()
ax.set_xscale("log", base=2)
ax.set_yscale("symlog", linthresh=1, linscale=0.5)
ax.xaxis.get_scale(), ax.yaxis.get_scale()  # => ('log', 'symlog')
type(ax.xaxis.get_transform()).__name__  # => 'LogTransform'
plt.close(fig)

# scale_factory() makes a scale object from a name.
log_scale = scale.scale_factory("log", None, base=10)  # type: ignore[arg-type]
type(log_scale).__name__  # => 'LogScale'

####################################################
## 2. The scale classes and their transforms
####################################################

# LinearScale uses the identity. LogScale uses LogTransform; its inverse is
# InvertedLogTransform. nonpositive is "clip" or "mask".
linear = scale.LinearScale(None)
log = scale.LogScale(base=10, nonpositive="mask")
type(linear.get_transform()).__name__  # => 'IdentityTransform'
log.get_transform().transform([1, 10, 100])  # => array([0., 1., 2.])
type(log.get_transform().inverted()).__name__  # => 'InvertedLogTransform'
issubclass(scale.InvertedLogTransform, Transform), log.base  # => (True, 10)

# SymmetricalLogScale is linear in (-linthresh, linthresh) and log outside.
symlog = scale.SymmetricalLogScale(linthresh=1, base=10)
symlog.get_transform().transform([-100, 0, 100]).round(3)  # => array([-3.111, 0. ,
#     3.111])
type(symlog.get_transform()).__name__  # => 'SymmetricalLogTransform'
type(symlog.get_transform().inverted()).__name__  # => 'InvertedSymmetricalLogTransform'

# LogitScale is for probabilities between 0 and 1. LogitTransform and
# LogisticTransform are its transforms.
logit = scale.LogitScale(None)
logit.get_transform().transform([0.5, 0.9]).round(3)  # => array([0. , 0.954])
(
    type(logit.get_transform()).__name__,
    type(logit.get_transform().inverted()).__name__,
)  # =>
#     ('LogitTransform', 'LogisticTransform')

# AsinhScale is like symlog, with a smooth change. AsinhTransform and
# InvertedAsinhTransform are its transforms.
asinh = scale.AsinhScale(linear_width=1.0)
asinh.get_transform().transform([0, 10]).round(3)  # => array([0. , 2.998])
type(asinh.get_transform().inverted()).__name__  # => 'InvertedAsinhTransform'

# FuncScale uses your own forward and inverse functions (FuncTransform).
# FuncScaleLog applies the functions, then a log scale.
square_root = scale.FuncScale(None, (np.sqrt, np.square))
square_root.get_transform().transform([4, 9])  # => array([2., 3.])
type(square_root.get_transform()).__name__  # => 'FuncTransform'
type(scale.FuncScaleLog(None, (np.sqrt, np.square)).get_transform()).__name__  # =>
#     'CompositeGenericTransform'

# limit_range_for_scale() changes limits that are not valid for the scale.
# val_in_range() tests a value. New scales get them from ScaleBase.
log.limit_range_for_scale(-1, 100, 1e-5)  # => (1e-05, 100)
log.val_in_range(-1), linear.val_in_range(-1)  # => (False, True)

####################################################
## 3. Your own scale
####################################################


# A scale subclasses ScaleBase. It sets name, get_transform(), and
# set_default_locators_and_formatters(). The axis argument is pending
# deprecation in 3.11: new scales do not need it.
class SquareScale(scale.ScaleBase):
    name = "square"

    def get_transform(self) -> Transform:
        return scale.FuncTransform(np.square, np.sqrt)

    def set_default_locators_and_formatters(self, axis: Axis) -> None:
        scale.LinearScale(None).set_default_locators_and_formatters(axis)


# register_scale() adds the scale. Then use its name.
scale.register_scale(SquareScale)
fig, ax = plt.subplots()
ax.plot([0, 1, 2], [0, 1, 2])
ax.set_yscale("square")
ax.get_yscale(), "square" in scale.get_scale_names()  # => ('square', True)
plt.close("all")

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/scale_api.html
# - Axis scales: https://matplotlib.org/3.11.2/users/explain/axes/axes_scales.html
# - Custom scale example: https://matplotlib.org/3.11.2/gallery/scales/custom_scale.html

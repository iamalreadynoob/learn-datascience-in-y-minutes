"""Learn the limit and scale methods of matplotlib.axes in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.axes (Limits, Scales, Autoscaling, and Aspect ratio)

These Axes methods control the visible data range. They set the limits and
the direction of each axis, the scales (linear, log, and more), the margins
of the autoscaling, and the aspect ratio. Use them to zoom in on the data or
to make the x and y units the same length.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

####################################################
## 1. The axis objects and the limits
####################################################

# xaxis and yaxis are the Axis objects of the Axes. get_xaxis() and
# get_yaxis() return them too. See axis.py.
fig, ax = plt.subplots()
ax.plot([0, 10], [0, 5])
type(ax.xaxis).__name__, ax.get_yaxis() is ax.yaxis  # => ('XAxis', True)

# get_xlim() and get_ylim() return the limits. Autoscaling adds a margin of
# 5 % on each side.
ax.get_xlim()  # => (np.float64(-0.5), np.float64(10.5))
ax.get_ylim()  # => (np.float64(-0.25), np.float64(5.25))

# set_xlim() and set_ylim() set the limits. Give one value with None to keep
# the other limit. They return the new limits.
ax.set_xlim(0, 10)  # => (0.0, 10.0)
ax.set_ylim(bottom=-1)  # => (-1.0, 5.25)
ax.set_ylim(None, 6)  # => (-1.0, 6.0)

# viewLim is the Bbox of the limits. dataLim is the Bbox of the data.
ax.viewLim.bounds  # => (np.float64(0.0), np.float64(-1.0), np.float64(10.0),
#                       np.float64(7.0))
ax.dataLim.bounds  # => (np.float64(0.0), np.float64(0.0), np.float64(10.0),
#                       np.float64(5.0))
plt.close(fig)

####################################################
## 2. Bounds and direction
####################################################

# set_xbound() and set_ybound() set the lower and upper limits, but keep the
# direction of the axis. get_xbound() returns (lower, upper).
fig, ax = plt.subplots()
ax.set_xlim(10, 0)
ax.set_xbound(2, 8)
ax.get_xlim(), ax.get_xbound()  # => ((np.float64(8.0), np.float64(2.0)),
#                                    (np.float64(2.0), np.float64(8.0)))
ax.set_ybound(lower=-2, upper=2)
ax.get_ybound()  # => (np.float64(-2.0), np.float64(2.0))

# set_xinverted() and get_xinverted() set and get the direction. New in
# 3.11. invert_xaxis() and xaxis_inverted() are the old functions.
ax.set_xinverted(False)
ax.get_xinverted(), ax.get_xlim()  # => (np.False_, (np.float64(2.0), np.float64(8.0)))
ax.invert_xaxis()
ax.xaxis_inverted()  # => np.True_
ax.set_yinverted(True)
ax.get_yinverted()  # => np.True_
ax.invert_yaxis()
ax.yaxis_inverted()  # => np.False_
plt.close(fig)

####################################################
## 3. Axis scales
####################################################

# set_xscale() and set_yscale() set the scale: "linear", "log", "symlog",
# "logit", "asinh", or "function". See scale.py.
fig, ax = plt.subplots()
ax.plot([1, 10, 100, 1000], [-50, -1, 1, 50])
ax.set_xscale("log", base=10)
ax.set_yscale("symlog", linthresh=1)
ax.get_xscale(), ax.get_yscale()  # => ('log', 'symlog')

# "function" uses your own forward and inverse functions.
ax.set_yscale("function", functions=(np.cbrt, lambda v: v**3))
ax.get_yscale()  # => 'function'
plt.close(fig)

####################################################
## 4. Autoscaling and margins
####################################################

# margins() sets the padding of the autoscaled limits, as a fraction of the
# data range. The default is 0.05 (rcParams["axes.xmargin"]).
fig, ax = plt.subplots()
ax.plot([0, 10], [0, 10])
ax.margins(x=0, y=0.1)
ax.get_xmargin(), ax.get_ymargin()  # => (0, 0.1)
ax.get_xlim(), ax.get_ylim()  # => ((np.float64(0.0), np.float64(10.0)),
#                                  (np.float64(-1.0), np.float64(11.0)))
ax.set_xmargin(0.5)
ax.set_ymargin(0)
ax.margins()  # => (0.5, 0)

# Some artists (images, bars, fills) have sticky edges: the margins stop at
# these values. use_sticky_edges=False turns them off.
ax.use_sticky_edges  # => True
ax.use_sticky_edges = False
plt.close(fig)

# set_xlim() turns off the autoscaling of x. set_autoscale_on() and
# autoscale() turn it on again.
fig, ax = plt.subplots()
ax.plot([0, 1])
ax.set_xlim(0, 5)
ax.get_autoscalex_on(), ax.get_autoscaley_on()  # => (False, True)
ax.set_autoscalex_on(True)
ax.set_autoscaley_on(False)
ax.get_autoscale_on()  # => False
ax.set_autoscale_on(True)

# autoscale() turns on autoscaling and fits the limits to the data. enable,
# axis ("both", "x", or "y"), and tight change it.
ax.autoscale(enable=True, axis="x", tight=True)
ax.get_xlim()  # => (np.float64(0.0), np.float64(1.0))

# If you change the data of an artist, call relim() to compute the data
# limits again. Then autoscale_view() changes the view limits.
(line,) = ax.plot([0, 1], [0, 1])
line.set_data([0, 20], [0, 30])
ax.relim()
ax.autoscale_view()
ax.get_xlim(), ax.get_ylim()  # => ((np.float64(0.0), np.float64(20.0)),
#                                  (np.float64(-1.5), np.float64(31.5)))

# update_datalim() adds points to the data limits.
ax.update_datalim([(-10, -10)])
ax.autoscale_view()
ax.get_xlim()  # => (np.float64(-10.0), np.float64(20.0))
plt.close(fig)

####################################################
## 5. Aspect ratio
####################################################

# set_aspect() sets the ratio of the y unit to the x unit. "equal" (or 1)
# makes circles round. "auto" (the default) fills the Axes.
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot([0, 1], [0, 1])
ax.set_aspect("equal")
ax.get_aspect()  # => 1.0

# set_adjustable() selects what changes for the aspect: "box" (default)
# changes the Axes size, and "datalim" changes the limits.
ax.get_adjustable()  # => 'box'
ax.set_adjustable("datalim")

# apply_aspect() computes the limits or the box now. A draw calls it.
ax.apply_aspect()
ax.get_xlim()  # => (np.float64(-0.6071428571428572), np.float64(1.6071428571428572))

# set_box_aspect() sets the ratio of the Axes height to the Axes width.
ax.set_box_aspect(1)
ax.get_box_aspect()  # => 1.0
plt.close("all")

####################################################
## 6. Spines and coordinate transforms
####################################################

# spines holds the four lines around the Axes. See spines.py.
fig, ax = plt.subplots()
list(ax.spines)  # => ['left', 'right', 'bottom', 'top']
ax.spines["top"].set_visible(False)

# transData converts data coordinates to display pixels. transAxes converts
# Axes coordinates (0 to 1). See transforms.py.
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
fig.canvas.draw()
ax.transData.transform((0, 0)) == ax.transAxes.transform((0, 0))  # => array([ True,
#     True])
plt.close("all")

####################################################
## 7. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/axes_api.html#axis-limits
# - Autoscaling and margins: https://matplotlib.org/3.11.2/users/explain/axes/autoscale.html
# - Axis scales: https://matplotlib.org/3.11.2/users/explain/axes/axes_scales.html

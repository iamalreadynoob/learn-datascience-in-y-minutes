"""Learn matplotlib.axis in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.axis

matplotlib.axis gives XAxis and YAxis, the Axis objects of an Axes. An Axis
has the ticks, the tick labels, the grid lines, and the axis label. Use
ax.xaxis and ax.yaxis to set the locators and the formatters of the ticks
and other settings that the Axes methods do not have.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import axis, ticker
from matplotlib.backend_bases import MouseEvent

####################################################
## 1. The Axis objects
####################################################

# ax.xaxis is an XAxis and ax.yaxis is a YAxis. Both subclass Axis.
fig, ax = plt.subplots()
ax.plot([0, 10], [0, 100])
type(ax.xaxis).__name__, isinstance(ax.yaxis, axis.Axis)  # => ('XAxis', True)
ax.xaxis.axes is ax  # => True
ax.xaxis.axis_name, ax.yaxis.axis_name  # => ('x', 'y')

# get_scale() returns the scale name of the axis.
ax.yaxis.get_scale()  # => 'linear'

# get_view_interval() is the visible range. get_data_interval() is the data
# range. The set_* methods change them, but use ax.set_xlim() for limits.
ax.xaxis.get_view_interval()  # => array([-0.5, 10.5])
ax.xaxis.get_data_interval()  # => array([ 0., 10.])
ax.xaxis.set_view_interval(0, 5, ignore=True)
ax.get_xlim()  # => (np.float64(0.0), np.float64(5.0))
ax.xaxis.set_data_interval(-1, 11, ignore=True)
ax.xaxis.get_data_interval()  # => array([-1., 11.])

# get_inverted() and set_inverted() get and set the direction.
ax.yaxis.set_inverted(True)
ax.yaxis.get_inverted()  # => np.True_

# get_minpos() is the lowest positive data value. Log scales use it.
ax.xaxis.get_minpos()  # => np.float64(10.0)
plt.close(fig)

####################################################
## 2. Locators and formatters
####################################################

# A locator selects the tick positions. A formatter makes the tick labels.
# Each axis has one pair for the major ticks and one for the minor ticks.
fig, ax = plt.subplots()
ax.plot([0, 10], [0, 1])
type(ax.xaxis.get_major_locator()).__name__  # => 'AutoLocator'
type(ax.xaxis.get_major_formatter()).__name__  # => 'ScalarFormatter'
type(ax.xaxis.get_minor_locator()).__name__  # => 'NullLocator'
type(ax.xaxis.get_minor_formatter()).__name__  # => 'NullFormatter'

# set_major_locator() and set_major_formatter() change them. A format
# string or a function also works as a formatter. See ticker.py.
ax.xaxis.set_major_locator(ticker.MultipleLocator(2.5))
ax.xaxis.set_major_formatter("{x:.1f} s")
ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
ax.xaxis.set_minor_formatter(ticker.NullFormatter())
ax.set_xlim(0, 10)
fig.canvas.draw()
ax.xaxis.get_majorticklocs()  # => array([-2.5, 0. , 2.5, 5. , 7.5, 10. , 12.5])
[label.get_text() for label in ax.xaxis.get_majorticklabels()][1:4]  # => ['0.0 s', '2.5
#     s', '5.0 s']
len(ax.xaxis.get_minorticklocs())  # => 16

# Ticker holds the locator and the formatter of the major or the minor ticks.
type(ax.xaxis.major).__name__, type(ax.xaxis.major.locator).__name__  # => ('Ticker',
#     'MultipleLocator')

# remove_overlapping_locs (default True) hides the minor ticks at the
# positions of the major ticks.
ax.xaxis.get_remove_overlapping_locs()  # => True
ax.xaxis.set_remove_overlapping_locs(False)
ax.xaxis.remove_overlapping_locs  # => False
plt.close(fig)

####################################################
## 3. Ticks, tick labels, and tick lines
####################################################

# set_ticks() and set_ticklabels() set the positions and the labels.
# get_ticklocs() returns the positions.
fig, ax = plt.subplots()
x_ticks = ax.xaxis.set_ticks([0, 0.5, 1], labels=["zero", "half", "one"])
len(x_ticks)  # => 3
ax.xaxis.get_ticklocs()  # => array([0. , 0.5, 1. ])
ax.yaxis.set_ticks([0, 1])
ax.yaxis.set_ticklabels(["low", "high"])  # => [Text(0, 0, 'low'), Text(0, 1, 'high')]
[label.get_text() for label in ax.yaxis.get_ticklabels()]  # => ['low', 'high']

# get_major_ticks() returns the Tick objects. A Tick has a tick line
# (tick1line), a label (label1), and a grid line (gridline). tick2line and
# label2 are on the other side.
tick = ax.xaxis.get_major_ticks()[1]
type(tick).__name__, isinstance(tick, axis.Tick)  # => ('XTick', True)
tick.label1.get_text(), tick.get_loc()  # => ('half', np.float64(0.5))
type(tick.tick1line).__name__, type(tick.gridline).__name__  # => ('Line2D', 'Line2D')
tick.label1.set_color("red")
tick.tick2line.set_visible(True)

# get_minor_ticks(), get_ticklines(), get_majorticklines(), and
# get_minorticklines() return the other tick objects.
len(ax.xaxis.get_minor_ticks()), len(ax.xaxis.get_ticklines())  # => (0, 6)
len(ax.xaxis.get_majorticklines()), len(ax.xaxis.get_minorticklines())  # => (6, 0)
len(ax.yaxis.get_minorticklabels())  # => 0

# get_ticklabels(minor=True) and get_ticklocs(minor=True) return the minor
# items. minorticks_on() and minorticks_off() turn the minor ticks on and off.
ax.xaxis.minorticks_on()
len(ax.xaxis.get_ticklocs(minor=True)) > 0  # => True
ax.xaxis.minorticks_off()
ax.xaxis.get_ticklabels(minor=True)  # => []
plt.close(fig)

####################################################
## 4. Tick style and grid lines
####################################################

# set_tick_params() styles the ticks. get_tick_params() returns the
# settings. which is "major" (default), "minor", or "both".
fig, ax = plt.subplots()
ax.xaxis.set_tick_params(direction="out", length=8, labelrotation=30)
ax.xaxis.get_tick_params()["rotation"]  # => 30

# get_tick_padding() is the space between the axis and the label in points.
# get_tick_space() is about the number of ticks that fit on the axis.
ax.xaxis.get_tick_padding()  # => 8.0
ax.xaxis.get_tick_space()  # => 11

# grid() turns on the grid lines of one axis. get_gridlines() returns them.
ax.yaxis.grid(True, which="major", linestyle=":")
ax.yaxis.get_gridlines()[0].get_linestyle()  # => ':'

# XAxis and YAxis select the sides with the ticks and the labels.
ax.xaxis.tick_top()
ax.xaxis.get_ticks_position()  # => 'top'
ax.xaxis.set_ticks_position("both")
ax.yaxis.tick_right()
ax.yaxis.get_ticks_position()  # => 'right'
ax.yaxis.tick_left()
ax.xaxis.tick_bottom()

# reset_ticks() makes new Tick objects with the current settings.
ax.xaxis.reset_ticks()
plt.close(fig)

####################################################
## 5. The axis label and the offset text
####################################################

# set_label_text() sets the label. label is the Text object of the label.
fig, ax = plt.subplots()
ax.xaxis.set_label_text("time (s)")
ax.xaxis.get_label_text(), ax.xaxis.label.get_text()  # => ('time (s)', 'time (s)')
ax.xaxis.get_label() is ax.xaxis.label  # => True

# set_label_position() puts the label at the "top" or "bottom" (x), or at
# the "left" or "right" (y). set_label_coords() gives the position in Axes
# coordinates.
ax.xaxis.set_label_position("top")
ax.xaxis.get_label_position()  # => 'top'
ax.yaxis.set_label_coords(-0.1, 0.5)
ax.yaxis.label.get_position()  # => (-0.1, 0.5)

# get_offset_text() returns the Text of the offset or the scale, such as
# "1e6". OFFSETTEXTPAD is its padding in points.
ax.plot([0, 1], [0, 2e6])
fig.canvas.draw()
ax.yaxis.get_offset_text().get_text()  # => '1e6'
axis.Axis.OFFSETTEXTPAD  # => 3

# get_tightbbox() is the box of the ticks and the labels in pixels.
ax.xaxis.get_tightbbox() is not None  # => True
plt.close(fig)

####################################################
## 6. Units and dates
####################################################

# An axis converts data such as dates and strings with a unit converter.
# update_units() selects the converter for the data. See units.py.
fig, ax = plt.subplots()
dates = np.array(["2026-01-01"], dtype="datetime64[D]")
changed = ax.xaxis.update_units(dates)  # type: ignore[no-untyped-call]
changed  # => True
type(ax.xaxis.get_converter()).__name__  # => '_SwitchableDateConverter'
day_number = ax.xaxis.convert_units(np.datetime64("2026-01-02"))  # type: ignore[no-untyped-call]
day_number  # => np.float64(20455.0)

# get_units() and set_units() get and set the unit (such as a time zone).
# set_converter() sets the converter.
units = ax.xaxis.get_units()  # type: ignore[no-untyped-call]
units  # => None
ax.xaxis.set_units(None)

# axis_date() sets a date converter, a date locator, and a date formatter.
ax.yaxis.axis_date()
type(ax.yaxis.get_major_formatter()).__name__  # => 'AutoDateFormatter'
plt.close(fig)

####################################################
## 7. Picking and limits for scales
####################################################

# pickradius is the distance in points for a click on the axis.
fig, ax = plt.subplots()
ax.xaxis.get_pickradius(), ax.xaxis.pickradius  # => (15, 15)
ax.xaxis.set_pickradius(10)

# contains() tests if a mouse event is on the axis.
fig.canvas.draw()
x_pixel, y_pixel = ax.transAxes.transform((0.5, 0))
click = MouseEvent("button_press_event", fig.canvas, x_pixel, y_pixel - 2)
ax.xaxis.contains(click)  # => (np.True_, {})

# limit_range_for_scale() changes the limits so that they are valid for the
# scale. For a log scale, it replaces values below 0.
ax.set_xscale("log")
ax.xaxis.limit_range_for_scale(-1, 10)  # => (1e-300, 10)

# set_default_intervals() sets the limits for an Axes with no data.
# clear() resets the axis (the label, the ticks, and the converter).
ax.yaxis.set_default_intervals()
ax.yaxis.clear()
ax.yaxis.get_label_text()  # => ''
plt.close("all")

####################################################
## 8. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/axis_api.html
# - Axis ticks: https://matplotlib.org/3.11.2/users/explain/axes/axes_ticks.html
# - Tick locators and formatters: https://matplotlib.org/3.11.2/gallery/ticks/tick-locators.html

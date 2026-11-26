"""Learn matplotlib.ticker in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.ticker

matplotlib.ticker gives the tick locators and the tick formatters. A
locator selects the tick positions, and a formatter makes the tick labels.
Set them on an axis with set_major_locator() and set_major_formatter(). Use
them for a fixed tick step, percentages, units, or log ticks.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

####################################################
## 1. Locators
####################################################

# tick_values(vmin, vmax) returns the tick positions for a range.
# AutoLocator is the default of linear axes. MaxNLocator sets the maximum
# number of intervals (nbins) and "nice" steps.
ticker.AutoLocator().tick_values(0, 10)  # => array([ 0., 2., 4., 6., 8., 10.])
ticker.MaxNLocator(nbins=4, integer=True).tick_values(0, 7)  # => array([0., 2., 4., 6.,
#     8.])
ticker.MaxNLocator(nbins=3, steps=[1, 2, 5], prune="lower").tick_values(0, 10)  # =>
#     array([ 5., 10.])

# MultipleLocator puts ticks at multiples of base, with an offset.
ticker.MultipleLocator(base=2.5, offset=0.5).tick_values(0, 10)  # => array([-2. , 0.5,
#     3. , 5.5, 8. , 10.5])

# FixedLocator uses fixed positions. nbins keeps some of them.
ticker.FixedLocator([1, 2, 3, 4, 5], nbins=3).tick_values(0, 10)  # => array([1, 3, 5])

# LinearLocator gives numticks evenly spaced ticks.
ticker.LinearLocator(numticks=5).tick_values(0, 1)  # => array([0. , 0.25, 0.5 , 0.75,
#                                                        1. ])

# IndexLocator puts a tick at every base-th data index, from offset.
index_locator = ticker.IndexLocator(base=2, offset=0.5)
fig, ax = plt.subplots()
ax.plot(np.arange(10))
ax.xaxis.set_major_locator(index_locator)
index_locator()  # => array([0.5, 2.5, 4.5, 6.5, 8.5])

# NullLocator gives no ticks.
ticker.NullLocator().tick_values(0, 10)  # => []
plt.close(fig)

# LogLocator gives ticks on a log scale. subs adds the ticks between the
# powers of base.
ticker.LogLocator(base=10).tick_values(1, 1000)  # => array([1.e-01, 1.e+00, 1.e+01,
#                                                     1.e+02, 1.e+03, 1.e+04])
ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)).tick_values(1, 100)  # =>
#     array([1.e-01, 2.e-01, 5.e-01, 1.e+00, 2.e+00, 5.e+00, 1.e+01, 2.e+01,
#            5.e+01, 1.e+02, 2.e+02, 5.e+02])

# SymmetricalLogLocator, AsinhLocator, and LogitLocator are for the symlog,
# asinh, and logit scales.
ticker.SymmetricalLogLocator(base=10, linthresh=1).tick_values(-100, 100)  # =>
#     array([-100., -10., -1., 0., 1., 10., 100.])
ticker.AsinhLocator(linear_width=1).tick_values(-100, 100)  # => array([-100., -10.,
#     -1., 0., 1., 10., 100.])
ticker.LogitLocator().tick_values(0.01, 0.99)  # => array([0.01, 0.1 , 0.5 , 0.9 ,
#                                                   0.99])

# AutoMinorLocator puts n - 1 minor ticks between the major ticks. Set it as
# the minor locator of an axis.
fig, ax = plt.subplots()
ax.set_xlim(0, 2)
ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(4))
ax.xaxis.get_minor_locator()()  # => array([0. , 0.25, 0.5 , 0.75, 1. , 1.25, 1.5 ,
#                                    1.75, 2. ])
plt.close(fig)

####################################################
## 2. Formatters
####################################################

# A formatter is called with a value and a position. format_ticks() formats
# a list. ScalarFormatter is the default of linear axes. It needs an axis.
fig, ax = plt.subplots()
type(ax.xaxis.get_major_formatter()).__name__  # => 'ScalarFormatter'
ax.xaxis.get_major_formatter().format_ticks([0, 0.5, 1])  # => ['0.0', '0.5', '1.0']
plt.close(fig)

# FormatStrFormatter uses an old-style format. StrMethodFormatter uses
# str.format with x (value) and pos (position).
ticker.FormatStrFormatter("%.1f s")(3)  # => '3.0 s'
ticker.StrMethodFormatter("{x:,.0f} €")(1234567)  # => '1,234,567 €'

# FuncFormatter calls your function. A plain function or a format string in
# set_major_formatter() also works.
ticker.FuncFormatter(lambda value, _position: f"[{value:g}]")(2.5)  # => '[2.5]'

# FixedFormatter uses fixed strings in order. NullFormatter gives empty
# labels.
ticker.FixedFormatter(["a", "b", "c"])(0, 1)  # => 'b'
ticker.NullFormatter()(5)  # => ''

# PercentFormatter shows values as percentages of xmax. Called alone, it
# needs an axis; format_pct() takes the display range.
ticker.PercentFormatter(xmax=1, decimals=0).format_pct(0.25, display_range=1)  # =>
#     '25%'
ticker.PercentFormatter(xmax=50, decimals=1).format_pct(10, display_range=50)  # =>
#     '20.0%'

# EngFormatter uses SI prefixes (k, M, m, ...). unit adds a unit.
ticker.EngFormatter(unit="Hz", places=1)(1500000)  # => '1.5 MHz'
ticker.EngFormatter(sep="")(0.002)  # => '2m'

# The log formatters: LogFormatter, LogFormatterExponent,
# LogFormatterMathtext, and LogFormatterSciNotation (the default of log
# axes). LogitFormatter is for logit axes.
fig, ax = plt.subplots()
ax.set_xscale("log")
ax.set_xlim(1, 1000)
for formatter in (
    ticker.LogFormatter(),
    ticker.LogFormatterExponent(),
    ticker.LogFormatterMathtext(),
    ticker.LogFormatterSciNotation(),
):
    formatter.set_axis(ax.xaxis)
    formatter.set_locs([1, 10, 100, 1000])
[ticker.LogFormatterSciNotation(base=10)(value) for value in (1, 100)]  # =>
#     ['$\\mathdefault{10^{0}}$', '$\\mathdefault{10^{2}}$']
ticker.LogitFormatter()(0.5)  # => '$\\mathdefault{\\frac{1}{2}}$'
plt.close(fig)

####################################################
## 3. ScalarFormatter options
####################################################

# useOffset, useMathText, and set_scientific() and set_powerlimits() change
# the ScalarFormatter. get_offset() returns the offset or the exponent text.
fig, ax = plt.subplots()
ax.plot([0, 1], [0, 2e6])
scalar = ticker.ScalarFormatter(useMathText=False)
scalar.set_scientific(True)
scalar.set_powerlimits((-3, 3))
scalar.set_useOffset(False)
ax.yaxis.set_major_formatter(scalar)
fig.canvas.draw()
scalar.get_offset()  # => '1e6'
scalar.get_useOffset(), scalar.get_useMathText(), scalar.get_useLocale()  # => (False,
#     False, False)
plt.close(fig)

####################################################
## 4. Set locators and formatters on an axis
####################################################

# set_major_locator() and set_major_formatter() connect them to an axis.
fig, ax = plt.subplots()
ax.set_xlim(0, 1)
ax.xaxis.set_major_locator(ticker.MultipleLocator(0.25))
ax.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))
fig.canvas.draw()
[label.get_text() for label in ax.get_xticklabels()][1:6]  # => ['0%', '25%', '50%',
#     '75%', '100%']

# A string or a function as a formatter makes a StrMethodFormatter or a
# FuncFormatter.
ax.xaxis.set_major_formatter("{x:.2f}")
type(ax.xaxis.get_major_formatter()).__name__  # => 'StrMethodFormatter'
plt.close(fig)

# Locator and Formatter are the base classes. TickHelper is their base
# class. MAXTICKS stops locators with too many ticks.
issubclass(ticker.Locator, ticker.TickHelper), ticker.Locator.MAXTICKS  # => (True,
#     1000)


# A custom locator implements __call__() and tick_values().
class HalfLocator(ticker.Locator):
    def __call__(self) -> list[float]:
        if self.axis is None:
            return []
        low, high = self.axis.get_view_interval()
        return self.tick_values(low, high)

    def tick_values(self, vmin: float, vmax: float) -> list[float]:
        return [float(vmin), float(vmin + vmax) / 2, float(vmax)]


# The custom locator gives the ends and the middle.
HalfLocator().tick_values(0, 10)  # => [0.0, 5.0, 10.0]

####################################################
## 5. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/ticker_api.html
# - Tick locators: https://matplotlib.org/3.11.2/gallery/ticks/tick-locators.html
# - Tick formatters: https://matplotlib.org/3.11.2/gallery/ticks/tick-formatters.html

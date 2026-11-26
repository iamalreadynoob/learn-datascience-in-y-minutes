"""Learn the figure functions of matplotlib.pyplot in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.pyplot (Managing Figure and Axes, Layout, and Output)

pyplot keeps a current Figure and a current Axes. These functions make,
select, and close Figures and Axes, change the layout of the subplots, and
show or save the figures. Use them in scripts and notebooks; use the Figure
and Axes methods in libraries.

Install:
    pip install matplotlib==3.11.2
"""

import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

####################################################
## 1. Make Figures
####################################################

# figure() makes a Figure and makes it current. num gives a number or a
# label. With an existing num, figure() selects that figure.
first = plt.figure(num=1, figsize=(4, 3))
second = plt.figure(num="results")
plt.figure(num=1) is first  # => True
plt.get_fignums(), plt.get_figlabels()  # => ([1, 2], ['', 'results'])

# clear=True clears an existing figure. fignum_exists() tests a number or a
# label.
plt.figure(num="results", clear=True) is second  # => True
plt.fignum_exists("results"), plt.fignum_exists(5)  # => (True, False)

# gcf() returns the current Figure. It makes one if there is none.
plt.gcf() is second  # => True
plt.close("all")

####################################################
## 2. Make Axes
####################################################

# subplots() makes a Figure and a grid of Axes. It is the usual start.
fig, axs = plt.subplots(2, 2, sharex=True, figsize=(6, 4), layout="constrained")
axs.shape, plt.gcf() is fig  # => ((2, 2), True)

# num= with an existing figure raises ValueError in 3.11. Use clear=True to
# reuse the figure.
fig, ax = plt.subplots(num=fig.number, clear=True)
len(fig.axes)  # => 1

# subplot_mosaic() makes Axes from a layout of names.
fig, axd = plt.subplot_mosaic([["left", "right"], ["bottom", "bottom"]])
sorted(axd)  # => ['bottom', 'left', 'right']

# subplot(nrows, ncols, index) adds one Axes to the current figure and
# makes it current. "221" is the short form.
plt.figure()
top_left = plt.subplot(2, 2, 1)
plt.subplot(222)
current_spec = plt.gca().get_subplotspec()
current_spec.colspan if current_spec else None  # => range(1, 2)

# subplot2grid() puts an Axes in a grid cell, with rowspan and colspan.
wide = plt.subplot2grid((3, 3), (2, 0), colspan=3)
wide_spec = wide.get_subplotspec()
wide_spec.colspan if wide_spec else None  # => range(0, 3)

# axes() adds an Axes at (left, bottom, width, height) in figure
# coordinates.
inset = plt.axes((0.6, 0.6, 0.2, 0.2))
plt.gca() is inset  # => True

# sca() makes an Axes current. gca() returns the current Axes.
plt.sca(top_left)
plt.gca() is top_left  # => True

# twinx() and twiny() add a twin Axes to the current Axes.
right = plt.twinx()
top = plt.twiny(top_left)
right.yaxis.get_ticks_position(), top.xaxis.get_ticks_position()  # => ('right', 'top')
plt.close("all")

####################################################
## 3. Clear and close
####################################################

# cla() clears the current Axes. clf() clears the current Figure.
# delaxes() removes an Axes.
fig, (left, right) = plt.subplots(1, 2)
left.plot([1, 2])
plt.sca(left)
plt.cla()
len(left.lines)  # => 0
plt.delaxes(right)
len(fig.axes)  # => 1
plt.clf()
len(fig.axes)  # => 0

# close() closes the current figure, a figure, a number, a label, or "all".
# Close the figures that you do not need, to free the memory.
plt.figure(num="temp")
plt.close("temp")
plt.close(fig)
plt.close("all")
plt.get_fignums()  # => []

####################################################
## 4. Layout
####################################################

# subplots_adjust() sets the space around and between the subplots.
fig, axs = plt.subplots(2, 2)
plt.subplots_adjust(left=0.1, right=0.95, wspace=0.4, hspace=0.4)
fig.subplotpars.wspace  # => 0.4

# tight_layout() moves the subplots so that the labels fit.
plt.tight_layout(pad=1.0)

# margins() sets the autoscale margins of the current Axes.
plt.plot([0, 10], [0, 10])
plt.margins(x=0, y=0.1)  # => None
plt.margins()  # => (0, 0.1)

# subplot_tool() opens a window with sliders for the subplot parameters.
# It needs an interactive backend with a toolbar.
# plt.subplot_tool()
plt.close("all")

####################################################
## 5. Output: save, show, and draw
####################################################

# savefig() saves the current figure. See figure.py for the options.
plt.figure(figsize=(2, 2))
plt.plot([0, 1])
buffer = io.BytesIO()
plt.savefig(buffer, format="png", dpi=50)
buffer.getvalue()[:4]  # => b'\x89PNG'

# show() shows all the figures and waits until the user closes the windows.
# block=False returns at once. With Agg, show() only shows a UserWarning.
# plt.show()
# plt.show(block=False)

# draw() draws the current figure again. draw_if_interactive() draws only
# in interactive mode. pause(interval) draws and runs the GUI event loop.
plt.draw()
plt.draw_if_interactive()  # type: ignore[no-untyped-call]
# plt.pause(0.5)

# ion() turns on the interactive mode: figures show and update at once.
# ioff() turns it off. isinteractive() tells the mode. ioff() also works as
# a context manager.
plt.ion()
plt.isinteractive()  # => True
plt.ioff()
with plt.ioff():
    plt.isinteractive()  # => False

# install_repl_displayhook() and uninstall_repl_displayhook() connect the
# drawing to the Python prompt. IPython does this for you.
plt.install_repl_displayhook()
plt.uninstall_repl_displayhook()

# switch_backend() changes the backend. It closes all the figures.
plt.switch_backend("agg")
matplotlib.get_backend()  # => 'agg'
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/pyplot_summary.html
# - Figure management: https://matplotlib.org/3.11.2/users/explain/figure/figure_intro.html
# - Interactive figures: https://matplotlib.org/3.11.2/users/explain/figure/interactive.html

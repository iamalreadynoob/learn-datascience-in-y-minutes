"""Learn the plotting functions of matplotlib.pyplot in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.pyplot (Adding data to the plot)

Each pyplot plotting function calls the Axes method with the same name on
the current Axes. If there is no figure, pyplot makes one. The arguments
and the return values are the same as for the Axes methods: see the
axes_plotting_*.py and axes_text.py cheat sheets for the details.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(0, 2 * np.pi, 20)
y = np.sin(x)
grid_x, grid_y = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))
grid_z = grid_x**2 + grid_y**2

####################################################
## 1. Basic plots
####################################################

# plot() draws on the current Axes. If there is no figure, it makes one.
plt.close("all")
lines = plt.plot(x, y, "b-", label="sin")
len(plt.get_fignums()), type(lines[0]).__name__  # => (1, 'Line2D')

# The other basic plots go to the same Axes.
plt.figure()
type(plt.scatter(x, y, c=y)).__name__  # => 'PathCollection'
type(plt.errorbar(x[:3], y[:3], yerr=0.1)).__name__  # => 'ErrorbarContainer'
len(plt.step(x, y, where="mid"))  # => 1
type(plt.fill_between(x, y, alpha=0.2)).__name__  # => 'FillBetweenPolyCollection'
type(plt.fill_betweenx(y, 0, x)).__name__  # => 'FillBetweenPolyCollection'
len(plt.fill([0, 1, 0.5], [0, 0, 1]))  # => 1
type(plt.vlines([1, 2], 0, 1)).__name__, type(plt.hlines(0.5, 0, 3)).__name__  # =>
#     ('LineCollection', 'LineCollection')
plt.close("all")

# loglog(), semilogx(), and semilogy() set log scales.
plt.figure()
plt.loglog([1, 10, 100], [1, 10, 100])
plt.gca().get_xscale(), plt.gca().get_yscale()  # => ('log', 'log')
plt.figure()
plt.semilogx([1, 10], [1, 2])
plt.gca().get_xscale()  # => 'log'
plt.figure()
plt.semilogy([1, 2], [1, 10])
plt.gca().get_yscale()  # => 'log'
plt.close("all")

# Bars, stems, pies, events, and stacked areas.
plt.figure()
bars = plt.bar(["a", "b"], [3, 5])
type(bars).__name__, len(plt.bar_label(bars))  # => ('BarContainer', 2)
type(plt.barh([0, 1], [2, 4])).__name__  # => 'BarContainer'
type(plt.grouped_bar({"x": [1, 2], "y": [3, 4]}, tick_labels=["A", "B"])).__name__  # =>
#     '_GroupedBarReturn'
type(plt.stem([1, 2], [3, 4])).__name__  # => 'StemContainer'
events = plt.eventplot([[1, 2], [3]])
event_count = len(events)  # type: ignore[arg-type]
event_count  # => 2
type(plt.broken_barh([(0, 1), (2, 1)], (0, 1))).__name__  # => 'PolyCollection'
len(plt.stackplot([0, 1], [1, 2], [2, 1]))  # => 2
plt.close("all")

# pie_label() labels the wedges of the current pie. New in 3.11.
plt.figure()
pie = plt.pie([1, 2, 3])
len(plt.pie_label(pie, "{frac:.0%}"))  # => 3
plt.close("all")

# polar() plots on a polar Axes.
plt.figure()
plt.polar(x, np.ones_like(x))
plt.gca().name  # => 'polar'
plt.close("all")

####################################################
## 2. Spans
####################################################

# axhline(), axvline(), axhspan(), axvspan(), and axline() draw reference
# lines and bands on the current Axes.
plt.figure()
plt.plot([0, 10], [0, 10])
type(plt.axhline(5)).__name__, type(plt.axvline(2)).__name__  # => ('Line2D', 'Line2D')
type(plt.axhspan(1, 2)).__name__, type(plt.axvspan(3, 4)).__name__  # => ('Rectangle',
#     'Rectangle')
type(plt.axline((0, 0), slope=1)).__name__  # => 'AxLine'
plt.close("all")

####################################################
## 3. Statistics and binned data
####################################################

# hist(), hist2d(), hexbin(), stairs(), boxplot(), violinplot(), and
# ecdf() summarize data.
rng = np.random.default_rng(0)
data = rng.normal(size=100)
plt.figure()
plt.hist(data, bins=5)[0]  # => array([ 2., 26., 31., 24., 17.])
type(plt.stairs([1, 2, 1])).__name__  # => 'StepPatch'
sorted(plt.boxplot([data, data * 2]))[:3]  # => ['boxes', 'caps', 'fliers']
sorted(plt.violinplot(data))[:2]  # => ['bodies', 'cbars']
type(plt.ecdf(data)).__name__  # => 'Line2D'
plt.figure()
type(plt.hist2d(data, data, bins=3)[3]).__name__  # => 'QuadMesh'
type(plt.hexbin(data, data, gridsize=3)).__name__  # => 'PolyCollection'
plt.close("all")

####################################################
## 4. Spectral analysis
####################################################

# psd(), csd(), cohere(), specgram(), magnitude_spectrum(),
# angle_spectrum(), phase_spectrum(), acorr(), and xcorr() analyze signals.
signal = np.sin(2 * np.pi * 5 * np.arange(0, 2, 0.02))
plt.figure()
len(plt.psd(signal, NFFT=32, Fs=50))  # => 2
len(plt.csd(signal, signal, NFFT=32, Fs=50))  # => 2
len(plt.cohere(signal, signal, NFFT=32, Fs=50))  # => 2
len(plt.specgram(signal, NFFT=32, Fs=50, noverlap=16))  # => 4
len(plt.magnitude_spectrum(signal, Fs=50))  # => 3
len(plt.angle_spectrum(signal, Fs=50)), len(plt.phase_spectrum(signal, Fs=50))  # => (3,
#     3)
len(plt.acorr(signal, maxlags=3)), len(plt.xcorr(signal, signal, maxlags=3))  # => (4,
#     4)
plt.close("all")

####################################################
## 5. 2D arrays, contours, and triangles
####################################################

# imshow(), matshow(), pcolor(), pcolormesh(), spy(), and figimage() draw
# arrays. matshow() makes a new figure.
plt.figure()
type(plt.imshow(grid_z)).__name__  # => 'AxesImage'
type(plt.pcolormesh(grid_z)).__name__, type(plt.pcolor(grid_z)).__name__  # =>
#     ('QuadMesh', 'PolyQuadMesh')
type(plt.spy(np.eye(3))).__name__  # => 'AxesImage'
type(plt.figimage(grid_z, xo=10, yo=10)).__name__  # => 'FigureImage'
type(plt.matshow(grid_z)).__name__  # => 'AxesImage'
plt.close("all")

# contour(), contourf(), and clabel() draw contours.
plt.figure()
contours = plt.contour(grid_x, grid_y, grid_z, levels=3)
type(plt.contourf(grid_x, grid_y, grid_z, levels=3)).__name__  # => 'QuadContourSet'
len(plt.clabel(contours)) > 0  # => True
plt.close("all")

# triplot(), tripcolor(), tricontour(), and tricontourf() work on points
# with no grid.
points_x = np.array([0.0, 1.0, 0.0, 1.0, 0.5])
points_y = np.array([0.0, 0.0, 1.0, 1.0, 0.5])
plt.figure()
len(plt.triplot(points_x, points_y))  # => 2
type(plt.tripcolor(points_x, points_y, points_x + points_y)).__name__  # =>
#     'PolyCollection'
type(plt.tricontour(points_x, points_y, points_x + points_y)).__name__  # =>
#     'TriContourSet'
type(plt.tricontourf(points_x, points_y, points_x + points_y)).__name__  # =>
#     'TriContourSet'
plt.close("all")

####################################################
## 6. Text, annotations, and legends
####################################################

# text(), annotate(), arrow(), table(), and legend() work on the current
# Axes. figtext() and figlegend() work on the current Figure.
plt.figure()
plt.plot([0, 1], label="line")
plt.text(0.5, 0.5, "middle").get_text()  # => 'middle'
type(plt.annotate("peak", xy=(1, 1), xytext=(0.5, 0.8), arrowprops={})).__name__  # =>
#     'Annotation'
type(plt.arrow(0, 0, 0.5, 0.5)).__name__  # => 'FancyArrow'
type(plt.table(cellText=[["1", "2"]], loc="bottom")).__name__  # => 'Table'
[text.get_text() for text in plt.legend().get_texts()]  # => ['line']
plt.figtext(0.01, 0.01, "note").get_position()  # => (0.01, 0.01)
type(plt.figlegend()).__name__  # => 'Legend'
plt.close("all")

####################################################
## 7. Vector fields
####################################################

# quiver(), quiverkey(), barbs(), and streamplot() draw vector fields.
plt.figure()
arrows = plt.quiver(grid_x, grid_y, -grid_y, grid_x)
(
    type(arrows).__name__,
    type(plt.quiverkey(arrows, 0.9, 1.02, 1, "1 unit")).__name__,
)  # =>
#     ('Quiver', 'QuiverKey')
type(plt.barbs([0], [0], [10], [5])).__name__  # => 'Barbs'
type(plt.streamplot(grid_x, grid_y, -grid_y, grid_x)).__name__  # => 'StreamplotSet'
plt.close("all")

####################################################
## 8. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/pyplot_summary.html
# - Pyplot tutorial: https://matplotlib.org/3.11.2/tutorials/pyplot.html
# - Plot types: https://matplotlib.org/3.11.2/plot_types/index.html

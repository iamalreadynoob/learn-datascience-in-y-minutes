"""Learn the statistics plotting methods of matplotlib.axes in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.axes (Plotting: Spectral, Statistics, and Binned)

These Axes methods summarize data before they draw it. The binned methods
draw histograms and hexagon bins, and the statistics methods draw box plots,
violin plots, and empirical distributions. The spectral methods draw power
spectra, spectrograms, and correlations of signals.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cbook

rng = np.random.default_rng(0)
samples = rng.normal(loc=5, scale=2, size=200)

####################################################
## 1. hist(): histograms
####################################################

# hist() counts the values in bins. It returns the counts, the bin edges,
# and the patches. bins is a number, a list of edges, or a rule name.
fig, ax = plt.subplots()
counts, edges, patches = ax.hist(samples, bins=5)
counts  # => array([ 8., 41., 65., 59., 27.])
edges.round(2)  # => array([0.2 , 1.96, 3.72, 5.48, 7.24, 9. ])
type(patches).__name__  # => 'BarContainer'

# range limits the data. density=True scales the area to 1. cumulative=True
# counts all the values below each edge.
density = ax.hist(samples, bins=4, range=(0, 8), density=True)[0]
np.round(density, 3)  # => array([0.021, 0.138, 0.202, 0.138])
cumulative = ax.hist(samples, bins=[0, 5, 10], cumulative=True)[0]
cumulative  # => array([ 98., 200.])

# histtype is "bar" (default), "barstacked", "step", or "stepfilled".
# orientation="horizontal" draws the bars along y. weights weighs each value.
step_counts = ax.hist(
    [1, 2, 2, 3],
    bins=3,
    weights=[1, 1, 1, 10],
    histtype="step",
    orientation="horizontal",
)[0]
step_counts  # => array([ 1., 2., 10.])

# Give a list of arrays for many datasets. stacked=True stacks them.
# One color applies to all the datasets (new in 3.11).
stacked = ax.hist([[1, 2, 2], [2, 3]], bins=3, stacked=True, color="gray")[0]
stacked  # => array([[1., 2., 0.],
#                    [1., 3., 1.]])
plt.close(fig)

# stairs() draws a step line from counts and edges, such as the output of
# np.histogram(). fill=True fills the area.
fig, ax = plt.subplots()
values, bin_edges = np.histogram(samples, bins=4)
steps = ax.stairs(values, bin_edges, fill=True, baseline=0)
type(steps).__name__, steps.get_data()[0]  # => ('StepPatch', array([17, 66, 76, 41]))
plt.close(fig)

####################################################
## 2. 2D histograms: hist2d() and hexbin()
####################################################

# hist2d() counts the points in rectangle bins. It returns the counts, the
# x edges, the y edges, and a QuadMesh.
fig, ax = plt.subplots()
x_values = rng.normal(size=500)
y_values = x_values + rng.normal(scale=0.5, size=500)
grid_counts, x_edges, y_edges, mesh = ax.hist2d(x_values, y_values, bins=3)
grid_counts  # => array([[ 20.,   2.,   0.],
#                        [ 54., 296.,  10.],
#                        [  0.,  63.,  55.]])
type(mesh).__name__  # => 'QuadMesh'

# cmin hides the bins with fewer counts. range and density work as in hist().
sparse = ax.hist2d(x_values, y_values, bins=3, cmin=50)[0]
sparse  # => array([[ nan,  nan,  nan],
#                   [ 54., 296.,  nan],
#                   [ nan,  63.,  55.]])

# hexbin() counts the points in hexagons. gridsize sets the number of
# hexagons along x. C and reduce_C_function aggregate other values.
hexagons = ax.hexbin(x_values, y_values, gridsize=5, mincnt=1)
type(hexagons).__name__, int(np.asarray(hexagons.get_array()).sum())  # =>
#     ('PolyCollection', 500)
means = ax.hexbin(x_values, y_values, C=y_values, reduce_C_function=np.mean, gridsize=3)
np.size(np.asarray(means.get_array()))  # => 7

# bins="log" uses a log color scale. xscale="log" uses log bins along x.
log_bins = ax.hexbin(x_values, y_values, gridsize=4, bins="log")
type(log_bins.norm).__name__  # => 'LogNorm'
plt.close(fig)

####################################################
## 3. Box plots
####################################################

# boxplot() draws the median, the quartiles, the whiskers, and the outliers.
# It returns a dict of the artists.
fig, ax = plt.subplots()
data = [samples, samples * 2]
boxes = ax.boxplot(data, tick_labels=["a", "b"])
sorted(boxes)  # => ['boxes', 'caps', 'fliers', 'means', 'medians', 'whiskers']
boxes["medians"][0].get_ydata().round(2)  # => array([5.1, 5.1])

# whis sets the whisker length (default 1.5 times the IQR). notch draws a
# notch at the median. patch_artist=True fills the boxes. showmeans adds the
# mean. orientation="horizontal" replaces vert=False (deprecated in 3.11).
styled_boxes = ax.boxplot(
    data,
    whis=(5, 95),
    notch=True,
    patch_artist=True,
    showmeans=True,
    showfliers=False,
    widths=0.4,
    positions=[1, 3],
    orientation="horizontal",
)
type(styled_boxes["boxes"][0]).__name__, len(styled_boxes["fliers"])  # => ('PathPatch',
#     0)

# boxprops, medianprops, whiskerprops, capprops, and flierprops style each
# part.
ax.boxplot(samples, medianprops={"color": "red"})["medians"][0].get_color()  # => 'red'

# bxp() draws box plots from precomputed statistics. cbook.boxplot_stats()
# computes them.
stats = cbook.boxplot_stats(samples, labels=["data"])
sorted(stats[0])  # => ['cihi', 'cilo', 'fliers', 'iqr', 'label', 'mean', 'med', 'q1',
#                      'q3', 'whishi', 'whislo']
len(ax.bxp(stats, showfliers=False)["boxes"])  # => 1
plt.close(fig)

####################################################
## 4. Violin plots and ECDF
####################################################

# violinplot() draws the density of each dataset. It returns a dict of the
# artists. showmeans, showmedians, and showextrema add lines.
fig, ax = plt.subplots()
violins = ax.violinplot(data, showmeans=True, showmedians=True, showextrema=True)
sorted(violins)  # => ['bodies', 'cbars', 'cmaxes', 'cmeans', 'cmedians', 'cmins']

# quantiles adds lines at quantiles. bw_method sets the width of the kernel.
# side draws one half. facecolor and linecolor are new in 3.11.
half = ax.violinplot(
    [samples],
    quantiles=[[0.25, 0.75]],
    bw_method=0.5,
    side="low",
    facecolor="tab:orange",
    linecolor="black",
    orientation="horizontal",
)
quantile_lines = half["cquantiles"].get_segments()  # type: ignore[attr-defined]
quantile_lines[0].shape  # => (2, 2)

# violin() draws violins from precomputed statistics. cbook.violin_stats()
# computes them with a kernel density function.
vpstats = cbook.violin_stats(samples, method=("GaussianKDE", "scott"))
sorted(vpstats[0])  # => ['coords', 'max', 'mean', 'median', 'min', 'quantiles', 'vals']
drawn = ax.violin(vpstats, widths=0.3)
body_count = len(drawn["bodies"])  # type: ignore[arg-type]
body_count  # => 1
plt.close(fig)

# ecdf() draws the empirical cumulative distribution function.
# complementary=True draws 1 - ECDF. compress=True merges equal values.
fig, ax = plt.subplots()
ecdf_line = ax.ecdf([3, 1, 2, 2])
ecdf_line.get_ydata()  # => array([0. , 0.25, 0.5 , 0.75, 1. ])
ax.ecdf([3, 1, 2, 2], complementary=True, compress=True).get_ydata()  # => array([1. ,
#     0.75, 0.5 , 0. ])
plt.close(fig)

####################################################
## 5. Spectral analysis
####################################################

# A signal with a 10 Hz sine wave and noise. Fs is the sample frequency.
fs = 100
times = np.arange(0, 2, 1 / fs)
signal = np.sin(2 * np.pi * 10 * times) + 0.1 * rng.normal(size=times.size)

# psd() plots the power spectral density (Welch method). NFFT is the length
# of each segment. noverlap is the overlap of the segments.
fig, ax = plt.subplots()
power, freqs = ax.psd(signal, NFFT=64, Fs=fs, noverlap=32)[:2]
freqs[np.argmax(power)]  # => np.float64(9.375)

# magnitude_spectrum(), angle_spectrum(), and phase_spectrum() plot one
# spectrum. scale="dB" uses decibels. pad_to adds zeros to the signal.
spectrum, spectrum_freqs, spectrum_line = ax.magnitude_spectrum(signal, Fs=fs)
spectrum_freqs[np.argmax(spectrum)]  # => np.float64(10.0)
ax.magnitude_spectrum(signal, Fs=fs, scale="dB", pad_to=256)[0].shape  # => (129,)
ax.angle_spectrum(signal, Fs=fs)[0].shape  # => (101,)
ax.phase_spectrum(signal, Fs=fs)[0].shape  # => (101,)
plt.close(fig)

# specgram() plots a spectrogram: the spectrum over time. It returns the
# spectrum, the frequencies, the times, and an image. noverlap (default 128)
# must be less than NFFT (default 256).
fig, ax = plt.subplots()
spec, spec_freqs, spec_times, spec_image = ax.specgram(
    signal,
    NFFT=32,
    Fs=fs,
    noverlap=16,
)
spec.shape, spec_times.size  # => ((17, 11), 11)

# csd() plots the cross spectral density of two signals. cohere() plots the
# coherence (0 to 1).
other_signal = np.roll(signal, 3)
cross = ax.csd(signal, other_signal, NFFT=64, Fs=fs)[0]
cross.dtype  # => dtype('complex128')
coherence, coherence_freqs = ax.cohere(signal, other_signal, NFFT=64, Fs=fs)
round(float(coherence.max()), 2), coherence_freqs.size  # => (1.0, 33)
plt.close(fig)

# acorr() plots the autocorrelation. xcorr() plots the cross-correlation.
# maxlags is the number of lags on each side. usevlines=False draws markers.
fig, ax = plt.subplots()
lags = ax.acorr(signal, maxlags=5)[0]
lags  # => array([-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5])
xlags, xcorr_values = ax.xcorr(signal, other_signal, maxlags=5, usevlines=False)[:2]
int(xlags[np.argmax(xcorr_values)])  # => -3
plt.close("all")

####################################################
## 6. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/axes_api.html#statistics
# - Statistics examples: https://matplotlib.org/3.11.2/gallery/statistics/index.html
# - Plot types: https://matplotlib.org/3.11.2/plot_types/index.html

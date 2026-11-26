"""Learn matplotlib.mlab in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.mlab

matplotlib.mlab computes the numbers behind the spectral plots of Axes:
power spectra, spectrograms, coherence, and single spectra. It also gives
window functions, detrend functions, and a Gaussian kernel density estimate.
Use it to get the numbers without a plot.

Install:
    pip install matplotlib==3.11.2
"""

import numpy as np
from matplotlib import mlab

# A 5 Hz sine wave, sampled at 50 Hz for 2 seconds.
fs = 50
times = np.arange(0, 2, 1 / fs)
signal = np.sin(2 * np.pi * 5 * times)

####################################################
## 1. Spectra
####################################################

# psd() returns the power spectral density and the frequencies (Welch
# method). NFFT is the segment length, noverlap the overlap. The type hints
# of mlab use ArrayLike, so np.asarray() makes NumPy arrays for mypy.
power, freqs = (
    np.asarray(part) for part in mlab.psd(signal, NFFT=50, Fs=fs, noverlap=25)
)
freqs[np.argmax(power)], power.shape  # => (np.float64(5.0), (26,))

# window sets the window function. detrend removes the mean ("mean"), a
# line ("linear"), or nothing ("none"). sides is "onesided" or "twosided".
two_sided = mlab.psd(
    signal,
    NFFT=50,
    Fs=fs,
    window=mlab.window_none,
    detrend="mean",
    sides="twosided",
)
np.shape(two_sided[1])  # => (50,)

# csd() is the cross spectral density of two signals. cohere() is the
# coherence (0 to 1).
shifted = np.roll(signal, 2)
cross, cross_freqs = (
    np.asarray(part) for part in mlab.csd(signal, shifted, NFFT=50, Fs=fs)
)
cross.dtype  # => dtype('complex128')
coherence, coherence_freqs = mlab.cohere(signal, shifted, NFFT=50, Fs=fs)
round(float(np.asarray(coherence).max()), 3)  # => 1.0

# specgram() returns the spectrum for each time segment, the frequencies,
# and the times. mode is "psd", "magnitude", "angle", "phase", or "complex".
spectrum, spec_freqs, spec_times = mlab.specgram(signal, NFFT=25, Fs=fs, noverlap=12)
np.shape(spectrum), np.asarray(spec_times)[:3]  # => ((13, 6), array([0.25, 0.51,
#                                                    0.77]))

# complex_spectrum(), magnitude_spectrum(), angle_spectrum(), and
# phase_spectrum() return one spectrum of the full signal. Their type hints
# in 3.11.2 are wrong, so mypy needs "type: ignore".
magnitude, magnitude_freqs = mlab.magnitude_spectrum(signal, Fs=fs)  # type: ignore[call-arg, arg-type]
np.asarray(magnitude_freqs)[np.argmax(magnitude)]  # => np.float64(5.0)
complex_values = mlab.complex_spectrum(signal, Fs=fs)[0]  # type: ignore[call-arg, arg-type]
angles = mlab.angle_spectrum(signal, Fs=fs)[0]  # type: ignore[call-arg, arg-type]
phases = mlab.phase_spectrum(signal, Fs=fs)[0]  # type: ignore[call-arg, arg-type]
np.asarray(complex_values).dtype, np.shape(angles), np.shape(phases)  # =>
#     (dtype('complex128'), (51,), (51,))

####################################################
## 2. Windows and detrend
####################################################

# window_hanning() multiplies by a Hanning window. window_none() returns
# the input.
mlab.window_hanning(np.ones(5))  # => array([0. , 0.5, 1. , 0.5, 0. ])
mlab.window_none(np.ones(3))  # => array([1., 1., 1.])

# detrend() removes a trend. detrend_mean(), detrend_linear(), and
# detrend_none() are the separate functions.
ramp = np.array([1.0, 2.0, 3.0, 4.0])
mlab.detrend(ramp, key="mean")  # => array([-1.5, -0.5, 0.5, 1.5])
mlab.detrend_mean(ramp)  # => array([-1.5, -0.5, 0.5, 1.5])
np.asarray(mlab.detrend_linear(ramp)).round(10)  # => array([0., 0., 0., 0.])
mlab.detrend_none(ramp)  # => array([1., 2., 3., 4.])

####################################################
## 3. GaussianKDE
####################################################

# GaussianKDE estimates a density from samples. bw_method is "scott"
# (default), "silverman", a number, or a function. evaluate() (or a call)
# returns the density at points.
rng = np.random.default_rng(0)
kde = mlab.GaussianKDE(rng.normal(size=200), bw_method="scott")
kde.evaluate(np.array([0.0, 3.0])).round(3)  # => array([0.379, 0. ])
kde(np.array([0.0])).round(3)  # => array([0.379])

# scotts_factor() and silverman_factor() return the bandwidth factors.
# covariance_factor() returns the factor in use.
round(kde.scotts_factor(), 4), round(kde.silverman_factor(), 4)  # =>
#     (np.float64(0.3466), np.float64(0.3671))
round(kde.covariance_factor(), 4)  # => np.float64(0.3466)

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/mlab_api.html
# - Spectrum examples: https://matplotlib.org/3.11.2/gallery/lines_bars_and_markers/spectrum_demo.html

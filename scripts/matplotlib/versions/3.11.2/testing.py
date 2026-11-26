"""Learn matplotlib.testing in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.testing

matplotlib.testing helps to test plots. compare_images() compares two image
files with a tolerance. The decorators check_figures_equal() and
image_comparison() make pytest tests that compare figures. Use them in the
tests of a library that makes plots.

Install:
    pip install matplotlib==3.11.2
    pip install pytest
"""

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import testing
from matplotlib.testing import compare, decorators
from matplotlib.testing.exceptions import ImageComparisonFailure

####################################################
## 1. Compare image files
####################################################

# compare_images() returns None if the images are the same within tol (an
# RMS value). Otherwise, it returns a message and writes a "-failed-diff"
# image.
with tempfile.TemporaryDirectory() as tmp:
    expected_path = Path(tmp) / "expected.png"
    actual_path = Path(tmp) / "actual.png"
    fig, ax = plt.subplots(figsize=(2, 2))
    ax.plot([0, 1], [0, 1])
    fig.savefig(expected_path)
    fig.savefig(actual_path)
    compare.compare_images(str(expected_path), str(actual_path), tol=0)  # => None
    ax.plot([0, 1], [1, 0])
    fig.savefig(actual_path)
    message = compare.compare_images(str(expected_path), str(actual_path), tol=0)
    isinstance(message, str) and message.startswith("Error: Image files")  # => True
    plt.close(fig)

# calculate_rms() returns the root mean square difference of two arrays.
compare.calculate_rms(np.zeros((2, 2)), np.ones((2, 2)))  # => np.float64(1.0)

# comparable_formats() lists the formats that can be compared. PDF, EPS,
# and SVG need Ghostscript or Inkscape.
"png" in compare.comparable_formats()  # => True

# ImageComparisonFailure is the error of a failed image comparison.
issubclass(ImageComparisonFailure, AssertionError)  # => True

####################################################
## 2. Decorators for pytest
####################################################

# check_figures_equal() gives two figures to the test. Draw the same plot
# in two ways. The test fails if the images differ. extensions defaults to
# ["png"] (changed in 3.11).
# @decorators.check_figures_equal(extensions=["png"])
# def test_plot(fig_test, fig_ref):
#     fig_test.subplots().plot([1, 2])
#     fig_ref.subplots().plot([0, 1], [1, 2])
callable(decorators.check_figures_equal(extensions=["png"]))  # => True

# image_comparison() compares the figures of a test with baseline images in
# baseline_images/<test file>/. Give style="mpl20": the default changes in
# 3.13. remove_text=True removes the text first.
# @decorators.image_comparison(["line.png"], style="mpl20", remove_text=True)
# def test_line():
#     plt.plot([1, 2])

# remove_ticks_and_titles() removes the ticks and the titles of a figure.
fig, ax = plt.subplots()
ax.set_title("title")
decorators.remove_ticks_and_titles(fig)
ax.get_title(), type(ax.xaxis.get_major_formatter()).__name__  # => ('',
#     'NullFormatter')
plt.close(fig)

####################################################
## 3. Test settings
####################################################

# setup() sets the locale, the backend, and the "classic" style for tests.
# set_font_settings_for_testing() and set_reproducibility_for_testing()
# change some rcParams. Use rc_context() to undo the changes.
with matplotlib.rc_context():
    testing.set_font_settings_for_testing()
    testing.set_reproducibility_for_testing()
    matplotlib.rcParams["svg.hashsalt"]  # => 'matplotlib'

# is_ci_environment() tells if the tests run on a CI server.
type(testing.is_ci_environment()).__name__  # => 'bool'

# subprocess_run_for_testing() runs a command and skips the test if the
# program is missing. subprocess_run_helper() runs a function in a new
# Python process. ipython_in_subprocess() tests the backends in IPython.
# testing.subprocess_run_helper(my_test_function, timeout=60)

# The text_placeholders fixture (in matplotlib.testing.conftest) draws boxes
# in place of the text. Use it to make image tests that do not depend on
# the font rendering, which changed in 3.11.

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/testing_api.html
# - Testing guide: https://matplotlib.org/3.11.2/devel/testing.html

"""Learn matplotlib (the top-level module) in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib

The top-level matplotlib module holds the configuration. rcParams stores the
default styles, use() selects the backend, and the registries give the
colormaps and the color sequences. Use it to change the defaults for all
your plots.

Install:
    pip install matplotlib==3.11.2
"""

import tempfile
import warnings
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

####################################################
## 1. Version and backend
####################################################

# __version__ is a string. __version_info__ can compare versions.
mpl.__version__  # => '3.11.2'
mpl.__version_info__  # => _VersionInfo(major=3, minor=11, micro=2,
#                          releaselevel='final', serial=0)
mpl.__version_info__ >= (3, 11)  # => True

# use() selects the backend. Call it before the first figure. "Agg" draws to
# PNG files without a window. force=True (the default) raises an error if
# the backend cannot load.
mpl.use("Agg", force=True)
mpl.get_backend()  # => 'Agg'

# interactive() turns the interactive mode on or off. In interactive mode,
# pyplot draws the figures after each command.
mpl.interactive(False)
mpl.is_interactive()  # => False

####################################################
## 2. rcParams: the default settings
####################################################

# rcParams is a dict-like RcParams object. Each key is "group.name".
type(mpl.rcParams).__name__  # => 'RcParams'
mpl.rcParams["lines.linewidth"]  # => 1.5
mpl.rcParams["figure.figsize"]  # => [6.4, 4.8]

# RcParams validates each new value. A bad value raises ValueError.
# mpl.rcParams["lines.linewidth"] = "thick"
# Raises ValueError: Key lines.linewidth: Could not convert 'thick' to float

# find_all() returns the keys that match a regular expression.
sorted(mpl.rcParams.find_all("^lines.mark").keys())  # => ['lines.marker',
#                                                         'lines.markeredgecolor',
#                                                         'lines.markeredgewidth',
#                                                         'lines.markerfacecolor',
#                                                         'lines.markersize']

# rcParamsDefault has the defaults of matplotlib. rcParamsOrig has the values
# from the matplotlibrc file at import time.
mpl.rcParamsDefault["font.size"]  # => 10.0
mpl.rcParamsOrig["font.size"]  # => 10.0

# copy() returns an independent RcParams. Changes to it do not change the
# global rcParams.
params_copy = mpl.rcParams.copy()
params_copy["font.size"] = 20
mpl.rcParams["font.size"]  # => 10.0

####################################################
## 3. Change the settings
####################################################

# rc_context() changes the settings only inside the with block. Use it to
# change the style of one figure.
with mpl.rc_context({"lines.linewidth": 3, "axes.grid": True}):
    mpl.rcParams["lines.linewidth"]  # => 3.0
mpl.rcParams["lines.linewidth"]  # => 1.5


# rc_context() is also a decorator.
@mpl.rc_context({"font.size": 8})
def small_font_size() -> float:
    return float(mpl.rcParams["font.size"])


# Inside the decorated function, the font size is 8.
small_font_size()  # => 8.0

# rc() sets many keys of one group. rcdefaults() restores the defaults of
# matplotlib.
mpl.rc("lines", linewidth=4, color="red")
mpl.rcParams["lines.color"]  # => 'red'
mpl.rcdefaults()
mpl.rcParams["lines.color"]  # => 'C0'

# rc_file() reads a matplotlibrc file. rc_params_from_file() reads it into a
# new RcParams and does not change the global settings. rc_file_defaults()
# restores the values of the matplotlibrc file at import time.
with tempfile.TemporaryDirectory() as tmp:
    rc_path = Path(tmp) / "matplotlibrc"
    rc_path.write_text("lines.linewidth: 5\naxes.titlesize: 20\n")
    mpl.rc_params_from_file(rc_path, use_default_template=False)  # =>
    #     RcParams({'axes.titlesize': 20.0, 'lines.linewidth': 5.0})
    mpl.rc_file(rc_path)
    mpl.rcParams["lines.linewidth"]  # => 5.0
mpl.rc_file_defaults()
mpl.rcParams["lines.linewidth"]  # => 1.5

# rc_params() returns a new RcParams from the default matplotlibrc file.
mpl.rc_params()["axes.titlesize"]  # => 'large'

# matplotlib_fname() returns the path of the matplotlibrc file in use.
Path(mpl.matplotlib_fname()).name  # => 'matplotlibrc'

####################################################
## 4. Directories
####################################################

# get_configdir() is the folder for your matplotlibrc file and style sheets.
# On Linux it is ~/.config/matplotlib. Set MPLCONFIGDIR to change it.
Path(mpl.get_configdir()).name  # => 'matplotlib'

# get_cachedir() is the folder for the font cache.
Path(mpl.get_cachedir()).name  # => 'matplotlib'

# get_data_path() is the folder with the fonts, images, and style sheets.
Path(mpl.get_data_path()).name  # => 'mpl-data'

####################################################
## 5. Registries of colormaps and color sequences
####################################################

# colormaps maps a name to a Colormap. Use it, not the removed cm.get_cmap().
mpl.colormaps["viridis"].name, mpl.colormaps["viridis"].N  # => ('viridis', 256)
"plasma" in mpl.colormaps  # => True
len(list(mpl.colormaps)) > 150  # => True

# color_sequences maps a name to a list of colors. "okabe_ito", "petroff6",
# and "petroff8" are new in 3.11.
mpl.color_sequences["tab10"][:2]  # => [(0.12156862745098039, 0.4666666666666667,
#                                      0.7058823529411765), (1.0, 0.4980392156862745,
#                                      0.054901960784313725)]
mpl.color_sequences["okabe_ito"][:2]  # => [(0.0, 0.0, 0.0), (0.9019607843137255,
#                                          0.6235294117647059, 0.0)]
sorted(mpl.color_sequences)[:4]  # => ['Accent', 'Dark2', 'Paired', 'Pastel1']

# bivar_colormaps and multivar_colormaps hold colormaps for two or more
# variables.
sorted(mpl.bivar_colormaps)[:3]  # => ['BiCone', 'BiOrangeBlue', 'BiPeak']
sorted(mpl.multivar_colormaps)  # => ['2VarAddA', '2VarSubA', '3VarAddA']

####################################################
## 6. Logging, warnings, and errors
####################################################

# set_loglevel() sets the level of the "matplotlib" logger.
mpl.set_loglevel("WARNING")

# matplotlib uses MatplotlibDeprecationWarning for deprecated APIs.
# Make it an error in your tests to find the old calls.
issubclass(mpl.MatplotlibDeprecationWarning, DeprecationWarning)  # => True
warnings.filterwarnings("error", category=mpl.MatplotlibDeprecationWarning)
warnings.resetwarnings()

# ExecutableNotFoundError means that a program (ffmpeg, latex, ...) is missing.
issubclass(mpl.ExecutableNotFoundError, FileNotFoundError)  # => True

# __bibtex__ gives the citation of matplotlib.
mpl.__bibtex__.split("\n")[0]  # => '@Article{Hunter:2007,'

####################################################
## 7. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/matplotlib_configuration_api.html
# - Customizing with style sheets and rcParams: https://matplotlib.org/3.11.2/users/explain/customizing.html
# - Backends: https://matplotlib.org/3.11.2/users/explain/figure/backends.html
# - Colormap reference: https://matplotlib.org/3.11.2/gallery/color/colormap_reference.html

"""Learn matplotlib.colorizer in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.colorizer

matplotlib.colorizer maps data to colors. A Colorizer holds a norm and a
colormap. A ColorizingArtist (an image, a mesh, a scatter plot) uses a
Colorizer. Give the same Colorizer to many artists to keep their colors and
their colorbar in sync.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colorizer
from matplotlib.colors import LogNorm, Normalize

####################################################
## 1. Colorizer
####################################################

# A Colorizer has a cmap and a norm. to_rgba() maps values to colors.
mapper = colorizer.Colorizer(cmap="viridis", norm=Normalize(vmin=0, vmax=10))
mapper.cmap.name, mapper.vmin, mapper.vmax  # => ('viridis', 0.0, 10.0)
mapper.to_rgba(np.array([0.0, 10.0]), bytes=True)  # =>
# array([[ 68,   1,  84, 255],
#        [253, 231,  36, 255]], dtype=uint8)

# The norm can be a string such as "log" or "linear".
log_mapper = colorizer.Colorizer(cmap="magma", norm="log")
type(log_mapper.norm).__name__  # => 'LogNorm'

# set_clim() and get_clim() set and get vmin and vmax. clip sets the
# clipping of the norm.
mapper.set_clim(0, 20)
mapper.get_clim(), mapper.clip  # => ((0.0, 20.0), False)

# autoscale() sets vmin and vmax from data. autoscale_None() sets only the
# limits that are None.
mapper.autoscale(np.array([5.0, 15.0]))
mapper.get_clim()  # => (5.0, 15.0)
open_mapper = colorizer.Colorizer(norm=Normalize(vmin=0))
open_mapper.autoscale_None(np.array([3.0, 7.0]))
open_mapper.get_clim()  # => (0.0, 7.0)

# changed() tells the artists that use the Colorizer to update.
calls: list[str] = []
mapper.callbacks.connect("changed", lambda: calls.append("changed"))
mapper.changed()
calls  # => ['changed']

####################################################
## 2. Share a Colorizer between artists
####################################################

# Give the Colorizer to the plotting methods with colorizer=. Then the
# artists use the same colors, and one change updates all of them.
shared = colorizer.Colorizer(cmap="plasma", norm=Normalize(vmin=0, vmax=1))
fig, (left, right) = plt.subplots(1, 2)
image_a = left.imshow([[0.0, 0.5]], colorizer=shared)
image_b = right.imshow([[1.0, 0.2]], colorizer=shared)
image_a.colorizer is image_b.colorizer  # => True
shared.norm = LogNorm(vmin=0.1, vmax=1)
type(image_b.norm).__name__  # => 'LogNorm'

# One colorbar for both images.
bar = fig.colorbar(image_a, ax=[left, right])
image_a.colorbar is bar  # => True
plt.close(fig)

####################################################
## 3. ColorizingArtist
####################################################

# ColorizingArtist is the base class of the artists with colormapped data.
# It has the methods of the Colorizer and the data (the array).
fig, ax = plt.subplots()
mesh = ax.pcolormesh([[1.0, 2.0], [3.0, 4.0]], cmap="viridis")
isinstance(mesh, colorizer.ColorizingArtist)  # => True

# get_array() and set_array() get and set the data. get_clim(), set_clim(),
# get_cmap(), set_cmap(), and set_norm() change the color mapping.
np.asarray(mesh.get_array()).ravel()  # => array([1., 2., 3., 4.])
mesh.set_cmap("magma")
mesh.set_norm(Normalize(vmin=0, vmax=8))
mesh.get_cmap().name, mesh.get_clim()  # => ('magma', (0.0, 8.0))
mesh.set_clim(1, 4)

# to_rgba() maps values with the colormap and the norm of the artist.
# get_alpha() returns the transparency.
mesh.to_rgba(np.array([4.0]))  # => array([[0.987053, 0.991438, 0.749504, 1. ]])
mesh.get_alpha()  # => None

# colorbar is the Colorbar of the artist, or None.
mesh.colorbar is None  # => True
fig.colorbar(mesh, ax=ax)
mesh.colorbar is None  # => False
plt.close(fig)

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/colorizer_api.html
# - Colormap normalization: https://matplotlib.org/3.11.2/users/explain/colors/colormapnorms.html

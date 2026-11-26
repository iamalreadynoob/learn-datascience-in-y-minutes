"""Learn matplotlib.cm in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.cm

matplotlib.cm gives the colormap registry and ScalarMappable.
ColormapRegistry (matplotlib.colormaps) finds a colormap by name and adds
your own colormaps. ScalarMappable maps numbers to colors, for example for a
colorbar with no plotted data.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import ListedColormap, Normalize

####################################################
## 1. The colormap registry
####################################################

# matplotlib.colormaps is the ColormapRegistry. Get a colormap by name.
# Each name also has a reversed version with "_r".
registry = matplotlib.colormaps
type(registry).__name__  # => 'ColormapRegistry'
registry["viridis"].name, registry["viridis_r"].name  # => ('viridis', 'viridis_r')

# The registry is a Mapping: use in, keys(), items(), and len().
"magma" in registry, len(registry) > 150  # => (True, True)
list(registry)[:4]  # => ['magma', 'inferno', 'plasma', 'viridis']

# get_cmap() also accepts a Colormap or None (the default colormap). It
# replaces the removed cm.get_cmap() (removed in 3.11).
default_cmap = registry.get_cmap(None)  # type: ignore[arg-type]
default_cmap.name  # => 'viridis'
registry.get_cmap("plasma").N  # => 256

# A colormap from the registry is a copy. Changes to it do not change the
# registry.
copy = registry["viridis"]
copy is registry["viridis"]  # => False

# cm also has the colormaps as attributes, for example cm.viridis.
cm.viridis.name, cm.okabe_ito.N  # => ('viridis', 8)

####################################################
## 2. Register your own colormap
####################################################

# register() adds a colormap. name defaults to the name of the colormap.
# If the name exists, it raises ValueError. force=True replaces the colormap
# and shows a UserWarning.
traffic = ListedColormap(["green", "yellow", "red"], name="traffic")
registry.register(traffic)
registry["traffic"].N  # => 3

# unregister() removes your colormap. You cannot remove the built-in ones.
registry.unregister("traffic")
"traffic" in registry  # => False

####################################################
## 3. ScalarMappable
####################################################

# ScalarMappable maps data to RGBA colors with a norm and a colormap.
mappable = cm.ScalarMappable(norm=Normalize(vmin=0, vmax=10), cmap="viridis")
mappable.to_rgba(np.array([5]))  # => array([[0.127568, 0.566949, 0.550556, 1. ]])
mappable.to_rgba(np.array([0, 10]), bytes=True)  # =>
# array([[ 68,   1,  84, 255],
#        [253, 231,  36, 255]], dtype=uint8)

# get_clim() and set_clim() get and set vmin and vmax. get_cmap() returns
# the colormap.
mappable.set_clim(0, 100)
mappable.get_clim(), mappable.get_cmap().name  # => ((0.0, 100.0), 'viridis')

# set_array() sets the data. autoscale() sets the limits from the data.
mappable.set_array(np.array([2.0, 4.0, 8.0]))
mappable.autoscale()
mappable.get_clim()  # => (2.0, 8.0)

# A ScalarMappable with no data can make a colorbar.
fig, ax = plt.subplots()
colorbar = fig.colorbar(cm.ScalarMappable(cmap="magma"), ax=ax, label="value")
colorbar.mappable.get_cmap().name  # => 'magma'
plt.close(fig)

####################################################
## 4. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/cm_api.html
# - Choosing colormaps: https://matplotlib.org/3.11.2/users/explain/colors/colormaps.html
# - Creating colormaps: https://matplotlib.org/3.11.2/users/explain/colors/colormap-manipulation.html

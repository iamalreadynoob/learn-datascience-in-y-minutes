# matplotlib

## Overview

matplotlib is the standard plotting library for Python. It draws line charts,
scatter plots, bar charts, histograms, images, contour plots, and 3D plots
from NumPy arrays. Use it to make charts for reports and papers, to explore
data, and to save the charts as PNG, PDF, or SVG files.

- Install: `pip install matplotlib`
- Import: `import matplotlib.pyplot as plt`
- Documentation: https://matplotlib.org/3.11.2/

## Architecture

Each item on a chart is an `Artist`. A `Figure` is the top Artist, and it
holds one or more `Axes`. An Axes is one plot, with an `XAxis`, a `YAxis`,
and the lines, patches, collections, images, and text that its plotting
methods add. `pyplot` makes Figures and Axes and keeps a "current" Figure and
Axes, while the object-oriented interface calls the methods of the Figure and
Axes objects. Transforms, scales, locators, formatters, colormaps, and norms
convert the data to positions and colors, and a backend draws the result to a
window or a file.

```
matplotlib/
├── pyplot             # State-based interface: figure(), subplots(), plot(), savefig()
├── figure             # Figure and SubFigure: the top container
├── axes               # Axes: the plotting methods and the axis settings
├── axis               # XAxis, YAxis, and Tick objects
├── artist             # Artist: the base class of each drawn item
├── lines, patches, collections, image, text, legend, table, ...
│                      # The Artist subclasses
├── colors, cm, colorizer, colorbar
│                      # Colors, colormaps, norms, and colorbars
├── ticker, dates, scale, transforms, units, category
│                      # Tick positions, tick labels, scales, and coordinates
├── gridspec, layout_engine, inset
│                      # Layout of the Axes in a Figure
├── backends, backend_bases, backend_managers, backend_tools
│                      # Draw to files and windows, and handle events
├── animation, widgets # Animations and interactive controls
└── (others)           # path, bezier, font_manager, mathtext, style, rcsetup, ...
mpl_toolkits/
├── mplot3d            # 3D Axes
├── axes_grid1         # Grids of Axes, dividers, and anchored artists
└── axisartist         # Custom axis lines and curvilinear grids
```

## Parts

| Part | What it does | Cheat sheet |
| ---- | ------------ | ----------- |
| `matplotlib` | Gives the configuration: rcParams, backends, colormaps, and directories. | `matplotlib_part.py` |
| `matplotlib.animation` | Makes animations and saves them with movie writers. | `animation.py` |
| `matplotlib.artist` | Gives the Artist base class and the property functions. | `artist.py` |
| `matplotlib.axes` (Plotting: Basic and Spans) | Draws lines, markers, bars, pies, and reference lines. | `axes_plotting_basic.py` |
| `matplotlib.axes` (Plotting: Spectral, Statistics, and Binned) | Draws spectra, box plots, violins, and histograms. | `axes_plotting_statistics.py` |
| `matplotlib.axes` (Plotting: 2D arrays, Contours, Triangles, and Vector fields) | Draws images, contours, meshes, triangles, and arrows. | `axes_plotting_arrays.py` |
| `matplotlib.axes` (Plotting: Text and annotations) | Adds text, annotations, tables, insets, and secondary axes. | `axes_text.py` |
| `matplotlib.axes` (Clearing, Appearance, Property cycle, and Labels) | Sets the frame, grid, colors, labels, title, and legend. | `axes_appearance.py` |
| `matplotlib.axes` (Limits, Scales, Autoscaling, and Aspect ratio) | Sets the limits, the direction, the scales, the margins, and the aspect. | `axes_limits.py` |
| `matplotlib.axes` (Ticks and tick labels, and Units) | Sets the tick positions, the tick labels, and the units. | `axes_ticks.py` |
| `matplotlib.axes` (Adding artists, Twinning and sharing, and Axes position) | Adds artists, twins and shares Axes, and moves Axes. | `axes_artists.py` |
| `matplotlib.axes` (Events, Interactive, Children, Drawing, Projection, and Other) | Gives callbacks, navigation, children, drawing, and transforms. | `axes_other.py` |
| `matplotlib.axis` | Controls one axis: ticks, labels, locators, and formatters. | `axis.py` |
| `matplotlib.backend_bases` | Gives the canvas, renderer, events, and manager base classes. | `backend_bases.py` |
| `matplotlib.backend_managers` | Gives the ToolManager of the interactive tools. | `backend_managers.py` |
| `matplotlib.backend_tools` | Gives the tools of the toolbar (zoom, pan, home, save). | `backend_tools.py` |
| `matplotlib.backends` | Draws to PNG, PDF, SVG, PS, and PGF, and lists the backends. | `backends.py` |
| `matplotlib.bezier` | Evaluates and splits Bezier curves. | `bezier.py` |
| `matplotlib.category` | Plots string categories on an axis. | `category.py` |
| `matplotlib.cbook` | Gives helper functions and the CallbackRegistry. | `cbook.py` |
| `matplotlib.cm` | Gives the colormap registry and ScalarMappable. | `cm.py` |
| `matplotlib.collections` | Draws many similar shapes as one artist. | `collections_part.py` |
| `matplotlib.colorbar` | Draws a colorbar for a colormapped artist. | `colorbar.py` |
| `matplotlib.colorizer` | Maps data to colors with a norm and a colormap. | `colorizer.py` |
| `matplotlib.colors` | Converts colors and gives colormaps and norms. | `colors.py` |
| `matplotlib.container` | Groups the artists of bar, errorbar, and stem plots. | `container.py` |
| `matplotlib.contour` | Gives ContourSet and the contour labels. | `contour.py` |
| `matplotlib.dates` | Converts dates and gives date locators and formatters. | `dates.py` |
| `matplotlib.dviread` | Reads the DVI files and the font maps of TeX. | `dviread.py` |
| `matplotlib.figure` | Gives Figure and SubFigure: Axes, labels, size, and saving. | `figure.py` |
| `matplotlib.font_manager` | Finds fonts and gives FontProperties. | `font_manager.py` |
| `matplotlib.ft2font` | Gives the FreeType wrapper that renders the glyphs. | `ft2font.py` |
| `matplotlib.gridspec` | Makes grids of subplots with different sizes. | `gridspec.py` |
| `matplotlib.hatch` | Makes the hatch patterns of patches. | `hatch.py` |
| `matplotlib.image` | Reads, writes, and draws images. | `image.py` |
| `matplotlib.inset` | Gives InsetIndicator for zoom insets. | `inset.py` |
| `matplotlib.layout_engine` | Gives the constrained, tight, and compressed layouts. | `layout_engine.py` |
| `matplotlib.legend` | Gives the Legend class and its options. | `legend.py` |
| `matplotlib.legend_handler` | Draws the legend entries of each artist type. | `legend_handler.py` |
| `matplotlib.lines` | Gives Line2D and the line styles. | `lines.py` |
| `matplotlib.markers` | Gives the marker styles. | `markers.py` |
| `matplotlib.mathtext` | Parses and renders math expressions. | `mathtext.py` |
| `matplotlib.mlab` | Gives the spectral functions and the window functions. | `mlab.py` |
| `matplotlib.offsetbox` | Places boxes of artists in points, not in data units. | `offsetbox.py` |
| `matplotlib.patches` | Draws 2D shapes: rectangles, circles, polygons, and arrows. | `patches.py` |
| `matplotlib.path` | Gives Path, the series of vertices and codes of each shape. | `path.py` |
| `matplotlib.patheffects` | Adds strokes and shadows to lines and text. | `patheffects.py` |
| `matplotlib.pyplot` (Managing Figure and Axes, Layout, and Output) | Makes, selects, saves, and closes Figures and Axes. | `pyplot_figures.py` |
| `matplotlib.pyplot` (Adding data to the plot) | Plots on the current Axes. | `pyplot_plotting.py` |
| `matplotlib.pyplot` (Axis configuration, Colormapping, Configuration, and Other) | Sets the current Axes, colormaps, rcParams, and properties. | `pyplot_axis.py` |
| `matplotlib.projections` | Gives the polar and geographic projections. | `projections.py` |
| `matplotlib.quiver` | Gives Quiver, QuiverKey, and Barbs. | `quiver.py` |
| `matplotlib.rcsetup` | Validates the values of rcParams. | `rcsetup.py` |
| `matplotlib.sankey` | Draws Sankey flow diagrams. | `sankey.py` |
| `matplotlib.scale` | Gives the axis scales: linear, log, symlog, logit, and more. | `scale.py` |
| `matplotlib.spines` | Controls the lines around the Axes. | `spines.py` |
| `matplotlib.style` | Uses and lists the style sheets. | `style.py` |
| `matplotlib.table` | Draws tables on an Axes. | `table.py` |
| `matplotlib.testing` | Compares images and figures in tests. | `testing.py` |
| `matplotlib.text` | Gives Text and Annotation. | `text.py` |
| `matplotlib.texmanager` | Renders text with an external LaTeX. | `texmanager.py` |
| `matplotlib.ticker` | Gives the tick locators and the tick formatters. | `ticker.py` |
| `matplotlib.transforms` | Converts between data, Axes, Figure, and display coordinates. | `transforms.py` |
| `matplotlib.tri` | Makes and uses triangular grids. | `tri.py` |
| `matplotlib.typing` | Gives the type aliases of the API. | `typing_part.py` |
| `matplotlib.units` | Adds support for your own data types. | `units.py` |
| `matplotlib.widgets` | Gives sliders, buttons, selectors, and cursors. | `widgets.py` |
| `mpl_toolkits.mplot3d` | Draws 3D plots. | `mplot3d.py` |
| `mpl_toolkits.axes_grid1` | Makes grids of Axes, dividers, and anchored artists. | `axes_grid1.py` |
| `mpl_toolkits.axisartist` | Draws custom axis lines and curvilinear grids. | `axisartist.py` |
| `pylab` | Gives the old MATLAB-style namespace. Do not use it. | `pylab_part.py` |

## Versions

| Version | Python | Released | Summary | Updates |
| ------- | ------ | -------- | ------- | ------- |
| [3.11.2](versions/3.11.2/) | >=3.11 | 2026-09-11 | First documented version. | [UPDATES.md](versions/3.11.2/UPDATES.md) |

## References

- Official documentation: https://matplotlib.org/3.11.2/
- API reference: https://matplotlib.org/3.11.2/api/index.html
- User guide or tutorials: https://matplotlib.org/3.11.2/users/index.html
- Release notes: https://matplotlib.org/3.11.2/release/release_notes.html
- Source code: https://github.com/matplotlib/matplotlib
- PyPI: https://pypi.org/project/matplotlib/
- Quick start guide: https://matplotlib.org/3.11.2/users/explain/quick_start.html
- Tutorials: https://matplotlib.org/3.11.2/tutorials/index.html
- Examples gallery: https://matplotlib.org/3.11.2/gallery/index.html
- What's new in 3.11.0: https://matplotlib.org/3.11.2/release/prev_whats_new/whats_new_3.11.0.html
- API changes in 3.11.0: https://matplotlib.org/3.11.2/api/prev_api_changes/api_changes_3.11.0.html

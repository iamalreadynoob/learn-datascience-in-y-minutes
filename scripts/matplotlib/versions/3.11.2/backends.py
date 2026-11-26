"""Learn matplotlib.backends in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.backends

matplotlib.backends holds the backends that draw the figures. The file
backends (agg, pdf, svg, ps, pgf) write PNG, PDF, SVG, and PostScript files.
The GUI backends (qtagg, tkagg, gtk4agg, wxagg, macosx, webagg, nbagg) show
windows. backend_registry lists and resolves the backend names.

Install:
    pip install matplotlib==3.11.2
"""

import io
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import (
    FigureCanvasAgg,
    RendererAgg,
    get_hinting_flag,
)
from matplotlib.backends.backend_mixed import MixedModeRenderer
from matplotlib.backends.backend_pdf import FigureCanvasPdf, PdfPages
from matplotlib.backends.backend_ps import FigureCanvasPS
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.backends.backend_template import FigureCanvasTemplate
from matplotlib.backends.registry import BackendFilter, backend_registry
from matplotlib.figure import Figure

####################################################
## 1. The backend registry
####################################################

# backend_registry lists the built-in backends. BackendFilter selects the
# interactive (GUI) or the non-interactive (file) backends.
file_backends = backend_registry.list_builtin(BackendFilter.NON_INTERACTIVE)  # type: ignore[no-untyped-call]
file_backends  # => ['agg', 'cairo', 'pdf', 'pgf', 'ps', 'svg', 'template']
gui_backends = backend_registry.list_builtin(BackendFilter.INTERACTIVE)  # type: ignore[no-untyped-call]
gui_backends[:6]  # => ['gtk3agg', 'gtk3cairo', 'gtk4agg', 'gtk4cairo', 'macosx',
#                      'nbagg']
all_backends = backend_registry.list_all()  # type: ignore[no-untyped-call]
"agg" in all_backends  # => True

# list_gui_frameworks() lists the GUI toolkits. backend_for_gui_framework()
# returns the default backend of a toolkit.
frameworks = backend_registry.list_gui_frameworks()  # type: ignore[no-untyped-call]
frameworks  # => ['gtk3', 'gtk4', 'macosx', 'qt', 'qt5', 'qt6', 'tk', 'wx']
qt_backend = backend_registry.backend_for_gui_framework("qt")  # type: ignore[no-untyped-call]
qt_backend  # => 'qtagg'

# is_valid_backend() checks a name. resolve_backend() returns the backend
# name and its GUI framework. resolve_gui_or_backend() also accepts a
# toolkit name.
valid = backend_registry.is_valid_backend("svg")  # type: ignore[no-untyped-call]
invalid = backend_registry.is_valid_backend("x")  # type: ignore[no-untyped-call]
valid, invalid  # => (True, False)
resolved = backend_registry.resolve_backend("tkagg")  # type: ignore[no-untyped-call]
resolved  # => ('tkagg', 'tk')
from_toolkit = backend_registry.resolve_gui_or_backend("tk")  # type: ignore[no-untyped-call]
from_toolkit  # => ('tkagg', 'tk')

# load_backend_module() imports the module of a backend.
agg_module = backend_registry.load_backend_module("agg")  # type: ignore[no-untyped-call]
agg_module.__name__  # => 'matplotlib.backends.backend_agg'

# Use your own backend with "module://package.module" in matplotlib.use().
# matplotlib.use("module://my_package.my_backend")

####################################################
## 2. Agg: draw to pixels
####################################################

# FigureCanvasAgg draws with the Anti-Grain Geometry library. Attach it to a
# Figure to draw without pyplot. The backend modules have no type hints.
fig = Figure(figsize=(2, 1), dpi=100)
canvas = FigureCanvasAgg(fig)
fig.add_subplot().plot([0, 1], [0, 1])
canvas.draw()  # type: ignore[no-untyped-call]

# buffer_rgba() returns the pixels as a memoryview. Make a NumPy array of it.
pixels = np.asarray(canvas.buffer_rgba())  # type: ignore[no-untyped-call]
pixels.shape, pixels.dtype  # => ((100, 200, 4), dtype('uint8'))

# print_png() and the other print_* methods write one file type.
# print_to_buffer() returns the bytes and the size.
png = io.BytesIO()
canvas.print_png(png)  # type: ignore[no-untyped-call]
png.getvalue()[:4]  # => b'\x89PNG'
data, size = canvas.print_to_buffer()  # type: ignore[no-untyped-call]
len(data), size  # => (80000, (200, 100))
argb = canvas.tostring_argb()  # type: ignore[no-untyped-call]
argb[:4]  # => b'\xff\xff\xff\xff'

# copy_from_bbox() and restore_region() save and restore a part of the
# image. Animations use them for blitting.
region = canvas.copy_from_bbox(fig.bbox)  # type: ignore[no-untyped-call]
canvas.restore_region(region)  # type: ignore[no-untyped-call]

# get_renderer() returns the RendererAgg. get_hinting_flag() is the font
# hinting setting of rcParams["text.hinting"].
agg_renderer = canvas.get_renderer()  # type: ignore[no-untyped-call]
isinstance(agg_renderer, RendererAgg)  # => True
hinting = get_hinting_flag()  # type: ignore[no-untyped-call]
hinting  # => <LoadFlags.DEFAULT: 0>

####################################################
## 3. PDF: one page or many pages
####################################################

# PdfPages writes many figures to one PDF file. Use it in a with block.
# metadata sets the document information.
with tempfile.TemporaryDirectory() as tmp:
    pdf_path = Path(tmp) / "report.pdf"
    with PdfPages(pdf_path, metadata={"Title": "Report", "Author": "Me"}) as pdf:
        for number in range(3):
            page = Figure()
            page.add_subplot().set_title(f"Page {number + 1}")
            pdf.savefig(page)
        pdf.attach_note("Made with matplotlib")
        pdf.infodict()["Title"]  # => 'Report'
        pdf.get_pagecount()  # => 3
    pdf_path.read_bytes()[:5]  # => b'%PDF-'

# FigureCanvasPdf saves one figure as PDF. Figure.savefig() selects it for
# ".pdf" files.
pdf_bytes = io.BytesIO()
FigureCanvasPdf(Figure()).print_pdf(pdf_bytes)  # type: ignore[no-untyped-call]
pdf_bytes.getvalue()[:5]  # => b'%PDF-'

####################################################
## 4. SVG, PostScript, and PGF
####################################################

# FigureCanvasSVG writes SVG files. Text is paths by default
# (rcParams["svg.fonttype"] is "path").
svg_bytes = io.BytesIO()
FigureCanvasSVG(Figure()).print_svg(svg_bytes)  # type: ignore[no-untyped-call]
svg_bytes.getvalue()[:5]  # => b'<?xml'

# FigureCanvasPS writes PostScript (.ps) and encapsulated PostScript (.eps).
eps_bytes = io.BytesIO()
FigureCanvasPS(Figure()).print_eps(eps_bytes)
eps_bytes.getvalue()[:10]  # => b'%!PS-Adobe'

# The PGF backend writes PGF code for LaTeX documents. It needs a LaTeX
# installation, as do its PdfPages, ps.usedistiller, gs_distill(), and
# xpdf_distill().
# fig.savefig("figure.pgf", backend="pgf")

####################################################
## 5. Mixed and template backends
####################################################

# MixedModeRenderer draws vector output, but rasterizes the artists that
# have set_rasterized(True). The PDF, SVG, and PS backends use it.
MixedModeRenderer.__name__  # => 'MixedModeRenderer'
fig = Figure()
ax = fig.add_subplot()
ax.plot(np.arange(1000), rasterized=True)[0].get_rasterized()  # => True
fig.savefig(io.BytesIO(), format="pdf", dpi=72)

# backend_template is an empty backend. Copy it to write a new backend.
# FigureCanvasTemplate, FigureManagerTemplate, RendererTemplate, and
# GraphicsContextTemplate are its classes.
template_canvas = FigureCanvasTemplate(Figure())
template_type = template_canvas.get_default_filetype()  # type: ignore[no-untyped-call]
template_type  # => 'foo'

####################################################
## 6. Select the backend
####################################################

# matplotlib.use() selects the backend before pyplot makes a figure.
# plt.switch_backend() changes it later. The MPLBACKEND environment
# variable and rcParams["backend"] also select it.
plt.switch_backend("agg")
matplotlib.get_backend()  # => 'agg'

# savefig(backend=...) uses another backend for one file.
with tempfile.TemporaryDirectory() as tmp:
    Figure().savefig(Path(tmp) / "plain.pdf", backend="pdf")
    (Path(tmp) / "plain.pdf").exists()  # => True

# The GUI backends need their toolkit: qtagg needs PyQt6 or PySide6, tkagg
# needs Tk, gtk4agg needs PyGObject, and wxagg needs wxPython. webagg
# needs tornado. nbagg works in a classic Jupyter notebook.
# matplotlib.use("qtagg")
plt.close("all")

####################################################
## 7. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/index_backend_api.html
# - Backend registry: https://matplotlib.org/3.11.2/api/backend_registry_api.html
# - PDF backend: https://matplotlib.org/3.11.2/api/backend_pdf_api.html
# - Backends guide: https://matplotlib.org/3.11.2/users/explain/figure/backends.html

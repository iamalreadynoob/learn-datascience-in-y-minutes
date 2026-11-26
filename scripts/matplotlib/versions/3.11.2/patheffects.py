"""Learn matplotlib.patheffects in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.patheffects

matplotlib.patheffects changes how an artist draws its path. A path effect
adds an outline (stroke), a shadow, or ticks along a line. Use path effects
to make text readable on any background, or to mark one side of a line.

Install:
    pip install matplotlib==3.11.2
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.backend_bases import GraphicsContextBase, RendererBase
from matplotlib.path import Path
from matplotlib.transforms import Transform
from matplotlib.typing import ColorType

####################################################
## 1. Strokes
####################################################

# withStroke() draws a wide line under the artist, then the artist. Use it
# to make an outline around text.
fig, ax = plt.subplots()
text = ax.text(0.5, 0.5, "Outlined", fontsize=20, color="white")
text.set_path_effects([patheffects.withStroke(linewidth=3, foreground="black")])
type(text.get_path_effects()[0]).__name__  # => 'withStroke'

# Stroke draws only the stroke. Normal draws the artist with no change. Put
# them in a list: matplotlib draws them in order.
(line,) = ax.plot([0, 1], [0, 1], color="tab:orange", linewidth=2)
line.set_path_effects(
    [patheffects.Stroke(linewidth=6, foreground="black"), patheffects.Normal()],
)
[type(effect).__name__ for effect in line.get_path_effects()]  # => ['Stroke', 'Normal']
plt.close(fig)

####################################################
## 2. Shadows
####################################################

# SimplePatchShadow draws a shadow of a patch. offset is in points.
# withSimplePatchShadow() also draws the patch.
fig, ax = plt.subplots()
bars = ax.bar([0, 1], [1, 2])
for bar in bars:
    bar.set_path_effects(
        [
            patheffects.withSimplePatchShadow(
                offset=(2, -2),
                shadow_rgbFace="gray",
                alpha=0.5,
            ),
        ],
    )
type(bars[0].get_path_effects()[0]).__name__  # => 'withSimplePatchShadow'

# SimpleLineShadow draws a shadow of a line.
(line,) = ax.plot([0, 1], [0, 2])
line.set_path_effects(
    [patheffects.SimpleLineShadow(offset=(2, -2), alpha=0.3), patheffects.Normal()],
)
len(line.get_path_effects())  # => 2
plt.close(fig)

####################################################
## 3. Ticked strokes
####################################################

# TickedStroke draws ticks along a line. angle sets the side (positive is
# the left side), spacing and length set the ticks. Use it to mark the
# valid side of a limit. withTickedStroke() also draws the line.
fig, ax = plt.subplots()
(limit,) = ax.plot([0, 1], [1, 0])
limit.set_path_effects(
    [patheffects.withTickedStroke(angle=135, spacing=10, length=0.5)],
)
type(limit.get_path_effects()[0]).__name__  # => 'withTickedStroke'
contour = ax.contour([[0, 1], [1, 2]], levels=[1])
contour.set(path_effects=[patheffects.TickedStroke(angle=-90)])
plt.close(fig)

####################################################
## 4. PathPatchEffect and your own effects
####################################################

# PathPatchEffect draws the path as a patch with other properties, for
# example a hatch.
fig, ax = plt.subplots()
label = ax.text(0.2, 0.5, "Hatched", fontsize=30)
label.set_path_effects(
    [patheffects.PathPatchEffect(offset=(2, -2), hatch="xx", facecolor="gray")],
)
type(label.get_path_effects()[0]).__name__  # => 'PathPatchEffect'


# AbstractPathEffect is the base class. Implement draw_path(). offset is in
# points.
class Thin(patheffects.AbstractPathEffect):
    def draw_path(
        self,
        renderer: RendererBase,
        gc: GraphicsContextBase,
        tpath: Path,
        affine: Transform,
        rgbFace: ColorType | None = None,
    ) -> None:
        gc.set_linewidth(0.5)
        renderer.draw_path(gc, tpath, affine, rgbFace)


# Use the custom effect like the built-in effects.
(line,) = ax.plot([0, 1], [0, 1], linewidth=5)
line.set_path_effects([Thin()])
fig.canvas.draw()

# PathEffectRenderer wraps a renderer and applies the effects. matplotlib
# uses it when an artist has path effects.
patheffects.PathEffectRenderer.__name__  # => 'PathEffectRenderer'

# rcParams["path.effects"] sets path effects for all the artists.
with matplotlib.rc_context(
    {"path.effects": [patheffects.withStroke(linewidth=2, foreground="w")]},
):
    fig2, ax2 = plt.subplots()
    len(ax2.plot([0, 1])[0].get_path_effects())  # => 1
plt.close("all")

####################################################
## 5. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/patheffects_api.html
# - Path effects guide: https://matplotlib.org/3.11.2/users/explain/artists/patheffects_guide.html

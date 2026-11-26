"""Learn matplotlib.animation in Y minutes.

Module: matplotlib 3.11.2
Part:   matplotlib.animation

matplotlib.animation makes animations from a Figure. FuncAnimation calls your
function for each frame, and ArtistAnimation shows a list of prepared frames.
Movie writers save the animation as a GIF, an MP4 file, or HTML.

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
from matplotlib import animation
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

####################################################
## 1. FuncAnimation: call a function for each frame
####################################################

# Make the artists first. The update function changes their data.
fig, ax = plt.subplots(figsize=(3, 2))
x = np.linspace(0, 2 * np.pi, 30)
(line,) = ax.plot(x, np.sin(x))


# The update function gets the frame number. It returns the changed artists.
def update(frame: int) -> list[Line2D]:
    line.set_ydata(np.sin(x + frame / 5))
    return [line]


# frames is the number of frames (or an iterable). interval is the time
# between frames in milliseconds. blit=True draws only the changed artists.
# Keep a reference to the animation, or Python deletes it.
anim = animation.FuncAnimation(fig, update, frames=10, interval=50, blit=True)
type(anim).__name__  # => 'FuncAnimation'


# init_func draws the first (clean) frame. Its function returns the
# artists, as the update function does.
def init() -> list[Line2D]:
    line.set_ydata(np.zeros_like(x))
    return [line]


# scaled_update() gets the frame number and the fargs values.
def scaled_update(frame: int, scale: float) -> list[Line2D]:
    line.set_ydata(scale * np.sin(x + frame))
    return [line]


# fargs gives more arguments to the update function. repeat=False stops at
# the last frame.
anim_args = animation.FuncAnimation(
    fig,
    scaled_update,
    frames=range(3),
    fargs=(0.5,),
    init_func=init,
    repeat=False,
    cache_frame_data=False,
)
isinstance(anim_args, animation.TimedAnimation)  # => True

####################################################
## 2. Save an animation
####################################################

# save() writes the file with a movie writer. "pillow" writes GIF files and
# needs no other program. fps sets the frames per second.
with tempfile.TemporaryDirectory() as tmp:
    gif_path = Path(tmp) / "wave.gif"
    anim.save(gif_path, writer="pillow", fps=10)
    gif_path.read_bytes()[:6]  # => b'GIF89a'

# Give a writer object to set more options. PillowWriter(fps, metadata,
# codec, bitrate).
with tempfile.TemporaryDirectory() as tmp:
    anim.save(Path(tmp) / "wave2.gif", writer=animation.PillowWriter(fps=5))

# to_jshtml() returns an HTML page with a JavaScript player. Use it in a
# Jupyter notebook. to_html5_video() needs ffmpeg.
html = anim.to_jshtml(fps=10, default_mode="loop")
html.startswith("\n<link rel")  # => True

# The writers registry gives the writer classes by name. "ffmpeg" and
# "imagemagick" work only if the programs are installed.
type(animation.writers).__name__  # => 'MovieWriterRegistry'
animation.writers.is_available("pillow")  # => True
animation.writers["pillow"]  # => <class 'matplotlib.animation.PillowWriter'>
"html" in animation.writers.list()  # => True

# Writers for external programs: FFMpegWriter and ImageMagickWriter pipe the
# frames to the program. FFMpegFileWriter and ImageMagickFileWriter write
# temporary files first. HTMLWriter writes an HTML file.
# anim.save("wave.mp4", writer=animation.FFMpegWriter(fps=30, bitrate=1800))
# anim.save("wave.gif", writer=animation.ImageMagickWriter(fps=10))
animation.FFMpegWriter.supported_formats  # => ['rgba']
animation.HTMLWriter.supported_formats  # => ['png', 'jpeg', 'tiff', 'svg']

####################################################
## 3. ArtistAnimation: a list of prepared frames
####################################################

# Each frame is a list of artists. ArtistAnimation shows one list at a time.
art_fig, art_ax = plt.subplots(figsize=(3, 2))
frames: list[list[Line2D]] = []
for shift in range(5):
    frames.append(art_ax.plot(x, np.cos(x + shift), color="tab:orange"))
artist_anim = animation.ArtistAnimation(art_fig, frames, interval=100, blit=True)
with tempfile.TemporaryDirectory() as tmp:
    artist_anim.save(Path(tmp) / "frames.html", writer="html")
    sorted(path.suffix for path in Path(tmp).rglob("*"))[:2]  # => ['', '.html']

####################################################
## 4. Control and custom writers
####################################################

# pause() and resume() stop and restart the timer of an interactive figure.
# new_frame_seq() restarts the frames.
anim.pause()
anim.resume()
type(anim.new_frame_seq()).__name__  # => 'range_iterator'

# The class tree: Animation > TimedAnimation > FuncAnimation, ArtistAnimation.
# AbstractMovieWriter > MovieWriter > FileMovieWriter. FFMpegBase and
# ImageMagickBase add the command line options of the programs.
issubclass(animation.FuncAnimation, animation.Animation)  # => True
issubclass(animation.FFMpegWriter, animation.FFMpegBase)  # => True
issubclass(animation.ImageMagickFileWriter, animation.ImageMagickBase)  # => True
issubclass(animation.FileMovieWriter, animation.MovieWriter)  # => True


# A custom writer subclasses AbstractMovieWriter. It implements setup(),
# grab_frame(), finish(), and isAvailable(). register() adds it to the
# registry.
@animation.writers.register("count")
class CountWriter(animation.AbstractMovieWriter):
    frames_seen = 0

    @classmethod
    def isAvailable(cls) -> bool:
        return True

    def setup(self, fig: Figure, outfile: str | Path, dpi: float | None = None) -> None:
        super().setup(fig, outfile, dpi=dpi)

    def grab_frame(self, **_savefig_kwargs: object) -> None:
        self.fig.savefig(io.BytesIO(), format="png", dpi=self.dpi)
        CountWriter.frames_seen += 1

    def finish(self) -> None:
        pass


# Use the registered name in save(). The writer gets each frame.
animation.MovieWriterRegistry  # => <class 'matplotlib.animation.MovieWriterRegistry'>
anim.save("unused.count", writer="count")
CountWriter.frames_seen  # => 10
plt.close("all")

####################################################
## 5. References
####################################################

# - API reference: https://matplotlib.org/3.11.2/api/animation_api.html
# - Animations tutorial: https://matplotlib.org/3.11.2/users/explain/animations/animations.html
# - Examples: https://matplotlib.org/3.11.2/gallery/animation/index.html

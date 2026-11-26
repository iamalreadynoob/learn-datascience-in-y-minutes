# Web UI

A small web site for the cheat sheets in `scripts/`, in the style of
[Learn X in Y Minutes](https://learnxinyminutes.com/).

## Run

From the repository root:

```bash
python3 ui/server.py              # http://127.0.0.1:8000/
python3 ui/server.py --port 9000  # another port
```

You can also use `uv run ui/server.py`. The server needs only the Python
standard library. The page loads highlight.js and marked from a CDN.

## Pages

- `#/`: the list of modules, with the overview and the latest version.
- `#/<module>`: opens the README of the module, at the latest version.
- `#/<module>/<version>/<file>`: one file of a version folder. The sidebar
  has the version selector, the README, UPDATES.md, chunks.json, and the
  cheat sheets (`hello.py` first, then the order of the README Parts table).

A cheat sheet shows the full `.py` file with syntax highlighting, and a link
to download it. The chunks.json page shows each chunk as Markdown.

## Files

- `server.py`: serves `index.html`, the JSON index of `scripts/` at
  `/api/index`, and the files of `scripts/` at `/files/<path>`.
- `index.html`: the page. All the HTML, CSS, and JavaScript is in this file.

The server reads `scripts/` on each request. Refresh the browser to see new
files.

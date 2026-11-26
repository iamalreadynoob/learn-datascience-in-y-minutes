"""Serve the cheat sheets in scripts/ as a small web site.

Run it from the repository root:

    python3 ui/server.py            # http://127.0.0.1:8000
    python3 ui/server.py --port 9000

It needs only the standard library. It reads scripts/ on each request, so new
files show after a browser refresh.
"""

import argparse
import contextlib
import json
import re
import sys
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

UI_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = UI_DIR.parent / "scripts"


def version_key(version: str) -> tuple[int | str, ...]:
    """Sort key for "x.y.z" folder names. Numbers sort as numbers."""
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"[.\-]", version))


def overview(readme: str) -> str:
    """First paragraph of the "## Overview" section of a module README."""
    match = re.search(r"^## Overview\s*\n+(.+?)(?:\n\s*\n|\Z)", readme, re.M | re.S)
    return " ".join(match.group(1).split()) if match else ""


def parts_order(readme: str) -> list[str]:
    """The .py file names in the order of the README "## Parts" section."""
    match = re.search(r"^## Parts\s*$(.*?)(?=^## )", readme, re.M | re.S)
    return re.findall(r"`([\w.]+\.py)`", match.group(1)) if match else []


def part_name(path: Path) -> str:
    """The "Part:" line of the docstring of a cheat sheet."""
    with path.open(encoding="utf-8") as file:
        for _, line in zip(range(15), file, strict=False):
            if line.startswith("Part:"):
                return line.removeprefix("Part:").strip()
    return path.stem


def version_files(folder: Path, order: list[str]) -> list[dict[str, str]]:
    """The files of a version folder, in reading order."""
    scripts = sorted(p.name for p in folder.glob("*.py") if p.name != "hello.py")
    rank = {name: i for i, name in enumerate(order)}
    scripts.sort(key=lambda name: (rank.get(name, len(rank)), name))
    names = ["UPDATES.md", "hello.py", *scripts, "chunks.json"]
    files = []
    for name in names:
        path = folder / name
        if not path.is_file():
            continue
        title = part_name(path) if path.suffix == ".py" else name
        files.append({"name": name, "title": title})
    return files


def build_index() -> list[dict[str, object]]:
    """All modules, with their versions and files."""
    modules: list[dict[str, object]] = []
    for module_dir in sorted(SCRIPTS_DIR.iterdir()):
        readme_path = module_dir / "README.md"
        if not readme_path.is_file():
            continue
        readme = readme_path.read_text(encoding="utf-8")
        order = parts_order(readme)
        version_dirs = [p for p in (module_dir / "versions").glob("*") if p.is_dir()]
        version_dirs.sort(key=lambda p: version_key(p.name), reverse=True)
        modules.append(
            {
                "name": module_dir.name,
                "overview": overview(readme),
                "versions": [
                    {"version": v.name, "files": version_files(v, order)}
                    for v in version_dirs
                ],
            },
        )
    return modules


class Handler(SimpleHTTPRequestHandler):
    """Serves ui/, the JSON index at /api/index, and scripts/ at /files/."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, directory=str(UI_DIR), **kwargs)  # type: ignore[arg-type]

    def do_GET(self) -> None:
        """Answer one GET request."""
        path = unquote(urlparse(self.path).path)
        if path == "/api/index":
            self.send_bytes(json.dumps(build_index()).encode(), "application/json")
        elif path.startswith("/files/"):
            self.send_script_file(path.removeprefix("/files/"))
        else:
            super().do_GET()

    def send_script_file(self, relative: str) -> None:
        """Send one file from scripts/. Refuse paths outside of it."""
        target = (SCRIPTS_DIR / relative).resolve()
        if not target.is_relative_to(SCRIPTS_DIR) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        types = {".json": "application/json", ".md": "text/markdown"}
        content_type = types.get(target.suffix, "text/plain")
        self.send_bytes(target.read_bytes(), f"{content_type}; charset=utf-8")

    def send_bytes(self, body: bytes, content_type: str) -> None:
        """Send a 200 response with no caching."""
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    """Start the server."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    sys.stderr.write(f"Open http://{args.host}:{args.port}/  (Ctrl+C to stop)\n")
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()


if __name__ == "__main__":
    main()

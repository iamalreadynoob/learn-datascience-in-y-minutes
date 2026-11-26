"""Run the code block of each chunk in a chunks.json file, each one alone.

Each chunk must run by itself. Thus the script runs each code block in a new
Python process, so that no import, variable, or global state of one chunk
reaches another chunk. For each `# =>` line, it compares the comment with the
real `repr` of the value, as `show_results.py` does. It prints each chunk that
fails or has a different value, and returns exit code 1 if it finds one.

The processes run in parallel (`--jobs`, default 4). Give chunk indexes after
the file to run only those chunks.

Usage:
    uv run --isolated --no-project --with numpy==2.3.4 \
        python tools/run_chunks.py scripts/numpy/versions/2.3.4/chunks.json
    uv run --isolated --no-project --with numpy==2.3.4 \
        python tools/run_chunks.py --jobs 8 .../chunks.json 12 40
"""

import argparse
import ast
import contextlib
import io
import json
import re
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from show_results import ShowExpressions, normalize, result_comments

CODE_BLOCK = re.compile(r"```python\n(.*?)\n```", flags=re.DOTALL)
TITLE = re.compile(r"^## (.+)$\n(?:.*\n)*?^### (.+)$", flags=re.MULTILINE)
TIMEOUT_SECONDS = 600


def chunk_label(index: int, text: str) -> str:
    """Return `[index] part / name` for the messages."""
    title = TITLE.search(text)
    return f"[{index}] {title.group(1)} / {title.group(2)}" if title else f"[{index}]"


def run_code(code: str, label: str) -> list[str]:
    """Run one code block in this process and return its problems."""
    comments = result_comments(code)
    problems: list[str] = []

    def show(line: int, value: object) -> None:
        actual = repr(value)
        if not any(normalize(text) == normalize(actual) for text in comments[line]):
            problems.append(
                f"CHECK {label} line {line}\n"
                f"    comment: {comments[line][0]}\n"
                f"    actual:  {actual}",
            )

    try:
        tree = ShowExpressions(set(comments)).visit(ast.parse(code, label))
        compiled = compile(ast.fix_missing_locations(tree), label, "exec")
        namespace: dict[str, Any] = {"__name__": "__main__", "_show": show}
        # The input is a chunk of a cheat sheet from this repository.
        exec(compiled, namespace)  # noqa: S102  # nosemgrep
    except Exception:
        problems.append(f"FAILED {label}\n{traceback.format_exc(limit=1)}")
    return problems


def run_child(path: Path, index: int) -> int:
    """Run one chunk and print its problems as JSON on the last line."""
    text = json.loads(path.read_text(encoding="utf-8"))[index]["text"]
    label = chunk_label(index, text)
    block = CODE_BLOCK.search(text)
    sys.path.insert(0, str(path.parent))
    # The output of print() in the chunk is not part of the result.
    with contextlib.redirect_stdout(io.StringIO()):
        problems = run_code(block.group(1), label) if block else [f"NO CODE {label}"]
    print(json.dumps(problems))
    return 0


def run_in_process(path: Path, index: int, label: str) -> list[str]:
    """Run one chunk in a new Python process and return its problems."""
    command = [sys.executable, __file__, "--child", str(path), str(index)]
    try:
        # The command is this script, with a chunk of this repository.
        result = subprocess.run(  # noqa: S603  # nosemgrep
            command,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return [f"FAILED {label}\nThe chunk ran for more than {TIMEOUT_SECONDS} s."]
    lines = result.stdout.strip().splitlines()
    try:
        problems: list[str] = json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError):
        error = result.stderr.strip().splitlines()[-5:]
        return [f"FAILED {label}\nThe process stopped:\n" + "\n".join(error)]
    return problems


def main() -> int:
    """Run the chunks of the chunks.json file in the arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("chunks", type=Path, help="the chunks.json file")
    parser.add_argument("indexes", type=int, nargs="*", help="run only these chunks")
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    path = args.chunks.resolve()
    if args.child:
        return run_child(path, args.indexes[0])

    chunks = json.loads(path.read_text(encoding="utf-8"))
    indexes = args.indexes or list(range(len(chunks)))
    labels = [chunk_label(index, chunks[index]["text"]) for index in indexes]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(
            pool.map(lambda i, label: run_in_process(path, i, label), indexes, labels),
        )
    failed = 0
    for problems in results:
        for problem in problems:
            print(problem)
        failed += bool(problems)
    print(f"\n{len(indexes)} chunks, {failed} to check.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

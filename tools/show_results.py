"""Run a cheat sheet and show the real value of each `# =>` line.

The script runs the cheat sheet once. For each bare expression with a
`# =>` comment, it prints the line number, the comment, and the real
`repr` of the value. `OK` means that the two are the same. `CHECK` means
that you must compare them and correct the comment.

Usage:
    uv run --isolated --no-project --with numpy==2.3.4 \
        python tools/show_results.py scripts/numpy/versions/2.3.4/linalg.py
"""

import ast
import io
import sys
import tokenize
from pathlib import Path
from typing import Any

MARKER = "# =>"


def normalize(text: str) -> str:
    """Collapse all whitespace, so that line breaks do not count."""
    return " ".join(text.split())


def result_comments(source: str) -> dict[int, list[str]]:
    """Map each line with a `# =>` comment to the possible expected texts.

    A result can continue on the comment-only lines directly below it. Thus
    each entry has the first line alone, then with one more line, and so on.
    """
    results: dict[int, str] = {}
    comment_only: dict[int, str] = {}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        line = token.start[0]
        if token.string.startswith(MARKER):
            results[line] = token.string[len(MARKER) :].strip()
        elif token.line.lstrip().startswith("#"):
            comment_only[line] = token.string[1:].strip()

    candidates: dict[int, list[str]] = {}
    for line, first in results.items():
        texts = [first]
        next_line = line + 1
        while next_line in comment_only:
            texts.append(f"{texts[-1]} {comment_only[next_line]}")
            next_line += 1
        candidates[line] = texts
    return candidates


class ShowExpressions(ast.NodeTransformer):
    """Change `expr  # => x` into `_show(line, expr)`."""

    def __init__(self, comment_lines: set[int]) -> None:
        self.comment_lines = comment_lines

    def visit_Expr(self, node: ast.Expr) -> ast.Expr:
        """Wrap the expression if one of its lines has a `# =>` comment."""
        last_line = node.end_lineno or node.lineno
        for line in range(node.lineno, last_line + 1):
            if line in self.comment_lines:
                call = ast.Call(
                    func=ast.Name(id="_show", ctx=ast.Load()),
                    args=[ast.Constant(value=line), node.value],
                    keywords=[],
                )
                return ast.copy_location(ast.Expr(value=call), node)
        return node


def main() -> int:
    """Run the cheat sheet in the first argument and report the results."""
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    path = Path(sys.argv[1]).resolve()
    source = path.read_text(encoding="utf-8")
    comments = result_comments(source)
    tree = ShowExpressions(set(comments)).visit(ast.parse(source, str(path)))
    code = compile(ast.fix_missing_locations(tree), str(path), "exec")

    mismatches = 0

    def show(line: int, value: object) -> None:
        nonlocal mismatches
        actual = repr(value)
        texts = comments[line]
        matched = next((t for t in texts if normalize(t) == normalize(actual)), None)
        if matched is None:
            mismatches += 1
        status = "OK   " if matched is not None else "CHECK"
        print(f"{status} {path.name}:{line}")
        print(f"    comment: {matched or texts[0]}")
        print(f"    actual:  {actual}")

    namespace: dict[str, Any] = {
        "__name__": "__main__",
        "__file__": str(path),
        "_show": show,
    }
    sys.path.insert(0, str(path.parent))
    # The input is a cheat sheet from this repository, which the user runs anyway.
    exec(code, namespace)  # noqa: S102  # nosemgrep
    print(f"\n{len(comments)} results, {mismatches} to check.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

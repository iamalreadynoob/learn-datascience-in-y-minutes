"""Check that a module folder follows the design of the repository.

The script checks these files in `scripts/<module>/`:

- `README.md`: the title and the sections, in order. Each version folder must
  have a row in the Versions table.
- `versions/<x.y.z>/UPDATES.md`: the title, the header items, the sections,
  and the subsections, in order. Each cheat sheet must be in the file table.
- `versions/<x.y.z>/*.py`: the docstring template, the version pin, and the
  numbered section banners. The last section must be "References".
- `versions/<x.y.z>/chunks.json`: the RAG chunks. The newest version folder
  must have one. Each chunk must use the chunk template, the module summary
  of the README, the part summary of its cheat sheet, and code lines from
  that cheat sheet.

It prints each problem and returns exit code 1 if it finds a problem.

Usage:
    python3 tools/check_structure.py scripts/numpy
"""

import ast
import json
import re
import sys
from pathlib import Path

README_SECTIONS = ["Overview", "Architecture", "Parts", "Versions", "References"]
UPDATES_SECTIONS = [
    "Summary",
    "Changes in the module",
    "Changes in the cheat sheets",
    "References",
]
UPDATES_SUBSECTIONS = ["Added", "Changed", "Deprecated", "Removed"]
UPDATES_ITEMS = [
    "Previous folder",
    "Releases covered",
    "Release date",
    "Python",
    "Architecture changed",
]
BANNER = "#" * 52
SECTION_TITLE = re.compile(r"^## (\d+)\. (.+)$")
CHUNK_KIND = "python_library"
CHUNK_KEYS = {"text", "kind", "specs"}
CHUNK_TEXT = re.compile(
    r"# (?P<module>[^\n]+)\n\n(?P<module_summary>[^\n]+)\n\n"
    r"## (?P<part>[^\n]+)\n\n(?P<part_summary>[^\n]+)\n\n"
    r"### (?P<name>[^\n]+)\n\n(?P<explanation>.+?)\n\n"
    r"```python\n(?P<code>.+?)\n```\n\n"
    r"Keywords: (?P<keywords>[^\n]+)\n\n"
    r"Example queries:\n(?P<queries>(?:- [^\n]+\n)*- [^\n]+)",
    flags=re.DOTALL,
)
HELLO_PART = "hello (basic usage)"


def headings(markdown: str, level: int) -> list[str]:
    """Return the headings of one level, outside code blocks, in order."""
    prefix = "#" * level + " "
    found: list[str] = []
    in_code = False
    for line in markdown.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        elif not in_code and line.startswith(prefix):
            found.append(line[len(prefix) :].strip())
    return found


def section_body(markdown: str, title: str) -> str:
    """Return the text of one `##` section, up to the next `##` heading."""
    match = re.search(
        rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)",
        markdown,
        flags=re.MULTILINE | re.DOTALL,
    )
    return match.group(1) if match else ""


def normalize(text: str) -> str:
    """Collapse all whitespace, so that line breaks do not count."""
    return " ".join(text.split())


def version_key(path: Path) -> tuple[int, ...]:
    """Sort version folders by version order, not by text order."""
    return tuple(int(number) for number in re.findall(r"\d+", path.name))


def overview_summary(module_dir: Path) -> str:
    """Return the first paragraph of the README Overview, on one line."""
    path = module_dir / "README.md"
    if not path.is_file():
        return ""
    overview = section_body(path.read_text(encoding="utf-8"), "Overview")
    return normalize(overview.strip().split("\n\n", 1)[0])


def part_summaries(version_dir: Path) -> dict[str, tuple[Path, str]]:
    """Map the `Part:` line of each cheat sheet to its file and explanation.

    The explanation is the docstring text between the `Part:` line and
    `Install:`, on one line.
    """
    parts: dict[str, tuple[Path, str]] = {}
    for script in sorted(version_dir.glob("*.py")):
        text = script.read_text(encoding="utf-8")
        docstring = ast.get_docstring(ast.parse(text)) or ""
        match = re.search(r"^Part: +([^\n]+)\n(.*?)^Install:", docstring, re.M | re.S)
        if match:
            parts[match.group(1).strip()] = (script, normalize(match.group(2)))
    return parts


def code_line(line: str) -> str:
    """Return a code line without its inline comment, such as `# => value`."""
    return line.split("  # ", 1)[0].rstrip()


def check_chunk_code(where: str, code: str, script: Path) -> list[str]:
    """Check that the code is Python and that its lines come from the script.

    Import lines can differ from the script, because a chunk imports only
    the names that it uses. Comment-only lines are not compared.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return [f"{where}: the code block is not valid Python ({error.msg})"]
    import_lines = {
        number
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for number in range(node.lineno, (node.end_lineno or node.lineno) + 1)
    }
    script_lines = {
        code_line(line) for line in script.read_text(encoding="utf-8").splitlines()
    }
    for number, line in enumerate(code.splitlines(), start=1):
        if number in import_lines or not line.strip() or line.lstrip()[0] == "#":
            continue
        if code_line(line) not in script_lines:
            return [f"{where}: code line {number} is not in {script.name}: {line!r}"]
    return []


def check_chunk(
    where: str,
    chunk: object,
    expected: dict[str, str],
    parts: dict[str, tuple[Path, str]],
) -> tuple[list[str], tuple[str, str, str] | None]:
    """Check one chunk object.

    Return the problems, and the module summary, the part, and the name of
    the chunk if its text uses the template.
    """
    if not isinstance(chunk, dict) or set(chunk) != CHUNK_KEYS:
        return [f"{where}: the chunk must be an object with {sorted(CHUNK_KEYS)}"], None
    errors: list[str] = []
    if chunk["kind"] != CHUNK_KIND:
        errors.append(f'{where}: kind must be "{CHUNK_KIND}"')
    specs = {"version": expected["version"], "name": expected["module"]}
    if chunk["specs"] != specs:
        errors.append(f"{where}: specs must be {json.dumps(specs)}")
    text = chunk["text"]
    match = CHUNK_TEXT.fullmatch(text) if isinstance(text, str) else None
    if match is None:
        errors.append(f"{where}: text does not use the chunk template")
        return errors, None
    if match["module"] != expected["module"]:
        errors.append(f"{where}: the `#` title must be `# {expected['module']}`")
    if expected["overview"] and match["module_summary"] != expected["overview"]:
        errors.append(f"{where}: the module summary is not the README Overview")
    if "```" in match["explanation"] or re.search(r"^#", match["explanation"], re.M):
        errors.append(f"{where}: the explanation has a heading or a code block")
    keywords = match["keywords"].split(", ")
    if not 3 <= len(keywords) <= 10:
        errors.append(f"{where}: give 3-10 keywords, got {len(keywords)}")
    queries = match["queries"].splitlines()
    if not 3 <= len(queries) <= 5:
        errors.append(f"{where}: give 3-5 example queries, got {len(queries)}")
    part = match["part"]
    if part == HELLO_PART:
        errors.append(f"{where}: do not make chunks for hello.py")
    elif part not in parts:
        errors.append(f"{where}: no cheat sheet has `Part:   {part}`")
    else:
        script, part_summary = parts[part]
        if match["part_summary"] != part_summary:
            errors.append(
                f"{where}: the part summary is not the docstring of {script.name}",
            )
        errors.extend(check_chunk_code(where, match["code"], script))
    return errors, (match["module_summary"], part, match["name"])


def check_chunks(version_dir: Path, module: str, overview: str) -> list[str]:
    """Check the chunks.json file of one version folder.

    `overview` is the README Overview paragraph, or "" if the folder is not
    the newest one (an older folder can have an older Overview).
    """
    path = version_dir / "chunks.json"
    if not path.is_file():
        return [f"{path}: missing"] if overview else []
    raw = path.read_text(encoding="utf-8")
    try:
        chunks = json.loads(raw)
    except json.JSONDecodeError as error:
        return [f"{path}: not valid JSON ({error})"]
    if not isinstance(chunks, list) or not chunks:
        return [f"{path}: must be a non-empty list of chunk objects"]
    errors: list[str] = []
    if raw != json.dumps(chunks, indent=2, ensure_ascii=False) + "\n":
        errors.append(
            f"{path}: use json.dumps(chunks, indent=2, ensure_ascii=False) + newline",
        )
    parts = part_summaries(version_dir)
    expected = {"module": module, "version": version_dir.name, "overview": overview}
    summaries: set[str] = set()
    names: set[tuple[str, str]] = set()
    for index, chunk in enumerate(chunks):
        where = f"{path}[{index}]"
        chunk_errors, found = check_chunk(where, chunk, expected, parts)
        errors.extend(chunk_errors)
        if found is None:
            continue
        summary, part, name = found
        summaries.add(summary)
        if (part, name) in names:
            errors.append(f"{where}: `### {name}` is twice in `## {part}`")
        names.add((part, name))
    if len(summaries) > 1:
        errors.append(f"{path}: the module summary must be the same in each chunk")
    covered = {part for part, _ in names}
    errors.extend(
        f"{path}: no chunk for {script.name} (`## {part}`)"
        for part, (script, _) in parts.items()
        if part != HELLO_PART and part not in covered
    )
    return errors


def check_readme(module_dir: Path, versions: list[str]) -> list[str]:
    """Check the module README."""
    path = module_dir / "README.md"
    if not path.is_file():
        return [f"{path}: missing"]
    text = path.read_text(encoding="utf-8")
    errors: list[str] = []
    if headings(text, 1) != [module_dir.name]:
        errors.append(f"{path}: the only `#` title must be `# {module_dir.name}`")
    if headings(text, 2) != README_SECTIONS:
        errors.append(
            f"{path}: sections must be {README_SECTIONS}, got {headings(text, 2)}",
        )
    versions_table = section_body(text, "Versions")
    errors.extend(
        f"{path}: no Versions row links to versions/{version}/"
        for version in versions
        if f"(versions/{version}/)" not in versions_table
    )
    return errors


def check_updates(version_dir: Path, module: str) -> list[str]:
    """Check the UPDATES.md file of one version folder."""
    path = version_dir / "UPDATES.md"
    if not path.is_file():
        return [f"{path}: missing"]
    text = path.read_text(encoding="utf-8")
    errors: list[str] = []
    title = f"Updates in {module} {version_dir.name}"
    if headings(text, 1) != [title]:
        errors.append(f"{path}: the only `#` title must be `# {title}`")
    header = text.split("\n## ", 1)[0]
    items = re.findall(r"^- \*\*(.+?):\*\*", header, flags=re.MULTILINE)
    if items != UPDATES_ITEMS:
        errors.append(f"{path}: header items must be {UPDATES_ITEMS}, got {items}")
    if headings(text, 2) != UPDATES_SECTIONS:
        errors.append(
            f"{path}: sections must be {UPDATES_SECTIONS}, got {headings(text, 2)}",
        )
    module_changes = section_body(text, "Changes in the module")
    if headings(module_changes, 3) != UPDATES_SUBSECTIONS:
        errors.append(
            f"{path}: 'Changes in the module' must have the subsections "
            f"{UPDATES_SUBSECTIONS}",
        )
    file_table = section_body(text, "Changes in the cheat sheets")
    errors.extend(
        f"{path}: {script.name} is not in 'Changes in the cheat sheets'"
        for script in sorted(version_dir.glob("*.py"))
        if f"`{script.name}`" not in file_table
    )
    return errors


def check_banners(path: Path, lines: list[str]) -> list[str]:
    """Check that the section banners are numbered 1, 2, ... and end correctly.

    The last section is "References". In `hello.py`, "Next steps" comes before it.
    """
    titles: list[str] = []
    errors: list[str] = []
    for index, line in enumerate(lines):
        match = SECTION_TITLE.match(line)
        if match is None:
            continue
        number, title = int(match.group(1)), match.group(2)
        framed = 0 < index < len(lines) - 1 and (
            lines[index - 1] == BANNER == lines[index + 1]
        )
        if not framed:
            errors.append(f"{path}:{index + 1}: the banner must have 52 `#` lines")
        if number != len(titles) + 1:
            errors.append(f"{path}:{index + 1}: section {number} is out of order")
        titles.append(title)
    if not titles or titles[-1] != "References":
        errors.append(f"{path}: the last section must be `## N. References`")
    if path.name == "hello.py" and titles[-2:-1] != ["Next steps"]:
        errors.append(f"{path}: the section before References must be `Next steps`")
    return errors


def check_script(path: Path, module: str, version: str) -> list[str]:
    """Check the docstring and the section banners of one cheat sheet."""
    text = path.read_text(encoding="utf-8")
    docstring = ast.get_docstring(ast.parse(text)) or ""
    errors: list[str] = []
    first_line = docstring.split("\n", 1)[0]
    if not re.fullmatch(r"Learn .+ in Y minutes\.", first_line):
        errors.append(f"{path}: docstring line 1 must be `Learn <part> in Y minutes.`")
    required = {
        "Module line": f"Module: {module} {version}",
        "Part line": "Part:   ",
        "Install section": "Install:\n",
        "version pin": f"pip install {module}=={version}",
    }
    errors.extend(
        f"{path}: the docstring has no {name} (`{snippet.strip()}`)"
        for name, snippet in required.items()
        if snippet not in docstring
    )
    errors.extend(check_banners(path, text.splitlines()))
    return errors


def main() -> int:
    """Check the module folder in the first argument."""
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    module_dir = Path(sys.argv[1])
    module = module_dir.name
    version_dirs = sorted(
        (p for p in (module_dir / "versions").glob("*") if p.is_dir()),
        key=version_key,
    )
    errors = check_readme(module_dir, [p.name for p in version_dirs])
    if not version_dirs:
        errors.append(f"{module_dir}/versions/: no version folder")
    for version_dir in version_dirs:
        if not (version_dir / "hello.py").is_file():
            errors.append(f"{version_dir}/hello.py: missing")
        errors.extend(check_updates(version_dir, module))
        for script in sorted(version_dir.glob("*.py")):
            errors.extend(check_script(script, module, version_dir.name))
        newest = version_dir == version_dirs[-1]
        overview = overview_summary(module_dir) if newest else ""
        errors.extend(check_chunks(version_dir, module, overview))
    for error in errors:
        print(error)
    print(f"\n{len(errors)} problems in {module_dir}.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

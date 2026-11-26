# CLAUDE.md

This repository holds cheat sheets for Python data science modules, in the format of
https://learnxinyminutes.com/. Each cheat sheet is a runnable `.py` file. There is no
application code. The content is the product.

Do not add modules or versions unless the user asks. The user selects the modules.

## The design guideline is in the agent

The full rules are in `.claude/agents/cheatsheet-maintainer.md`. They cover the
procedure, the naming, the README and UPDATES.md templates, the docstring template,
the learnxinyminutes format, the coverage, the chunks.json template, STE, and the
quality gate. That file is the only copy of the rules.
Read it before you create or change a file in `scripts/`. Change a rule there, not
here.

To add a module, or to update a module to a new release, use the
`cheatsheet-maintainer` agent. Run one agent for each module. You can run agents
for different modules in parallel.

## Summary

```
scripts/<pypi-name>/
├── README.md                     # Overview, Architecture, Parts, Versions, References
└── versions/<x.y.z>/             # Full PyPI version
    ├── UPDATES.md                # What changed since the previous folder
    ├── chunks.json               # RAG chunks of the cheat sheets, for Open WebUI
    ├── hello.py                  # Minimum basic usage. Always the first file.
    └── <part>.py                 # One cheat sheet for each part
```

- Each file type has one fixed design. Do not add, remove, rename, or reorder
  sections. If a section has no content, write `None.`
- Module README sections: Overview, Architecture, Parts, Versions, References.
- UPDATES.md sections: Summary, Changes in the module (Added, Changed, Deprecated,
  Removed), Changes in the cheat sheets, References.
- Each file starts with a docstring with these items: `Learn <part> in Y minutes.`,
  the module and version, the part, a 2–4 sentence STE explanation, and
  `pip install <pypi-name>==<x.y.z>`.
- The last section of each cheat sheet is `References`. In `hello.py`, `Next steps`
  comes before it.
- Each version folder has one `chunks.json`: a list of objects with exactly
  `text`, `kind`, and `specs`. `kind` is always `"python_library"`. `specs` is
  `{"version": "<x.y.z>", "name": "<pypi-name>"}`. `text` is Markdown:
  `# <pypi-name>` and the README Overview paragraph (the same in each chunk),
  `## <Part>` and the docstring explanation (the same in each chunk of the part),
  `### <method or action>` with the comment of one comment block and a `python`
  code block, then `Keywords:` and `Example queries:`. The text and code come from
  the cheat sheets. The code block has the imports and setup lines it needs, so it
  runs alone. There are no chunks for `hello.py`.
- Each file runs from top to bottom. The `# =>` values are the real `repr` output of
  that version.
- Do not change an old version folder, unless you correct an error in it.
- Do not add data science packages to `pyproject.toml`. Each version folder runs in
  its own environment: `uv run --isolated --no-project --with <pkg>==<x.y.z> ...`.

## Tools

- `tools/api_snapshot.py <import-name>`: prints the public API of the installed
  module. Compare two versions with `diff` to find API and architecture changes.
- `tools/show_results.py <file>`: runs a cheat sheet and compares each `# =>` comment
  with the real value.
- `tools/check_structure.py scripts/<pypi-name>`: checks the README, each UPDATES.md,
  each cheat sheet, and each chunks.json of a module against the templates. The
  newest version folder must have a chunks.json. It needs only the standard
  library: `python3 tools/check_structure.py scripts/numpy`.
- `tools/run_chunks.py <chunks.json>`: runs the code block of each chunk alone and
  compares each `# =>` comment with the real value. Run it with uv and the pinned
  package, the same as `show_results.py`.

## Checks

pre-commit cannot run the Python hooks on this machine, because `python3.12` is not
on PATH (uv manages Python 3.12). Run the same tools with uv, at the versions that
pre-commit uses. The exact commands are in the agent file, in "Part 3: The quality
gate".

- ruff `0.14.10`: `uvx ruff@0.14.10 check <path>` and `format --check`.
- mypy `2.4.0`, strict: run one version folder at a time, because each folder has a
  `hello.py`.
- semgrep `1.182.1` with `p/python`, `p/security-audit`, and `p/secrets`.

`pyproject.toml` lets `scripts/**` use `print`, bare `expr  # => value` lines,
imports inside the file, seeded `random`, and functions with no docstring.
`tools/**` can use `print`. All the other rules apply.

## Project notes

- The package manager is uv (`uv sync`). The project has no runtime dependencies.
- Python is `>=3.12`.
- `mypy_path = "tools"` in `pyproject.toml` lets `run_chunks.py` import
  `show_results.py`.
- The project name in `pyproject.toml` is still `coldplay_sparks`. The mypy `files`
  list and the pre-commit mypy hook also name `coldplay_sparks/`, which does not
  exist.
- Do not commit or push unless the user asks.

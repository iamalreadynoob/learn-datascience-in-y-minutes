# Learn Data Science in Y Minutes

Cheat sheets for Python data science modules, in the style of
[Learn X in Y Minutes](https://learnxinyminutes.com/).

Each cheat sheet is one Python file. You read it from top to bottom, and you
can also run it. The comments explain each line. Results show as `# =>`
comments, and each result is the real output of the pinned version.

```python
import pandas as pd

df = pd.DataFrame({"city": ["Oslo", "Lima"], "temp": [3.5, 19.0]})
df.shape  # => (2, 2)
df.loc[0, "city"]  # => 'Oslo'
```

## Modules

| Module | Latest version | Cheat sheets |
| ------ | -------------- | ------------ |
| [imbalanced-learn](scripts/imbalanced-learn/) | 0.14.2 | 14: `hello.py` and one for each section of the API reference |
| [matplotlib](scripts/matplotlib/) | 3.11.2 | 72: `hello.py` and one or more for each module of the API reference and the toolkits |
| [pandas](scripts/pandas/) | 3.1.1 | 35: `hello.py` and one or more for each section of the API reference |
| [pandera](scripts/pandera/) | 0.36.0 | 22: `hello.py`, one for each section of the API reference, and five for the Core section |
| [scikit-learn](scripts/scikit-learn/) | 1.9.1 | 49: `hello.py` and one for each section of the API reference |
| [ydata-profiling](scripts/ydata-profiling/) | 4.18.4 | 15: `hello.py` and one for each public module (the project has no API reference) |

## Quick start

### Read the cheat sheets in a browser

Run this command from the repository root, then open http://127.0.0.1:8000/:

```bash
python3 ui/server.py
```

The server uses only the Python standard library. The home page lists the
modules. Select a module to open its README at the latest version. The
sidebar has the version selector, the README, the updates, the RAG chunks,
and the cheat sheets. For more information, see [ui/README.md](ui/README.md).

### Run a cheat sheet

Each file runs without changes. Each version folder has its own environment.
Use [uv](https://docs.astral.sh/uv/) to run a file with the correct version:

```bash
uv run --isolated --no-project --with pandas==3.1.1 \
    python scripts/pandas/versions/3.1.1/hello.py
```

You can also use pip:

```bash
python -m venv .venv-pandas && source .venv-pandas/bin/activate
pip install pandas==3.1.1
python scripts/pandas/versions/3.1.1/hello.py
```

Some cheat sheets need more packages. The `Install:` lines of the docstring
give all of them.

## How to use a cheat sheet

1. Open `scripts/<module>/README.md` to see how the module is organized.
2. Select the version folder that matches the version you use.
3. Read `hello.py` first.
4. Open the cheat sheet for the part that you need, for example
   `preprocessing.py`.
5. To see what changed since the previous version folder, read `UPDATES.md`.

## Repository layout

```
.
├── scripts/                      # The cheat sheets
│   └── <module>/                 # One folder for each module, with the PyPI name
│       ├── README.md             # Overview, Architecture, Parts, Versions, References
│       └── versions/
│           └── <x.y.z>/          # One folder for each release, with the full version
│               ├── UPDATES.md    # What changed since the previous folder
│               ├── chunks.json   # RAG chunks of the cheat sheets
│               ├── hello.py      # Start here: the minimum you need to use the module
│               └── <part>.py     # One cheat sheet for each part of the module
├── ui/                           # The web UI (server.py and index.html)
├── tools/                        # Helper scripts for the checks
└── .claude/agents/               # The design guideline (cheatsheet-maintainer agent)
```

Example for scikit-learn:

```
scripts/scikit-learn/
├── README.md
└── versions/
    └── 1.9.1/
        ├── UPDATES.md
        ├── chunks.json
        ├── hello.py
        ├── preprocessing.py
        ├── model_selection.py
        ├── linear_model.py
        └── ...
```

## File format

Each file type has one fixed design:

- Each module README has the same sections: Overview, Architecture, Parts,
  Versions, References.
- Each UPDATES.md has the same sections: Summary, Changes in the module
  (Added, Changed, Deprecated, Removed), Changes in the cheat sheets,
  References.
- Each cheat sheet starts with a docstring. The docstring gives the module
  and the version, the part, a short explanation of the part, and the
  `pip install` command for that exact version.
- The last section of each cheat sheet is "References". In `hello.py`, "Next
  steps" comes before it.

## RAG chunks (chunks.json)

Each version folder has one `chunks.json`. You can add it as a knowledge
resource to an [Open WebUI](https://openwebui.com/) agent, or to another RAG
system. The file is a JSON list. Each object is one chunk:

```json
{
  "text": "# scikit-learn\n\n<module summary>\n\n## sklearn.preprocessing\n\n<part summary>\n\n### MinMaxScaler\n\n<explanation>\n\n```python\n...\n```\n\nKeywords: ...\n\nExample queries:\n- ...",
  "kind": "python_library",
  "specs": {
    "version": "1.9.1",
    "name": "scikit-learn"
  }
}
```

- `text` is the Markdown text to embed. It has the module (`#`) with a short
  summary, the part (`##`) with a short summary, and one method or action
  (`###`) with its explanation and a `python` code block. The text and the
  code come from the cheat sheets. The code block has the imports and the
  setup lines that it needs, so each chunk runs alone. At the end,
  `Keywords:` and `Example queries:` help the search find the chunk.
- `kind` is always `"python_library"`.
- `specs` gives the `version` and the `name` (the PyPI name) of the module.
  Use them to filter the chunks by module and version.

`hello.py` has no chunks.

## Tools

The helper scripts are in `tools/`:

| Script | What it does |
| ------ | ------------ |
| `api_snapshot.py <import-name>` | Prints the public API of the installed module. Use `diff` on two snapshots to find the changes between two versions. |
| `show_results.py <file>` | Runs a cheat sheet and compares each `# =>` comment with the real value. |
| `check_structure.py scripts/<module>` | Checks the README, each UPDATES.md, each cheat sheet, and each chunks.json of a module against the templates. It needs only the standard library. |
| `run_chunks.py <chunks.json>` | Runs the code block of each chunk alone and compares each `# =>` comment with the real value. |

Run `show_results.py` and `run_chunks.py` with the pinned package:

```bash
uv run --isolated --no-project --with pandas==3.1.1 \
    python tools/show_results.py scripts/pandas/versions/3.1.1/hello.py
python3 tools/check_structure.py scripts/pandas
```

## Checks

The repository uses ruff, mypy (strict), and semgrep. The settings are in
`pyproject.toml` and `.pre-commit-config.yaml`.

```bash
uvx ruff@0.14.10 check scripts tools ui
uvx ruff@0.14.10 format --check scripts tools ui
```

Run mypy on one version folder at a time, because each folder has a
`hello.py`. The exact commands for each check are in "Part 3: The quality
gate" of
[.claude/agents/cheatsheet-maintainer.md](.claude/agents/cheatsheet-maintainer.md).

## Contributing

The design guideline is in
[.claude/agents/cheatsheet-maintainer.md](.claude/agents/cheatsheet-maintainer.md).
It covers the folder names, the docstring template, the cheat sheet format,
and the checks. Read it before you add a module or a version.

With [Claude Code](https://claude.com/claude-code), ask for the module. Example:
"Use the cheatsheet-maintainer agent to update pandas." The agent then does
these steps:

1. It finds the latest release on PyPI.
2. It compares that release with the latest version folder.
3. If the architecture changed, it updates the module README.
4. It copies the latest version folder and updates each script.
5. It writes the UPDATES.md and the chunks.json of the new version.
6. It runs the structure check, the chunk check, ruff, mypy, and semgrep
   until all of them pass.

Do not change an old version folder, unless you correct an error in it.

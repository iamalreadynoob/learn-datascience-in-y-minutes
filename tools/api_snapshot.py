"""Print the public API of an installed module, one name per line.

Run it once for each version, then compare the two outputs with `diff`.
Lines that start with `MODULE` list the public submodules. A change in
these lines is a change in the architecture of the module.

Usage:
    uv run --isolated --no-project --with numpy==2.3.4 \
        python tools/api_snapshot.py numpy > old.txt
    uv run --isolated --no-project --with numpy==2.4.1 \
        python tools/api_snapshot.py numpy > new.txt
    diff old.txt new.txt
"""

import importlib
import pkgutil
import sys
import warnings

SKIP_PARTS = frozenset({"tests", "testing", "conftest", "setup"})


def is_public(module_name: str) -> bool:
    """Return True if no part of the dotted name is private or a test package."""
    return not any(
        part.startswith("_") or part in SKIP_PARTS for part in module_name.split(".")
    )


def find_modules(root_name: str) -> list[str]:
    """Return the root module and all its public submodules, sorted."""
    root = importlib.import_module(root_name)
    names = [root_name]
    if hasattr(root, "__path__"):
        for info in pkgutil.walk_packages(
            root.__path__,
            prefix=f"{root_name}.",
            onerror=lambda _name: None,
        ):
            if is_public(info.name):
                names.append(info.name)
    return sorted(names)


def public_names(module_name: str) -> list[str] | None:
    """Return the public names of a module, or None if it does not import."""
    try:
        module = importlib.import_module(module_name)
    except Exception:  # Any import failure only gets reported.
        return None
    exported = getattr(module, "__all__", None)
    if exported is None:
        exported = [name for name in dir(module) if not name.startswith("_")]
    return sorted(str(name) for name in exported)


def main() -> int:
    """Print the snapshot for the module name in the first argument."""
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    warnings.simplefilter("ignore")
    for module_name in find_modules(sys.argv[1]):
        names = public_names(module_name)
        if names is None:
            print(f"MODULE {module_name} (import failed)")
            continue
        print(f"MODULE {module_name}")
        for name in names:
            print(f"{module_name}.{name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

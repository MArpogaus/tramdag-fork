#!/usr/bin/env python3
"""Fail when a size or duplication count moves off its baseline.

Two counts over the production code (``src/``, ``experiments/`` and ``tools/``,
their ``tests/`` folders excluded):

- ``duplicate_windows``: windows of eight consecutive code lines that occur
  more than once, after stripping whitespace. Blank lines and comments do not
  count, and a window shorter than 160 characters is too trivial to count.
- ``max_file_code_lines``: the code lines of the largest file, without
  docstrings, comments and blank lines.

``tools/ratchet.json`` holds the baseline. A count above it fails. A count
below it passes and names the new value, which the merge then writes into the
baseline, so the baseline only shrinks.

Usage: ``python tools/check_ratchet.py [ROOT [BASELINE]]``. ``ROOT`` defaults
to the current directory, ``BASELINE`` to ``ROOT/tools/ratchet.json``.
"""

# %% imports ---------------------------------------------------------------------------
import ast
import io
import json
import sys
import tokenize
from collections import Counter
from pathlib import Path

# %% global variables ------------------------------------------------------------------
PRODUCTION = ("src", "experiments", "tools")
WINDOW = 8
MIN_CHARS = 160


# %% private functions -----------------------------------------------------------------
def _files(root: Path) -> list[Path]:
    """Give the production Python files under ``root``, sorted."""
    return sorted(
        p
        for top in PRODUCTION
        for p in (root / top).rglob("*.py")
        if "tests" not in p.relative_to(root).parts
    )


def _docstring_lines(source: str) -> set[int]:
    """Give the line numbers of every module, class and function docstring."""
    lines = set()
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and ast.get_docstring(node, clean=False) is not None
        ):
            doc = node.body[0]
            lines.update(range(doc.lineno, doc.end_lineno + 1))
    return lines


def _comment_lines(source: str) -> set[int]:
    """Give the line numbers that hold nothing but a comment."""
    return {
        token.start[0]
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT and token.line.lstrip().startswith("#")
    }


def _code_lines(source: str) -> int:
    """Count the lines that are not blank, a comment or a docstring."""
    skip = _docstring_lines(source) | _comment_lines(source)
    return sum(
        1
        for number, line in enumerate(source.splitlines(), 1)
        if line.strip() and number not in skip
    )


def _windows(source: str) -> list[tuple[str, ...]]:
    """Give the file's windows of eight stripped non-comment lines."""
    skip = _comment_lines(source)
    lines = [
        line.strip()
        for number, line in enumerate(source.splitlines(), 1)
        if line.strip() and number not in skip
    ]
    windows = (tuple(lines[i : i + WINDOW]) for i in range(len(lines) - WINDOW + 1))
    return [w for w in windows if sum(map(len, w)) >= MIN_CHARS]


def measure(root: Path) -> dict[str, int]:
    """Give both counts for the tree under ``root``."""
    sources = [p.read_text(encoding="utf-8") for p in _files(root)]
    seen = Counter(w for source in sources for w in _windows(source))
    return {
        "duplicate_windows": sum(1 for count in seen.values() if count > 1),
        "max_file_code_lines": max((_code_lines(s) for s in sources), default=0),
    }


# %% main ------------------------------------------------------------------------------
if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path()
    path = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "tools" / "ratchet.json"
    baseline = json.loads(path.read_text(encoding="utf-8"))
    counts = measure(root)
    above = [key for key, value in baseline.items() if counts[key] > value]
    below = [key for key, value in baseline.items() if counts[key] < value]
    for key in above:
        print(f"{key}: {counts[key]} is above the baseline {baseline[key]} in {path}")
    for key in below:
        print(f"{key}: {counts[key]} is below the baseline; set it to {counts[key]}")
    sys.exit(bool(above))

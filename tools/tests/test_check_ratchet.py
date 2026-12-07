"""The ratchet guard fails on a planted violation and passes on its baseline."""

# %% imports ---------------------------------------------------------------------------
import json
import subprocess
import sys
from pathlib import Path

# %% global variables ------------------------------------------------------------------
SCRIPT = Path(__file__).parents[1] / "check_ratchet.py"
BLOCK = "\n".join(f"value_{i} = compute_long(argument_{i}, {i})" for i in range(8))


# %% private functions -----------------------------------------------------------------
def _run(root: Path, baseline: dict) -> subprocess.CompletedProcess:
    path = root / "ratchet.json"
    path.write_text(json.dumps(baseline))
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(root), str(path)],
        capture_output=True,
        text=True,
        check=False,
    )


def _tree(tmp_path: Path, copies: int) -> Path:
    (tmp_path / "src").mkdir()
    for i in range(copies):
        (tmp_path / "src" / f"m{i}.py").write_text(BLOCK + "\n")
    return tmp_path


# %% public functions ------------------------------------------------------------------
def test_baseline_passes(tmp_path):
    result = _run(_tree(tmp_path, 1), dict(duplicate_windows=0, max_file_code_lines=8))
    assert result.returncode == 0, result.stdout


def test_planted_duplicate_fails(tmp_path):
    result = _run(_tree(tmp_path, 2), dict(duplicate_windows=0, max_file_code_lines=8))
    assert result.returncode == 1
    assert "duplicate_windows: 1 is above the baseline 0" in result.stdout


def test_planted_large_file_fails(tmp_path):
    result = _run(_tree(tmp_path, 1), dict(duplicate_windows=0, max_file_code_lines=7))
    assert result.returncode == 1
    assert "max_file_code_lines: 8 is above the baseline 7" in result.stdout


def test_shrunk_count_passes_and_names_the_new_baseline(tmp_path):
    result = _run(_tree(tmp_path, 1), dict(duplicate_windows=3, max_file_code_lines=8))
    assert result.returncode == 0
    assert "set it to 0" in result.stdout

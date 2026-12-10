"""Every YAML key is read by its script.

A misspelled or leftover key would otherwise be silent, so this test keeps the
config files and the code that reads them from drifting apart.
"""

# %% imports ---------------------------------------------------------------------------
import re
from pathlib import Path

import pytest
import yaml

from tramdag import CausalFlowDAG, spec_from_dict

# %% global variables ------------------------------------------------------------------
EXPERIMENTS = Path(__file__).resolve().parents[1]
CONFIGS = sorted(EXPERIMENTS.glob("*.yaml"))


# %% private functions -----------------------------------------------------------------
def _keys_read(script: Path, pattern: str) -> set[str]:
    """Keys the script reads by string subscript, the shared helpers included."""
    source = script.read_text()
    for helper in ("helpers.py", "common.py"):
        source += (script.parent / helper).read_text()
    return set(re.findall(pattern, source))


# %% public functions ------------------------------------------------------------------
@pytest.mark.parametrize("config", CONFIGS, ids=lambda p: p.stem)
def test_every_yaml_key_is_read_by_the_script(config):
    sections = yaml.safe_load(config.read_text())["variants"]
    read = _keys_read(config.with_suffix(".py"), r"""config\[["']([a-z_0-9]+)["']\]""")
    for section, values in sections.items():
        unread = set(values) - read
        assert not unread, (
            f"{config.name}[{section}]: keys nothing reads: {sorted(unread)}"
        )


def _specs(node):
    if isinstance(node, dict):
        if "spec" in node:
            yield node["spec"]
        for value in node.values():
            yield from _specs(value)


@pytest.mark.parametrize("config", CONFIGS, ids=lambda p: p.stem)
def test_every_spec_loads_strictly_and_builds(config):
    specs = list(_specs(yaml.safe_load(config.read_text())["variants"]))
    assert specs
    for spec in specs:
        CausalFlowDAG(spec_from_dict(spec, strict=True))

"""The extension modules built on the runner (:mod:`jepadag.games`,
:mod:`jepadag.lifecycle`) import only the standard library and jepadag siblings, never
torch, and are not pulled in by ``import jepadag``."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
EXT_MODULES = ("games.py", "lifecycle.py")
SIBLINGS = {p.stem for p in PACKAGE.glob("*.py")} - {"__main__"}


@pytest.mark.parametrize("module", EXT_MODULES)
def test_ext_module_imports_only_stdlib_and_jepadag_siblings(module):
    tree = ast.parse((PACKAGE / module).read_text(encoding="utf-8"), filename=module)
    seen = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                seen += 1
                top = alias.name.split(".")[0]
                assert top in sys.stdlib_module_names, f"{module}: non-stdlib import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            seen += 1
            if node.level == 0:
                top = (node.module or "").split(".")[0]
                assert top == "__future__" or top in sys.stdlib_module_names, f"{module}: {node.module}"
            else:
                parts = (node.module or "").split(".")
                assert node.level == 1 and len(parts) == 1 and parts[0] in SIBLINGS, \
                    f"{module}: relative import {'.' * node.level}{node.module}"
                assert parts[0] != "adapters"
    assert seen  # the walk saw the imports


def test_importing_the_ext_modules_does_not_import_torch_and_init_does_not_import_them():
    code = (
        "import sys\n"
        "import jepadag\n"
        "assert 'jepadag.games' not in sys.modules and 'jepadag.lifecycle' not in sys.modules\n"
        "import jepadag.games, jepadag.lifecycle, jepadag.variance\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
        "assert not [m for m in sys.modules if m.startswith('jepadag.adapters')]\n"
        "print('ok')\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=str(PACKAGE.parent), timeout=120)
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr


def test_ext_public_api():
    import jepadag.games as games
    import jepadag.lifecycle as lifecycle
    import jepadag.variance as variance

    for name in ("Absent", "CounterfactualGame", "CoalitionFailed", "GameBudgetExceeded", "ManifestError",
                 "verify_manifest", "stored_result", "MANIFEST_EVENT"):
        assert name in games.__all__ and hasattr(games, name)
    assert lifecycle.__all__ == ["ResumeError", "resume_run"]
    for name in ("node_flip_rate", "node_variance", "flip_rate_interval", "VarianceReport", "FlipRate"):
        assert name in variance.__all__ and hasattr(variance, name)
    assert issubclass(games.CounterfactualGame, __import__("jepadag").attribution.Game)
    assert issubclass(lifecycle.ResumeError, ValueError) and issubclass(games.ManifestError, ValueError)

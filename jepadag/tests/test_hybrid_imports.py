"""Hard rules for the HYBRID modules: standard library only, never torch, never DYNDAG."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
HYBRID_MODULES = ("hybrid.py", "variance.py", "__main__.py", "adapters/__init__.py", "adapters/dyndag.py")
FIRST_PARTY = {"_version", "canonical", "log", "graph", "activities", "runner", "determinism",
               "selectors", "attribution", "audit", "hybrid", "variance", "adapters"}


@pytest.mark.parametrize("module", HYBRID_MODULES)
def test_hybrid_module_imports_only_stdlib_and_jepadag(module):
    tree = ast.parse((PACKAGE / module).read_text(encoding="utf-8"), filename=module)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in sys.stdlib_module_names, f"{module}: import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                top = (node.module or "").split(".")[0]
                assert top == "__future__" or top in sys.stdlib_module_names, f"{module}: from {node.module}"
            else:
                target = (node.module or "").split(".")[0]
                assert target in FIRST_PARTY and target != "intact", f"{module}: relative {node.module}"


def test_importing_jepadag_and_the_hybrid_layer_never_imports_torch_or_dyndag():
    code = (
        "import sys, jepadag, jepadag.hybrid, jepadag.variance, jepadag.adapters, "
        "jepadag.adapters.dyndag, jepadag.__main__\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'numpy', 'dyndag'))\n"
        "print(bad)"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=PACKAGE.parent, capture_output=True, text=True,
                          timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "[]"


def test_package_exports_the_extension_api():
    import jepadag

    for name in ("PhiExecutor", "ValidityFilter", "build_s1s2", "reevaluate_phi", "phi_game", "verifier_ledger",
                 "node_flip_rate", "MajorityVote", "EnergyAnchored", "SelectorRegistry", "shapley",
                 "verifier_player_game", "argmin_closed_form", "classify_dilution", "audit_runs",
                 "SELECTOR_VERSION", "ProposerExecutor", "VerifierExecutor", "FlipRate"):
        assert name in jepadag.__all__ and hasattr(jepadag, name), name
    assert len(jepadag.__all__) == len(set(jepadag.__all__))
    assert set(jepadag.__all__) <= set(dir(jepadag))

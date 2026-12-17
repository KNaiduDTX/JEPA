"""Hard rule: the CORE modules import only the Python standard library and each other."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
CORE_MODULES = ("__init__.py", "_version.py", "canonical.py", "log.py", "graph.py",
                "activities.py", "runner.py", "determinism.py")
CORE_SIBLINGS = {"_version", "canonical", "log", "graph", "activities", "runner", "determinism"}
# The package __init__ also re-exports the standard-library-only extension modules (their own
# import hygiene is checked by test_pure_imports.py and test_hybrid_imports.py).
INIT_EXTRA_SIBLINGS = {"selectors", "attribution", "audit", "hybrid", "variance"}


@pytest.mark.parametrize("module", CORE_MODULES)
def test_core_module_imports_only_stdlib_and_core_siblings(module):
    tree = ast.parse((PACKAGE / module).read_text(encoding="utf-8"), filename=module)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in sys.stdlib_module_names or (module == "determinism.py" and top == "torch"), \
                    f"{module}: non-stdlib import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                top = (node.module or "").split(".")[0]
                assert top == "__future__" or top in sys.stdlib_module_names, f"{module}: {node.module}"
            else:
                sibling = (node.module or "").split(".")[0]
                allowed = CORE_SIBLINGS | (INIT_EXTRA_SIBLINGS if module == "__init__.py" else set())
                assert node.level == 1 and sibling in allowed, f"{module}: .{node.module}"


def test_determinism_imports_torch_only_lazily_inside_a_function():
    tree = ast.parse((PACKAGE / "determinism.py").read_text(encoding="utf-8"))
    for node in tree.body:  # module level
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names]
            assert "torch" not in names and getattr(node, "module", None) != "torch"


def test_public_api_is_exported():
    import jepadag

    for name in ("Runner", "NodeSpec", "JoinSpec", "ExecutionResult", "TerminalError", "MemoryLog",
                 "SQLiteLog", "Graph", "Context", "ActivityStore", "canonical_dumps", "register_codec",
                 "SerializationError", "ChainError", "CycleError", "ReplayMismatch",
                 "CounterfactualViolation", "fingerprint", "probe", "REGIMES", "verify_run"):
        assert hasattr(jepadag, name), name
    assert set(jepadag.__all__) <= set(dir(jepadag))

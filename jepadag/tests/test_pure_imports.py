"""The PURE modules are standard-library only and independent of the CORE runtime."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
PURE_MODULES = ("selectors.py", "attribution.py", "audit.py")
ALLOWED_SIBLINGS = {"selectors", "attribution", "audit", "canonical"}
FORBIDDEN_SIBLINGS = {"log", "runner", "graph", "activities", "determinism", "hybrid"}


@pytest.mark.parametrize("module", PURE_MODULES)
def test_pure_module_imports_only_stdlib_and_pure_siblings(module):
    tree = ast.parse((PACKAGE / module).read_text(encoding="utf-8"), filename=module)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in sys.stdlib_module_names, f"{module}: non-stdlib import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                top = (node.module or "").split(".")[0]
                if top == "jepadag":
                    sibling = (node.module or "").split(".")[1:2]
                    assert sibling and sibling[0] in ALLOWED_SIBLINGS, f"{module}: {node.module}"
                else:
                    assert top == "__future__" or top in sys.stdlib_module_names, \
                        f"{module}: non-stdlib import {node.module}"
            else:
                sibling = (node.module or "").split(".")[0]
                assert node.level == 1 and sibling in ALLOWED_SIBLINGS, \
                    f"{module}: relative import {'.' * node.level}{node.module}"
                assert sibling not in FORBIDDEN_SIBLINGS


def test_pure_modules_hold_no_core_or_third_party_module_references():
    import importlib
    import types

    for name in ("jepadag.selectors", "jepadag.attribution", "jepadag.audit"):
        module = importlib.import_module(name)
        for attr, value in vars(module).items():
            if isinstance(value, types.ModuleType):
                top = value.__name__.split(".")[0]
                assert top in sys.stdlib_module_names, f"{name}.{attr} -> {value.__name__}"
            owner = getattr(value, "__module__", None)
            if isinstance(owner, str) and owner.startswith("jepadag."):
                sibling = owner.split(".")[1]
                assert sibling in ALLOWED_SIBLINGS, f"{name}.{attr} comes from {owner}"

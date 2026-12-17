"""The package namespace re-exports the public names of the modules it imports.

Each module's ``__all__`` is the source of truth: a name added there must be added to
``jepadag/__init__.py`` (or this test fails).  ``jepadag.games`` and ``jepadag.lifecycle``
are imported explicitly and are deliberately not re-exported.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

import jepadag

REPO = Path(jepadag.__file__).resolve().parents[1]

#: Modules whose ``__all__`` the package re-exports.
REEXPORTED = ("canonical", "log", "graph", "activities", "runner", "determinism",
              "selectors", "attribution", "audit", "hybrid", "variance")

#: Names exported under another name (module, name) -> package name.
RENAMED = {("selectors", "VERSION"): "SELECTOR_VERSION"}

#: Modules that are imported explicitly, never from the package namespace.
EXPLICIT = ("games", "lifecycle")


@pytest.mark.parametrize("module_name", REEXPORTED)
def test_every_public_name_of_a_reexported_module_is_exported(module_name):
    module = importlib.import_module(f"jepadag.{module_name}")
    assert len(module.__all__) == len(set(module.__all__)), f"{module_name}.__all__ has duplicates"
    for name in module.__all__:
        exported = RENAMED.get((module_name, name), name)
        assert exported in jepadag.__all__, f"jepadag does not export {module_name}.{name}"
        assert getattr(jepadag, exported) is getattr(module, name), f"{module_name}.{name}"


def test_all_has_no_duplicates_and_every_name_resolves():
    assert len(jepadag.__all__) == len(set(jepadag.__all__))
    for name in jepadag.__all__:
        assert hasattr(jepadag, name), name
    assert "VERSION" not in jepadag.__all__  # the selector version is SELECTOR_VERSION
    assert jepadag.SELECTOR_VERSION is jepadag.selectors.VERSION


def test_every_exported_name_comes_from_a_reexported_module():
    origin = {"__version__", "LOG_FORMAT", "SUPPORTED_LOG_FORMATS"}  # jepadag._version
    for module_name in REEXPORTED:
        module = importlib.import_module(f"jepadag.{module_name}")
        origin |= {RENAMED.get((module_name, name), name) for name in module.__all__}
    assert set(jepadag.__all__) <= origin, sorted(set(jepadag.__all__) - origin)


def test_no_two_reexported_modules_export_different_objects_under_one_name():
    seen: dict[str, tuple[str, object]] = {}
    for module_name in REEXPORTED:
        module = importlib.import_module(f"jepadag.{module_name}")
        for name in module.__all__:
            exported = RENAMED.get((module_name, name), name)
            if exported in seen:
                assert seen[exported][1] is getattr(module, name), (exported, module_name, seen[exported][0])
            seen[exported] = (module_name, getattr(module, name))


def test_games_and_lifecycle_are_not_reexported():
    for module_name in EXPLICIT:
        module = importlib.import_module(f"jepadag.{module_name}")
        for name in module.__all__:
            assert name not in jepadag.__all__, f"{module_name}.{name} must be imported explicitly"


def test_importing_the_package_imports_neither_torch_nor_the_explicit_modules():
    code = (
        "import sys, jepadag\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'jepadag.games' not in sys.modules and 'jepadag.lifecycle' not in sys.modules\n"
        "assert not any(m.startswith('jepadag.adapters') for m in sys.modules)\n"
        "print(len(jepadag.__all__))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert int(done.stdout) == len(jepadag.__all__)

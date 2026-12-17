"""The documentation states what the code is: version and log format, real test names,
consistent pass counts, and a backlog that lists every scoped gap id.

These checks read ``docs/`` next to the package; they are skipped when the package is used
without the repository's documentation."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

import jepadag

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parents[1]
GUIDE = REPO / "docs" / "JEPADAG.md"
BACKLOG = REPO / "docs" / "JEPADAG_BACKLOG.md"
README = TESTS.parent / "README.md"
PROGRAM = REPO / "docs" / "RESEARCH_PROGRAM.md"

pytestmark = pytest.mark.skipif(not GUIDE.exists(), reason="repository docs not present")

#: The 92 gap ids of the S1/S2 scoping (merged into backlog items P-01 .. P-60).
GAP_IDS = (
    [f"AT-{i:02d}" for i in range(1, 20)] + [f"CR-{i:02d}" for i in range(1, 10)]
    + [f"G1-{i:02d}" for i in range(1, 16)] + [f"G2-{i:02d}" for i in range(1, 11)]
    + [f"G3-{i:02d}" for i in range(1, 8)] + [f"G4-{i:02d}" for i in range(1, 8)]
    + [f"G5-{i:02d}" for i in range(1, 12)] + [f"IN-{i:02d}" for i in range(1, 12)]
    + ["VERIFY-1-X01", "VERIFY-2-X01", "VERIFY-2-X02"]
)
#: The gap ids the INTACT adapter package worked on; each has a "not delivered" entry.
ADAPTER_GAPS = ("G4-05", "G5-08", "IN-04", "VERIFY-2-X02", "G5-01", "G1-15", "G3-07", "IN-01", "G4-03")


def _defined_tests() -> tuple[set[str], set[str]]:
    files, functions = set(), set()
    for path in TESTS.glob("test_*.py"):
        files.add(path.stem)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                functions.add(node.name)
    return files, functions


def test_guide_and_readme_state_the_package_version_and_log_format():
    guide = GUIDE.read_text(encoding="utf-8")
    head = guide[: guide.index("## 1.")]
    assert f"version {jepadag.__version__}" in head
    assert f"`{jepadag.LOG_FORMAT}`" in head
    for fmt in jepadag.SUPPORTED_LOG_FORMATS:
        assert f"`{fmt}`" in head, fmt
    readme = README.read_text(encoding="utf-8")
    assert f"Version {jepadag.__version__}" in readme
    assert f"selftest passed: 5 checks (jepadag {jepadag.__version__})" in readme
    assert "0.1.0," not in readme


def test_every_test_cited_in_the_test_map_exists():
    guide = GUIDE.read_text(encoding="utf-8")
    section = guide[guide.index("## 9. Test map"): guide.index("## 10. Deviations")]
    files, functions = _defined_tests()
    cited = re.findall(r"(test_[A-Za-z0-9_]+)(\.\.\.|\*)?", section)
    assert len(cited) > 150
    missing = []
    for name, wildcard in cited:
        if wildcard or name.endswith("_"):
            prefix = name.rstrip("_")
            if not any(f.startswith(prefix) for f in functions | files):
                missing.append(name + "*")
        elif name not in files and name not in functions:
            missing.append(name)
    assert not missing, missing


def test_documented_pass_counts_agree_across_documents():
    guide = GUIDE.read_text(encoding="utf-8")
    with_torch = set(re.findall(r"(\d+) passed in the torch venv", guide))
    with_torch |= set(re.findall(r"pytest -q jepadag/tests`: (\d+) passed", guide))
    without = set(re.findall(r"no torch: (\d+) passed, (\d+) skipped", guide))
    without |= set(re.findall(r"`pytest\.importorskip`: (\d+) passed,\s+(\d+) skipped", guide))
    assert len(with_torch) == 1 and len(without) == 1, (with_torch, without)
    (venv,), ((system, skipped),) = with_torch, without
    readme = README.read_text(encoding="utf-8")
    assert f"with torch: {venv} passed" in readme
    assert f"without torch: {system} passed, {skipped} skipped" in readme
    assert f"`jepadag/tests`, {venv} passed" in PROGRAM.read_text(encoding="utf-8")
    assert "@@" not in guide + readme + PROGRAM.read_text(encoding="utf-8")
    # The per-group counts in the guide add up to the torch-venv total.
    groups = re.search(r"Per-group counts \(torch venv\): (.*?)\.\n", guide).group(1)
    assert sum(int(n) for n in re.findall(r" (\d+)(?:,|$)", groups + ",")) == int(venv)


def test_backlog_lists_every_scoped_gap_id_and_every_backlog_item():
    assert len(GAP_IDS) == len(set(GAP_IDS)) == 92
    backlog = BACKLOG.read_text(encoding="utf-8")
    tables = backlog[backlog.index("## 1. Closed"): backlog.index("## 4. Not finished")]
    rows = [line for line in tables.splitlines() if re.match(r"\| P-\d\d \|", line)]
    assert sorted(row.split("|")[1].strip() for row in rows) == [f"P-{i:02d}" for i in range(1, 61)]
    listed = [gap.strip() for row in rows for gap in row.split("|")[2].split(",")]
    assert set(listed) == set(GAP_IDS)
    # every id under exactly one item, except AT-12 (merged into two)
    assert sorted(listed) == sorted(GAP_IDS + ["AT-12"])
    for row in rows:  # every row gives a reason / location, not an empty cell
        assert all(cell.strip() for cell in row.strip().strip("|").split("|")), row[:60]
    remainder = backlog[backlog.index("## 4. Not finished"): backlog.index("## 5. Checked")]
    for gap in ADAPTER_GAPS:
        assert gap in remainder, gap


def test_guide_links_the_backlog_and_names_the_explicit_modules():
    guide = GUIDE.read_text(encoding="utf-8")
    assert "JEPADAG_BACKLOG.md" in guide and "JEPADAG_BACKLOG.md" in README.read_text(encoding="utf-8")
    for name in ("`games`", "`lifecycle`", "`adapters.llm`", "CounterfactualGame", "resume_run",
                 "UnappliedIntervention", "InfoSources", "ModelHandle", "prefix_energies"):
        assert name in guide, name

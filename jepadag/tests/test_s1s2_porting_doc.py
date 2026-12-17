"""``docs/S1S2_PORTING.md`` states what the code is: every test and API it names exists, every
name it lists as not built is absent, and its gap tables partition the 92 scoped gap ids.

These checks read ``docs/`` next to the package; they are skipped when the package is used
without the repository's documentation."""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

import pytest

import jepadag

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parents[1]
DOC = REPO / "docs" / "S1S2_PORTING.md"
GUIDE = REPO / "docs" / "JEPADAG.md"
README = TESTS.parent / "README.md"

pytestmark = pytest.mark.skipif(not DOC.exists(), reason="repository docs not present")

GAP_IDS = (
    [f"AT-{i:02d}" for i in range(1, 20)] + [f"CR-{i:02d}" for i in range(1, 10)]
    + [f"G1-{i:02d}" for i in range(1, 16)] + [f"G2-{i:02d}" for i in range(1, 11)]
    + [f"G3-{i:02d}" for i in range(1, 8)] + [f"G4-{i:02d}" for i in range(1, 8)]
    + [f"G5-{i:02d}" for i in range(1, 12)] + [f"IN-{i:02d}" for i in range(1, 12)]
    + ["VERIFY-1-X01", "VERIFY-2-X01", "VERIFY-2-X02"]
)
GAP = re.compile(r"\b(?:AT|CR|G[1-5]|IN)-\d\d\b|\bVERIFY-[12]-X\d\d\b")

#: Names the page presents as existing, and the module that must provide each.
EXISTS = {
    "jepadag": (
        "Target", "UnappliedIntervention", "InterventionAddressMismatch", "ExpansionDropped", "ContextClosed",
        "verify_run", "build_s1s2", "ProposerExecutor", "VerifierExecutor", "PhiExecutor", "PhiView", "phi_game",
        "verifier_ledger", "NonSeparableGame", "UnseparableVerifier", "budget_curve", "SAMPLING_MODES",
        "ArgminEnergy", "EnergyAnchored", "ThresholdAccept", "FirstAccept", "classify_s2_failure",
        "shapley_estimate", "group_game", "owen", "banzhaf", "interaction_index", "node_variance",
        "invariance_probe", "rng_for_address",
    ),
    "jepadag.games": ("CounterfactualGame", "Absent", "verify_manifest"),
    "jepadag.lifecycle": ("resume_run",),
    "jepadag.adapters.llm": ("LLMJudgeExecutor",),
}
#: INTACT adapter names (the module imports without torch; these are plain attributes).
INTACT = ("IntactPlanNoiseExecutor", "GuardedSelect", "InfoSources", "ModelStore", "ModelHandle", "prefix_energies")
#: Words the open-items sections use for things that are not built.  None may be a public name.
NOT_BUILT = (
    "RouteSpec", "force_branch", "StateStore", "BlobStore", "EnvProvider", "build_cem", "record_anytime",
    "ValueSpec", "verifier_lattice_game", "select_k", "accept_prefix", "StopRule", "ImportSpec", "TrainingRun",
    "probe_identity", "attribution_stats",
)


def _text() -> str:
    return DOC.read_text(encoding="utf-8")


def _section(text: str, start: str, end: str | None) -> str:
    begin = text.index(start)
    return text[begin: text.index(end, begin) if end else len(text)]


def _row_ids(section: str) -> list[str]:
    ids: list[str] = []
    for line in section.splitlines():
        cells = line.split("|")
        if len(cells) > 2 and GAP.match(cells[1].strip()):
            ids.extend(GAP.findall(cells[1]))
    return ids


def test_every_test_named_on_the_page_exists():
    files, functions = set(), set()
    for path in TESTS.glob("test_*.py"):
        files.add(path.stem)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                functions.add(node.name)
    cited = set(re.findall(r"`(test_[A-Za-z0-9_]+)`", _text()))
    assert len(cited) > 45
    assert not sorted(cited - files - functions)


def test_every_api_named_as_existing_resolves_and_is_named_on_the_page():
    text = _text()
    for module_name, names in EXISTS.items():
        module = importlib.import_module(module_name)
        for name in names:
            assert hasattr(module, name), (module_name, name)
            assert name in text, name
    intact = importlib.import_module("jepadag.adapters.intact")
    for name in INTACT:
        assert hasattr(intact, name) and name in text, name
    # keyword arguments and members the page relies on
    import inspect

    from jepadag import PhiGame, Runner
    from jepadag.games import CounterfactualGame

    cf = inspect.signature(Runner.counterfactual).parameters
    for kw in ("replace_params", "resample_seeds", "allow_effects", "effect_handlers", "on_unapplied",
               "reuse_unchanged", "strict_targets"):
        assert kw in cf and kw in text, kw
    assert {"seeds", "resample", "value", "on_failure"} <= set(inspect.signature(CounterfactualGame.__init__).parameters)
    assert "key_width" in inspect.signature(jepadag.build_s1s2).parameters
    assert "sources" in inspect.signature(jepadag.verify_run).parameters
    assert {"required", "fixed", "semantics", "utility"} <= set(inspect.signature(jepadag.phi_game).parameters)
    assert "utility" not in inspect.signature(jepadag.verifier_ledger).parameters  # stated as a limit
    assert hasattr(PhiGame, "estimate") and hasattr(jepadag.PhiView, "prefix") and hasattr(jepadag.PhiView, "separability")
    assert hasattr(jepadag.Graph, "world_cost") and hasattr(jepadag.Graph, "billed_cost")
    assert set(jepadag.NON_REEXECUTABLE_EFFECTS) == {"stateful", "actuating", "irreproducible"}
    assert jepadag.MAX_PLAYERS == 20 and CounterfactualGame.__init__.__kwdefaults__["max_players"] == 20
    assert jepadag.S2_FAILURE_KINDS == ("none", "no_correct", "mis_rank", "margin_blocked",
                                        "anchor_retained_wrong", "abstained")


def test_nothing_listed_as_not_built_is_a_public_name():
    modules = [jepadag] + [importlib.import_module(m) for m in (
        "jepadag.games", "jepadag.lifecycle", "jepadag.runner", "jepadag.hybrid", "jepadag.selectors",
        "jepadag.activities", "jepadag.adapters.llm", "jepadag.adapters.intact")]
    for name in NOT_BUILT:
        assert not any(hasattr(m, name) for m in modules), name
    assert not hasattr(jepadag.Runner, "open") and not hasattr(jepadag.Context, "record_anytime")


def test_gap_tables_partition_the_92_scoped_ids_and_every_open_id_has_a_step():
    assert len(GAP_IDS) == len(set(GAP_IDS)) == 92
    text = _text()
    closed = _row_ids(_section(text, "### 5.1 Closed", "### 5.2 Closed in part"))
    partial = _row_ids(_section(text, "### 5.2 Closed in part", "### 5.3 Also delivered"))
    not_started = _row_ids(_section(text, "### 6.3 Not started", "## 7."))
    assert (len(closed), len(partial), len(not_started)) == (21, 34, 37)
    assert sorted(closed + partial + not_started) == sorted(GAP_IDS)
    steps = _section(text, "### 6.1 Engineering", "### 6.3 Not started")
    in_steps = set(GAP.findall(steps))
    assert set(partial) | set(not_started) <= in_steps
    assert not in_steps & set(closed)  # a closed id is not scheduled again
    # every step id used in 6.3 is a row of 6.1 or 6.2
    defined = set(re.findall(r"^\| (E\d|R\d) \|", steps, flags=re.M))
    used = set(re.findall(r"\b[ER]\d\b", _section(text, "### 6.3 Not started", "## 7.")))
    assert used <= defined and defined == {f"E{i}" for i in range(1, 8)} | {f"R{i}" for i in range(1, 9)}


def test_the_family_table_has_one_row_per_family_with_known_cell_words():
    table = _section(_text(), "### 3.2 The table", "### 3.3 Family notes")
    rows = [line.split("|") for line in table.splitlines() if re.match(r"\| F\d+ ", line)]
    assert sorted(int(re.match(r" F(\d+)", r[1]).group(1)) for r in rows) == list(range(1, 15))
    words = {"yes", "by hand", "part", "generic", "no"}
    for row in rows:
        assert len(row) == 9, row[1]
        for cell in row[2:7]:
            parts = [re.sub(r"\(.*?\)", "", part).strip() for part in cell.split(",")]
            assert parts and set(parts) <= words, (row[1], cell)
    notes = _section(_text(), "### 3.3 Family notes", "## 4.")
    for i in range(1, 15):
        assert f"**F{i} " in notes, i


def test_the_guide_and_readme_link_this_page():
    assert "S1S2_PORTING.md" in GUIDE.read_text(encoding="utf-8")
    assert "S1S2_PORTING.md" in README.read_text(encoding="utf-8")

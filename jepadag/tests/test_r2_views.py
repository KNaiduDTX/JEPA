"""Read-only views over the log (backlog P-48 / IN-10): catalog, run summary, node table,
graph, lineage, run diff, merge decisions and timeline, each as plain data plus a text
formatter."""

from __future__ import annotations

import ast
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from jepadag import (
    ArgminEnergy,
    ChainError,
    EnergyTieBreakMajority,
    ExecutionResult,
    MajorityVote,
    MemoryLog,
    NodeSpec,
    Runner,
    SQLiteLog,
    TerminalError,
    ThresholdAccept,
)
from jepadag.tests._golden import golden_log
from jepadag.tests._hybrid_fixtures import run_s1s2
from jepadag.views import (
    ViewError,
    catalog,
    format_catalog,
    format_decisions,
    format_diff,
    format_graph,
    format_lineage,
    format_node_table,
    format_summary,
    format_timeline,
    format_view,
    graph_view,
    merge_decisions,
    node_lineage,
    node_table,
    run_diff,
    run_summary,
    timeline,
)

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parent


@pytest.fixture()
def hybrid():
    """A 4-branch verified run: three energies tie at the minimum, branch 3 timed out."""
    return run_s1s2(["a", "b", "b", "c"], {"a": 0.125, "b": 0.125, "c": 0.875}, ArgminEnergy(), timeouts=[3])


def snapshot(log) -> dict:
    return {run_id: [(e.seq, e.type, e.node_id, e.hash) for e in log.read(run_id)] for run_id in log.runs()}


def plain(data) -> str:
    """JSON text of a view; fails when the view holds anything that is not plain data."""
    return json.dumps(data, allow_nan=False)


# ---------------------------------------------------------------- read-only, plain data
def test_every_view_is_plain_data_and_leaves_the_log_untouched(hybrid):
    log, run_id = hybrid.log, hybrid.run_id
    cf = hybrid.runner.counterfactual(run_id, resample=["wm_00.g1"])
    before = snapshot(log)
    views = [
        catalog(log), run_summary(log, run_id), node_table(log, run_id), graph_view(log, cf.run_id),
        node_lineage(log, run_id, "phi"), run_diff(log, run_id, cf.run_id), merge_decisions(log, run_id),
        timeline(log, run_id),
    ]
    names = [v["view"] for v in views]
    assert names == ["catalog", "summary", "nodes", "graph", "lineage", "diff", "decisions", "timeline"]
    for view in views:
        text = format_view(view)
        assert isinstance(text, str) and text and json.loads(plain(view)) == view
        assert format_view(json.loads(plain(view))) == text  # the text needs nothing but the data
    assert snapshot(log) == before
    assert hybrid.proposer.total == 4 and hybrid.verifier.total == 4  # 3 + the one resampled verifier call


def test_views_are_deterministic(hybrid):
    log, run_id = hybrid.log, hybrid.run_id
    for make in (lambda: run_summary(log, run_id), lambda: node_table(log, run_id), lambda: timeline(log, run_id)):
        assert plain(make()) == plain(make()) and format_view(make()) == format_view(make())


def test_format_view_refuses_what_is_not_a_view():
    with pytest.raises(ViewError):
        format_view({"view": "nope"})
    with pytest.raises(ViewError):
        format_view({})


def test_unknown_runs_and_chains_that_are_not_runs(hybrid):
    log = hybrid.log
    with pytest.raises(KeyError):
        run_summary(log, "missing")
    with pytest.raises(KeyError):
        timeline(log, "missing")
    log.append("notes", "ext:note", None, {"text": "hello"})
    for view in (run_summary, node_table, graph_view, merge_decisions):
        with pytest.raises(ViewError, match="not a run"):
            view(log, "notes")
    rows = timeline(log, "notes")["events"]  # the timeline works for any chain
    assert rows == [{"seq": 0, "type": "ext:note", "node_id": None, "hash": log.digest("notes")[:12],
                     "detail": {"payload_keys": ["text"]}}]


# ---------------------------------------------------------------- catalog
def test_catalog_lists_runs_counterfactuals_and_other_chains(hybrid):
    log, run_id = hybrid.log, hybrid.run_id
    cf = hybrid.runner.counterfactual(run_id, remove=["prop_01.g0"])
    log.append("experiment-x", "ext:experiment_declared", None, {})
    chains = catalog(log)["chains"]
    assert [c["run_id"] for c in chains] == [run_id, cf.run_id, "experiment-x"]
    assert [c["kind"] for c in chains] == ["run", "counterfactual", "other"]
    assert chains[0]["status"] == "partial" and chains[0]["nodes"] == 9 and chains[0]["source_run_id"] is None
    assert chains[0]["digest"] == hybrid.result.digest and chains[0]["events"] == len(log.read(run_id))
    assert chains[1]["source_run_id"] == run_id and chains[1]["billed_cost"] == 0.0
    assert chains[2]["first_event"] == "ext:experiment_declared" and "status" not in chains[2]
    assert all(c["chain_ok"] for c in chains)
    text = format_catalog(catalog(log))
    assert run_id in text and "counterfactual" in text and "experiment-x" in text


# ---------------------------------------------------------------- summary
def test_summary_of_a_run(hybrid):
    data = run_summary(hybrid.log, hybrid.run_id)
    assert data["mode"] == "run" and data["status"] == "partial" and data["closed"] is True
    assert data["format"] == "jepadag.log/2" and data["run_seed"] == 0 and data["terminal_id"] == "phi.g2"
    assert data["digest"] == hybrid.result.digest and data["events"] == len(hybrid.log.read(hybrid.run_id))
    assert data["nodes"] == 9 and data["nodes_by_state"] == {"blocked": 1, "completed": 7, "failed": 1}
    assert data["nodes_by_kind"] == {"phi": 1, "prop": 4, "wm": 4}
    assert data["calls"] == {"executor": 8, "pinned_executions": 0, "fresh": 6, "replayed": 0, "pinned": 0}
    assert data["cost"] == {"billed": hybrid.result.graph.billed_cost(), "world": hybrid.result.graph.world_cost()}
    assert data["activities_by_kind"]["proposal"] == {"recorded": 3, "pinned": 0, "cost": pytest.approx(0.006)}
    assert data["counterfactual"] is None and data["verify"] == {"ok": True, "problems": []}
    assert data["chain_ok"] is True and data["chain_problem"] is None and data["resumes"] == 0
    text = format_summary(data)
    assert f"run        {hybrid.run_id}" in text and "status     partial" in text and "verify     ok" in text
    assert "activities fresh 6, replayed 0, pinned 0" in text and "blocked=1, completed=7, failed=1" in text


def test_summary_of_a_counterfactual_separates_fresh_from_replayed_and_pinned(hybrid):
    cf = hybrid.runner.counterfactual(hybrid.run_id, replace_outputs={"prop_01.g0": {"plan": "c", "final_answer": "c"}})
    data = run_summary(hybrid.log, cf.run_id)
    assert data["mode"] == "counterfactual"
    assert data["calls"] == {"executor": 6, "pinned_executions": 4, "fresh": 1, "replayed": 4, "pinned": 4}
    assert data["cost"]["billed"] == 0.0 and data["cost"]["world"] == pytest.approx(0.004)
    info = data["counterfactual"]
    assert info["source_run_id"] == hybrid.run_id and info["source_digest"] == hybrid.result.digest
    assert info["cone_size"] == 3 and info["affected"] == ["prop_01.g0"]
    assert [(r["op"], r["bound_ids"], r["status"]) for r in info["interventions"]] == \
        [("replace_outputs", ["prop_01.g0"], "applied")]
    text = format_summary(data)
    assert f"source     {hybrid.run_id}" in text and "replace_outputs -> ['prop_01.g0'] [applied]" in text


def test_summary_of_an_open_and_of_an_aborted_run():
    log = MemoryLog()

    def interrupting(ctx):
        raise KeyboardInterrupt

    runner = Runner(log, {"ok": lambda ctx: {"x": 1}, "stop": interrupting})
    with pytest.raises(KeyboardInterrupt):
        runner.run([NodeSpec("a", "ok"), NodeSpec("b", "stop", inputs=("a",))], run_id="aborted")
    data = run_summary(log, "aborted")
    assert data["status"] == "aborted" and data["abort_reason"] == "interrupted" and data["closed"] is True
    assert data["verify"]["ok"] is None and "aborted" in data["verify"]["problems"][0]
    assert data["nodes_by_state"] == {"completed": 1, "running": 1}
    assert "abort reason: interrupted" in format_summary(data) and "verify     not applicable" in format_summary(data)
    for event in log.read("aborted")[:4]:
        log.append("open", event.type, event.node_id, event.payload)
    open_data = run_summary(log, "open")
    assert open_data["status"] == "running" and open_data["closed"] is False and open_data["terminal_id"] is None
    assert node_table(log, "open")["rows"][0]["id"] == "a.g0"  # an open run can be viewed


def test_a_broken_chain_is_reported_by_the_summary_and_raised_by_the_other_views(tmp_path):
    path = str(tmp_path / "run.db")
    log = SQLiteLog(path)
    run = run_s1s2(["a", "b"], {"a": 0.5, "b": 0.25}, ArgminEnergy(), log=log)
    db = sqlite3.connect(path)
    db.execute("UPDATE jepadag_events SET payload = replace(payload, '0.25', '0.75') "
               "WHERE run_id = ? AND type = 'NODE_COMPLETED' AND node_id = 'wm_01.g1'", (run.run_id,))
    db.commit()
    db.close()
    data = run_summary(log, run.run_id)
    assert data["chain_ok"] is False and "hash mismatch" in data["chain_problem"]
    assert data["verify"]["ok"] is False and "BROKEN" in format_summary(data)
    assert catalog(log)["chains"][0]["chain_ok"] is False and "BROKEN" in format_catalog(catalog(log))
    for view in (node_table, graph_view, merge_decisions, timeline):
        with pytest.raises(ChainError):
            view(log, run.run_id)
    with pytest.raises(ChainError):
        node_lineage(log, run.run_id, "phi")
    assert node_table(log, run.run_id, verify=False)["rows"]  # explicit opt-out
    log.close()


# ---------------------------------------------------------------- node table and graph
def test_node_table_rows(hybrid):
    rows = node_table(hybrid.log, hybrid.run_id)["rows"]
    assert [r["id"] for r in rows] == ["prop_00.g0", "prop_01.g0", "prop_02.g0", "prop_03.g0",
                                       "wm_00.g1", "wm_01.g1", "wm_02.g1", "wm_03.g1", "phi.g2"]
    by_id = {r["id"]: r for r in rows}
    assert by_id["prop_03.g0"]["state"] == "failed" and by_id["prop_03.g0"]["error_reason"] == "timed_out"
    assert by_id["wm_03.g1"]["state"] == "blocked" and by_id["wm_03.g1"]["attempts"] == 0
    assert by_id["wm_00.g1"] == {
        "id": "wm_00.g1", "key": "wm_00", "kind": "wm", "generation": 1, "state": "completed",
        "origin": "executed", "inputs": ["prop_00.g0"], "creator": None, "added": [], "attempts": 1,
        "failures": 0, "fresh_calls": 1, "replayed_calls": 0, "pinned_activities": 0, "cost": 0.0,
        "address": None, "error_reason": None, "interventions": [],
    }
    assert by_id["phi.g2"]["inputs"] == ["wm_00.g1", "wm_01.g1", "wm_02.g1", "wm_03.g1"]
    text = format_node_table(node_table(hybrid.log, hybrid.run_id))
    lines = text.splitlines()
    assert lines[0] == f"run {hybrid.run_id}" and lines[1].split()[:3] == ["node", "kind", "state"]
    assert len(lines) == 3 + 9 and any(l.startswith("prop_03.g0") and "timed_out" in l for l in lines)


def test_node_table_shows_origins_and_interventions_of_a_counterfactual(hybrid):
    cf = hybrid.runner.counterfactual(hybrid.run_id, remove=["prop_01.g0"])
    by_id = {r["id"]: r for r in node_table(hybrid.log, cf.run_id)["rows"]}
    assert by_id["prop_01.g0"]["state"] == "removed" and by_id["prop_01.g0"]["interventions"] == ["remove"]
    assert by_id["prop_01.g0"]["error_reason"] == "removed"
    assert by_id["prop_00.g0"]["origin"] == "pinned_replay" and by_id["prop_00.g0"]["pinned_activities"] == 1
    assert by_id["phi.g2"]["origin"] == "executed" and by_id["wm_01.g1"]["state"] == "blocked"


def test_graph_view_layers_edges_and_text(hybrid):
    cf = hybrid.runner.counterfactual(hybrid.run_id, resample=["wm_02.g1"])
    data = graph_view(hybrid.log, cf.run_id)
    assert [layer["generation"] for layer in data["layers"]] == [0, 1, 2]
    assert [len(layer["nodes"]) for layer in data["layers"]] == [4, 4, 1]
    assert ["prop_00.g0", "wm_00.g1", "input"] in data["edges"] and ["wm_03.g1", "phi.g2", "input"] in data["edges"]
    assert len(data["edges"]) == 8 and sorted(data["cone"]) == ["phi.g2", "wm_02.g1"] and data["pending_joins"] == []
    assert data["terminal_id"] == "phi.g2" and data["status"] == "partial"
    lines = format_graph(data).splitlines()
    assert lines[0] == f"run {cf.run_id}  [partial]" and lines[1] == "generation 0"
    assert "    prop_00.g0  [prop]  completed" in lines
    assert "  ~ wm_02.g1  [wm]  completed  <- prop_02.g0" in lines
    assert " *~ phi.g2  [phi]  completed  <- wm_00.g1, wm_01.g1, wm_02.g1, wm_03.g1" in lines


def refining_runner(log):
    """draft -> refine (created by draft, reads it) -> a second generation of the same key."""
    def draft(ctx):
        return ExecutionResult({"text": "v0"}, add_nodes=(NodeSpec("draft", "redraft", inputs=("draft.g0",)),))

    def redraft(ctx):
        return {"text": "v1"}

    return Runner(log, {"draft": draft, "redraft": redraft, "judge": lambda ctx: {"ok": True}})


def test_graph_view_shows_creator_edges():
    log = MemoryLog()
    result = refining_runner(log).run([NodeSpec("draft", "draft"), NodeSpec("judge", "judge", inputs=("draft.g0",))])
    data = graph_view(log, result.run_id)
    assert ["draft.g0", "draft.g1", "creator"] in data["edges"] and ["draft.g0", "draft.g1", "input"] in data["edges"]
    assert "created by draft.g0" in format_graph(data)


# ---------------------------------------------------------------- lineage
def test_lineage_of_a_node(hybrid):
    data = node_lineage(hybrid.log, hybrid.run_id, "phi")  # a key resolves to its latest generation
    assert data["node"]["id"] == "phi.g2" and data["generations"] == [{"id": "phi.g2", "state": "completed"}]
    assert [(a["id"], a["depth"], a["via"]) for a in data["ancestors"]] == [
        ("wm_00.g1", 1, "phi.g2"), ("wm_01.g1", 1, "phi.g2"), ("wm_02.g1", 1, "phi.g2"), ("wm_03.g1", 1, "phi.g2"),
        ("prop_00.g0", 2, "wm_00.g1"), ("prop_01.g0", 2, "wm_01.g1"), ("prop_02.g0", 2, "wm_02.g1"),
        ("prop_03.g0", 2, "wm_03.g1"),
    ]
    assert data["consumers"] == [] and data["descendants"] == [] and data["counterfactual"] is None
    assert data["params"] == hybrid.result.graph.nodes["phi.g2"].params
    leaf = node_lineage(hybrid.log, hybrid.run_id, "prop_01.g0")
    assert leaf["ancestors"] == [] and leaf["consumers"] == ["wm_01.g1"]
    assert leaf["descendants"] == ["wm_01.g1", "phi.g2"]
    assert [(a["kind"], a["origin"], a["source_run_id"]) for a in leaf["activities"]] == [("proposal", "recorded", None)]
    assert leaf["activities"][0]["cost"] == pytest.approx(0.002)
    text = format_lineage(data)
    assert "node       phi.g2  [phi]  completed  origin executed" in text and "ancestors  8" in text
    assert "    prop_03.g0  [prop]  failed  (via wm_03.g1)" in text
    with pytest.raises(ViewError, match="no node or lineage key"):
        node_lineage(hybrid.log, hybrid.run_id, "nope")


def test_lineage_follows_creator_edges_and_generations():
    log = MemoryLog()
    result = refining_runner(log).run([NodeSpec("draft", "draft"), NodeSpec("judge", "judge", inputs=("draft.g0",))])
    data = node_lineage(log, result.run_id, "draft")
    assert data["node"]["id"] == "draft.g1" and data["node"]["creator"] == "draft.g0"
    assert [g["id"] for g in data["generations"]] == ["draft.g0", "draft.g1"]
    assert [(a["id"], a["depth"]) for a in data["ancestors"]] == [("draft.g0", 1)]
    first = node_lineage(log, result.run_id, "draft.g0")
    assert first["node"]["added"] == ["draft.g1"] and "draft.g1" in first["descendants"]


def test_lineage_in_a_counterfactual_names_the_source_the_cone_and_the_pins(hybrid):
    cf = hybrid.runner.counterfactual(hybrid.run_id, resample=["wm_02.g1"])
    inside = node_lineage(hybrid.log, cf.run_id, "wm_02.g1")
    assert inside["counterfactual"]["source_run_id"] == hybrid.run_id and inside["counterfactual"]["in_cone"] is True
    assert [p["op"] for p in inside["counterfactual"]["interventions"]] == ["resample"]
    assert [a["origin"] for a in inside["activities"]] == ["recorded"]
    outside = node_lineage(hybrid.log, cf.run_id, "wm_00.g1")
    assert outside["counterfactual"]["in_cone"] is False and outside["counterfactual"]["interventions"] == []
    assert [(a["origin"], a["source_run_id"]) for a in outside["activities"]] == [("pinned", hybrid.run_id)]
    assert "in cone: True  interventions: resample" in format_lineage(inside)


# ---------------------------------------------------------------- diff
def test_diff_of_a_run_with_its_counterfactual_explains_every_changed_node(hybrid):
    cf = hybrid.runner.counterfactual(hybrid.run_id, replace_outputs={"prop_01.g0": {"plan": "c", "final_answer": "c"}})
    data = run_diff(hybrid.log, hybrid.run_id, cf.run_id)
    assert data["relation"] == "b_counterfactual_of_a" and data["identical"] is False
    assert data["digest_a"] == hybrid.result.digest and data["digest_b"] == cf.digest
    why = {row["id"]: row["why"] for row in data["nodes"]}
    assert why == {"prop_00.g0": "same", "prop_01.g0": "intervention", "prop_02.g0": "same", "prop_03.g0": "same",
                   "wm_00.g1": "same", "wm_01.g1": "downstream", "wm_02.g1": "same", "wm_03.g1": "same",
                   "phi.g2": "downstream"}
    rows = {row["id"]: row for row in data["nodes"]}
    assert rows["prop_01.g0"]["differs"] == ["output"] and rows["prop_01.g0"]["interventions"] == ["b:replace_outputs"]
    assert rows["prop_01.g0"]["origin_b"] == "replaced" and rows["prop_01.g0"]["reexecuted"] is False
    assert rows["wm_01.g1"]["reexecuted"] is True and rows["wm_00.g1"]["reexecuted"] is False
    assert rows["wm_00.g1"]["origin_b"] == "pinned_replay" and rows["wm_00.g1"]["differs"] == []
    assert data["counts"] == {"downstream": 2, "intervention": 1, "same": 6}
    assert data["changed"] == ["prop_01.g0", "wm_01.g1", "phi.g2"]
    assert data["cost"]["fresh_calls_a"] == 6 and data["cost"]["fresh_calls_b"] == 1
    assert data["terminal"] == {"a": "phi.g2", "b": "phi.g2", "same_output": False}
    text = format_diff(data)
    assert "relation   b_counterfactual_of_a" in text and "different output" in text
    assert [l.split()[0] for l in text.splitlines()[8:]] == ["prop_01.g0", "wm_01.g1", "phi.g2"]
    assert len(format_diff(data, all_nodes=True).splitlines()) == 8 + 9


def test_diff_separates_reexecution_from_a_different_output(hybrid):
    cf = hybrid.runner.counterfactual(hybrid.run_id, resample=["wm_00.g1"])
    data = run_diff(hybrid.log, hybrid.run_id, cf.run_id)
    rows = {row["id"]: row for row in data["nodes"]}
    # the deterministic verifier returned the same energy: nothing differs, two nodes were recomputed
    assert rows["wm_00.g1"]["why"] == "intervention" and rows["wm_00.g1"]["differs"] == []
    assert rows["phi.g2"]["why"] == "re-executed" and rows["phi.g2"]["differs"] == []
    assert data["changed"] == [] and data["terminal"]["same_output"] is True
    assert data["counts"] == {"intervention": 1, "re-executed": 1, "same": 7}
    reverse = run_diff(hybrid.log, cf.run_id, hybrid.run_id)
    assert reverse["relation"] == "a_counterfactual_of_b"
    assert {r["id"]: r["why"] for r in reverse["nodes"]}["phi.g2"] == "re-executed"
    assert {r["id"]: r["interventions"] for r in reverse["nodes"]}["wm_00.g1"] == ["a:resample"]


def test_diff_of_a_removal_shows_state_changes_downstream(hybrid):
    cf = hybrid.runner.counterfactual(hybrid.run_id, remove=["prop_00.g0"])
    rows = {row["id"]: row for row in run_diff(hybrid.log, hybrid.run_id, cf.run_id)["nodes"]}
    assert rows["prop_00.g0"]["why"] == "intervention" and "state" in rows["prop_00.g0"]["differs"]
    assert (rows["prop_00.g0"]["state_a"], rows["prop_00.g0"]["state_b"]) == ("completed", "removed")
    assert rows["wm_00.g1"]["why"] == "downstream" and rows["wm_00.g1"]["state_b"] == "blocked"
    assert rows["phi.g2"]["why"] == "downstream" and rows["phi.g2"]["differs"] == ["output"]


def test_diff_of_two_independent_runs():
    log = MemoryLog()
    one = run_s1s2(["a", "b", "b"], {"a": 0.5, "b": 0.25}, ArgminEnergy(), log=log)
    two = run_s1s2(["a", "c", "b"], {"a": 0.5, "b": 0.25, "c": 0.125}, ArgminEnergy(), log=log)
    data = run_diff(log, one.run_id, two.run_id)
    assert data["relation"] == "unrelated" and all(row["reexecuted"] is None for row in data["nodes"])
    why = {row["id"]: row["why"] for row in data["nodes"]}
    assert why["prop_01.g0"] == "different_output"  # same creation, same (no) parents, another proposal
    assert why["wm_01.g1"] == "downstream" and why["phi.g2"] == "downstream" and why["prop_00.g0"] == "same"
    assert data["changed"] == ["prop_01.g0", "wm_01.g1", "phi.g2"]
    same = run_diff(log, one.run_id, one.run_id)
    assert same["relation"] == "same_run" and same["identical"] and same["counts"] == {"same": 7}


def test_diff_reports_nodes_of_one_side_and_changed_creation():
    log = MemoryLog()
    registry = {"k": lambda ctx: {"v": ctx.params.get("v", 0)}}
    one = Runner(log, registry).run([NodeSpec("a", "k"), NodeSpec("b", "k", inputs=("a",)), NodeSpec("old", "k")])
    two = Runner(log, registry).run([NodeSpec("a", "k", params={"v": 2}), NodeSpec("b", "k", inputs=("a",)),
                                     NodeSpec("new", "k")])
    rows = {row["id"]: row for row in run_diff(log, one.run_id, two.run_id)["nodes"]}
    assert rows["a.g0"]["why"] == "different_creation" and rows["a.g0"]["creation_fields"] == ["params"]
    assert rows["a.g0"]["differs"] == ["creation", "output"]
    assert rows["b.g1"]["why"] == "same"  # it ignores its input: identical creation and output
    assert (rows["old.g0"]["presence"], rows["old.g0"]["why"]) == ("only_a", "only_in_a")
    assert (rows["new.g0"]["presence"], rows["new.g0"]["why"]) == ("only_b", "only_in_b")
    assert rows["new.g0"]["state_a"] is None and rows["old.g0"]["state_b"] is None


def test_diff_of_two_counterfactuals_of_one_source_and_across_logs(hybrid):
    one = hybrid.runner.counterfactual(hybrid.run_id, remove=["prop_01.g0"])
    two = hybrid.runner.counterfactual(hybrid.run_id, remove=["prop_02.g0"])
    data = run_diff(hybrid.log, one.run_id, two.run_id)
    assert data["relation"] == "counterfactuals_of_one_source"
    rows = {row["id"]: row for row in data["nodes"]}
    assert rows["prop_01.g0"]["interventions"] == ["a:remove"] and rows["prop_02.g0"]["interventions"] == ["b:remove"]
    assert rows["prop_01.g0"]["why"] == rows["prop_02.g0"]["why"] == "intervention"
    other = run_s1s2(["a", "b", "b", "c"], {"a": 0.125, "b": 0.125, "c": 0.875}, ArgminEnergy(), timeouts=[3])
    across = run_diff(hybrid.log, hybrid.run_id, other.run_id, log_b=other.log)
    assert across["identical"] is True and across["relation"] == "unrelated" and across["changed"] == []


# ---------------------------------------------------------------- merge decisions
def test_decision_report_of_an_energy_selector_with_a_tie(hybrid):
    data = merge_decisions(hybrid.log, hybrid.run_id)
    assert len(data["decisions"]) == 1
    d = data["decisions"][0]
    assert d["node"] == "phi.g2" and d["family"] == "phi" and d["outcome"] == "selected"
    assert d["policy"] == "argmin_energy" and d["policy_identity"] == ArgminEnergy().identity
    assert d["tie_break"] == "lowest_order" and d["tie_break_used"] is True and d["decided_by_tie"] is True
    assert d["candidates"] == [
        {"id": "wm_00.g1", "valid": True, "excluded": None, "answer": "a", "energy": 0.125, "chosen": True},
        {"id": "wm_01.g1", "valid": True, "excluded": None, "answer": "b", "energy": 0.125, "chosen": False},
        {"id": "wm_02.g1", "valid": True, "excluded": None, "answer": "b", "energy": 0.125, "chosen": False},
        {"id": "wm_03.g1", "valid": False, "excluded": "timed_out", "answer": None, "energy": None, "chosen": False},
    ]
    assert (d["n_candidates"], d["n_valid"]) == (4, 3) and d["winner"] == "a" and d["chosen"] == ["wm_00.g1"]
    assert d["tied_ids"] == ["wm_00.g1", "wm_01.g1", "wm_02.g1"] and d["tied_answers"] == ["a", "b"]
    assert d["votes"] is None and d["has_energies"] is True and d["abstention_reason"] is None
    text = format_decisions(data)
    assert "phi.g2  [phi: argmin_energy]  outcome selected" in text
    assert "tie-break rule lowest_order; used: yes" in text and "winner: 'a' from wm_00.g1" in text
    assert "wm_03.g1  excluded: timed_out" in text and "> wm_00.g1" in text


def test_decision_report_of_a_vote_and_of_a_vote_with_energy_tie_break():
    vote = run_s1s2(["a", "b", "b"], None, MajorityVote())
    d = merge_decisions(vote.log, vote.run_id, "phi")["decisions"][0]
    assert d["policy"] == "majority_vote" and d["votes"] == {"a": 1, "b": 2} and d["winner"] == "b"
    assert d["has_energies"] is False and d["tie_break_used"] is False and d["chosen"] == ["prop_01.g0"]
    assert [c["energy"] for c in d["candidates"]] == [None, None, None]
    assert "votes: a=1, b=2" in format_decisions(merge_decisions(vote.log, vote.run_id))
    tied = run_s1s2(["a", "b"], {"a": 0.5, "b": 0.25}, EnergyTieBreakMajority())
    d = merge_decisions(tied.log, tied.run_id)["decisions"][0]
    assert d["votes"] == {"a": 1, "b": 1} and d["winner"] == "b" and d["details"]["count_tie"] is True
    assert d["tie_break_used"] is True and d["decided_by_tie"] is False  # energy settled the count tie
    assert d["details"]["energy_sums"] == {"a": 0.5, "b": 0.25}


def test_decision_report_of_an_abstention_and_of_a_failed_merge():
    abstained = run_s1s2(["a", "b"], {"a": 0.5, "b": 0.75}, ThresholdAccept(tau=0.125, fallback="abstain"))
    d = merge_decisions(abstained.log, abstained.run_id)["decisions"][0]
    assert d["outcome"] == "abstained" and d["chosen"] == [] and d["winner"] is None
    assert d["abstention_reason"] and d["details"]["fallback_used"] is True and d["details"]["tau"] == 0.125
    assert [c["energy"] for c in d["candidates"]] == [0.5, 0.75]
    assert "abstained:" in format_decisions(merge_decisions(abstained.log, abstained.run_id))
    failed = run_s1s2(["a", "b"], {"a": 0.5, "b": 0.25}, ArgminEnergy(), timeouts=[0, 1])
    d = merge_decisions(failed.log, failed.run_id)["decisions"][0]
    assert d["outcome"] == "failed" and d["error_reason"] == "quorum_not_met" and d["policy"] == "argmin_energy"
    assert [c["id"] for c in d["candidates"]] == ["wm_00.g1", "wm_01.g1"] and d["chosen"] == []
    assert "no decision: node is failed (quorum_not_met)" in format_decisions(merge_decisions(failed.log, failed.run_id))


def test_decision_report_refuses_a_node_that_is_not_a_merge(hybrid):
    with pytest.raises(ViewError, match="not a merge node"):
        merge_decisions(hybrid.log, hybrid.run_id, "wm_00.g1")
    with pytest.raises(ViewError, match="no node or lineage key"):
        merge_decisions(hybrid.log, hybrid.run_id, "nope")


def test_decision_report_of_a_merges_module_node():
    merges = pytest.importorskip("jepadag.merges")
    log = MemoryLog()
    executor = merges.MergeExecutor(merges.TopK(2))
    energies = {"c0": 0.5, "c1": 0.125, "c2": 0.25}
    registry = {"cand": lambda ctx: {"energy": energies[ctx.node_id.split(".")[0]]}, "topk": executor}
    specs = [NodeSpec(k, "cand") for k in energies]
    specs.append(NodeSpec("pick", "topk", inputs=tuple(energies), params=executor.node_params, allow_failed_inputs=True))
    result = Runner(log, registry).run(specs)
    d = merge_decisions(log, result.run_id)["decisions"][0]
    assert d["node"] == "pick.g1" and d["family"] == "merge" and d["outcome"] == "selected"
    assert d["policy"] == executor.merge_policy.describe()["name"] and d["chosen"] == ["c1.g0", "c2.g0"]
    assert {c["id"]: (c["energy"], c["chosen"]) for c in d["candidates"]} == \
        {"c0.g0": (0.5, False), "c1.g0": (0.125, True), "c2.g0": (0.25, True)}
    assert d["winner"] is None and d["details"]["ranking"] == ["c1.g0", "c2.g0", "c0.g0"]
    assert d["tie_break_used"] is False and "chosen: c1.g0, c2.g0" in format_decisions({"run_id": "r", "decisions": [d]})


# ---------------------------------------------------------------- timeline
def test_timeline_rows_follow_the_log(hybrid):
    events = hybrid.log.read(hybrid.run_id)
    data = timeline(hybrid.log, hybrid.run_id)
    assert data["total"] == len(events) == len(data["events"])
    assert [(r["seq"], r["type"], r["node_id"], r["hash"]) for r in data["events"]] == \
        [(e.seq, e.type, e.node_id, e.hash[:12]) for e in events]
    first, last = data["events"][0], data["events"][-1]
    assert first["detail"] == {"mode": "run", "format": "jepadag.log/2", "seeds": 9}
    assert last["detail"] == {"status": "partial", "terminal_id": "phi.g2"}
    created = next(r for r in data["events"] if r["type"] == "NODE_CREATED" and r["node_id"] == "wm_00.g1")
    assert created["detail"] == {"kind": "wm", "inputs": ["prop_00.g0"], "creator": None}
    failed = next(r for r in data["events"] if r["type"] == "NODE_FAILED")
    assert failed["node_id"] == "prop_03.g0" and failed["detail"]["reason"] == "timed_out"
    activity = next(r for r in data["events"] if r["type"] == "ACTIVITY_RECORDED")
    assert activity["detail"]["kind"] == "proposal" and activity["detail"]["cost"] == pytest.approx(0.002)
    lines = format_timeline(data).splitlines()
    assert lines[0] == f"run {hybrid.run_id}: {len(events)} of {len(events)} event(s)" and len(lines) == len(events) + 1
    assert "RUN_STARTED" in lines[1] and "RUN_COMPLETED" in lines[-1]


def test_timeline_filters_by_node_and_type(hybrid):
    cf = hybrid.runner.counterfactual(hybrid.run_id, resample=["wm_00.g1"])
    one = timeline(hybrid.log, cf.run_id, node="wm_00.g1")
    assert [r["type"] for r in one["events"]] == ["NODE_CREATED", "INTERVENTION_BOUND", "NODE_STARTED",
                                                   "ACTIVITY_RECORDED", "NODE_COMPLETED"]
    assert one["events"][1]["detail"] == {"op": "resample", "target": 0} and one["total"] > 5
    pins = timeline(hybrid.log, cf.run_id, types=["ACTIVITY_PINNED"])
    assert len(pins["events"]) == 5 and all(r["detail"]["source_run_id"] == hybrid.run_id for r in pins["events"])
    assert timeline(hybrid.log, cf.run_id)["events"][0]["detail"]["source_run_id"] == hybrid.run_id


# ---------------------------------------------------------------- old logs, import hygiene
def test_views_read_a_golden_format_1_log():
    log, named = golden_log()
    run_ids = list(named.values())
    for run_id in run_ids:
        data = run_summary(log, run_id)
        assert data["format"] == "jepadag.log/1" and data["chain_ok"] and data["verify"]["ok"]
        for view in (node_table(log, run_id), graph_view(log, run_id), timeline(log, run_id),
                     merge_decisions(log, run_id)):
            assert format_view(view) and json.loads(plain(view)) == view
    diff = run_diff(log, named["hybrid"], named["counterfactual"])
    assert diff["relation"] == "b_counterfactual_of_a"
    rows = {row["id"]: row for row in diff["nodes"]}
    # a format-1 log has no binding events: the intervention is read from the logged spec
    assert rows["prop_02.g0"]["why"] == "intervention" and rows["prop_02.g0"]["interventions"] == ["b:remove"]
    assert merge_decisions(log, named["hybrid"])["decisions"][0]["policy"] == "energy_anchored"


def test_views_module_is_stdlib_only_and_not_imported_by_the_package():
    tree = ast.parse((PACKAGE / "views.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in sys.stdlib_module_names, alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            assert node.module == "__future__" or node.module.split(".")[0] in sys.stdlib_module_names, node.module
    code = (
        "import sys, jepadag\n"
        "assert 'jepadag.views' not in sys.modules\n"
        "import jepadag.views\n"
        "assert 'torch' not in sys.modules and 'numpy' not in sys.modules\n"
        "assert 'jepadag.merges' not in sys.modules and 'jepadag.experiment' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=REPO, check=True)

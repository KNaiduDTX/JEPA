"""J0/J5 across versions: logs written by jepadag 0.1.0 (format jepadag.log/1) still fold,
verify, re-evaluate and serve as counterfactual sources, byte for byte."""

from __future__ import annotations

import pytest

from jepadag._version import LOG_FORMAT, SUPPORTED_LOG_FORMATS
from jepadag.canonical import dumps_tree
from jepadag.graph import Graph, NodeState
from jepadag.hybrid import PhiView
from jepadag.log import EventType, verify_events
from jepadag.runner import Runner, load_run, verify_run

from ._core_fixtures import refinement_registry
from ._golden import GOLDEN_FORMAT, GOLDEN_RUNS, golden_log, hybrid_runner, load_golden


def test_golden_file_is_the_one_written_by_0_1_0():
    doc = load_golden()  # asserts the file's sha256
    assert doc["format"] == GOLDEN_FORMAT == "jepadag.log/1" and doc["version"] == "0.1.0"
    assert set(doc["runs"]) == set(GOLDEN_RUNS)
    assert GOLDEN_FORMAT in SUPPORTED_LOG_FORMATS and LOG_FORMAT != GOLDEN_FORMAT
    types = {e["type"] for run in doc["runs"].values() for e in run["events"]}
    assert types <= EventType.ALL and {EventType.ACTIVITY_PINNED, EventType.JOIN_DECLARED,
                                       EventType.NODE_REMOVED, EventType.NODE_FAILED} <= types


@pytest.mark.parametrize("name", GOLDEN_RUNS)
def test_golden_run_reappends_to_identical_hashes_and_verifies(name):
    log, run_ids = golden_log()  # asserts every stored hash and digest is recomputed
    rid = run_ids[name]
    stored = load_golden()["runs"][name]
    assert verify_events(log.read(rid), rid, expected_digest=stored["digest"]) == stored["digest"]
    report = verify_run(log, rid, strict=True)
    assert report.ok and report.structural_ok and report.output_ok and report.activity_ok
    graph = load_run(log, rid)
    assert graph.log_format == GOLDEN_FORMAT
    # the hashes this version computes are the ones 0.1.0 declared in RUN_COMPLETED
    assert graph.hashes() == graph.completion["hashes"]
    assert graph.resumes == 0 and graph.interventions() == {}
    assert all(r.address is None for r in graph.nodes.values())


def test_golden_hybrid_contents_are_what_was_generated():
    log, run_ids = golden_log()
    g = load_run(log, run_ids["hybrid"])
    assert g.status == "partial" and g.terminal_id == "phi.g2"
    assert g.nodes["wm_04.g1"].state == NodeState.FAILED
    assert g.nodes["wm_04.g1"].error["reason"] == "non_finite_energy"
    assert g.nodes["phi.g2"].output["final_answer"] == 13
    assert g.world_cost() == g.billed_cost() == pytest.approx(5 * 0.002)
    cf = load_run(log, run_ids["counterfactual"])
    assert cf.run_info["counterfactual"]["source_run_id"] == run_ids["hybrid"]
    assert cf.run_info["counterfactual"]["source_digest"] == log.digest(run_ids["hybrid"])
    assert cf.nodes["prop_02.g0"].state == NodeState.REMOVED
    assert cf.billed_cost() == 0.0
    # world cost: four pinned proposals (0.002 each) + pinned verifiers (0) + the pure phi
    assert cf.world_cost() == pytest.approx(4 * 0.002)
    assert cf.world_cost("prop_00.g0") == pytest.approx(0.002) and cf.world_cost("prop_02.g0") == 0.0


def test_golden_phi_views_reevaluate_the_logged_phi():
    log, run_ids = golden_log()
    for name in ("hybrid", "counterfactual"):
        g = load_run(log, run_ids[name])
        view = PhiView.load(log, run_ids[name], g.terminal_id)  # raises PhiReplayMismatch otherwise
        assert view.full is not None and view.full_error is None
        assert view.selection().output["final_answer"] == g.nodes[g.terminal_id].output["final_answer"]
        assert view.full.output == g.nodes[g.terminal_id].output
    hybrid = PhiView.load(log, run_ids["hybrid"], "phi.g2")
    assert hybrid.excluded == {"wm_04.g1": "non_finite_energy"} and hybrid.n_valid == 4


def test_counterfactual_copy_on_the_golden_hybrid_source_verifies_and_matches_0_1_0():
    log, run_ids = golden_log()
    runner = hybrid_runner(log)  # proposer/verifier executors explode if called
    cf = runner.counterfactual(run_ids["hybrid"], remove=["prop_02.g0"], pinned_mode="copy")
    assert cf.replay.ok and verify_run(log, cf.run_id, strict=True).ok
    assert cf.graph.log_format == LOG_FORMAT
    assert cf.graph.run_info["counterfactual"]["source_digest"] == log.digest(run_ids["hybrid"])
    old = load_run(log, run_ids["counterfactual"])
    # the new version's counterfactual world equals the one 0.1.0 computed (pinned replay)
    for nid, rec in old.nodes.items():
        new = cf.graph.nodes[nid]
        assert cf.graph.state_of(nid) == old.state_of(nid), nid
        assert dumps_tree(new.output) == dumps_tree(rec.output), nid
    assert cf.graph.world_cost() == pytest.approx(old.world_cost()) == pytest.approx(4 * 0.002)
    # the golden source itself is untouched by being used as a source
    assert log.digest(run_ids["hybrid"]) == load_golden()["runs"]["hybrid"]["digest"]


def test_counterfactual_copy_on_the_golden_counterfactual_and_refinement_sources():
    log, run_ids = golden_log()
    chained = hybrid_runner(log).counterfactual(
        run_ids["counterfactual"], remove=["prop_03.g0"], pinned_mode="copy")
    assert chained.replay.ok
    assert chained.graph.nodes["prop_02.g0"].state == NodeState.REMOVED  # inherited
    assert chained.graph.nodes["prop_03.g0"].state == NodeState.REMOVED
    assert chained.graph.nodes["phi.g2"].output["final_answer"] == 5

    calls: list = []
    refine = Runner(log, refinement_registry({0: 0, 1: 2, 2: 1}, calls), run_seed=7)
    src = load_run(log, run_ids["refinement"])
    target = "solver_0.g0"
    cf = refine.counterfactual(
        run_ids["refinement"], replace_outputs={target: {"answer": 99, "rev": 0}}, pinned_mode="copy")
    assert cf.replay.ok and calls == []  # no model call: the cone holds only pure nodes
    phi = cf.graph.terminal_id
    assert phi == src.terminal_id
    assert cf.graph.nodes[phi].output["answers"]["checker_0.g1"] == 99
    untouched = {k: v for k, v in cf.graph.nodes[phi].output["answers"].items() if k != "checker_0.g1"}
    assert untouched == {k: v for k, v in src.nodes[phi].output["answers"].items() if k != "checker_0.g1"}


def test_golden_logs_refold_incrementally_and_reject_new_events_after_close():
    """A ``jepadag.log/1`` run keeps the 0.1.0 contract: an ``ext:`` annotation appended
    after completion is counted and ignored (the run verifies with unchanged hashes and
    still serves as a source); any graph event after the close is refused."""
    from jepadag.graph import GraphError

    log, run_ids = golden_log()
    rid = run_ids["refinement"]
    g = Graph.replay(log.read(rid))
    assert g.completion is not None and g.log_format == "jepadag.log/1"
    hashes = g.hashes()
    log.append(rid, "ext:note", None, {"text": "late"})
    annotated = Graph.replay(log.read(rid))
    assert annotated.hashes() == hashes and annotated.events_applied == g.events_applied + 1
    report = verify_run(log, rid)
    assert report.ok and report.problems == ()
    assert load_run(log, rid).hashes() == hashes  # counts as closed
    calls: list = []
    cf = Runner(log, refinement_registry({0: 0, 1: 2, 2: 1}, calls), run_seed=7).counterfactual(
        rid, replace_outputs={"solver_0.g0": {"answer": 99, "rev": 0}}, pinned_mode="copy")
    assert cf.replay.ok and verify_run(log, cf.run_id, sources=True).ok
    log.append(rid, "NODE_CREATED", "late.g0", {"key": "late", "kind": "k", "generation": 0, "inputs": [],
                                                 "params": {}, "allow_failed_inputs": False, "creator": None})
    with pytest.raises(GraphError, match="after the run closed"):
        Graph.replay(log.read(rid))

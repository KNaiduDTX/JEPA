"""Hybrid replay and counterfactual invariants: T2.1 (verifier recorded and replayed, zero
recompute), T2.3 (phi purity over all 31 coalitions with exploding executors), T2.9
(deterministic order), T1.8 (curated counterfactual: only the cone re-executes, pins
logged, replays free) and the T1.12 equivalent (no orphan contributors at a join)."""

from __future__ import annotations

import json
import random
from itertools import combinations

import pytest

from jepadag.activities import Context
from jepadag.canonical import canonical_dumps, roundtrip
from jepadag.graph import JoinSpec, NodeSpec
from jepadag.hybrid import (
    PhiExecutor,
    PhiReplayMismatch,
    PhiView,
    ProposerExecutor,
    ValidityFilter,
    VerifierExecutor,
    build_s1s2,
    reevaluate_phi,
)
from jepadag.log import EventType, MemoryLog, SQLiteLog
from jepadag.runner import ExecutionResult, Runner, load_run, verify_run
from jepadag.selectors import (
    Candidate,
    EnergyAnchored,
    MajorityVote,
    SelectorIdentityMismatch,
    SelectorRegistry,
    UnknownSelector,
)

from ._hybrid_fixtures import (
    CHECKPOINT,
    PROPOSAL_COST,
    EnergyTable,
    PlantedProposer,
    count_events,
    events_of,
    exploding,
    ids,
    run_s1s2,
    standard_validity,
)

HERO = [5, 5, 13, 13, 7]
HERO_E = {5: 0.9, 13: 0.2, 7: 0.8}
WM = ids("wm", 5, 1)
PROP = ids("prop", 5, 0)


def hero(**kw):
    return run_s1s2(HERO, HERO_E, EnergyAnchored(margin=0.5), validity=standard_validity(), **kw)


# ----------------------------------------------------------------------------- T2.1


def test_t21a_verifier_failing_after_record_replays_on_retry_without_recompute():
    energy = EnergyTable(HERO_E)
    inner = VerifierExecutor(energy, checkpoint=CHECKPOINT)

    def flaky(ctx: Context) -> dict:
        out = inner(ctx)
        if ctx.key == "wm_02" and ctx.attempt == 1:
            raise RuntimeError("transient failure after the energy was recorded")
        return out

    run = run_s1s2(HERO, energy, EnergyAnchored(margin=0.5), validity=standard_validity(),
                   overrides={"wm": flaky}, max_retries=1)
    res = run.result
    assert res.status == "completed" and res.terminal_output["final_answer"] == 13
    assert res.graph.nodes["wm_02.g1"].attempts == 2
    assert energy.calls == {5: 2, 13: 2, 7: 1}  # one real call per verifier node, retry included
    assert count_events(run.log, run.run_id, EventType.ACTIVITY_RECORDED, "wm_02.g1") == 1
    (replay,) = [e for e in events_of(run.log, run.run_id, EventType.ACTIVITY_REPLAYED) if e.node_id == "wm_02.g1"]
    assert replay.payload["cost"] == 0.0 and replay.payload["attempt"] == 2
    assert verify_run(run.log, run.run_id).ok


def test_t21b_counterfactual_recomputes_only_the_resampled_lineage():
    run = hero()
    src = run.result
    before_p, before_v = run.proposer.total, run.verifier.total
    cf = run.runner.counterfactual(src.run_id, resample=("prop_00.g0",))
    assert cf.cone == {"prop_00.g0", "wm_00.g1", "phi.g2"}
    assert run.proposer.total - before_p == 1 and run.proposer.calls[0] == 2
    assert run.verifier.total - before_v == 1  # only wm_00 re-scored
    assert cf.calls.fresh == {"prop_00.g0": 1, "wm_00.g1": 1}
    for nid in WM[1:]:
        assert canonical_dumps(cf.outputs[nid]) == canonical_dumps(src.outputs[nid])
        assert cf.graph.nodes[nid].origin == "pinned_replay" and cf.graph.billed_cost(nid) == 0.0
    assert count_events(run.log, cf.run_id, EventType.ACTIVITY_PINNED) == 8  # prop_01..04 + wm_01..04
    assert cf.terminal_output == src.terminal_output
    assert verify_run(run.log, cf.run_id).ok


def test_t21c_whole_run_replays_from_the_log_with_zero_calls(tmp_path):
    log = SQLiteLog(str(tmp_path / "hybrid.db"))
    run = hero(log=log)
    calls = (run.proposer.total, run.verifier.total)
    graph = load_run(log, run.run_id)  # pure fold, no executor
    assert graph.hashes() == run.result.graph.hashes()
    assert {n: canonical_dumps(o) for n, o in graph.outputs().items()} == {
        n: canonical_dumps(o) for n, o in run.result.outputs.items()}
    assert (run.proposer.total, run.verifier.total) == calls
    assert graph.billed_cost() == pytest.approx(5 * PROPOSAL_COST)
    log.close()


# ----------------------------------------------------------------------------- T2.3


def test_t23_phi_purity_over_all_31_coalitions_with_exploding_executors():
    run = hero()
    src = run.result
    phi_id = "phi.g2"
    logged = src.graph.nodes[phi_id].output
    # a runner whose model executors explode: re-evaluation must never reach them
    Runner(run.log, {"prop": exploding, "wm": exploding, "phi": run.phi})
    calls = (run.proposer.total, run.verifier.total)
    registry = SelectorRegistry([EnergyAnchored(margin=0.5)])
    view = PhiView.load(run.log, src.run_id, phi_id, registry=registry)
    winners = {}
    for size in range(1, 6):
        for coalition in combinations(WM, size):
            ev = view.evaluate(coalition)
            winners[coalition] = ev.selection.chosen_id
            # permutation invariance: any candidate order gives the same selection
            cands = [Candidate(c, src.output(c)) for c in coalition]
            random.Random(size).shuffle(cands)
            assert view.selector.select(cands).basis == ev.selection.basis
            # JSON round-trip invariance
            rt = [Candidate(c.id, roundtrip(json.loads(json.dumps(c.output)))) for c in cands]
            assert view.selector.select(rt).chosen_id == ev.selection.chosen_id
    assert len(winners) == 31
    assert (run.proposer.total, run.verifier.total) == calls  # zero model calls
    full = view.evaluate(WM)
    assert canonical_dumps(full.output) == canonical_dumps(logged)  # byte-identical to the log
    assert reevaluate_phi(run.log, src.run_id, phi_id, WM, registry).chosen_id == "wm_02.g1"
    # the same purity through the executor entry point, from a sealed offline context
    ctx = Context.from_graph(load_run(run.log, src.run_id), phi_id)
    assert canonical_dumps(run.phi(ctx)) == canonical_dumps(logged)


def test_t23_reevaluation_agrees_with_counterfactual_removal():
    run = hero()
    src = run.result
    guard = Runner(run.log, {"prop": exploding, "wm": exploding, "phi": run.phi})
    for coalition in (("wm_00.g1", "wm_01.g1"), ("wm_00.g1", "wm_04.g1"), ("wm_01.g1", "wm_03.g1", "wm_04.g1")):
        removed = sorted(set(WM) - set(coalition))
        cf = guard.counterfactual(src.run_id, remove=removed, pinned_mode="copy")
        offline = reevaluate_phi(run.log, src.run_id, "phi.g2", coalition)
        assert cf.terminal_output["selected_from"] == offline.chosen_id
        assert cf.terminal_output["phi"]["validity"]["excluded"] == {r: "removed" for r in removed}


def test_reevaluation_resolves_by_identity_and_refuses_mismatches():
    run = hero()
    src = run.result
    with pytest.raises(UnknownSelector):
        reevaluate_phi(run.log, src.run_id, "phi.g2", WM, SelectorRegistry([EnergyAnchored(margin=0.4)]))
    with pytest.raises(ValueError):
        reevaluate_phi(run.log, src.run_id, "phi.g2", ["prop_00.g0"])  # not a phi input
    with pytest.raises(ValueError):
        reevaluate_phi(run.log, src.run_id, "phi.g9", WM)


def test_reevaluation_refuses_a_log_whose_phi_was_not_produced_by_its_declared_policy():
    # The declared policy says margin 0.5, but forge a log where the phi chose the anchor.
    run = hero()
    forged = MemoryLog()
    for e in run.log.read(run.run_id):
        payload = e.payload
        if e.type == EventType.NODE_COMPLETED and e.node_id == "phi.g2":
            payload = json.loads(json.dumps(payload))
            payload["output"]["selected_from"] = "wm_00.g1"
        forged.append(run.run_id, e.type, e.node_id, payload)
    with pytest.raises(PhiReplayMismatch):
        PhiView.load(forged, run.run_id, "phi.g2", verify=False)


def test_params_and_output_descriptors_must_agree():
    run = hero()
    forged = MemoryLog()
    for e in run.log.read(run.run_id):
        payload = e.payload
        if e.type == EventType.NODE_CREATED and e.node_id == "phi.g2":
            payload = json.loads(json.dumps(payload))
            payload["params"]["selector"]["params"]["margin"] = 0.25
        forged.append(run.run_id, e.type, e.node_id, payload)
    with pytest.raises(SelectorIdentityMismatch):
        PhiView.load(forged, run.run_id, "phi.g2", verify=False)


# ----------------------------------------------------------------------------- T2.9


def test_t29_execution_order_is_deterministic_and_independent_of_spec_order():
    a, b = hero(), hero()
    assert a.result.digest == b.result.digest and a.run_id == b.run_id
    specs = build_s1s2(5, proposer_kind="prop", verifier_kind="wm", selector=a.phi)
    shuffled = list(specs)
    random.Random(7).shuffle(shuffled)
    log = MemoryLog()
    runner = Runner(log, {
        "prop": ProposerExecutor(PlantedProposer(HERO), cost=PROPOSAL_COST),
        "wm": VerifierExecutor(EnergyTable(HERO_E), checkpoint=CHECKPOINT),
        "phi": a.phi,
    })
    c = runner.run(shuffled)
    assert c.graph.hashes() == a.result.graph.hashes()  # structure, outputs and activities identical
    assert canonical_dumps(c.terminal_output) == canonical_dumps(a.result.terminal_output)
    started = [e.node_id for e in events_of(log, c.run_id, EventType.NODE_STARTED)]
    assert started == PROP + WM + ["phi.g2"]  # (generation, natural key) order


# ----------------------------------------------------------------------------- T1.8


def test_t18_curated_counterfactual_in_an_s1s2_graph():
    """[17,17,17,42,42] merged by score-free majority gives 17; re-executing prop_00 with a
    model that answers 42 moves the answer to 42 while every non-descendant replays from its
    logged pins for free."""
    energy = {17: 0.5, 42: 0.5}
    run = run_s1s2([17, 17, 17, 42, 42], energy, MajorityVote(), validity=standard_validity())
    src = run.result
    assert src.terminal_output["final_answer"] == 17
    chat42 = PlantedProposer([42])
    replacement = ProposerExecutor(lambda req: chat42({"params": {"index": 0}}), cost=PROPOSAL_COST)
    before_p, before_v = run.proposer.total, run.verifier.total
    cf = run.runner.counterfactual(src.run_id, replace_executors={"prop_00.g0": replacement})
    assert cf.cone == {"prop_00.g0", "wm_00.g1", "phi.g2"}
    assert cf.terminal_output["final_answer"] == 42  # 17 -> 42
    assert chat42.total == 1 and run.proposer.total == before_p  # exactly one new model call
    assert run.verifier.total == before_v + 1  # wm_00 re-scores the new proposal
    assert count_events(run.log, cf.run_id, EventType.ACTIVITY_RECORDED) == 2
    assert cf.calls.fresh == {"prop_00.g0": 1, "wm_00.g1": 1}
    for e in events_of(run.log, cf.run_id, EventType.ACTIVITY_REPLAYED):
        assert e.payload["cost"] == 0.0 and e.payload["origin"] == "pinned"
    assert cf.graph.billed_cost() == pytest.approx(PROPOSAL_COST)  # only the cone is billed
    for nid in src.graph.nodes:
        if nid not in cf.cone:
            assert canonical_dumps(cf.outputs[nid]) == canonical_dumps(src.outputs[nid])
            assert cf.graph.billed_cost(nid) == 0.0
    pinned = {(e.node_id, e.payload["key"]) for e in events_of(run.log, cf.run_id, EventType.ACTIVITY_PINNED)}
    expected = {(n, k) for n in src.graph.nodes if n not in cf.cone for k in src.graph.activities.get(n, {})}
    assert pinned == expected and len(pinned) == 8  # the counterfactual log carries its pins
    assert verify_run(run.log, cf.run_id).ok
    # the counterfactual is itself an attributable phi: re-evaluate it offline
    assert reevaluate_phi(run.log, cf.run_id, "phi.g2", WM).basis["votes"] == {"42": 3, "17": 2}


# ----------------------------------------------------------------------------- T1.12


def _refinement_registry(depth: dict[int, int], model_calls: list):
    def solver(ctx):
        lineage, rev = ctx.params["lineage"], ctx.params["rev"]
        answer = ctx.record("llm", {"lineage": lineage, "rev": rev},
                            lambda: model_calls.append((lineage, rev)) or f"{lineage}-{rev}")
        return {"final_answer": answer, "rev": rev}

    def checker(ctx):
        (sol,) = ctx.inputs.values()
        lineage = ctx.params["lineage"]
        if sol["rev"] < depth[lineage]:
            return ExecutionResult(
                output={"verdict": "reject", "final_answer": sol["final_answer"]},
                add_nodes=(
                    NodeSpec(f"solver_{lineage}", "solver", inputs=(ctx.node_id,),
                             params={"lineage": lineage, "rev": sol["rev"] + 1}),
                    NodeSpec(f"checker_{lineage}", "checker", inputs=(f"solver_{lineage}",),
                             params={"lineage": lineage}),
                ),
            )
        return {"verdict": "accept", "final_answer": sol["final_answer"]}

    return {"solver": solver, "checker": checker}


def test_t112_join_wires_every_lineage_final_contributor_no_orphans():
    depth = {0: 3, 1: 0, 2: 1, 3: 2}
    model_calls: list = []
    phi = PhiExecutor(MajorityVote(), ValidityFilter(required_fields=("final_answer",)))
    registry = {**_refinement_registry(depth, model_calls), "phi": phi}
    seeds = []
    for i in depth:
        seeds.append(NodeSpec(f"solver_{i}", "solver", params={"lineage": i, "rev": 0}))
        seeds.append(NodeSpec(f"checker_{i}", "checker", inputs=(f"solver_{i}",), params={"lineage": i}))
    seeds.append(JoinSpec("phi", "phi", join_keys=tuple(f"checker_{i}" for i in depth),
                          params=phi.node_params, allow_failed_inputs=True))
    log = MemoryLog()
    res = Runner(log, registry).run(seeds)
    g = res.graph
    assert res.status == "completed" and len(model_calls) == sum(d + 1 for d in depth.values())
    phi_id = res.terminal_id
    finals = {g.latest(f"checker_{i}") for i in depth}
    assert finals == {"checker_0.g7", "checker_1.g1", "checker_2.g3", "checker_3.g5"}
    assert set(g.nodes[phi_id].inputs) == finals  # every lineage contributes its final generation
    # no orphan: every accepting checker (a lineage end) is wired into the join, and nothing else is
    accepting = {n for n, r in g.nodes.items() if r.kind == "checker" and r.output["verdict"] == "accept"}
    assert accepting == finals
    out = res.terminal_output
    assert out["phi"]["validity"]["valid"] == sorted(finals, key=lambda n: (n.split(".")[0], n))
    assert out["phi"]["validity"]["n_valid"] == 4 and out["phi"]["validity"]["excluded"] == {}
    assert out["phi"]["basis"]["votes"] == {"0-3": 1, "1-0": 1, "2-1": 1, "3-2": 1}
    assert split_gen(phi_id) == max(split_gen(f) for f in finals) + 1
    assert reevaluate_phi(log, res.run_id, phi_id, None).chosen_id == out["selected_from"]


def split_gen(node_id: str) -> int:
    return int(node_id.rsplit(".g", 1)[1])

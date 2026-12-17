"""WP2 runner features on an S1/S2 hybrid graph: System-2 ablations addressed by kind and
by logical address, an effect table that refuses to re-fire the System-1 model, and a
per-lineage reseed.  The graph is the ``build_s1s2`` fan-out (S1 proposers, S2 verifiers,
phi); it does not grow, so these tests show the targets on a static graph -- the loops and
re-created nodes are covered by ``test_core_targets``."""

from __future__ import annotations

import pytest

from jepadag.graph import NodeState
from jepadag.log import EventType
from jepadag.runner import CounterfactualViolation, Runner, Target, verify_run

from ._hybrid_fixtures import events_of
from .test_s1s2_wp1_fold_primitives import PLANS, run_hybrid

WM = [f"wm_{i:02d}.g1" for i in range(len(PLANS))]
PROP = [f"prop_{i:02d}.g0" for i in range(len(PLANS))]


def test_address_target_equals_the_id_target_it_resolves_to():
    log, runner, src, proposer, verifier = run_hybrid()
    by_id = runner.counterfactual(src.run_id, remove=["prop_02.g0"], pinned_mode="copy")
    by_address = runner.counterfactual(src.run_id, remove=[Target.address(["s1", 2])], pinned_mode="copy")
    assert by_address.outputs == by_id.outputs and by_address.cone == by_id.cone
    assert by_address.graph.output_hash() == by_id.graph.output_hash()
    (record,) = by_address.interventions
    assert record == {"op": "remove", "target": {"by": "address", "value": ["s1", 2]},
                      "source_ids": ["prop_02.g0"], "bound_ids": ["prop_02.g0"], "status": "applied"}
    spec = by_address.graph.run_info["counterfactual"]
    assert spec["remove"] == [] and spec["affected"] == ["prop_02.g0"]
    assert verify_run(log, by_address.run_id, strict=True, sources=True).ok


def test_system_2_blind_in_every_lineage_is_one_logged_kind_target():
    log, runner, src, proposer, verifier = run_hybrid()
    calls = verifier.total

    def blind_verifier(ctx):
        (proposal,) = ctx.completed_inputs().values()
        return {**proposal, "energy": 0.5}

    cf = runner.counterfactual(src.run_id, replace_executors={Target.kind("wm"): blind_verifier})
    assert verifier.total == calls and proposer.total == len(PLANS)  # no real S1 or S2 call
    assert all(cf.output(n)["energy"] == 0.5 for n in WM)
    bound = [e.node_id for e in events_of(log, cf.run_id, EventType.INTERVENTION_BOUND)]
    assert sorted(bound) == WM
    (entry,) = cf.graph.run_info["counterfactual"]["targets"]
    assert entry["target"] == {"by": "kind", "value": "wm"} and entry["source_ids"] == WM
    assert entry["executor"].endswith("blind_verifier")
    assert cf.interventions[0]["bound_ids"] == WM and cf.interventions[0]["status"] == "applied"
    # with S2 uninformative, phi no longer picks the low-energy plan the source picked
    assert src.terminal_output["final_answer"] == 13
    assert cf.terminal_output["final_answer"] != 13
    assert verify_run(log, cf.run_id, strict=True).ok


def test_system_2_absent_in_every_lineage():
    log, runner, src, proposer, verifier = run_hybrid()
    cf = runner.counterfactual(src.run_id, remove=[Target.kind("wm")], pinned_mode="copy")
    assert all(cf.graph.nodes[n].state == NodeState.REMOVED for n in WM)
    assert cf.interventions[0]["bound_ids"] == WM and cf.calls.total_fresh == 0
    assert verify_run(log, cf.run_id, strict=True).ok


def test_effect_table_refuses_to_refire_system_1_and_allows_the_declared_opt_in():
    log, runner, src, proposer, verifier = run_hybrid()
    kind = runner.registry["prop"].activity_kind
    hosted = Runner(log, runner.registry, effects={kind: "irreproducible"})
    with pytest.raises(CounterfactualViolation, match="irreproducible"):
        hosted.counterfactual(src.run_id, resample=["prop_01.g0"], run_id="cf")
    assert proposer.total == len(PLANS) and not log.has_run("cf")
    # do(prop_01 = x) and removing it never call the model: allowed
    forced = dict(src.output("prop_01.g0"), final_answer=7)
    cf = hosted.counterfactual(src.run_id, replace_outputs={Target.address(["s1", 1]): forced})
    assert proposer.total == len(PLANS) and cf.calls.fresh == {"wm_01.g1": 1}
    assert cf.graph.run_info["effects"] == {kind: "irreproducible"}
    cf = hosted.counterfactual(src.run_id, resample=["prop_01.g0"], allow_effects=("irreproducible",))
    assert proposer.total == len(PLANS) + 1
    assert cf.graph.run_info["counterfactual"]["allow_effects"] == ["irreproducible"]


def test_one_lineage_can_be_reseeded_while_the_others_keep_their_pins():
    log, runner, src, proposer, verifier = run_hybrid()
    cf = runner.counterfactual(src.run_id, resample_seeds={Target.address(["s1", 3]): 1234})
    assert cf.graph.nodes["prop_03.g0"].seed == 1234
    assert cf.calls.fresh == {"prop_03.g0": 1, "wm_03.g1": 1}
    assert cf.calls.pinned_executions.keys() >= {"prop_00.g0", "wm_00.g1"}
    assert cf.graph.run_info["run_seed"] == src.graph.run_info["run_seed"]
    assert cf.outputs == src.outputs  # the planted proposer does not draw from the seed

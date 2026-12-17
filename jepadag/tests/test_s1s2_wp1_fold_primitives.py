"""The WP1 fold primitives on an S1/S2 hybrid graph run by the (unmodified) runner: logical
addresses on proposer/verifier/phi nodes, world cost of a counterfactual, and declared
effects on System-1 / System-2 activities.  Runner-side use of these primitives (binding
interventions by address, refusing effects, write-through logging) is not tested here: this
module only checks what the fold and the context provide."""

from __future__ import annotations

from dataclasses import replace

import pytest

from jepadag.activities import NON_REEXECUTABLE_EFFECTS, Context, EffectRefused
from jepadag.graph import NodeState
from jepadag.hybrid import PhiExecutor, PhiView, VerifierExecutor, build_s1s2
from jepadag.log import MemoryLog
from jepadag.runner import Runner, verify_run
from jepadag.selectors import EnergyAnchored

from ._hybrid_fixtures import CHECKPOINT, PROPOSAL_COST, EnergyTable, PlantedProposer, standard_validity
from jepadag.hybrid import ProposerExecutor

PLANS = [5, 5, 13, 13, 7]
ENERGY = {5: 0.9, 13: 0.2, 7: 0.8}


def addressed_specs(phi):
    """build_s1s2 specs with a logical address per node: ["s1", i], ["s2", i], ["phi"]."""
    out = []
    for spec in build_s1s2(len(PLANS), proposer_kind="prop", verifier_kind="wm", selector=phi):
        if spec.key.startswith("prop_"):
            out.append(replace(spec, address=["s1", spec.params["index"]]))
        elif spec.key.startswith("wm_"):
            out.append(replace(spec, address=["s2", spec.params["index"]]))
        else:
            out.append(replace(spec, address=["phi"]))
    return out


def run_hybrid(addressed=True):
    log = MemoryLog()
    proposer, verifier = PlantedProposer(PLANS), EnergyTable(ENERGY)
    phi = PhiExecutor(EnergyAnchored(margin=0.5), standard_validity())
    runner = Runner(log, {"prop": ProposerExecutor(proposer, cost=PROPOSAL_COST),
                          "wm": VerifierExecutor(verifier, checkpoint=CHECKPOINT), "phi": phi})
    specs = addressed_specs(phi) if addressed else build_s1s2(
        len(PLANS), proposer_kind="prop", verifier_kind="wm", selector=phi)
    return log, runner, runner.run(specs, run_id="hybrid"), proposer, verifier


def test_addresses_do_not_change_what_the_hybrid_computes():
    _, _, plain, _, _ = run_hybrid(addressed=False)
    log, _, addressed, _, _ = run_hybrid()
    assert addressed.replay.ok and verify_run(log, addressed.run_id, strict=True).ok
    assert addressed.outputs == plain.outputs
    assert addressed.graph.output_hash() == plain.graph.output_hash()
    assert addressed.graph.activity_hash() == plain.graph.activity_hash()
    assert addressed.graph.structural_hash() != plain.graph.structural_hash()  # addresses are hashed
    assert addressed.digest != plain.digest
    g = addressed.graph
    assert [g.by_address(["s1", i]) for i in range(5)] == [f"prop_{i:02d}.g0" for i in range(5)]
    assert [g.by_address(["s2", i]) for i in range(5)] == [f"wm_{i:02d}.g1" for i in range(5)]
    assert g.by_address(["phi"]) == "phi.g2" == g.terminal_id
    assert g.by_address(["s2", 5]) is None
    assert PhiView.load(log, addressed.run_id, g.by_address(["phi"])).n_valid == 5


def test_a_lineage_resolved_by_address_can_be_removed_and_world_cost_counts_the_rest():
    log, runner, src, proposer, verifier = run_hybrid()
    target = src.graph.by_address(["s1", 2])
    calls_before = (proposer.total, verifier.total)
    cf = runner.counterfactual(src.run_id, remove=[target], pinned_mode="copy")
    assert cf.replay.ok and (proposer.total, verifier.total) == calls_before
    assert cf.graph.nodes[cf.graph.by_address(["s1", 2])].state == NodeState.REMOVED
    assert cf.graph.state_of(cf.graph.by_address(["s2", 2])) == NodeState.BLOCKED
    assert cf.graph.by_address(["phi"]) == src.graph.by_address(["phi"])  # same logical node
    assert src.graph.world_cost() == src.graph.billed_cost() == pytest.approx(5 * PROPOSAL_COST)
    assert cf.graph.billed_cost() == 0.0
    assert cf.graph.world_cost() == pytest.approx(4 * PROPOSAL_COST)
    assert cf.graph.world_cost(target) == 0.0


def test_declared_effects_and_numerics_on_s1_and_s2_activities_survive_the_run():
    def proposer(ctx):
        plan = ctx.record("llm", {"params": ctx.params}, lambda: PLANS[ctx.params["index"]],
                          cost=PROPOSAL_COST, effect="stochastic")
        return {"final_answer": plan}

    def verifier(ctx):
        (proposal,) = ctx.completed_inputs().values()
        energy = ctx.record("wm_energy", {"plan": proposal["final_answer"]},
                            lambda: ENERGY[proposal["final_answer"]],
                            fingerprint={"checkpoint": CHECKPOINT}, effect="deterministic",
                            numerics={"threads": 1, "kernel": "math", "batch": 1})
        return {**proposal, "energy": energy}

    log = MemoryLog()
    phi = PhiExecutor(EnergyAnchored(margin=0.5), standard_validity())
    runner = Runner(log, {"prop": proposer, "wm": verifier, "phi": phi})
    res = runner.run(addressed_specs(phi))
    assert res.replay.ok and res.terminal_output["final_answer"] == 13
    effects = {n: [a.effect for a in acts.values()] for n, acts in res.graph.activities.items()}
    assert effects["prop_00.g0"] == ["stochastic"] and effects["wm_00.g1"] == ["deterministic"]
    (wm_act,) = res.graph.activities["wm_03.g1"].values()
    assert wm_act.numerics == {"threads": 1, "kernel": "math", "batch": 1}
    # offline re-evaluation replays the declared activity and keeps the address
    ctx = Context.from_graph(res.graph, "wm_03.g1")
    assert ctx.address == ["s2", 3] and verifier(ctx)["energy"] == 0.2
    # a counterfactual of the declared run still verifies (pins are found by identity)
    cf = runner.counterfactual(res.run_id, remove=["prop_04.g0"], pinned_mode="replay")
    assert cf.replay.ok and cf.terminal_output["final_answer"] == res.terminal_output["final_answer"] == 13
    pinned = next(iter(cf.graph.activities["wm_03.g1"].values()))
    assert pinned.origin == "pinned" and cf.graph.nodes["wm_03.g1"].origin == "pinned_replay"


def test_a_guard_policy_can_refuse_non_reexecutable_s2_environment_steps():
    """The hook a runner needs to fail closed on actuating world-model/environment steps."""
    fired = []

    def guard(kind, effect, node_id):
        if effect in NON_REEXECUTABLE_EFFECTS:
            raise EffectRefused(node_id, kind, effect)

    ctx = Context(run_id="r", node_id="env_2.g8", key="env_2", kind="env", generation=8, params={},
                  inputs={}, run_seed=0, attempt=1, guard=guard,
                  default_effects={"env_step": "actuating", "wm_rollout": "deterministic"})
    assert ctx.record("wm_rollout", {"plan": 13}, lambda: 0.2) == 0.2  # simulated: allowed
    with pytest.raises(EffectRefused) as exc:
        ctx.record("env_step", {"action": "grasp"}, lambda: fired.append(1))
    assert fired == [] and ctx.refused is exc.value and exc.value.node_id == "env_2.g8"
    assert [p["kind"] for _, p in ctx.events] == ["wm_rollout"]

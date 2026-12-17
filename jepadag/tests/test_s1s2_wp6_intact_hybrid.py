"""The hardened INTACT adapter inside an S1/S2 hybrid, end to end.

One actor call (System 1) feeds a pool of pure noise samples; a registered
:class:`ModelHandle` scores each sample (System 2); ``GuardedSelect`` merges.  The merge
game over the recorded pool is then attributed three ways -- closed form, enumeration and
re-execution -- with zero further model calls.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

torch = pytest.importorskip("torch")

from jepadag.adapters.intact import (  # noqa: E402
    GuardedSelect,
    InfoSources,
    IntactPlanNoiseExecutor,
    IntactProposerExecutor,
    IntactVerifierExecutor,
    ModelHandle,
    ModelStore,
    per_env_energy,
    sdpa_context,
    tiny_info,
    tiny_intact,
)
from jepadag.games import Absent, CounterfactualGame  # noqa: E402
from jepadag.graph import NodeSpec  # noqa: E402
from jepadag.hybrid import NonSeparableGame, PhiExecutor, PhiView, ValidityFilter, phi_game  # noqa: E402
from jepadag.log import EventType, MemoryLog  # noqa: E402
from jepadag.runner import Runner, Target, verify_run  # noqa: E402

K = 6  # the reference plan plus five noise samples


def _emit(ctx) -> dict:
    return dict(ctx.params)


def _hybrid(selector=None):
    model = tiny_intact(11)
    handle = ModelHandle(model)
    store = ModelStore()
    ref = store.register(handle)
    env_info = tiny_info(111, batch=1)
    subgoal = tiny_info(211, batch=1)["goal"]
    sources = InfoSources(pixels=("env", "info.pixels"), goal=("high", "subgoal"),
                          action=("env", "info.action"))
    actor = IntactProposerExecutor(handle, horizon=4, sources=sources, echo_info=True)
    scorer = IntactVerifierExecutor(model_input="train", models=store)
    phi = PhiExecutor(selector or GuardedSelect(), ValidityFilter(finite_fields=("energy",)))
    runner = Runner(MemoryLog(), {
        "emit": _emit, "act": actor, "noise": IntactPlanNoiseExecutor(noise_std=0.5, echo_info=True),
        "copy": IntactPlanNoiseExecutor(noise_std=0.0, echo_info=True), "wm": scorer, "phi": phi,
    }, run_seed=17)
    specs = [
        NodeSpec("env", "emit", params={"info": env_info}),
        NodeSpec("high", "emit", params={"subgoal": subgoal}),
        NodeSpec("train", "emit", params={"model_ref": ref}),
        NodeSpec("act", "act", inputs=("env", "high"), params={"anchor": True}),
    ]
    specs += [NodeSpec(f"s{i}", "noise", inputs=("act",), params={"noise_material": i},
                       address=["sample", i]) for i in range(1, K)]
    specs += [NodeSpec("wm0", "wm", inputs=("act", "train"), address=["s2", 0])]
    specs += [NodeSpec(f"wm{i}", "wm", inputs=(f"s{i}", "train"), address=["s2", i]) for i in range(1, K)]
    specs.append(NodeSpec("phi", "phi", inputs=tuple(f"wm{i}" for i in range(K)),
                          params=phi.node_params, allow_failed_inputs=True))
    composed = {"pixels": env_info["pixels"], "goal": subgoal, "action": env_info["action"]}
    return model, handle, actor, scorer, runner, specs, composed


def test_one_actor_call_feeds_a_scored_pool_and_the_merge_is_never_worse_than_the_reference():
    model, handle, actor, scorer, runner, specs, composed = _hybrid()
    result = runner.run(specs)
    assert result.status == "completed" and result.replay.ok
    assert verify_run(runner.log, result.run_id, strict=True).ok
    kinds = [e.payload["kind"] for e in runner.log.read(result.run_id)
             if e.type == EventType.ACTIVITY_RECORDED]
    assert kinds.count("intact.direct_plan") == 1 and kinds.count("intact.energy") == K
    assert actor.model_calls == 1 and scorer.model_calls == K
    assert handle.verifications == 1  # one full hash for the whole run (plus registration)

    phi = result.terminal_output["phi"]
    energies = phi["basis"]["energies"]
    reference_id = result.graph.by_address(["s2", 0])
    assert phi["basis"]["anchor"] == reference_id
    chosen = result.terminal_output["selected_from"]
    assert energies[chosen] <= energies[reference_id]
    assert energies[chosen] == min(energies.values())  # margin 0: the pool minimum wins
    # Every recorded energy is the energy of the model the graph carried, for the composed
    # observation (current pixels, the slow level's subgoal).
    with sdpa_context("math"):
        for i in (0, 3):
            node = result.output(f"wm{i}.g{2 if i == 0 else 3}")
            assert node["energy"] == float(per_env_energy(model, composed, node["plan"])[0])
            assert node["model_input"] == "train.g0" and node["checkpoint"] == handle.checkpoint


def test_the_recorded_pool_is_attributed_exactly_with_zero_model_calls():
    _, _, actor, scorer, runner, specs, _ = _hybrid()
    result = runner.run(specs)
    phi_id = result.terminal_id
    gold = result.terminal_output["plan_sha256"]  # "correct" = the plan the full merge chose
    calls = (actor.model_calls, scorer.model_calls)

    # The samples share the actor call (and every verifier the model input), so the pool
    # is not separable into independent proposals: the default refuses, and the game that
    # IS exact here is the declared direct-effect game over the merge inputs.
    with pytest.raises(NonSeparableGame, match="act.g1"):
        phi_game(runner.log, result.run_id, phi_id, gold)
    game = phi_game(runner.log, result.run_id, phi_id, gold, semantics="pin")
    closed = game.shapley(method="closed_form")
    assert closed == game.shapley(method="enumerate")
    assert all(isinstance(v, Fraction) for v in closed.values()) and sum(closed.values()) == 1
    chosen = result.terminal_output["selected_from"]
    assert closed[chosen] == max(closed.values()) > 0

    # The same vector by re-execution: each merge input removed in a verified run.
    players = {wm: Absent.remove(wm) for wm in game.players}
    reexec = CounterfactualGame(runner, result.run_id, players,
                                value=lambda r: int(r.terminal_output["plan_sha256"] == gold),
                                on_failure=0)
    assert reexec.shapley() == closed
    report = reexec.report()
    assert report["regime"] == "exact" and report["fresh_calls"] == 0
    assert (actor.model_calls, scorer.model_calls) == calls


def test_reference_copies_scored_every_round_merge_under_the_content_anchor_policy():
    """Guarded A re-scores the reference each round: flagged copies of one plan in the pool."""
    _, _, actor, scorer, runner, specs, _ = _hybrid(GuardedSelect(anchor_by="content"))
    # A second flagged copy of the reference (a zero-noise sample is anchor False, so the
    # copy is re-flagged through the verifier's params), scored by its own verifier.
    phi_spec = specs.pop()
    specs += [
        NodeSpec("ref_copy", "copy", inputs=("act",)),
        NodeSpec("wm_copy", "wm", inputs=("ref_copy", "train"), params={"anchor": True}),
        NodeSpec("phi", phi_spec.kind, inputs=phi_spec.inputs + ("wm_copy",), params=phi_spec.params,
                 allow_failed_inputs=True),
    ]
    result = runner.run(specs)
    assert result.status == "completed"
    basis = result.terminal_output["phi"]["basis"]
    assert basis["anchor_source"] == "content" and len(basis["anchor_ids"]) == 2
    view = PhiView.load(runner.log, result.run_id, result.terminal_id)
    assert isinstance(view.selector, GuardedSelect) and view.selector.anchor_by == "content"
    # Under the default flag policy the same pool fails closed (two flagged anchors).
    with pytest.raises(Exception, match="ambiguous anchors"):
        GuardedSelect().select(view.candidates())
    # A blind System 2 for every lineage is one kind-level target; the actor is not re-run.
    actor_calls = actor.model_calls

    def blind(ctx):
        plan_node = next(o for o in ctx.completed_inputs().values() if "plan" in o)
        return {"energy": 1.0, "plan": plan_node["plan"], "plan_sha256": plan_node["plan_sha256"],
                "final_answer": plan_node["plan_sha256"], "anchor": bool(ctx.params.get("anchor", plan_node["anchor"]))}

    cf = runner.counterfactual(result.run_id, replace_executors={Target.kind("wm"): blind})
    assert actor.model_calls == actor_calls and cf.calls.total_fresh == 0
    # With S2 uninformative nothing beats the reference: the merge keeps it.
    assert cf.terminal_output["plan_sha256"] == result.output("act.g1")["plan_sha256"]

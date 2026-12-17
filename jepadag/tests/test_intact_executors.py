"""INTACT adapter, part 3: recorded proposer/verifier executors inside a jepadag run, exact
replay and counterfactual pinning of model calls, and the GuardedSelect phi selector."""

from __future__ import annotations

import random

import pytest

torch = pytest.importorskip("torch")

from jepadag.adapters.intact import (  # noqa: E402
    GuardedSelect,
    IntactProposerExecutor,
    IntactVerifierExecutor,
    aligned_direct_plan,
    checkpoint_fingerprint,
    per_env_energy,
    sdpa_context,
    tiny_info,
    tiny_intact,
)
from jepadag.canonical import decode  # noqa: E402
from jepadag.graph import NodeSpec, NodeState  # noqa: E402
from jepadag.log import EventType, MemoryLog, SQLiteLog  # noqa: E402
from jepadag.runner import CounterfactualViolation, Runner, load_run, verify_run  # noqa: E402
from jepadag.selectors import (  # noqa: E402
    Candidate,
    EnergyAnchored,
    MalformedCandidate,
    SelectorRegistry,
    selector_from_spec,
)

K = 3
PROPS = [f"prop_{i:02d}.g0" for i in range(K)]
WMS = [f"wm_{i:02d}.g1" for i in range(K)]  # SSA: generation = max(parent gens) + 1
PHI = "phi.g2"


def _guarded_phi(ctx) -> dict:
    """A minimal pure phi executor: GuardedSelect over the completed verifier outputs."""
    selector = GuardedSelect()
    candidates = [Candidate(node_id, out) for node_id, out in ctx.completed_inputs().items()]
    selection = selector.select(candidates)
    return {
        "chosen": selection.chosen_id,
        "energy": selection.output["energy"],
        "plan": selection.output["plan"],
        "basis": selection.basis,
        "excluded": sorted(ctx.failed_inputs()),
    }


def _setup(seed: int = 0, *, log=None, echo: bool = False):
    """K proposers (prop_00 is the anchor, the others keyed perturbations), one verifier per
    lineage and a GuardedSelect phi.  With ``echo`` the verifiers read the observation from
    their proposer's output instead of their own params."""
    model = tiny_intact(seed)
    info = tiny_info(50 + seed, batch=1)
    proposer = IntactProposerExecutor(model, horizon=4, echo_info=echo)
    verifier = IntactVerifierExecutor(model)
    registry = {"intact_proposer": proposer, "intact_verifier": verifier, "guarded_phi": _guarded_phi}
    runner = Runner(log if log is not None else MemoryLog(), registry, run_seed=7)
    specs = [
        NodeSpec(f"prop_{i:02d}", "intact_proposer",
                 params={"info": info, "anchor": i == 0, "noise_std": 0.0 if i == 0 else 0.3,
                         "noise_material": f"m{i}"})
        for i in range(K)
    ]
    specs += [
        NodeSpec(f"wm_{i:02d}", "intact_verifier", inputs=(f"prop_{i:02d}",),
                 params={} if echo else {"info": info})
        for i in range(K)
    ]
    specs.append(NodeSpec("phi", "guarded_phi", inputs=tuple(f"wm_{i:02d}" for i in range(K)),
                          allow_failed_inputs=True))
    return model, info, proposer, verifier, runner, specs


def _events(log, run_id, type_):
    return [e for e in log.read(run_id) if e.type == type_]


# ============================================================ recorded and replayed calls


def test_s1_s2_run_records_every_model_call_once():
    model, info, proposer, verifier, runner, specs = _setup()
    result = runner.run(specs)
    assert result.status == "completed" and result.replay.ok
    assert proposer.model_calls == K and verifier.model_calls == K
    assert dict(result.calls.fresh) == {n: 1 for n in PROPS + WMS}
    assert result.calls.total_replayed == 0
    recorded = _events(runner.log, result.run_id, EventType.ACTIVITY_RECORDED)
    sha = checkpoint_fingerprint(model)
    assert len(recorded) == 2 * K
    assert all(e.payload["fingerprint"]["checkpoint"] == sha for e in recorded)
    assert {e.payload["kind"] for e in recorded} == {"intact.direct_plan", "intact.energy"}
    # The verifier energy is exactly per_env_energy of the proposer's plan under the same
    # (fingerprinted) math SDPA policy.
    for prop, wm in zip(PROPS, WMS, strict=True):
        plan = result.output(prop)["plan"]
        assert torch.equal(result.output(wm)["plan"], plan)
        with sdpa_context("math"):
            assert result.output(wm)["energy"] == float(per_env_energy(model, info, plan)[0])
        assert result.output(wm)["proposer"] == prop
        assert result.output(wm)["plan_sha256"] == result.output(prop)["plan_sha256"]
    # The anchor's plan is the aligned Direct plan; the others are keyed perturbations of it.
    with sdpa_context("math"):
        anchor_plan = aligned_direct_plan(model, info, 4)[0]
    assert torch.equal(result.output(PROPS[0])["plan"], anchor_plan)
    assert not torch.equal(result.output(PROPS[1])["plan"], result.output(PROPS[2])["plan"])
    phi = result.output(PHI)
    energies = {wm: result.output(wm)["energy"] for wm in WMS}
    assert phi["energy"] <= energies[WMS[0]]
    assert phi["chosen"] == (min(energies, key=energies.get) if min(energies.values()) < energies[WMS[0]]
                             else WMS[0])
    assert phi["basis"]["anchor"] == WMS[0] and phi["basis"]["anchor_flagged"] is True


def test_runs_are_replay_exact_and_digest_deterministic(tmp_path):
    _, _, _, _, first, specs = _setup(log=SQLiteLog(str(tmp_path / "a.sqlite")))
    _, _, _, _, second, specs2 = _setup()
    r1, r2 = first.run(specs), second.run(specs2)
    assert r1.digest == r2.digest and r1.run_id == r2.run_id
    assert verify_run(first.log, r1.run_id, strict=True).ok
    graph = load_run(SQLiteLog(str(tmp_path / "a.sqlite")), r1.run_id)
    plan = decode(graph.nodes[PROPS[1]].output)["plan"]
    assert torch.equal(plan, r2.output(PROPS[1])["plan"])


def test_observation_can_travel_with_the_lineage():
    _, info, proposer, verifier, runner, specs = _setup(echo=True)
    result = runner.run(specs)
    assert result.status == "completed"
    assert torch.equal(result.output(PROPS[0])["info"]["pixels"], info["pixels"])
    assert verifier.model_calls == K


def test_verifier_activity_replays_free_on_retry():
    model = tiny_intact(0)
    info = tiny_info(60, batch=1)
    verifier = IntactVerifierExecutor(model, cost=2.5)

    def flaky(ctx):
        output = verifier(ctx)
        if ctx.attempt == 1:
            raise RuntimeError("transient failure after the model call")
        return output

    plan = aligned_direct_plan(model, info, 3)[0]
    runner = Runner(MemoryLog(), {"wm": flaky}, max_retries=1)
    result = runner.run([NodeSpec("wm", "wm", params={"info": info, "plan": plan})])
    assert result.status == "completed"
    assert verifier.model_calls == 1
    assert len(_events(runner.log, result.run_id, EventType.ACTIVITY_RECORDED)) == 1
    replayed = _events(runner.log, result.run_id, EventType.ACTIVITY_REPLAYED)
    assert len(replayed) == 1 and replayed[0].payload["cost"] == 0.0
    assert result.graph.nodes["wm.g0"].cost == 2.5  # billed once, replay free


# ============================================================ counterfactual pinning


def test_counterfactual_reexecutes_only_the_cone_and_pins_the_rest():
    _, _, proposer, verifier, runner, specs = _setup()
    source = runner.run(specs)
    p0, v0 = proposer.model_calls, verifier.model_calls
    cf = runner.counterfactual(source.run_id, resample=[WMS[1]])
    assert cf.cone == frozenset({WMS[1], PHI})
    assert verifier.model_calls == v0 + 1 and proposer.model_calls == p0
    assert dict(cf.calls.fresh) == {WMS[1]: 1}
    pinned = _events(runner.log, cf.run_id, EventType.ACTIVITY_PINNED)
    assert {e.node_id for e in pinned} == set(PROPS) | {WMS[0], WMS[2]}
    assert set(cf.calls.pinned_executions) == set(PROPS) | {WMS[0], WMS[2]}
    for node in PROPS + WMS:
        assert decode(cf.outputs[node]) is not None
        if node != WMS[1]:
            assert cf.calls.fresh.get(node, 0) == 0
    # A deterministic verifier reproduces its energy exactly when resampled.
    assert cf.output(WMS[1])["energy"] == source.output(WMS[1])["energy"]
    assert cf.output(PHI)["chosen"] == source.output(PHI)["chosen"]


def test_removing_a_proposer_excludes_its_lineage_from_phi():
    _, _, proposer, verifier, runner, specs = _setup()
    source = runner.run(specs)
    p0, v0 = proposer.model_calls, verifier.model_calls
    cf = runner.counterfactual(source.run_id, remove=[PROPS[2]], pinned_mode="copy")
    assert proposer.model_calls == p0 and verifier.model_calls == v0  # zero model calls
    phi = cf.output(PHI)
    assert phi["excluded"] == [WMS[2]]
    assert set(phi["basis"]["candidate_ids"]) == {WMS[0], WMS[1]}
    assert cf.graph.nodes[PROPS[2]].state == NodeState.REMOVED


def test_checkpoint_change_under_pin_refuses():
    model, _, proposer, verifier, runner, specs = _setup()
    source = runner.run(specs)
    with torch.no_grad():
        model.predictor.transformer.layers[0].modulation[-1].bias.add_(1e-3)
    calls = (proposer.model_calls, verifier.model_calls)
    with pytest.raises(CounterfactualViolation):
        runner.counterfactual(source.run_id, resample=[PHI])
    assert (proposer.model_calls, verifier.model_calls) == calls  # sealed: nothing called out
    copied = runner.counterfactual(source.run_id, resample=[PHI], pinned_mode="copy")
    assert copied.output(PHI)["chosen"] == source.output(PHI)["chosen"]
    assert (proposer.model_calls, verifier.model_calls) == calls


# ============================================================ fail-closed executors


def test_non_finite_energy_fails_the_node_without_retry():
    model = tiny_intact(0)
    info = tiny_info(61, batch=1)
    plan = torch.zeros(1, 3, 4)
    plan[0, 1, 2] = float("nan")
    verifier = IntactVerifierExecutor(model)
    runner = Runner(MemoryLog(), {"wm": verifier}, max_retries=3)
    result = runner.run([NodeSpec("wm", "wm", params={"info": info, "plan": plan})])
    node = result.graph.nodes["wm.g0"]
    assert node.state == NodeState.FAILED and node.attempts == 1
    assert node.error["reason"] == "non_finite_energy"
    assert verifier.model_calls == 1


@pytest.mark.parametrize(
    "params,reason",
    [
        ({}, "missing_observation"),
        ({"info": {"pixels": [[0.0]]}}, "malformed_observation"),
        ({"noise_std": -1.0}, "bad_params"),
        ({"noise_std": "large"}, "bad_params"),
        ({"anchor": 1}, "bad_params"),
        ({"pairing": "diagonal"}, "bad_params"),
        ({"horizon": 0}, "bad_params"),
    ],
)
def test_proposer_param_contract(params, reason):
    model = tiny_intact(0)
    if "info" not in params and reason != "missing_observation":
        params = {**params, "info": tiny_info(62, batch=1)}
    runner = Runner(MemoryLog(), {"p": IntactProposerExecutor(model, horizon=2)}, max_retries=0)
    result = runner.run([NodeSpec("p", "p", params=params)])
    node = result.graph.nodes["p.g0"]
    assert node.state == NodeState.FAILED and node.error["reason"] == reason


def test_verifier_needs_exactly_one_plan_input():
    _, info, _, verifier, runner, specs = _setup()
    two = NodeSpec("wm_both", "intact_verifier", inputs=("prop_00", "prop_01"), params={"info": info})
    result = runner.run(specs[:K] + [two])
    node = result.graph.nodes["wm_both.g1"]
    assert node.state == NodeState.FAILED and node.error["reason"] == "bad_inputs"


def test_executors_refuse_training_mode_models_and_bad_costs():
    model = tiny_intact(0)
    with pytest.raises(ValueError):
        IntactProposerExecutor(model, cost=-1.0)
    with pytest.raises(ValueError):
        IntactVerifierExecutor(model, cost=float("nan"))
    model.train()
    with pytest.raises(ValueError):
        IntactProposerExecutor(model)
    with pytest.raises(ValueError):
        IntactVerifierExecutor(model)


# ============================================================ GuardedSelect


def test_guarded_select_identity_is_rebuildable_and_margin_is_fixed():
    selector = GuardedSelect()
    assert selector.margin == 0.0 and selector.name == "intact_guarded_select"
    rebuilt = selector_from_spec(selector.name, selector.params, identity=selector.identity)
    assert rebuilt == selector
    assert SelectorRegistry([selector]).resolve_basis(
        selector.select([Candidate("a", {"plan_sha256": "x", "energy": 1.0, "anchor": True})]).basis
    ) is selector
    assert selector.identity != EnergyAnchored(key="plan_sha256", margin=0.0).identity
    with pytest.raises(ValueError):
        GuardedSelect(margin=0.1)


def test_guarded_select_is_never_worse_than_the_anchor_on_random_pools():
    rng = random.Random(1234)
    selector = GuardedSelect()
    for trial in range(500):
        size = rng.randint(1, 8)
        anchor_index = rng.randrange(size)
        grid = [0.0, 0.5, 1.0, 1.5] if trial % 2 else None
        energies = [rng.choice(grid) if grid else rng.uniform(-2, 2) for _ in range(size)]
        candidates = [
            Candidate(f"wm_{i:02d}", {"plan_sha256": f"p{i}", "energy": energies[i],
                                      "anchor": i == anchor_index})
            for i in range(size)
        ]
        rng.shuffle(candidates)
        selection = selector.select(candidates)
        chosen = selection.output["energy"]
        anchor_energy = energies[anchor_index]
        best_alternative = min((e for i, e in enumerate(energies) if i != anchor_index), default=None)
        assert chosen <= anchor_energy
        if best_alternative is None or not best_alternative < anchor_energy:
            assert selection.chosen_id == f"wm_{anchor_index:02d}"
        else:
            assert chosen == best_alternative


def test_guarded_select_keeps_the_anchor_on_ties_and_refuses_nan():
    selector = GuardedSelect()
    tie = [Candidate(f"wm_{i:02d}", {"plan_sha256": f"p{i}", "energy": 0.5, "anchor": i == 2})
           for i in range(4)]
    assert selector.select(tie).chosen_id == "wm_02"
    with pytest.raises(MalformedCandidate):
        selector.select([Candidate("a", {"plan_sha256": "p", "energy": float("nan"), "anchor": True}),
                         Candidate("b", {"plan_sha256": "q", "energy": 0.0})])


def test_guarded_select_over_a_scored_pool_of_real_plans():
    model = tiny_intact(1)
    info = tiny_info(63, batch=1)
    reference, _ = aligned_direct_plan(model, info, 5)
    generator = torch.Generator().manual_seed(5)
    pool = [reference] + [reference + 0.2 * torch.randn(reference.shape, generator=generator)
                          for _ in range(8)]
    energies = per_env_energy(model, info, torch.stack([p[0] for p in pool])[None])[0]
    candidates = [
        Candidate(f"c{i}", {"plan_sha256": f"p{i}", "energy": float(energies[i]), "anchor": i == 0})
        for i in range(len(pool))
    ]
    selection = GuardedSelect().select(candidates)
    assert selection.output["energy"] <= float(energies[0])
    assert selection.output["energy"] == min(float(e) for e in energies)

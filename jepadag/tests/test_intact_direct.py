"""INTACT adapter, part 2: Direct imagination semantics (I1 determinism, I2 purity and
history sensitivity, I3 proposer/verifier agreement) on the tiny perturbed INTACT model."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from jepadag.adapters.intact import (  # noqa: E402
    aligned_direct_plan,
    checkpoint_fingerprint,
    direct_plan,
    expand_info,
    legacy_direct_plan,
    per_env_energy,
    rollout_terminal_latent,
    tiny_info,
    tiny_intact,
)

sdpa_policy = pytest.importorskip("sdpa_policy")
MATH = sdpa_policy.sdpa_kernel_context

#: I3 configuration: model seed, observation seed, batch.  Any seed shows the effect; this
#: one gives a ~1% legacy gap in every environment.
I3_MODEL, I3_INFO, I3_BATCH = 3, 103, 2
REL_TOL = 1e-5


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-12)


def _copy_info(info: dict) -> dict:
    return {k: v.clone() for k, v in info.items()}


def _get_cost(model, info: dict, plan):
    """``model.get_cost`` on one plan per environment, under inference mode (as Guarded A
    calls it; ``get_action`` returns inference tensors)."""
    with torch.inference_mode():
        return model.get_cost({k: v[:, None] for k, v in info.items()}, plan[:, None])


# ================================================================== I3: pairing agreement


def test_i3_aligned_terminal_error_equals_get_cost():
    model = tiny_intact(I3_MODEL)
    info = tiny_info(I3_INFO, batch=I3_BATCH)
    with MATH("math"):
        plan, diag = aligned_direct_plan(model, info, 5)
        cost = _get_cost(model, info, plan)
    assert tuple(cost.shape) == (I3_BATCH, 1)
    for b in range(I3_BATCH):
        assert _rel(diag.terminal_sq_error[b], float(cost[b, 0])) <= REL_TOL
        assert _rel(diag.terminal_latent_error[b] ** 2, float(cost[b, 0])) <= REL_TOL


def test_i3_legacy_terminal_error_differs_from_get_cost_by_a_clear_margin():
    model = tiny_intact(I3_MODEL)
    info = tiny_info(I3_INFO, batch=I3_BATCH)
    with MATH("math"):
        plan, diag = legacy_direct_plan(model, info, 5)
        cost = _get_cost(model, info, plan)
    gaps = [_rel(diag.terminal_sq_error[b], float(cost[b, 0])) for b in range(I3_BATCH)]
    assert min(gaps) >= 100 * REL_TOL, gaps  # observed ~1e-2: three orders above aligned


@pytest.mark.parametrize("pairing,agrees", [("aligned", True), ("legacy", False)])
def test_i3_explainer_sketch_single_environment(pairing, agrees):
    """The explainer's I3 sketch, verbatim in spirit: batch 1, err**2 vs get_cost."""
    model = tiny_intact(I3_MODEL)
    full = tiny_info(I3_INFO, batch=I3_BATCH)
    info = {k: v[:1] for k, v in full.items()}
    with MATH("math"):
        if pairing == "legacy":
            plan = model.get_action(dict(info), horizon=5)
            err = model.last_direct_diagnostics["terminal_latent_error"]
        else:
            plan, diag = aligned_direct_plan(model, info, 5)
            err = diag.batch_mean_terminal_latent_error()
        cost = float(_get_cost(model, info, plan)[0, 0])
    within = abs(err ** 2 - cost) <= REL_TOL * max(1.0, cost)
    assert within is agrees


def test_i3_aligned_terminal_latent_is_rollouts_terminal_latent():
    model = tiny_intact(I3_MODEL)
    info = tiny_info(I3_INFO, batch=I3_BATCH)
    with MATH("math"):
        aligned, a_diag = aligned_direct_plan(model, info, 5)
        legacy, l_diag = legacy_direct_plan(model, info, 5)
        rolled_a = rollout_terminal_latent(model, info, aligned)
        rolled_l = rollout_terminal_latent(model, info, legacy)
    a_err = (torch.tensor(a_diag.terminal_latent) - rolled_a).norm(dim=-1) / rolled_a.norm(dim=-1)
    l_err = (torch.tensor(l_diag.terminal_latent) - rolled_l).norm(dim=-1) / rolled_l.norm(dim=-1)
    assert float(a_err.max()) <= REL_TOL
    assert float(l_err.min()) >= 1e-3


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("horizon", range(1, 6))
def test_i3_aligned_agreement_holds_for_every_model_and_horizon(seed, horizon):
    model = tiny_intact(seed)
    info = tiny_info(1000 + seed, batch=2)
    with MATH("math"):
        plan, diag = aligned_direct_plan(model, info, horizon)
        energy = per_env_energy(model, info, plan)
    for b in range(2):
        assert _rel(diag.terminal_sq_error[b], float(energy[b])) <= REL_TOL


def test_plans_agree_at_horizon_1_and_differ_at_horizon_5():
    model = tiny_intact(I3_MODEL)
    info = tiny_info(I3_INFO, batch=I3_BATCH)
    with MATH("math"):
        a1, _ = aligned_direct_plan(model, info, 1)
        l1, _ = legacy_direct_plan(model, info, 1)
        a2, a2_diag = aligned_direct_plan(model, info, 2)
        l2, l2_diag = legacy_direct_plan(model, info, 2)
        a5, _ = aligned_direct_plan(model, info, 5)
        l5, _ = legacy_direct_plan(model, info, 5)
    assert torch.equal(a1, l1)  # no imagined latent reaches the actor
    # Horizon 2: zhat1 comes from the same (z_t, a0) context, so the plans agree, but the
    # terminal latent zhat2 is already imagined from different contexts.
    assert torch.equal(a2, l2)
    assert a2_diag.terminal_latent != l2_diag.terminal_latent
    assert torch.equal(a5[:, :2], l5[:, :2])
    assert float((a5 - l5).norm()) > 1e-3
    assert not torch.allclose(a5[:, 2:], l5[:, 2:], atol=1e-5, rtol=0)


# ================================================================== legacy == get_action


@pytest.mark.parametrize("horizon", [1, 2, 5])
@pytest.mark.parametrize("intent_mode", ["goal_displacement", "waypoint"])
def test_legacy_plan_is_get_action_bit_for_bit(horizon, intent_mode):
    model = tiny_intact(2, intent_mode=intent_mode)
    info = tiny_info(7, batch=3)
    with MATH("math"):
        reference = model.get_action(dict(info), horizon=horizon)
        stored = dict(model.last_direct_diagnostics)
        plan, diag = legacy_direct_plan(model, info, horizon)
    assert torch.equal(plan, reference)
    assert _rel(diag.batch_mean_terminal_latent_error(), stored["terminal_latent_error"]) <= 1e-6
    assert diag.forward_calls == horizon == int(stored["forward_calls"])
    mean_intent = sum(diag.intent_norm) / len(diag.intent_norm)
    assert _rel(mean_intent, stored["intent_norm"]) <= 1e-5


def test_legacy_prefix_actions_match_get_action():
    model = tiny_intact(4)
    info = tiny_info(8, batch=2)
    prefix = torch.randn(2, 2, 4, generator=torch.Generator().manual_seed(3))
    with MATH("math"):
        reference = model.get_action(dict(info), horizon=3, prefix_actions=prefix)
        plan, diag = legacy_direct_plan(model, info, 3, prefix_actions=prefix)
    assert torch.equal(plan, reference)
    assert diag.forward_calls == 5


def test_aligned_prefix_imagination_equals_get_cost_of_prefix_plus_plan():
    model = tiny_intact(4)
    info = tiny_info(8, batch=2)
    prefix = torch.randn(2, 2, 4, generator=torch.Generator().manual_seed(3))
    with MATH("math"):
        plan, diag = aligned_direct_plan(model, info, 3, prefix_actions=prefix)
        energy = per_env_energy(model, info, torch.cat([prefix, plan], dim=1))
    for b in range(2):
        assert _rel(diag.terminal_sq_error[b], float(energy[b])) <= REL_TOL


def test_aligned_multi_frame_pairs_history_as_outgoing_actions():
    """With T=2 observed frames, z_{t-1} is paired with h-1 (the action taken from it)."""
    model = tiny_intact(1)
    info = tiny_info(9, batch=2, frames=2, history=1)
    with MATH("math"):
        plan, diag = aligned_direct_plan(model, info, 1)
        legacy, _ = legacy_direct_plan(model, info, 1)
        with torch.inference_mode():
            emb = model.encode({"pixels": info["pixels"]})["emb"]
            outgoing = torch.cat([info["action"][:, -1:], plan[:, :1]], dim=1)
            expected = model.predict(emb[:, -2:], model.action_encoder(outgoing))[:, -1]
    assert torch.equal(plan, legacy)  # step-0 actor inputs are identical
    assert torch.allclose(torch.tensor(diag.terminal_latent), expected, rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError, match="T == 1"):
        per_env_energy(model, info, plan)


# ================================================================== I1: determinism


def test_i1_direct_is_deterministic_under_math_sdpa():
    model = tiny_intact(0)
    info = tiny_info(11, batch=2)
    with MATH("math"):
        for planner in (aligned_direct_plan, legacy_direct_plan):
            first, d1 = planner(model, info, 5)
            second, d2 = planner(model, info, 5)
            assert torch.equal(first, second) and d1 == d2
        g1 = model.get_action(dict(info), horizon=5)
        g2 = model.get_action(dict(info), horizon=5)
    assert torch.equal(g1, g2)


def test_i1_fresh_instance_from_state_dict_reproduces_plans():
    model = tiny_intact(0)
    clone = tiny_intact(9)
    clone.load_state_dict(model.state_dict())
    clone.eval()
    assert checkpoint_fingerprint(clone) == checkpoint_fingerprint(model)
    info = tiny_info(12, batch=2)
    with MATH("math"):
        for planner in (aligned_direct_plan, legacy_direct_plan):
            assert torch.equal(planner(model, info, 5)[0], planner(clone, info, 5)[0])


def test_i1_batch_position_invariance_is_measured_to_tolerance():
    """Bitwise batch invariance is not promised by CPU GEMMs; the plan of one environment
    alone and inside a batch of two must agree to float32 tolerance (measured)."""
    model = tiny_intact(0)
    info = tiny_info(13, batch=2)
    alone = {k: v[1:] for k, v in info.items()}
    with MATH("math"):
        for planner in (aligned_direct_plan, legacy_direct_plan):
            batched = planner(model, info, 5)[0][1:]
            single = planner(model, alone, 5)[0]
            assert torch.allclose(batched, single, rtol=1e-5, atol=1e-6)


# ================================================================== I2: purity and history


@pytest.mark.parametrize("planner", [aligned_direct_plan, legacy_direct_plan])
def test_i2_history_slot_is_live(planner):
    model = tiny_intact(0)
    info = tiny_info(14, batch=2)
    changed = _copy_info(info)
    changed["action"] = changed["action"] + 0.5
    with MATH("math"):
        plan_a, _ = planner(model, info, 5)
        plan_b, _ = planner(model, changed, 5)
        with torch.inference_mode():
            goal_a = model._encode_goal(info)
            goal_b = model._encode_goal(changed)
    assert not torch.allclose(plan_a[:, 0], plan_b[:, 0])  # A(a_{t-1}) feeds step 0
    assert torch.equal(goal_a, goal_b)  # the goal never sees the action history


@pytest.mark.parametrize("planner", [aligned_direct_plan, legacy_direct_plan])
def test_i2_plan_is_a_pure_function_with_aba_order(planner):
    model = tiny_intact(0)
    info_a = tiny_info(15, batch=2)
    info_b = tiny_info(16, batch=2)
    with MATH("math"):
        first, d_first = planner(model, info_a, 5)
        other, _ = planner(model, info_b, 5)
        again, d_again = planner(model, _copy_info(info_a), 5)
    assert torch.equal(first, again) and d_first == d_again
    assert not torch.equal(first, other)


@pytest.mark.parametrize("planner", [aligned_direct_plan, legacy_direct_plan])
def test_i2_diagnostics_are_returned_never_stored(planner):
    model = tiny_intact(0)
    info = tiny_info(17, batch=2)
    snapshot = _copy_info(info)
    attributes = set(vars(model))
    fingerprint = checkpoint_fingerprint(model)
    with MATH("math"):
        planner(model, info, 5)
    assert not hasattr(model, "last_direct_diagnostics")
    assert set(vars(model)) == attributes
    assert checkpoint_fingerprint(model) == fingerprint
    assert model.training is False
    assert info.keys() == snapshot.keys()
    assert all(torch.equal(info[k], snapshot[k]) for k in info)
    with MATH("math"):
        model.get_action(dict(info), horizon=5)
    assert hasattr(model, "last_direct_diagnostics")  # the side effect being avoided


# ================================================================== contracts and energy


def test_planning_refuses_training_mode_and_bad_horizons():
    model = tiny_intact(0)
    info = tiny_info(18, batch=1)
    with pytest.raises(ValueError):
        aligned_direct_plan(model, info, 0)
    with pytest.raises(ValueError):
        direct_plan(model, info, 2, pairing="diagonal")
    model.train()
    try:
        with pytest.raises(ValueError, match="eval mode"):
            legacy_direct_plan(model, info, 2)
        with pytest.raises(ValueError, match="eval mode"):
            per_env_energy(model, info, torch.zeros(1, 2, 4))
    finally:
        model.eval()
    model.intent_actor = None
    with pytest.raises(RuntimeError):
        aligned_direct_plan(model, info, 1)


def test_per_env_energy_shapes_and_batched_flag():
    model = tiny_intact(0)
    info = tiny_info(19, batch=2)
    plans = torch.randn(2, 3, 5, 4, generator=torch.Generator().manual_seed(1))
    with MATH("math"):
        single = per_env_energy(model, info, plans)
        batched = per_env_energy(model, info, plans, batched=True)
        one = per_env_energy(model, info, plans[:, 0])
        with torch.inference_mode():
            direct = model.get_cost(expand_info(info, 3), plans)
    assert single.shape == (2, 3) and one.shape == (2,)
    assert torch.equal(one, single[:, 0])
    assert torch.allclose(single, batched, rtol=1e-5, atol=1e-6)
    assert torch.allclose(batched, direct.float())
    assert expand_info(info, 3)["pixels"].shape == (2, 3, *info["pixels"].shape[1:])


def test_per_env_energy_fails_closed():
    model = tiny_intact(0)
    info = tiny_info(20, batch=2)
    bad = torch.zeros(2, 5, 4)
    bad[1, 2, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        per_env_energy(model, info, bad)
    with pytest.raises(ValueError):
        per_env_energy(model, info, torch.zeros(3, 5, 4))
    with pytest.raises(ValueError):
        per_env_energy(model, info, torch.zeros(5, 4))

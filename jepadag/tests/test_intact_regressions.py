"""Regression tests for the INTACT adapter found by adversarial review.

* J4/J8: an activity's content address covers the model *configuration* and code, not only
  its weights -- a pinned counterfactual under ``predict_residual``/``intent_mode``/head
  split changes refuses instead of replaying stale model calls;
* J3: deterministic contract violations of the executors are terminal (never retried) and
  make no model call;
* J1: nested tensors and non-canonical base64 tensor envelopes are refused with
  ``SerializationError``;
* the documented Direct-plan identities hold exactly as qualified (prefix actions).
"""

from __future__ import annotations

import base64

import pytest

torch = pytest.importorskip("torch")

from jepadag.adapters.intact import (  # noqa: E402
    GuardedSelect,
    IntactProposerExecutor,
    IntactVerifierExecutor,
    aligned_direct_plan,
    checkpoint_fingerprint,
    decode_tensor,
    encode_tensor,
    intact_fingerprint,
    legacy_direct_plan,
    model_config_digest,
    per_env_energy,
    tensor_bytes,
    tiny_info,
    tiny_intact,
)
from jepadag.canonical import SerializationError, to_canonical  # noqa: E402
from jepadag.graph import NodeSpec  # noqa: E402
from jepadag.log import MemoryLog  # noqa: E402
from jepadag.runner import CounterfactualViolation, Runner  # noqa: E402
from jepadag.selectors import Candidate  # noqa: E402

K = 3


def _phi(ctx) -> dict:
    selection = GuardedSelect().select([Candidate(n, o) for n, o in ctx.completed_inputs().items()])
    return {"chosen": selection.chosen_id, "energy": selection.output["energy"]}


def _run(model):
    info = tiny_info(50, batch=1)
    proposer, verifier = IntactProposerExecutor(model, horizon=3), IntactVerifierExecutor(model)
    runner = Runner(MemoryLog(), {"p": proposer, "v": verifier, "phi": _phi}, run_seed=7)
    specs = [NodeSpec(f"prop_{i:02d}", "p", params={"info": info, "anchor": i == 0,
                                                    "noise_std": 0.0 if i == 0 else 0.3,
                                                    "noise_material": f"m{i}"}) for i in range(K)]
    specs += [NodeSpec(f"wm_{i:02d}", "v", inputs=(f"prop_{i:02d}",), params={"info": info})
              for i in range(K)]
    specs.append(NodeSpec("phi", "phi", inputs=tuple(f"wm_{i:02d}" for i in range(K))))
    return runner, runner.run(specs), proposer, verifier


# ======================================================= J4/J8: configuration in the address


@pytest.mark.parametrize("attribute, value", [("predict_residual", True), ("intent_mode", "waypoint")])
def test_configuration_change_with_identical_weights_refuses_pinned_replay(attribute, value):
    model = tiny_intact(0)
    runner, src, proposer, verifier = _run(model)
    sha, config = checkpoint_fingerprint(model), model_config_digest(model)
    calls = (proposer.model_calls, verifier.model_calls)
    setattr(model, attribute, value)  # same state_dict, different computation
    try:
        assert checkpoint_fingerprint(model) == sha and model_config_digest(model) != config
        with pytest.raises(CounterfactualViolation, match="not pinned"):
            runner.counterfactual(src.run_id, resample=("phi.g2",))
        assert (proposer.model_calls, verifier.model_calls) == calls  # nothing was re-scored
    finally:
        setattr(model, attribute, getattr(tiny_intact(0), attribute))
    assert model_config_digest(model) == config
    cf = runner.counterfactual(src.run_id, resample=("phi.g2",))  # restored: pins answer again
    assert cf.outputs == src.outputs


def test_head_split_with_identical_state_dict_has_a_different_fingerprint():
    a = tiny_intact(0, heads=2, dim_head=8)
    b = tiny_intact(0, heads=4, dim_head=4)
    b.load_state_dict(a.state_dict())
    info = tiny_info(1, batch=1)
    assert checkpoint_fingerprint(a) == checkpoint_fingerprint(b)
    assert model_config_digest(a) != model_config_digest(b)
    assert intact_fingerprint(a, info, sdpa_backend="math") != intact_fingerprint(b, info, sdpa_backend="math")


def test_configuration_digest_is_stable_and_ignores_runtime_side_effects():
    model = tiny_intact(3)
    digest = model_config_digest(model)
    assert model_config_digest(tiny_intact(3)) == digest  # rebuild
    assert model_config_digest(tiny_intact(4)) == digest  # other weights, same configuration
    model.get_action(tiny_info(2, batch=1), 2)  # sets last_direct_diagnostics (not configuration)
    assert model_config_digest(model) == digest
    model.predictor.train()  # a sub-module in training mode is a different computation
    assert model_config_digest(model) != digest
    model.eval()
    assert "model_config" in intact_fingerprint(model, tiny_info(2, batch=1), sdpa_backend="math")


# ================================================================ J3: terminal contract


def _single(model, kind, params, *, train=False):
    executor = IntactVerifierExecutor(model) if kind == "v" else IntactProposerExecutor(model, horizon=2)
    runner = Runner(MemoryLog(), {kind: executor}, max_retries=2)
    if train:
        model.train()
    try:
        res = runner.run([NodeSpec("n", kind, params=params)])
    finally:
        model.eval()
    return res.graph.nodes["n.g0"], executor


def test_executor_contract_violations_are_terminal_and_make_no_model_call():
    model = tiny_intact(0)
    plan = torch.zeros(1, 3, 4)
    one = tiny_info(1, batch=1)
    cases = [
        ("v", {"info": tiny_info(1, batch=2), "plan": plan}, "bad_inputs"),
        ("v", {"info": tiny_info(1, batch=1, frames=2), "plan": plan}, "bad_inputs"),
        ("v", {"info": {k: v for k, v in one.items() if k != "goal"}, "plan": plan}, "bad_inputs"),
        ("p", {"info": {k: v for k, v in one.items() if k != "action"}}, "bad_inputs"),
        ("p", {"info": {**one, "goal": tiny_info(1, batch=2)["goal"]}}, "bad_inputs"),
    ]
    for kind, params, reason in cases:
        node, executor = _single(model, kind, params)
        assert node.state == "failed" and node.attempts == 1, params
        assert node.error["reason"] == reason and executor.model_calls == 0
    for kind, params in (("p", {"info": one}), ("v", {"info": one, "plan": plan})):
        node, executor = _single(model, kind, params, train=True)
        assert node.attempts == 1 and node.error["reason"] == "model_not_eval" and executor.model_calls == 0
    node, executor = _single(model, "v", {"info": one, "plan": plan})
    assert node.state == "completed" and executor.model_calls == 1


# ======================================================================= J1: tensor codec


def test_nested_tensors_are_refused_with_serialization_error():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nested = torch.nested.nested_tensor([torch.zeros(2), torch.ones(3)])
    with pytest.raises(SerializationError, match="nested"):
        tensor_bytes(nested)
    with pytest.raises(SerializationError):
        to_canonical({"t": nested})


def test_tensor_envelope_base64_must_be_canonical():
    fields = encode_tensor(torch.tensor([1.0]))
    assert fields["data"] == "AACAPw=="
    assert decode_tensor(fields).tolist() == [1.0]
    raw = base64.b64decode(fields["data"])
    assert base64.b64decode("AACAPx==") == raw  # same bytes, non-zero padding bits
    with pytest.raises(SerializationError, match="canonical"):
        decode_tensor({**fields, "data": "AACAPx=="})
    with pytest.raises(SerializationError):
        to_canonical({"__codec__": "torch_tensor", **fields, "data": "AACAPx=="})


# ==================================================== Direct-plan identities, as qualified


def test_aligned_terminal_error_matches_get_cost_of_prefix_plus_plan():
    model = tiny_intact(1)
    info = tiny_info(11, batch=2)
    prefix = torch.randn(2, 2, 4, generator=torch.Generator().manual_seed(5))
    plan, diag = aligned_direct_plan(model, info, 3, prefix_actions=prefix)
    cost = per_env_energy(model, info, torch.cat([prefix, plan], dim=1))
    for got, want in zip(diag.terminal_sq_error, cost.tolist()):
        assert got == pytest.approx(want, rel=1e-5)
    # horizon 1: equal to the legacy plan without a prefix, not in general with one
    bare_aligned, _ = aligned_direct_plan(model, info, 1)
    bare_legacy, _ = legacy_direct_plan(model, info, 1)
    assert torch.equal(bare_aligned, bare_legacy)
    multi = tiny_info(11, batch=2, frames=2, history=2)
    with_prefix_aligned, _ = aligned_direct_plan(model, multi, 1, prefix_actions=prefix)
    with_prefix_legacy, _ = legacy_direct_plan(model, multi, 1, prefix_actions=prefix)
    assert not torch.allclose(with_prefix_aligned, with_prefix_legacy, atol=1e-4)

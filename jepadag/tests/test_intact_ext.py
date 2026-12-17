"""INTACT adapter hardening: declared observation sources, model handles and model
references as dataflow, pure noise-sample nodes, prefix energies, the opt-in identity
fingerprint and GuardedSelect's anchor policies."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

import jepadag.adapters.intact as intact  # noqa: E402
from jepadag.adapters.intact import (  # noqa: E402
    FINGERPRINT_MODES,
    IDENTITY_FIELDS,
    GuardedSelect,
    InfoSources,
    IntactPlanNoiseExecutor,
    IntactProposerExecutor,
    IntactVerifierExecutor,
    ModelHandle,
    ModelMutatedError,
    ModelStore,
    aligned_direct_plan,
    checkpoint_fingerprint,
    intact_fingerprint,
    model_config_digest,
    per_env_energy,
    prefix_energies,
    sdpa_context,
    tiny_info,
    tiny_intact,
)
from jepadag.activities import activity_key  # noqa: E402
from jepadag.canonical import SerializationError  # noqa: E402
from jepadag.graph import NodeSpec, NodeState  # noqa: E402
from jepadag.log import EventType, MemoryLog  # noqa: E402
from jepadag.runner import (  # noqa: E402
    ConfigurationError,
    CounterfactualViolation,
    Runner,
    TerminalError,
    verify_run,
)
from jepadag.selectors import Candidate, selector_from_spec  # noqa: E402

#: GuardedSelect().identity at HEAD ba06755 (computed from ``git archive HEAD``).
HEAD_GUARDED_IDENTITY = "a638e004290f9c0e9a466e0c15407a79af92f1f5eae18520d9daa9c09bd4b3bc"


def _events(log, run_id, type_):
    return [e for e in log.read(run_id) if e.type == type_]


def _emit(ctx) -> dict:
    """A plain node that outputs its params (an env step, a high-level planner, a trainer)."""
    return dict(ctx.params)


def _failed(result, node_id, reason):
    node = result.graph.nodes[node_id]
    assert node.state == NodeState.FAILED, node.state
    assert node.error["reason"] == reason, node.error
    assert node.attempts == 1  # terminal: never retried
    return node


# ============================================================ observation sources (G4-05)


def _two_level(seed=0):
    """An env node (current observation, final goal) and a high-level node (subgoal)."""
    model = tiny_intact(seed)
    env_info = tiny_info(70 + seed, batch=1)
    subgoal = tiny_info(170 + seed, batch=1)["goal"]
    stale_info = {**tiny_info(270 + seed, batch=1), "goal": subgoal}
    specs = [
        NodeSpec("env", "emit", params={"info": env_info}),
        NodeSpec("high", "emit", params={"info": stale_info, "subgoal": subgoal}),
    ]
    return model, env_info, subgoal, specs


def test_two_inputs_carrying_info_fail_closed_without_a_model_call():
    model, _, _, specs = _two_level()
    proposer = IntactProposerExecutor(model, horizon=3)
    verifier = IntactVerifierExecutor(model)
    runner = Runner(MemoryLog(), {"emit": _emit, "act": proposer, "wm": verifier}, max_retries=2)
    plan = torch.zeros(1, 3, 4)
    result = runner.run(specs + [
        NodeSpec("act", "act", inputs=("env", "high")),
        NodeSpec("score", "wm", inputs=("env", "high"), params={"plan": plan}),
    ])
    for node_id in ("act.g1", "score.g1"):
        node = _failed(result, node_id, "ambiguous_observation")
        assert "env.g0" in node.error["message"] and "high.g0" in node.error["message"]
    assert proposer.model_calls == 0 and verifier.model_calls == 0
    assert _events(runner.log, result.run_id, EventType.ACTIVITY_RECORDED) == []


def test_params_and_single_input_keep_their_precedence():
    model, env_info, _, specs = _two_level()
    proposer = IntactProposerExecutor(model, horizon=3, info=tiny_info(999, batch=1))
    runner = Runner(MemoryLog(), {"emit": _emit, "act": proposer})
    result = runner.run(specs + [
        # params win over two carrying inputs; one carrying input wins over the default.
        NodeSpec("by_params", "act", inputs=("env", "high"), params={"info": env_info}),
        NodeSpec("by_input", "act", inputs=("env",)),
    ])
    assert result.status == "completed"
    with sdpa_context("math"):
        expected = aligned_direct_plan(model, env_info, 3)[0]
    assert torch.equal(result.output("by_params.g1")["plan"], expected)
    assert torch.equal(result.output("by_input.g1")["plan"], expected)


def test_info_sources_compose_the_observation_field_by_field():
    model, env_info, subgoal, specs = _two_level()
    sources = InfoSources(pixels=("env", "info.pixels"), goal=("high", "subgoal"),
                          action=("env", "info.action"))
    proposer = IntactProposerExecutor(model, horizon=3, sources=sources)
    verifier = IntactVerifierExecutor(model, sources=sources)
    runner = Runner(MemoryLog(), {"emit": _emit, "act": proposer, "wm": verifier}, run_seed=3)
    result = runner.run(specs + [
        NodeSpec("act", "act", inputs=("env", "high")),
        NodeSpec("score", "wm", inputs=("act", "env", "high")),
    ])
    assert result.status == "completed" and result.replay.ok
    origin = {"pixels": "env.g0", "goal": "high.g0", "action": "env.g0"}
    assert result.output("act.g1")["info_sources"] == origin
    assert result.output("score.g2")["info_sources"] == origin

    # Bit for bit the run a hand-composed single observation gives (same content address).
    composed = {"pixels": env_info["pixels"], "goal": subgoal, "action": env_info["action"]}
    hand_p, hand_v = IntactProposerExecutor(model, horizon=3), IntactVerifierExecutor(model)
    hand = Runner(MemoryLog(), {"act": hand_p, "wm": hand_v}, run_seed=3)
    by_hand = hand.run([
        NodeSpec("act", "act", params={"info": composed}),
        NodeSpec("score", "wm", inputs=("act",), params={"info": composed}),
    ])
    assert torch.equal(result.output("act.g1")["plan"], by_hand.output("act.g0")["plan"])
    assert result.output("score.g2")["energy"] == by_hand.output("score.g1")["energy"]
    keys = lambda r, log: sorted(e.payload["key"] for e in _events(log, r.run_id, EventType.ACTIVITY_RECORDED))  # noqa: E731
    assert keys(result, runner.log) == keys(by_hand, hand.log)
    assert "info_sources" not in by_hand.output("act.g0")

    # ... and not the stale observation the high-level node also carries.
    with sdpa_context("math"):
        stale = aligned_direct_plan(model, specs[1].params["info"], 3)[0]
    assert not torch.equal(result.output("act.g1")["plan"], stale)

    cf = runner.counterfactual(result.run_id, resample=["act.g1"])
    assert cf.replay.ok and torch.equal(cf.output("act.g1")["plan"], result.output("act.g1")["plan"])


@pytest.mark.parametrize(
    "sources,params,reason",
    [
        (InfoSources(pixels=("nowhere", "info.pixels"), goal=("high", "subgoal"),
                     action=("env", "info.action")), {}, "ambiguous_observation"),
        (InfoSources(pixels=("env", "info.pixels"), goal=("high", "missing"),
                     action=("env", "info.action")), {}, "missing_observation"),
        (InfoSources(pixels=("env", "info"), goal=("high", "subgoal"),
                     action=("env", "info.action")), {}, "malformed_observation"),
        (InfoSources(pixels=("env", "info.pixels"), goal=("high", "subgoal")), {}, "bad_inputs"),
        (InfoSources(pixels=("env", "info.pixels"), goal=("high", "subgoal"),
                     action=("env", "info.action")), {"info": "from params"}, "ambiguous_observation"),
    ],
)
def test_info_sources_fail_closed(sources, params, reason):
    model, env_info, _, specs = _two_level()
    if params:
        params = {"info": env_info}
    proposer = IntactProposerExecutor(model, horizon=2, sources=sources)
    runner = Runner(MemoryLog(), {"emit": _emit, "act": proposer}, max_retries=2)
    result = runner.run(specs + [NodeSpec("act", "act", inputs=("env", "high"), params=params)])
    _failed(result, "act.g1", reason)
    assert proposer.model_calls == 0


def test_info_sources_validation():
    with pytest.raises(ValueError):
        InfoSources()
    for bad in (("env",), ("env", ""), ("", "a"), ("env", "a..b"), "env.info", ("env", 3)):
        with pytest.raises(ValueError):
            InfoSources(pixels=bad)
    sources = InfoSources(pixels=["env", "info.pixels"])
    assert sources.pixels == ("env", "info.pixels")
    assert sources.to_dict() == {"pixels": ["env", "info.pixels"]}
    model = tiny_intact(0)
    with pytest.raises(ValueError):
        IntactProposerExecutor(model, sources=sources, info=tiny_info(1, batch=1))
    with pytest.raises(TypeError):
        IntactVerifierExecutor(model, sources={"pixels": ("env", "info.pixels")})


# ============================================================ model handles (G5-08, IN-04, X02)


def _pool(model_or_handle, *, n=4, seed=0, **kwargs):
    info = tiny_info(80 + seed, batch=1)
    proposer = IntactProposerExecutor(model_or_handle, horizon=3, **kwargs)
    verifier = IntactVerifierExecutor(model_or_handle, **kwargs)
    runner = Runner(MemoryLog(), {"p": proposer, "v": verifier}, run_seed=11)
    specs = [NodeSpec(f"p{i}", "p", params={"info": info, "noise_std": 0.2 * i, "noise_material": i})
             for i in range(n)]
    specs += [NodeSpec(f"v{i}", "v", inputs=(f"p{i}",), params={"info": info}) for i in range(n)]
    return info, proposer, verifier, runner, specs


def _count_hashes(monkeypatch):
    calls = {"checkpoint": 0, "config": 0}
    real_ckpt, real_cfg = intact.checkpoint_fingerprint, intact.model_config_digest

    def counted_ckpt(model):
        calls["checkpoint"] += 1
        return real_ckpt(model)

    def counted_cfg(model):
        calls["config"] += 1
        return real_cfg(model)

    monkeypatch.setattr(intact, "checkpoint_fingerprint", counted_ckpt)
    monkeypatch.setattr(intact, "model_config_digest", counted_cfg)
    return calls


def test_handle_hashes_once_per_run_and_matches_the_module_path_bit_for_bit(monkeypatch):
    model = tiny_intact(0)
    calls = _count_hashes(monkeypatch)
    handle = ModelHandle(model)
    assert calls == {"checkpoint": 1, "config": 1}  # registration
    assert handle.checkpoint == checkpoint_fingerprint(model)
    assert handle.model_config == model_config_digest(model)
    assert handle.ref == {"checkpoint": handle.checkpoint, "model_config": handle.model_config}
    assert handle.module is not model and not handle.module.training
    assert not any(p.requires_grad for p in handle.module.parameters())
    assert any(p.requires_grad for p in model.parameters())  # the original is untouched

    calls.update(checkpoint=0, config=0)
    _, hp, hv, handled, specs = _pool(handle, n=4)
    via_handle = handled.run(specs)
    assert via_handle.status == "completed"
    assert hp.model_calls == 4 and hv.model_calls == 4 and handle.calls == 8
    # 8 executions: one full verification (the first call of the run id), nothing else.
    assert calls == {"checkpoint": 1, "config": 1} and handle.verifications == 1

    calls.update(checkpoint=0, config=0)
    _, _, _, legacy, specs2 = _pool(model, n=4)
    via_module = legacy.run(specs2)
    assert calls == {"checkpoint": 8, "config": 8}  # legacy: one hash per execution
    assert via_handle.digest == via_module.digest and via_handle.run_id == via_module.run_id
    for i in range(4):
        assert torch.equal(via_handle.output(f"p{i}.g0")["plan"], via_module.output(f"p{i}.g0")["plan"])
        assert via_handle.output(f"v{i}.g1")["energy"] == via_module.output(f"v{i}.g1")["energy"]
    info = tiny_info(80, batch=1)
    assert intact_fingerprint(handle, info, sdpa_backend="math") == \
        intact_fingerprint(model, info, sdpa_backend="math")


def test_verify_every_and_run_boundaries(monkeypatch):
    handle = ModelHandle(tiny_intact(0), verify_every=3)
    _, _, _, runner, specs = _pool(handle, n=3)
    source = runner.run(specs)  # 6 calls: the first (run boundary) plus calls 3 and 6
    assert handle.calls == 6 and handle.verifications == 3
    runner.counterfactual(source.run_id, resample=["v1.g1"], pinned_mode="copy")
    assert handle.calls == 7 and handle.verifications == 4  # a new run id: verified again
    with pytest.raises(ValueError):
        ModelHandle(tiny_intact(0), verify_every=-1)
    with pytest.raises(TypeError):
        ModelHandle(handle)
    with pytest.raises(TypeError):
        ModelHandle(object())


def test_writes_to_the_original_module_cannot_reach_the_handle():
    model = tiny_intact(1)
    handle = ModelHandle(model)
    info, _, _, runner, specs = _pool(handle, n=2, seed=1)
    before = runner.run(specs)
    fp_before = intact_fingerprint(handle, info, sdpa_backend="math")
    for p in model.parameters():
        p.data.add_(1e-3)  # bypasses _version and data_ptr; the handle shares no tensor
    assert checkpoint_fingerprint(model) != handle.checkpoint
    handle.verify()  # the private copy still hashes to its registered identity
    assert checkpoint_fingerprint(handle.module) == handle.checkpoint
    _, _, _, again, specs2 = _pool(handle, n=2, seed=1)
    after = again.run(specs2)
    assert after.digest == before.digest
    assert after.output("v1.g1")["energy"] == before.output("v1.g1")["energy"]
    assert intact_fingerprint(handle, info, sdpa_backend="math") == fp_before
    # The source still replays under its pins: the executors run the frozen copy.
    cf = runner.counterfactual(before.run_id, resample=["v0.g1"])
    assert cf.output("v0.g1")["energy"] == before.output("v0.g1")["energy"]
    # Every logged checkpoint sha is the sha of the weights that actually ran.
    recorded = _events(again.log, after.run_id, EventType.ACTIVITY_RECORDED)
    assert {e.payload["fingerprint"]["checkpoint"] for e in recorded} == \
        {checkpoint_fingerprint(handle.module)}


def test_a_write_to_the_handle_module_is_refused_at_the_next_verify_boundary():
    handle = ModelHandle(tiny_intact(2))
    _, proposer, verifier, runner, specs = _pool(handle, n=2, seed=2)
    source = runner.run(specs)
    calls = (proposer.model_calls, verifier.model_calls)
    next(handle.module.parameters()).data.add_(1e-3)
    with pytest.raises(ConfigurationError, match="model mutated after registration") as caught:
        handle.verify()
    assert isinstance(caught.value, ModelMutatedError) and isinstance(caught.value, TerminalError)
    with pytest.raises(ModelMutatedError):
        handle.verify()  # stays refused
    # A new run id is a verify boundary: every node fails terminally, no model call.
    _, p2, v2, fresh, specs2 = _pool(handle, n=2, seed=2)
    result = fresh.run(specs2, run_id="after-write")
    assert result.status != "completed"
    _failed(result, "p0.g0", "model_mutated")
    assert p2.model_calls == 0 and v2.model_calls == 0
    with pytest.raises(CounterfactualViolation):
        runner.counterfactual(source.run_id, resample=["v0.g1"])
    assert (proposer.model_calls, verifier.model_calls) == calls


def test_a_mid_run_write_is_caught_by_verify_every_one():
    handle = ModelHandle(tiny_intact(3), verify_every=1)
    info = tiny_info(83, batch=1)
    verifier = IntactVerifierExecutor(handle)

    def vandal(ctx):
        next(handle.module.parameters()).data.add_(1e-3)
        return {"done": True}

    runner = Runner(MemoryLog(), {"v": verifier, "vandal": vandal})
    plan = torch.zeros(1, 2, 4)
    result = runner.run([
        NodeSpec("first", "v", params={"info": info, "plan": plan}),
        NodeSpec("vandal", "vandal", inputs=("first",)),
        NodeSpec("second", "v", inputs=("vandal",), params={"info": info, "plan": plan + 1}),
    ])
    assert result.graph.nodes["first.g0"].state == NodeState.COMPLETED
    _failed(result, "second.g2", "model_mutated")
    assert verifier.model_calls == 1


# ============================================================ models as dataflow (G5-01)


def _trained_pair():
    """Two models and a store: the 'training stub' emits the second one's reference."""
    base, trained = tiny_intact(4), tiny_intact(5)
    store = ModelStore()
    ref = store.register(trained)
    assert store.register(ModelHandle(trained)) == ref and len(store) == 1  # idempotent
    assert ref in store and store.refs() == [ref]
    assert ref == {"checkpoint": checkpoint_fingerprint(trained),
                   "model_config": model_config_digest(trained)}
    return base, trained, store, ref


def test_model_input_scores_with_the_referenced_model():
    base, trained, store, ref = _trained_pair()
    info = tiny_info(84, batch=1)
    plan = torch.randn((1, 3, 4), generator=torch.Generator().manual_seed(1))
    verifier = IntactVerifierExecutor(model_input="train", models=store)
    proposer = IntactProposerExecutor(model_input="train", models=store, horizon=3)
    runner = Runner(MemoryLog(), {"emit": _emit, "wm": verifier, "act": proposer})
    result = runner.run([
        NodeSpec("train", "emit", params={"model_ref": ref}),
        NodeSpec("score", "wm", inputs=("train",), params={"info": info, "plan": plan}),
        NodeSpec("act", "act", inputs=("train",), params={"info": info}),
    ])
    assert result.status == "completed" and result.replay.ok
    with sdpa_context("math"):
        direct = float(per_env_energy(trained, info, plan)[0])
        stale = float(per_env_energy(base, info, plan)[0])
        direct_plan = aligned_direct_plan(trained, info, 3)[0]
    out = result.output("score.g1")
    assert out["energy"] == direct and out["energy"] != stale
    assert out["checkpoint"] == ref["checkpoint"] and out["model_input"] == "train.g0"
    assert torch.equal(result.output("act.g1")["plan"], direct_plan)
    recorded = _events(runner.log, result.run_id, EventType.ACTIVITY_RECORDED)
    assert len(recorded) == 2
    for event in recorded:
        assert event.payload["fingerprint"]["checkpoint"] == ref["checkpoint"]
        assert event.payload["fingerprint"]["model_config"] == ref["model_config"]

    # do(train = another model): the cone re-scores with the model the graph now carries.
    other = tiny_intact(6)
    other_ref = store.register(other)
    cf = runner.counterfactual(result.run_id, replace_outputs={"train.g0": {"model_ref": other_ref}})
    with sdpa_context("math"):
        assert cf.output("score.g1")["energy"] == float(per_env_energy(other, info, plan)[0])
    assert cf.output("score.g1")["checkpoint"] == other_ref["checkpoint"]


def test_an_ignored_model_input_fails_the_node():
    base, _, _, ref = _trained_pair()
    info = tiny_info(85, batch=1)
    plan = torch.zeros(1, 3, 4)
    verifier = IntactVerifierExecutor(base)
    proposer = IntactProposerExecutor(ModelHandle(base), horizon=2)
    runner = Runner(MemoryLog(), {"emit": _emit, "wm": verifier, "act": proposer}, max_retries=2)
    own = {"checkpoint": checkpoint_fingerprint(base), "model_config": model_config_digest(base)}
    result = runner.run([
        NodeSpec("train", "emit", params={"model_ref": ref}),
        NodeSpec("same", "emit", params={"model_ref": own}),
        NodeSpec("junk", "emit", params={"model_ref": "latest"}),
        NodeSpec("score", "wm", inputs=("train",), params={"info": info, "plan": plan}),
        NodeSpec("act", "act", inputs=("train",), params={"info": info}),
        NodeSpec("malformed", "wm", inputs=("junk",), params={"info": info, "plan": plan}),
        # A reference to the executor's own model is not ignored: nothing to refuse.
        NodeSpec("ok", "wm", inputs=("same",), params={"info": info, "plan": plan}),
    ])
    for node_id in ("score.g1", "act.g1", "malformed.g1"):
        _failed(result, node_id, "model_input_ignored")
    assert result.graph.nodes["ok.g1"].state == NodeState.COMPLETED
    assert verifier.model_calls == 1 and proposer.model_calls == 0


def test_unknown_model_refs_fail_closed():
    _, trained, store, ref = _trained_pair()
    info = tiny_info(86, batch=1)
    plan = torch.zeros(1, 3, 4)
    verifier = IntactVerifierExecutor(model_input="train", models=store)
    runner = Runner(MemoryLog(), {"emit": _emit, "wm": verifier}, max_retries=2)
    unknown = {"checkpoint": "0" * 64, "model_config": ref["model_config"]}
    wrong_config = {"checkpoint": ref["checkpoint"], "model_config": "0" * 64}
    result = runner.run([
        NodeSpec("train", "emit", params={"model_ref": unknown}),
        NodeSpec("score", "wm", inputs=("train",), params={"info": info, "plan": plan}),
        NodeSpec("other", "emit", params={"model_ref": ref}),
        NodeSpec("not_declared", "wm", inputs=("other",), params={"info": info, "plan": plan}),
    ])
    _failed(result, "score.g1", "unknown_model_ref")
    _failed(result, "not_declared.g1", "unknown_model_ref")  # no input with key 'train'
    assert verifier.model_calls == 0
    second = Runner(MemoryLog(), {"emit": _emit, "wm": verifier})
    for bad in (wrong_config, None, "x"):
        params = {} if bad is None else {"model_ref": bad}
        r = second.run([NodeSpec("train", "emit", params=params),
                        NodeSpec("score", "wm", inputs=("train",), params={"info": info, "plan": plan})])
        _failed(r, "score.g1", "unknown_model_ref")
    with pytest.raises(KeyError):
        store.resolve(unknown)
    assert store.resolve(ref).checkpoint == checkpoint_fingerprint(trained)


def test_model_binding_arguments_are_validated():
    model, store = tiny_intact(0), ModelStore()
    for cls in (IntactProposerExecutor, IntactVerifierExecutor):
        with pytest.raises(ValueError):
            cls()
        with pytest.raises(ValueError):
            cls(model, model_input="train", models=store)
        with pytest.raises(TypeError):
            cls(model_input="train")
        with pytest.raises(ValueError):
            cls(model, models=store)
        with pytest.raises(ValueError):
            cls(model_input="", models=store)
        with pytest.raises(ValueError):
            cls(model, fingerprint_mode="loose")
    # A stored model the proposer cannot use (no intent actor) is a terminal 'bad_model'.
    actorless = tiny_intact(0)
    actorless.intent_actor = None
    ref = store.register(actorless)
    proposer = IntactProposerExecutor(model_input="train", models=store)
    runner = Runner(MemoryLog(), {"emit": _emit, "act": proposer}, max_retries=2)
    result = runner.run([NodeSpec("train", "emit", params={"model_ref": ref}),
                         NodeSpec("act", "act", inputs=("train",), params={"info": tiny_info(1, batch=1)})])
    _failed(result, "act.g1", "bad_model")


# ============================================================ pure noise samples (G1-15)

K = 16


def _noise_pool(*, with_verifiers=False, addresses=False):
    model = tiny_intact(7)
    info = tiny_info(87, batch=1)
    proposer = IntactProposerExecutor(model, horizon=4, echo_info=True)
    verifier = IntactVerifierExecutor(model)
    sampler = IntactPlanNoiseExecutor(noise_std=0.3, echo_info=True)
    runner = Runner(MemoryLog(), {"direct": proposer, "noise": sampler, "wm": verifier}, run_seed=5)
    specs = [NodeSpec("direct", "direct", params={"info": info, "anchor": True})]
    specs += [NodeSpec(f"s{i:02d}", "noise", inputs=("direct",), params={"noise_material": i},
                       address=["sample", i] if addresses else None) for i in range(K)]
    if with_verifiers:
        specs += [NodeSpec(f"wm{i:02d}", "wm", inputs=(f"s{i:02d}",)) for i in range(K)]
    return model, info, proposer, verifier, runner, specs


def test_a_sixteen_sample_pool_costs_one_actor_call():
    model, info, proposer, _, runner, specs = _noise_pool()
    result = runner.run(specs)
    assert result.status == "completed" and result.replay.ok
    recorded = _events(runner.log, result.run_id, EventType.ACTIVITY_RECORDED)
    assert [e.payload["kind"] for e in recorded] == ["intact.direct_plan"]
    assert proposer.model_calls == 1
    samples = [result.output(f"s{i:02d}.g1") for i in range(K)]
    assert len({s["plan_sha256"] for s in samples}) == K
    base = result.output("direct.g0")
    with sdpa_context("math"):
        assert torch.equal(base["plan"], aligned_direct_plan(model, info, 4)[0])
    for sample in samples:
        assert sample["anchor"] is False and sample["final_answer"] == sample["plan_sha256"]
        assert sample["base"] == {"node": "direct.g0", "plan_sha256": base["plan_sha256"]}
        assert sample["noise"]["keyed_by"] == "node" and sample["noise"]["std"] == 0.3
        assert (sample["pairing"], sample["horizon"], sample["checkpoint"]) == \
            (base["pairing"], base["horizon"], base["checkpoint"])
        generator = torch.Generator().manual_seed(sample["noise"]["seed"])
        expected = base["plan"] + 0.3 * torch.randn(base["plan"].shape, generator=generator)
        assert torch.equal(sample["plan"], expected)
        assert torch.equal(sample["info"]["pixels"], info["pixels"])

    assert verify_run(runner.log, result.run_id, strict=True).ok
    # Re-drawing one sample under a new seed: zero model calls, only that sample changes.
    cf = runner.counterfactual(result.run_id, resample_seeds={"s03.g1": 12345})
    assert cf.replay.ok and proposer.model_calls == 1
    assert _events(runner.log, cf.run_id, EventType.ACTIVITY_RECORDED) == []
    assert cf.output("s03.g1")["plan_sha256"] != result.output("s03.g1")["plan_sha256"]
    assert cf.output("s03.g1")["base"] == result.output("s03.g1")["base"]
    for i in range(K):
        if i != 3:
            assert cf.output(f"s{i:02d}.g1")["plan_sha256"] == samples[i]["plan_sha256"]
    # A plain counterfactual re-execution of a sample reproduces it (it is a pure node).
    same = runner.counterfactual(result.run_id, resample=["s05.g1"])
    assert same.output("s05.g1")["plan_sha256"] == samples[5]["plan_sha256"]
    assert proposer.model_calls == 1


def test_a_128_sample_pool_records_one_direct_plan_activity():
    """The scoping gap's own acceptance size (G1-15)."""
    model = tiny_intact(7)
    info = tiny_info(87, batch=1)
    proposer = IntactProposerExecutor(model, horizon=4)
    runner = Runner(MemoryLog(), {"direct": proposer, "noise": IntactPlanNoiseExecutor(noise_std=0.3)},
                    run_seed=5)
    n = 128
    specs = [NodeSpec("direct", "direct", params={"info": info, "anchor": True})]
    specs += [NodeSpec(f"s{i:03d}", "noise", inputs=("direct",), params={"noise_material": i})
              for i in range(n)]
    result = runner.run(specs)
    assert result.status == "completed"
    recorded = _events(runner.log, result.run_id, EventType.ACTIVITY_RECORDED)
    assert [e.payload["kind"] for e in recorded] == ["intact.direct_plan"]
    assert len({result.output(f"s{i:03d}.g1")["plan_sha256"] for i in range(n)}) == n
    cf = runner.counterfactual(result.run_id, resample_seeds={"s064.g1": 7}, pinned_mode="copy")
    assert proposer.model_calls == 1 and cf.calls.total_fresh == 0
    assert cf.output("s064.g1")["plan_sha256"] != result.output("s064.g1")["plan_sha256"]


def test_noise_samples_feed_verifiers_and_address_keyed_noise_survives_a_rename():
    _, _, proposer, verifier, runner, specs = _noise_pool(with_verifiers=True, addresses=True)
    result = runner.run(specs)
    assert result.status == "completed"
    assert proposer.model_calls == 1 and verifier.model_calls == K
    assert result.output("s00.g1")["noise"]["keyed_by"] == "address"
    assert result.output("wm04.g2")["plan_sha256"] == result.output("s04.g1")["plan_sha256"]
    assert result.output("wm04.g2")["anchor"] is False
    # The same address under another node key draws the same noise (and a new address a new one).
    renamed = [s if not s.key.startswith("s") else
               NodeSpec("t" + s.key[1:], s.kind, inputs=s.inputs, params=s.params, address=s.address)
               for s in specs[:K + 1]]
    other = Runner(MemoryLog(), runner.registry, run_seed=5).run(renamed)
    assert other.output("t04.g1")["plan_sha256"] == result.output("s04.g1")["plan_sha256"]
    assert proposer.model_calls == 1 + 1


@pytest.mark.parametrize(
    "inputs,params,reason",
    [
        ((), {}, "bad_inputs"),
        (("direct", "direct2"), {}, "bad_inputs"),
        (("direct",), {"noise_std": -1}, "bad_params"),
        (("direct",), {"noise_std": True}, "bad_params"),
        (("ints",), {}, "bad_plan"),
        (("direct",), {"noise_std": "0.1"}, "bad_params"),
    ],
)
def test_noise_executor_contract(inputs, params, reason):
    plan = torch.zeros(1, 2, 4)
    runner = Runner(MemoryLog(), {"emit": _emit, "noise": IntactPlanNoiseExecutor(noise_std=0.1)},
                    max_retries=2)
    result = runner.run([
        NodeSpec("direct", "emit", params={"plan": plan}),
        NodeSpec("direct2", "emit", params={"plan": plan}),
        NodeSpec("ints", "emit", params={"plan": torch.zeros(1, 2, 4, dtype=torch.int64)}),
        NodeSpec("s", "noise", inputs=inputs, params=params),
    ])
    _failed(result, "s.g1" if inputs else "s.g0", reason)


def test_noise_executor_needs_a_std_and_zero_std_copies_the_base():
    plan = torch.ones(1, 2, 4)
    for bad in (-0.1, float("inf"), float("nan"), True, "0.1"):
        with pytest.raises(ValueError):
            IntactPlanNoiseExecutor(noise_std=bad)
    # A non-finite std cannot even be planned: params are canonical JSON.
    with pytest.raises(SerializationError):
        Runner(MemoryLog(), {"noise": IntactPlanNoiseExecutor()}).run(
            [NodeSpec("s", "noise", params={"noise_std": float("inf")})])
    runner = Runner(MemoryLog(), {"emit": _emit, "noise": IntactPlanNoiseExecutor()}, max_retries=0)
    result = runner.run([
        NodeSpec("direct", "emit", params={"plan": plan}),
        NodeSpec("none", "noise", inputs=("direct",)),
        NodeSpec("zero", "noise", inputs=("direct",), params={"noise_std": 0}),
    ])
    _failed(result, "none.g1", "bad_params")
    assert torch.equal(result.output("zero.g1")["plan"], plan)
    assert "checkpoint" not in result.output("zero.g1")


# ============================================================ prefix energies (G3-07 slice)

HORIZON = 6


@pytest.mark.parametrize("seed", range(5))
def test_prefix_energies_equal_separate_prefix_scorings(seed):
    """Measured exactness on tiny_intact (CPU, float32, math SDPA): bitwise equality."""
    model = tiny_intact(seed)
    info = tiny_info(100 + seed, batch=2)
    plan = torch.randn((2, HORIZON, 4), generator=torch.Generator().manual_seed(seed))
    snapshot = checkpoint_fingerprint(model)
    with sdpa_context("math"):
        energies = prefix_energies(model, info, plan)
        separate = torch.stack(
            [per_env_energy(model, info, plan[:, :h]) for h in range(1, HORIZON + 1)], dim=1
        )
        full = per_env_energy(model, info, plan)
    assert energies.shape == (2, HORIZON) and energies.dtype == torch.float32
    assert torch.equal(energies, separate)
    assert torch.equal(energies[:, -1], full)
    assert not energies.is_inference()
    assert checkpoint_fingerprint(model) == snapshot and set(info) == {"pixels", "goal", "action"}
    # The columns are genuinely different energies (the test is not vacuous).
    assert len({float(v) for v in energies[0]}) == HORIZON


def test_prefix_energies_contract():
    model = tiny_intact(0)
    info = tiny_info(100, batch=1)
    plan = torch.zeros(1, 3, 4)
    with pytest.raises(ValueError):
        prefix_energies(model, tiny_info(100, batch=1, frames=2), plan)
    with pytest.raises(ValueError):
        prefix_energies(model, info, plan[0])
    with pytest.raises(ValueError):
        prefix_energies(model, info, torch.zeros(2, 3, 4))
    with pytest.raises(ValueError):
        prefix_energies(model, info, torch.zeros(1, 0, 4))
    bad = plan.clone()
    bad[0, 1, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        prefix_energies(model, info, bad)
    model.train()
    with pytest.raises(ValueError):
        prefix_energies(model, info, plan)


# ============================================================ identity fingerprints (IN-01 slice)


def _fp_setup(mode):
    model = tiny_intact(8)
    _, proposer, verifier, runner, specs = _pool(model, n=2, seed=8, fingerprint_mode=mode)
    return model, proposer, verifier, runner, specs


@pytest.fixture
def restore_threads():
    threads = torch.get_num_threads()
    yield threads
    torch.set_num_threads(threads)


def test_identity_mode_reuses_pins_across_a_thread_count_change(restore_threads):
    other = 1 if restore_threads != 1 else 2
    assert FINGERPRINT_MODES == ("strict", "identity")

    _, proposer, verifier, strict, specs = _fp_setup("strict")
    strict_run = strict.run(specs)
    _, ip, iv, ident, ispecs = _fp_setup("identity")
    ident_run = ident.run(ispecs)
    calls = (ip.model_calls, iv.model_calls)

    # The numerics profile is on the logged activity and outside its key.
    for event in _events(ident.log, ident_run.run_id, EventType.ACTIVITY_RECORDED):
        payload = event.payload
        assert sorted(payload["fingerprint"]) == sorted(IDENTITY_FIELDS)
        numerics = payload["numerics"]
        assert numerics["torch"]["num_threads"] == restore_threads
        assert {k: numerics[k] for k in IDENTITY_FIELDS} == payload["fingerprint"]
        assert {"python", "device"} <= set(numerics)
        assert payload["key"] == activity_key(payload["kind"], payload["request"], payload["fingerprint"])
    for event in _events(strict.log, strict_run.run_id, EventType.ACTIVITY_RECORDED):
        assert "numerics" not in event.payload
        assert event.payload["fingerprint"]["torch"]["num_threads"] == restore_threads
    # Same computation either way.
    assert ident_run.output("v1.g1")["energy"] == strict_run.output("v1.g1")["energy"]

    torch.set_num_threads(other)
    with pytest.raises(CounterfactualViolation):
        strict.counterfactual(strict_run.run_id, resample=["v1.g1"])
    cf = ident.counterfactual(ident_run.run_id, resample=["v1.g1"])
    assert cf.replay.ok and cf.cone == frozenset({"v1.g1"})
    assert (ip.model_calls, iv.model_calls) == (calls[0], calls[1] + 1)
    # The fresh cone activity records the numerics it actually ran under.
    fresh = _events(ident.log, cf.run_id, EventType.ACTIVITY_RECORDED)
    assert len(fresh) == 1 and fresh[0].payload["numerics"]["torch"]["num_threads"] == other


@pytest.mark.parametrize("mode", FINGERPRINT_MODES)
def test_a_changed_checkpoint_or_config_refuses_in_both_modes(mode):
    model, proposer, verifier, runner, specs = _fp_setup(mode)
    source = runner.run(specs)
    calls = (proposer.model_calls, verifier.model_calls)
    model.predict_residual = not model.predict_residual  # same weights, other configuration
    with pytest.raises(CounterfactualViolation):
        runner.counterfactual(source.run_id, resample=["v1.g1"])
    model.predict_residual = not model.predict_residual
    runner.counterfactual(source.run_id, resample=["v1.g1"], run_id=f"ok-{mode}")
    with torch.no_grad():
        next(model.parameters()).add_(1e-3)
    with pytest.raises(CounterfactualViolation):
        runner.counterfactual(source.run_id, resample=["v1.g1"])
    assert (proposer.model_calls, verifier.model_calls) == (calls[0], calls[1] + 1)


# ============================================================ GuardedSelect anchors (G4-03)


def test_guarded_select_default_identity_is_unchanged():
    selector = GuardedSelect()
    assert selector.identity == HEAD_GUARDED_IDENTITY
    assert selector.params == {"key": "plan_sha256", "norm": None, "tie_break": "lowest_order",
                               "energy_field": "energy", "margin": 0.0, "anchor_field": "anchor"}
    assert GuardedSelect(anchor_by="flag", on_missing_anchor="first").identity == HEAD_GUARDED_IDENTITY
    assert GuardedSelect(anchor_by="content").identity != HEAD_GUARDED_IDENTITY
    assert GuardedSelect(on_missing_anchor="fail").identity != HEAD_GUARDED_IDENTITY
    spec = GuardedSelect(anchor_by="content", on_missing_anchor="fail").describe()
    rebuilt = selector_from_spec(spec["name"], spec["params"], identity=spec["identity"],
                                 version=spec["version"])
    assert isinstance(rebuilt, GuardedSelect) and rebuilt.anchor_by == "content"
    assert rebuilt.on_missing_anchor == "fail"
    with pytest.raises(ValueError):
        GuardedSelect(anchor_by="nearest")


def test_guarded_select_by_content_completes_on_several_flagged_reference_copies():
    """Guarded A re-scores the reference every round: several flagged copies of one plan."""
    model = tiny_intact(9)
    info = tiny_info(89, batch=1)
    proposer = IntactProposerExecutor(model, horizon=3)
    verifier = IntactVerifierExecutor(model)
    runner = Runner(MemoryLog(), {"p": proposer, "v": verifier}, run_seed=2)
    specs = [NodeSpec("ref", "p", params={"info": info, "anchor": True})]
    specs += [NodeSpec(f"alt{i}", "p", params={"info": info, "noise_std": 0.4, "noise_material": i})
              for i in range(3)]
    specs += [NodeSpec(f"v_ref_r{r}", "v", inputs=("ref",), params={"info": info}) for r in range(3)]
    specs += [NodeSpec(f"v_alt{i}", "v", inputs=(f"alt{i}",), params={"info": info}) for i in range(3)]
    result = runner.run(specs)
    pool = [Candidate(node_id, result.output(node_id))
            for node_id in sorted(result.outputs) if node_id.startswith("v_")]
    flagged = [c.id for c in pool if c.output["anchor"] is True]
    assert len(flagged) == 3  # one flagged copy per round
    with pytest.raises(Exception, match="ambiguous anchors"):
        GuardedSelect().select(pool)
    selection = GuardedSelect(anchor_by="content").select(pool)
    reference = result.output("v_ref_r0.g1")
    assert selection.output["energy"] <= reference["energy"]
    # The same choice as the single-flag workaround (flag only the round-0 copy).
    single = [Candidate(c.id, {**c.output, "anchor": c.id == "v_ref_r0.g1"}) for c in pool]
    workaround = GuardedSelect().select(single)
    assert selection.output["plan_sha256"] == workaround.output["plan_sha256"]
    assert selection.output["energy"] == workaround.output["energy"]

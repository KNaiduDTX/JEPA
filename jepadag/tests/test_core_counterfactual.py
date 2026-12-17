"""J4/J5 counterfactuals: pin every activity outside affected ∪ desc(affected), log the pins,
re-execute only the cone, and refuse (CounterfactualViolation) when a non-descendant does
not reproduce byte-identically.  Call counters prove what ran."""

from __future__ import annotations

import sqlite3

import pytest

from jepadag.canonical import canonical_dumps
from jepadag.graph import NodeSpec
from jepadag.log import ChainError, EventType, MemoryLog, SQLiteLog
from jepadag.runner import (
    ConfigurationError,
    CounterfactualViolation,
    ExecutionResult,
    ReplayMismatch,
    Runner,
    load_run,
    verify_run,
)

from ._core_fixtures import (
    LLM_COST,
    Q,
    Chat,
    Counted,
    answers_for,
    count_events,
    events_of,
    exploding,
    majority_phi,
    proposer,
    refinement_registry,
    refinement_seeds,
    sc_specs,
)

PROPS = [f"prop_{i:02d}.g0" for i in range(5)]


def _base(values, *, log=None, allow_failed=True):
    log = log or MemoryLog()
    chat = Chat(answers_for(values))
    prop = proposer(chat)
    phi = Counted(majority_phi)
    runner = Runner(log, {"prop": prop, "phi": phi})
    src = runner.run(sc_specs(len(values), allow_failed=allow_failed))
    return log, runner, src, chat, prop, phi


def _non_descendants_identical(src, cf):
    for nid in src.graph.nodes:
        if nid in cf.cone:
            continue
        assert canonical_dumps(cf.graph.nodes[nid].output) == canonical_dumps(src.graph.nodes[nid].output)
        assert cf.graph.nodes[nid].state == src.graph.nodes[nid].state


# ----------------------------------------------------------------------------- T1.8


def test_t18_replay_mode_reexecutes_only_the_cone_and_bills_nothing_else():
    log, runner, src, chat, prop, phi = _base([17, 17, 17, 42, 42])
    assert src.terminal_output["answer"] == 17
    chat42 = Chat({"prop_00": 42})
    replacement = proposer(chat42)
    chat_before, prop_before, phi_before = chat.total, dict(prop.calls), phi.total

    cf = runner.counterfactual(src.run_id, replace_executors={"prop_00.g0": replacement})

    assert cf.cone == {"prop_00.g0", "phi.g1"}
    assert cf.source_run_id == src.run_id
    assert cf.terminal_output["answer"] == 42  # 17 -> 42
    # exactly one new model call, made by the cone; none by the original model
    assert chat42.total == 1 and chat.total == chat_before
    assert replacement.calls == {"prop_00.g0": 1}
    assert phi.total == phi_before + 1
    # non-descendants: executor re-run once against sealed pins, zero model calls
    assert {n: prop.calls[n] - prop_before[n] for n in PROPS} == {
        "prop_00.g0": 0, "prop_01.g0": 1, "prop_02.g0": 1, "prop_03.g0": 1, "prop_04.g0": 1,
    }
    assert cf.calls.pinned_executions == {n: 1 for n in PROPS[1:]}
    assert cf.calls.fresh == {"prop_00.g0": 1}
    assert cf.calls.replayed == {n: 1 for n in PROPS[1:]}
    assert count_events(log, cf.run_id, EventType.ACTIVITY_RECORDED) == 1
    assert count_events(log, cf.run_id, EventType.ACTIVITY_PINNED) == 4
    for e in events_of(log, cf.run_id, EventType.ACTIVITY_REPLAYED):
        assert e.payload["cost"] == 0.0 and e.payload["origin"] == "pinned"
    # pinned activities are never billed
    for n in PROPS[1:]:
        assert cf.graph.billed_cost(n) == 0.0
    assert cf.graph.billed_cost() == LLM_COST
    for e in events_of(log, cf.run_id, EventType.ACTIVITY_PINNED):
        assert e.payload["cost"] == 0.0 and e.payload["source_cost"] == LLM_COST
    _non_descendants_identical(src, cf)
    # the counterfactual log contains its pins: it is self-contained and replayable
    pinned = {(e.node_id, e.payload["key"]) for e in events_of(log, cf.run_id, EventType.ACTIVITY_PINNED)}
    expected = {(n, k) for n in src.graph.nodes if n not in cf.cone for k in src.graph.activities.get(n, {})}
    assert pinned == expected
    assert verify_run(log, cf.run_id).ok and cf.replay.ok
    reloaded = load_run(log, cf.run_id)
    acts = reloaded.activities["prop_01.g0"]
    assert all(a.origin == "pinned" and a.source_run_id == src.run_id for a in acts.values())


def test_copy_mode_never_calls_non_descendant_executors():
    log, _, src, chat, _, _ = _base([17, 17, 17, 42, 42])
    guard = Counted(exploding)
    phi = Counted(majority_phi)
    runner = Runner(log, {"prop": guard, "phi": phi})
    replacement = proposer(Chat({"prop_00": 42}))
    calls_before = chat.total

    cf = runner.counterfactual(
        src.run_id, replace_executors={"prop_00.g0": replacement}, pinned_mode="copy"
    )

    assert guard.total == 0 and chat.total == calls_before
    assert replacement.total == 1 and phi.calls == {"phi.g1": 1}
    assert cf.calls.executor == {"phi.g1": 1, "prop_00.g0": 1}
    assert cf.calls.total_fresh == 1 and cf.calls.total_replayed == 0 and cf.calls.total_pinned == 4
    assert cf.terminal_output["answer"] == 42
    origins = {n: cf.graph.nodes[n].origin for n in PROPS}
    assert origins == {"prop_00.g0": "executed", **{n: "pinned_copy" for n in PROPS[1:]}}
    _non_descendants_identical(src, cf)
    assert verify_run(log, cf.run_id).ok


# ----------------------------------------------------------------------------- interventions


def test_remove_is_seen_by_the_phi_validity_filter_and_costs_zero_calls():
    log, _, src, chat, _, _ = _base([17, 17, 17, 42, 42])
    guard = Counted(exploding)
    phi = Counted(majority_phi)
    runner = Runner(log, {"prop": guard, "phi": phi})
    before = chat.total
    cf = runner.counterfactual(src.run_id, remove=("prop_00.g0", "prop_01.g0"), pinned_mode="copy")
    assert cf.cone == {"prop_00.g0", "prop_01.g0", "phi.g1"}
    assert cf.terminal_output == {
        "answer": 42, "n_valid": 3, "excluded": {"prop_00.g0": "removed", "prop_01.g0": "removed"},
    }
    assert guard.total == 0 and chat.total == before and phi.total == 1
    assert cf.calls.total_fresh == 0
    assert cf.graph.nodes["prop_00.g0"].state == "removed"
    assert count_events(log, cf.run_id, EventType.NODE_REMOVED) == 2


def test_remove_blocks_fail_closed_consumers():
    log, runner, src, *_ = _base([1, 2], allow_failed=False)
    cf = runner.counterfactual(src.run_id, remove=("prop_00.g0",))
    assert cf.status == "partial" and cf.graph.state_of("phi.g1") == "blocked"
    assert cf.terminal_output is None


def test_remove_propagates_as_blocked_through_a_per_lineage_verifier():
    def verifier(ctx):
        (prop_out,) = ctx.inputs.values()
        return {"answer": prop_out["answer"], "energy": 0.5}

    chat = Chat(answers_for([5, 5, 13]))
    log = MemoryLog()
    runner = Runner(log, {"prop": proposer(chat), "wm": verifier, "phi": majority_phi})
    specs = [NodeSpec(f"prop_{i:02d}", "prop", params=dict(Q)) for i in range(3)]
    specs += [NodeSpec(f"wm_{i:02d}", "wm", inputs=(f"prop_{i:02d}",)) for i in range(3)]
    specs += [NodeSpec("phi", "phi", inputs=tuple(f"wm_{i:02d}" for i in range(3)), allow_failed_inputs=True)]
    src = runner.run(specs)
    cf = runner.counterfactual(src.run_id, remove=("prop_00.g0",))
    assert cf.cone == {"prop_00.g0", "wm_00.g1", "phi.g2"}
    # the verifier is blocked, but the phi sees the root cause: the spec's reason "removed"
    assert cf.terminal_output["excluded"] == {"wm_00.g1": "removed"}
    record = cf.graph.inputs_of("phi.g2")["wm_00.g1"]
    assert record["state"] == "blocked" and record["reason"] == "removed"
    assert "prop_00.g0" in record["detail"]
    assert cf.terminal_output["answer"] == 5 and cf.terminal_output["n_valid"] == 2


def test_replace_outputs_is_do_intervention_without_executing_the_node():
    log, runner, src, chat, prop, _ = _base([17, 17, 42, 42, 42])
    assert src.terminal_output["answer"] == 42
    before = dict(prop.calls)
    cf = runner.counterfactual(src.run_id, replace_outputs={"prop_02.g0": {"answer": 17}}, pinned_mode="copy")
    assert cf.cone == {"prop_02.g0", "phi.g1"}
    assert cf.terminal_output["answer"] == 17
    assert dict(prop.calls) == before
    rec = cf.graph.nodes["prop_02.g0"]
    assert rec.origin == "replaced" and rec.attempts == 0
    spec = cf.graph.run_info["counterfactual"]
    assert spec["replace_outputs"] == {"prop_02.g0": {"output": {"answer": 17}, "added": []}}
    assert spec["affected"] == ["prop_02.g0"] and spec["cone"] == ["phi.g1", "prop_02.g0"]


def test_resample_reexecutes_with_fresh_activities():
    log, runner, src, chat, _, _ = _base([5, 5, 13, 13, 7])
    before = chat.calls.copy()
    cf = runner.counterfactual(src.run_id, resample=("prop_01.g0",))
    assert chat.calls["prop_01"] == before["prop_01"] + 1
    assert sum(chat.calls.values()) == sum(before.values()) + 1
    assert cf.terminal_output == src.terminal_output  # the planted model is deterministic
    assert cf.calls.fresh == {"prop_01.g0": 1}


def test_keyed_rng_resample_reproduces_exactly():
    def sampler(ctx):
        return {"answer": ctx.rng("sample").randrange(1000)}

    log = MemoryLog()
    runner = Runner(log, {"s": sampler, "phi": majority_phi}, run_seed=11)
    src = runner.run([NodeSpec("s_00", "s"), NodeSpec("s_01", "s"),
                      NodeSpec("phi", "phi", inputs=("s_00", "s_01"))])
    outcomes = {
        canonical_dumps(runner.counterfactual(src.run_id, resample=("s_00.g0",)).outputs["s_00.g0"])
        for _ in range(4)
    }
    assert outcomes == {canonical_dumps(src.outputs["s_00.g0"])}
    other_seed = runner.counterfactual(src.run_id, resample=("s_00.g0",), run_seed=12)
    assert other_seed.outputs["s_01.g0"] == src.outputs["s_01.g0"]  # pinned: source seed
    assert other_seed.outputs["s_00.g0"] != src.outputs["s_00.g0"]


# ----------------------------------------------------------------------------- violations


def test_hidden_executor_state_is_a_counterfactual_violation():
    state = {"n": 0}

    def leaky(ctx):
        state["n"] += 1  # state outside ctx.record / ctx.rng
        return {"answer": ctx.record("llm", {"b": ctx.key}, lambda: 1), "n": state["n"]}

    log = MemoryLog()
    runner = Runner(log, {"prop": leaky, "phi": majority_phi})
    src = runner.run(sc_specs(3))
    with pytest.raises(CounterfactualViolation):
        runner.counterfactual(src.run_id, resample=("prop_02.g0",))
    (cf_id,) = [r for r in log.runs() if r != src.run_id]
    assert count_events(log, cf_id, EventType.RUN_ABORTED) == 1
    failed = events_of(log, cf_id, EventType.NODE_FAILED)
    assert failed and failed[-1].payload["error"]["reason"] == "counterfactual_violation"
    assert load_run(log, cf_id).status == "aborted"
    with pytest.raises(ValueError):  # an aborted run cannot be a counterfactual source
        runner.counterfactual(cf_id, resample=("prop_02.g0",))
    # copy mode does not re-execute non-descendants, so it is unaffected
    assert runner.counterfactual(src.run_id, resample=("prop_02.g0",), pinned_mode="copy").replay.ok


def test_unpinned_activity_request_is_a_counterfactual_violation():
    state = {"n": 0}

    def drifting(ctx):
        state["n"] += 1
        return {"answer": ctx.record("llm", {"b": ctx.key, "nonce": state["n"]}, lambda: 7)}

    log = MemoryLog()
    runner = Runner(log, {"prop": drifting, "phi": majority_phi})
    src = runner.run(sc_specs(2))
    with pytest.raises(CounterfactualViolation, match="not pinned"):
        runner.counterfactual(src.run_id, resample=("prop_01.g0",))


def test_changed_checkpoint_fingerprint_under_pin_refuses():
    ckpt = {"sha": "aaa"}

    def verifier(ctx):
        energy = ctx.record("wm", {"plan": ctx.key}, lambda: 0.25, fingerprint={"checkpoint": ckpt["sha"]})
        return {"answer": 1, "energy": energy}

    log = MemoryLog()
    runner = Runner(log, {"prop": verifier, "phi": majority_phi})
    src = runner.run(sc_specs(3))
    assert runner.counterfactual(src.run_id, resample=("prop_00.g0",)).replay.ok
    ckpt["sha"] = "bbb"
    with pytest.raises(CounterfactualViolation):
        runner.counterfactual(src.run_id, resample=("prop_00.g0",))


def test_counterfactual_of_a_counterfactual_chains_pins():
    log, runner, src, chat, _, _ = _base([17, 17, 17, 42, 42])
    cf1 = runner.counterfactual(src.run_id, replace_executors={"prop_00.g0": proposer(Chat({"prop_00": 42}))})
    before = chat.total
    cf2 = runner.counterfactual(cf1.run_id, resample=("prop_04.g0",))
    assert chat.total == before + 1
    assert cf2.terminal_output["answer"] == 42
    origin = {e.node_id: e.payload["origin_run_id"] for e in events_of(log, cf2.run_id, EventType.ACTIVITY_PINNED)}
    assert origin == {"prop_00.g0": cf1.run_id, "prop_01.g0": src.run_id,
                      "prop_02.g0": src.run_id, "prop_03.g0": src.run_id}
    sources = {e.payload["source_run_id"] for e in events_of(log, cf2.run_id, EventType.ACTIVITY_PINNED)}
    assert sources == {cf1.run_id}
    # prop_00 was settled by a replacement executor in cf1: it is copied, not re-run
    assert cf2.graph.nodes["prop_00.g0"].origin == "pinned_copy"
    assert cf2.graph.nodes["prop_00.g0"].source_origin == "executed"
    assert cf2.calls.pinned_executions == {n: 1 for n in PROPS[1:4]}
    assert verify_run(log, cf2.run_id).ok


def _lineage_graph(values):
    def verifier(ctx):
        (prop_out,) = ctx.inputs.values()
        return {"answer": prop_out["answer"], "energy": 0.5}

    chat = Chat(answers_for(values))
    log = MemoryLog()
    runner = Runner(log, {"prop": proposer(chat), "wm": verifier, "phi": majority_phi})
    k = len(values)
    specs = [NodeSpec(f"prop_{i:02d}", "prop", params=dict(Q)) for i in range(k)]
    specs += [NodeSpec(f"wm_{i:02d}", "wm", inputs=(f"prop_{i:02d}",)) for i in range(k)]
    specs += [NodeSpec("phi", "phi", inputs=tuple(f"wm_{i:02d}" for i in range(k)), allow_failed_inputs=True)]
    return log, runner, runner.run(specs), chat


def test_interventions_of_a_counterfactual_source_are_inherited_inside_the_new_cone():
    log, runner, src, chat = _lineage_graph([5, 5, 13])
    cf1 = runner.counterfactual(src.run_id, remove=("wm_01.g1",), replace_outputs={"wm_02.g1": {"answer": 7}})
    assert cf1.terminal_output["excluded"] == {"wm_01.g1": "removed"}
    cf2 = runner.counterfactual(cf1.run_id, resample=("prop_01.g0", "prop_02.g0"))
    assert cf2.cone == {"prop_01.g0", "wm_01.g1", "prop_02.g0", "wm_02.g1", "phi.g2"}
    inherited = cf2.graph.run_info["counterfactual"]["inherited"]
    assert inherited == {"remove": ["wm_01.g1"], "replace_outputs": ["wm_02.g1"]}
    assert cf2.graph.nodes["wm_01.g1"].state == "removed"
    assert cf2.outputs["wm_02.g1"] == {"answer": 7}
    assert cf2.terminal_output == cf1.terminal_output
    cf3 = runner.counterfactual(cf2.run_id, resample=("prop_00.g0",))
    rec = cf3.graph.nodes["wm_02.g1"]  # outside the cone: copied, never re-executed
    assert rec.origin == "pinned_copy" and rec.source_origin == "replaced"
    cf4 = runner.counterfactual(cf3.run_id, resample=("prop_02.g0",))
    assert cf4.outputs["wm_02.g1"] == {"answer": 7}  # replacement survives a chain of copies
    assert cf4.graph.run_info["counterfactual"]["inherited"]["replace_outputs"] == ["wm_02.g1"]
    for run in (cf1, cf2, cf3, cf4):
        assert verify_run(log, run.run_id).ok


def test_pinned_replay_uses_the_seed_each_node_actually_ran_with():
    def sampler(ctx):
        return {"answer": ctx.rng("sample").randrange(10**6)}

    log = MemoryLog()
    runner = Runner(log, {"s": sampler, "phi": majority_phi}, run_seed=11)
    src = runner.run([NodeSpec("s_00", "s"), NodeSpec("s_01", "s"), NodeSpec("phi", "phi", inputs=("s_00", "s_01"))])
    cf1 = runner.counterfactual(src.run_id, resample=("s_00.g0",), run_seed=12)
    assert cf1.graph.nodes["s_01.g0"].seed == 11 and cf1.graph.nodes["s_00.g0"].seed == 12
    # cf1's run seed is 12, but s_01 ran under 11: replaying it under 12 would diverge
    cf2 = runner.counterfactual(cf1.run_id, resample=("s_00.g0",))
    assert cf2.outputs["s_01.g0"] == src.outputs["s_01.g0"]
    assert cf2.outputs["s_00.g0"] == cf1.outputs["s_00.g0"]
    assert cf2.calls.pinned_executions == {"s_01.g0": 1}


def test_dynamic_lineages_are_pinned_with_their_added_nodes():
    chat_calls: list = []
    log = MemoryLog()
    registry = refinement_registry({0: 2, 1: 0, 2: 1}, chat_calls)
    runner = Runner(log, registry)
    src = runner.run(refinement_seeds(3))
    assert len(chat_calls) == 6

    def other_solver(ctx):
        return {"answer": ctx.record("llm", {"alt": ctx.key}, lambda: chat_calls.append("alt") or 99), "rev": 0}

    cf = runner.counterfactual(src.run_id, replace_executors={"solver_1.g0": other_solver})
    assert cf.cone == {"solver_1.g0", "checker_1.g1", "phi.g6"}
    assert chat_calls[6:] == ["alt"]  # lineages 0 and 2 replay their dynamic nodes for free
    assert cf.terminal_output == {"answers": {"checker_0.g5": 20, "checker_1.g1": 99, "checker_2.g3": 10}}
    for nid in ("solver_0.g4", "checker_0.g5", "solver_2.g2", "checker_2.g3"):
        assert cf.graph.nodes[nid].origin == "pinned_replay"
        assert cf.graph.nodes[nid].creator == src.graph.nodes[nid].creator
    _non_descendants_identical(src, cf)

    def accept_now(ctx):
        (sol,) = ctx.inputs.values()
        return {"verdict": "accept", "answer": sol["answer"]}

    shorter = runner.counterfactual(src.run_id, replace_executors={"checker_0.g1": accept_now})
    assert shorter.cone == {"checker_0.g1", "solver_0.g2", "checker_0.g3", "solver_0.g4",
                            "checker_0.g5", "phi.g6"}
    assert shorter.terminal_id == "phi.g4"
    assert shorter.terminal_output == {"answers": {"checker_0.g1": 0, "checker_1.g1": 0, "checker_2.g3": 10}}
    assert "solver_0.g2" not in shorter.graph.nodes
    assert shorter.calls.total_fresh == 0
    assert verify_run(log, shorter.run_id).ok


# ----------------------------------------------------------------------------- refusals


def test_tampered_source_is_refused(tmp_path):
    path = str(tmp_path / "cf.db")
    log = SQLiteLog(path)
    _, runner, src, *_ = _base([1, 2, 3], log=log)
    raw = sqlite3.connect(path)
    raw.execute(
        "UPDATE jepadag_events SET payload = replace(payload, '\"answer\":1', '\"answer\":3') "
        "WHERE run_id = ? AND type = ?",
        (src.run_id, EventType.NODE_COMPLETED),
    )
    raw.commit()
    raw.close()
    with pytest.raises(ChainError):
        runner.counterfactual(src.run_id, resample=("prop_00.g0",))
    log.close()


def test_invalid_interventions_are_refused_before_logging():
    log, runner, src, *_ = _base([1, 2, 3])
    runs = log.runs()
    with pytest.raises(ValueError):
        runner.counterfactual(src.run_id, remove=("prop_09.g0",))
    with pytest.raises(ValueError):
        runner.counterfactual(src.run_id, remove=("prop_00",))  # keys are not ids
    with pytest.raises(TypeError):
        runner.counterfactual(src.run_id, remove="prop_00.g0")
    with pytest.raises(ValueError):
        runner.counterfactual(src.run_id, remove=("prop_00.g0",), resample=("prop_00.g0",))
    with pytest.raises(ValueError):
        runner.counterfactual(src.run_id, pinned_mode="sometimes")
    with pytest.raises(ValueError):
        runner.counterfactual("no-such-run")
    with pytest.raises(TypeError):
        runner.counterfactual(src.run_id, replace_executors={"prop_00.g0": 5})
    with pytest.raises(ConfigurationError):
        Runner(log, {"prop": exploding}).counterfactual(src.run_id, resample=("prop_00.g0",))
    with pytest.raises(ConfigurationError):  # replay mode needs executors for pinned nodes
        Runner(log, {"phi": majority_phi}).counterfactual(src.run_id, resample=("phi.g1",))
    assert log.runs() == runs


def test_source_that_does_not_verify_is_refused():
    log, runner, src, *_ = _base([1, 2])
    # Forge a run whose declared hashes disagree with its fold (chain itself is valid).
    for e in log.read(src.run_id):
        payload = e.payload
        if e.type == EventType.RUN_COMPLETED:
            payload = dict(payload, hashes=dict(payload["hashes"], output="0" * 64))
        log.append("forged", e.type, e.node_id, payload)
    with pytest.raises(ReplayMismatch):
        runner.counterfactual("forged", resample=("prop_00.g0",))


def test_replace_outputs_may_add_nodes():
    log, runner, src, *_ = _base([1, 1])
    extra = ExecutionResult({"answer": 1}, add_nodes=(NodeSpec("note", "phi", inputs=("prop_00.g0",)),))
    cf = runner.counterfactual(src.run_id, replace_outputs={"prop_00.g0": extra})
    assert cf.graph.nodes["note.g1"].creator == "prop_00.g0"
    assert cf.outputs["note.g1"]["answer"] == 1

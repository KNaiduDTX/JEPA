"""J3/J4/J5: fail-closed dispatch, bounded retries, content-addressed activities with free
replays, dynamic lineages and joins, and strict end-of-run replay verification."""

from __future__ import annotations

import dataclasses
import json

import pytest

from jepadag.activities import Context, UnpinnedActivityError, activity_key, is_failed_input
from jepadag.canonical import SerializationError, canonical_dumps, tree_sha256
from jepadag.graph import CycleError, Graph, GraphError, JoinSpec, NodeSpec, NodeState
from jepadag.log import ChainError, Event, EventType, MemoryLog, SQLiteLog, compute_event_hash
from jepadag.runner import (
    ConfigurationError,
    ExecutionResult,
    ReplayMismatch,
    Runner,
    TerminalError,
    load_run,
    verify_run,
)

from ._core_fixtures import (
    LLM_COST,
    refinement_registry,
    refinement_seeds,
    Chat,
    Counted,
    answers_for,
    count_events,
    events_of,
    exploding,
    majority_phi,
    proposer,
    sc_specs,
)


def _sc(values, *, log=None, **runner_kw):
    log = log or MemoryLog()
    chat = Chat(answers_for(values))
    prop = proposer(chat)
    phi = Counted(majority_phi)
    runner = Runner(log, {"prop": prop, "phi": phi}, **runner_kw)
    res = runner.run(sc_specs(len(values)))
    return log, runner, res, chat, prop, phi


# ----------------------------------------------------------------------------- basics


def test_run_produces_outputs_digest_and_verified_replay():
    log, _, res, chat, prop, phi = _sc([17, 17, 17, 42, 42])
    assert res.status == "completed"
    assert res.terminal_id == "phi.g1"
    assert res.terminal_output == {"answer": 17, "n_valid": 5, "excluded": {}}
    assert res.digest == log.digest(res.run_id) == log.verify_chain(res.run_id)
    assert res.replay.ok and res.replay.output_ok and res.replay.activity_ok
    assert chat.total == 5 and prop.total == 5 and phi.total == 1
    assert res.calls.total_fresh == 5 and res.calls.total_replayed == 0
    assert res.graph.billed_cost() == pytest.approx(5 * LLM_COST)
    assert verify_run(log, res.run_id).ok


def test_executor_receives_inputs_keyed_by_input_node_id_in_declared_order():
    seen = {}

    def leaf(ctx):
        return {"v": ctx.params["v"]}

    def merge(ctx):
        seen["inputs"] = dict(ctx.inputs)
        seen["order"] = list(ctx.inputs)
        seen["meta"] = (ctx.node_id, ctx.key, ctx.kind, ctx.generation, ctx.attempt, ctx.run_seed)
        return {"n": len(ctx.inputs)}

    res = Runner(MemoryLog(), {"leaf": leaf, "merge": merge}, run_seed=7).run(
        [
            NodeSpec("solver_10", "leaf", params={"v": 10}),
            NodeSpec("solver_2", "leaf", params={"v": 2}),
            NodeSpec("m", "merge", inputs=("solver_10", "solver_2.g0")),
        ]
    )
    assert seen["inputs"] == {"solver_10.g0": {"v": 10}, "solver_2.g0": {"v": 2}}
    assert seen["order"] == ["solver_10.g0", "solver_2.g0"]
    assert seen["meta"] == ("m.g1", "m", "merge", 1, 1, 7)
    assert res.terminal_output == {"n": 2}


def test_dispatch_order_is_natural_not_lexicographic():
    order = []

    def leaf(ctx):
        order.append(ctx.node_id)
        return {}

    Runner(MemoryLog(), {"leaf": leaf}).run([NodeSpec(f"solver_{i}", "leaf") for i in (10, 2, 1, 0)])
    assert order == ["solver_0.g0", "solver_1.g0", "solver_2.g0", "solver_10.g0"]


def test_identical_runs_have_identical_digests_and_deterministic_ids():
    _, _, r1, *_ = _sc([1, 2, 3])
    _, _, r2, *_ = _sc([1, 2, 3])
    assert r1.run_id == r2.run_id and r1.digest == r2.digest
    log, runner, r3, *_ = _sc([1, 2, 3])
    again = runner.run(sc_specs(3))
    assert again.run_id == r3.run_id + "-1" and again.digest != r3.digest  # run id is hashed
    assert again.outputs == r3.outputs
    with pytest.raises(ValueError):
        runner.run(sc_specs(3), run_id=r3.run_id)


def test_seed_validation_happens_before_anything_is_logged():
    log = MemoryLog()
    runner = Runner(log, {"k": lambda ctx: {}})
    with pytest.raises(CycleError):
        runner.run([NodeSpec("a", "k", inputs=("b",)), NodeSpec("b", "k", inputs=("a",))])
    with pytest.raises(GraphError):
        runner.run([NodeSpec("a", "k", inputs=("missing",))])
    with pytest.raises(ConfigurationError):
        runner.run([NodeSpec("a", "unknown_kind")])
    with pytest.raises(SerializationError):
        runner.run([NodeSpec("a", "k", params={"x": object()})])
    assert log.runs() == []


# ----------------------------------------------------------------------------- fail-closed


def test_failed_input_blocks_fail_closed_consumers_transitively():
    downstream = Counted(lambda ctx: {"ok": True})

    def boom(ctx):
        raise TerminalError("no answer")

    log = MemoryLog()
    res = Runner(log, {"boom": boom, "down": downstream, "leaf": lambda ctx: {"v": 1}}).run(
        [
            NodeSpec("a", "boom"),
            NodeSpec("ok", "leaf"),
            NodeSpec("b", "down", inputs=("a", "ok")),
            NodeSpec("c", "down", inputs=("b",)),
        ]
    )
    assert downstream.total == 0
    g = res.graph
    assert g.nodes["a.g0"].state == NodeState.FAILED
    assert g.state_of("b.g1") == NodeState.BLOCKED and g.state_of("c.g2") == NodeState.BLOCKED
    assert res.status == "partial" and res.terminal_output is None
    assert count_events(log, res.run_id, EventType.NODE_STARTED) == 2


def test_allow_failed_inputs_receives_failure_records_with_reasons():
    seen = {}

    def fail_terminal(ctx):
        raise TerminalError("deadline", reason="timed_out")

    def fail_timeout(ctx):
        raise TimeoutError("slow")

    def fail_plain(ctx):
        raise TerminalError("bad")

    def phi(ctx):
        seen.update(ctx.inputs)
        seen["completed"] = sorted(ctx.completed_inputs())
        seen["failed"] = sorted(ctx.failed_inputs())
        return {"n": len(ctx.completed_inputs())}

    res = Runner(
        MemoryLog(),
        {"t": fail_terminal, "to": fail_timeout, "f": fail_plain, "ok": lambda c: {"v": 1},
         "mid": lambda c: {"v": 2}, "phi": phi},
        max_retries=0,
    ).run(
        [
            NodeSpec("a", "t"),
            NodeSpec("b", "to"),
            NodeSpec("c", "f"),
            NodeSpec("d", "ok"),
            NodeSpec("e", "mid", inputs=("c",)),  # blocked by c
            NodeSpec("phi", "phi", inputs=("a", "b", "c", "d", "e"), allow_failed_inputs=True),
        ]
    )
    assert res.terminal_output == {"n": 1}
    assert seen["a.g0"]["reason"] == "timed_out" and seen["a.g0"]["error_type"] == "TerminalError"
    assert seen["b.g0"]["reason"] == "timed_out" and seen["b.g0"]["error_type"] == "TimeoutError"
    assert seen["c.g0"]["reason"] == "failed" and seen["c.g0"]["state"] == "failed"
    # a blocked input reports its root cause (c failed with reason "failed"), state "blocked"
    assert seen["e.g1"]["state"] == "blocked" and seen["e.g1"]["reason"] == "failed"
    assert "root cause c.g0" in seen["e.g1"]["detail"] and seen["e.g1"]["error_type"] == "TerminalError"
    assert seen["d.g0"] == {"v": 1}
    assert all(is_failed_input(seen[k]) for k in ("a.g0", "b.g0", "c.g0", "e.g1"))
    assert seen["completed"] == ["d.g0"] and seen["failed"] == ["a.g0", "b.g0", "c.g0", "e.g1"]


# ----------------------------------------------------------------------------- retries


def test_transient_failure_is_retried_and_activities_replay_for_free():
    state = {"attempts": 0}
    chat_calls = []

    def flaky(ctx):
        state["attempts"] += 1
        answer = ctx.record("llm", {"q": 1}, lambda: chat_calls.append(1) or 42, cost=1.5)
        if ctx.attempt == 1:
            raise RuntimeError("parser crashed after the model answered")
        return {"answer": answer}

    log = MemoryLog()
    res = Runner(log, {"flaky": flaky}, max_retries=1).run([NodeSpec("a", "flaky")])
    assert res.terminal_output == {"answer": 42}
    assert state["attempts"] == 2 and len(chat_calls) == 1
    assert res.calls.executor == {"a.g0": 2}
    assert res.calls.fresh == {"a.g0": 1} and res.calls.replayed == {"a.g0": 1}
    replayed = events_of(log, res.run_id, EventType.ACTIVITY_REPLAYED)
    assert len(replayed) == 1 and replayed[0].payload["cost"] == 0.0
    assert res.graph.billed_cost() == 1.5  # billed once, never for the replay
    failed = events_of(log, res.run_id, EventType.NODE_FAILED)
    assert len(failed) == 1 and failed[0].payload["retry"] is True


@pytest.mark.parametrize("max_retries", [0, 1, 3])
def test_retries_are_bounded(max_retries):
    calls = Counted(lambda ctx: (_ for _ in ()).throw(ValueError("always")))
    res = Runner(MemoryLog(), {"bad": calls}, max_retries=max_retries).run([NodeSpec("a", "bad")])
    assert calls.total == max_retries + 1
    rec = res.graph.nodes["a.g0"]
    assert rec.state == NodeState.FAILED and rec.error["type"] == "ValueError"


@pytest.mark.parametrize("max_retries", [0, 1, 5])
def test_terminal_error_is_never_retried(max_retries):
    calls = Counted(lambda ctx: (_ for _ in ()).throw(TerminalError("stop")))
    log = MemoryLog()
    res = Runner(log, {"t": calls}, max_retries=max_retries).run([NodeSpec("a", "t")])
    assert calls.total == 1
    (failed,) = events_of(log, res.run_id, EventType.NODE_FAILED)
    assert failed.payload["terminal"] is True and failed.payload["retry"] is False


# ----------------------------------------------------------------------------- output contract


@pytest.mark.parametrize(
    "result",
    [
        [1, 2],
        "text",
        None,
        {"x": object()},
        {"x": float("nan")},
        {"__jepadag_failed_input__": True},
        ExecutionResult(output=[1]),  # type: ignore[arg-type]
    ],
)
def test_bad_results_fail_the_node_and_are_never_logged(result):
    log = MemoryLog()
    res = Runner(log, {"k": lambda ctx: result}, max_retries=0).run([NodeSpec("a", "k")])
    assert res.graph.nodes["a.g0"].state == NodeState.FAILED
    assert count_events(log, res.run_id, EventType.NODE_COMPLETED) == 0
    assert res.replay.ok


def test_validator_rejection_and_acceptance():
    def validator(out):
        if "answer" not in out:
            raise ValueError("missing answer")

    log = MemoryLog()
    runner = Runner(
        log,
        {"good": lambda c: {"answer": 1}, "bad": lambda c: {"other": 1}, "falsy": lambda c: {"answer": 2}},
        validators={"good": validator, "bad": validator, "falsy": lambda out: False},
        max_retries=0,
    )
    res = runner.run([NodeSpec("a", "good"), NodeSpec("b", "bad"), NodeSpec("c", "falsy")])
    states = {n: r.state for n, r in res.graph.nodes.items()}
    assert states == {"a.g0": "completed", "b.g0": "failed", "c.g0": "failed"}
    assert "missing answer" in res.graph.nodes["b.g0"].error["message"]


# ----------------------------------------------------------------------------- activities (J4)


def test_activity_keys_are_content_addresses_and_identical_requests_replay():
    calls = []

    def ex(ctx):
        a = ctx.record("llm", {"p": "x", "sample": 0}, lambda: calls.append("a") or (1, 2), cost=1.0)
        b = ctx.record("llm", {"sample": 0, "p": "x"}, lambda: calls.append("b") or 99, cost=1.0)
        c = ctx.record("llm", {"p": "x", "sample": 1}, lambda: calls.append("c") or 3, cost=1.0)
        d = ctx.record("llm", {"p": "x", "sample": 0}, lambda: calls.append("d") or 4,
                       fingerprint={"ckpt": "abc"}, cost=1.0)
        return {"a": a, "b": b, "c": c, "d": d}

    log = MemoryLog()
    res = Runner(log, {"ex": ex}).run([NodeSpec("n", "ex")])
    assert calls == ["a", "c", "d"]
    assert res.terminal_output == {"a": [1, 2], "b": [1, 2], "c": 3, "d": 4}  # replay-exact values
    recorded = events_of(log, res.run_id, EventType.ACTIVITY_RECORDED)
    assert [e.payload["key"] for e in recorded] == [
        activity_key("llm", {"p": "x", "sample": 0}),
        activity_key("llm", {"p": "x", "sample": 1}),
        activity_key("llm", {"p": "x", "sample": 0}, {"ckpt": "abc"}),
    ]
    assert res.graph.billed_cost() == 3.0 and res.calls.replayed == {"n.g0": 1}


def test_activities_are_scoped_per_node():
    calls = []

    def ex(ctx):
        return {"v": ctx.record("llm", {"same": True}, lambda: calls.append(ctx.node_id) or len(calls))}

    res = Runner(MemoryLog(), {"ex": ex}).run([NodeSpec("a", "ex"), NodeSpec("b", "ex")])
    assert calls == ["a.g0", "b.g0"]
    assert res.outputs["a.g0"] == {"v": 1} and res.outputs["b.g0"] == {"v": 2}


@pytest.mark.parametrize("cost", [-1.0, float("inf"), "1", True])
def test_activity_cost_is_validated(cost):
    res = Runner(MemoryLog(), {"k": lambda c: {"v": c.record("x", {}, lambda: 1, cost=cost)}}, max_retries=0).run(
        [NodeSpec("a", "k")]
    )
    assert res.graph.nodes["a.g0"].state == NodeState.FAILED


def test_non_canonical_activity_result_fails_the_node():
    res = Runner(MemoryLog(), {"k": lambda c: {"v": c.record("x", {}, lambda: object())}}, max_retries=0).run(
        [NodeSpec("a", "k")]
    )
    assert res.graph.nodes["a.g0"].error["type"] == "SerializationError"
    assert res.calls.total_fresh == 0


def test_ctx_rng_is_keyed_and_independent_of_global_state():
    import random

    def ex(ctx):
        return {"a": ctx.rng("x").random(), "a2": ctx.rng("x").random(), "b": ctx.rng("y").random()}

    random.seed(1)
    r1 = Runner(MemoryLog(), {"ex": ex}, run_seed=3).run([NodeSpec("n", "ex"), NodeSpec("m", "ex")])
    random.seed(2)
    r2 = Runner(MemoryLog(), {"ex": ex}, run_seed=3).run([NodeSpec("n", "ex"), NodeSpec("m", "ex")])
    r3 = Runner(MemoryLog(), {"ex": ex}, run_seed=4).run([NodeSpec("n", "ex")])
    n = r1.outputs["n.g0"]
    assert n == r2.outputs["n.g0"] and n["a"] == n["a2"] and n["a"] != n["b"]
    assert r1.outputs["m.g0"] != n and r3.outputs["n.g0"] != n


# ----------------------------------------------------------------------------- dynamic nodes


def test_refinement_lineages_and_join_at_quiescence_have_no_orphans():
    chat_calls: list = []
    log = MemoryLog()
    res = Runner(log, refinement_registry({0: 2, 1: 0, 2: 1}, chat_calls)).run(refinement_seeds(3))
    g = res.graph
    assert res.status == "completed"
    assert g.generations("checker_0") == ["checker_0.g1", "checker_0.g3", "checker_0.g5"]
    assert g.generations("checker_1") == ["checker_1.g1"]
    assert g.nodes["solver_0.g2"].creator == "checker_0.g1"
    phi = res.terminal_id
    assert phi == "phi.g6"
    # every lineage contributes exactly its final generation
    assert g.nodes[phi].inputs == ("checker_0.g5", "checker_1.g1", "checker_2.g3")
    assert g.nodes[phi].join == {"keys": ["checker_0", "checker_1", "checker_2"], "missing": []}
    assert res.terminal_output == {"answers": {"checker_0.g5": 20, "checker_1.g1": 0, "checker_2.g3": 10}}
    assert {"solver_0.g2", "checker_0.g3", "solver_0.g4", "checker_0.g5", "phi.g6"} == g.descendants("checker_0.g1")
    for u in g.nodes:
        for v in g.descendants(u):
            assert g.nodes[v].generation > g.nodes[u].generation
    assert len(chat_calls) == 6
    assert verify_run(log, res.run_id).ok


def test_join_with_missing_lineage_is_fail_closed_unless_allowed():
    def leaf(ctx):
        return {"v": 1}

    def phi(ctx):
        return {"inputs": sorted(ctx.inputs)}

    for allow, state in ((False, NodeState.FAILED), (True, NodeState.COMPLETED)):
        res = Runner(MemoryLog(), {"leaf": leaf, "phi": phi}).run(
            [NodeSpec("a", "leaf"), JoinSpec("j", "phi", join_keys=("a", "never"), allow_failed_inputs=allow)]
        )
        rec = res.graph.nodes["j.g1"]
        assert rec.state == state and rec.join["missing"] == ["never"]
    assert res.terminal_output == {"inputs": ["a.g0"]}


def test_invalid_add_nodes_fail_the_creator():
    def creator(ctx):
        return ExecutionResult({"v": 1}, add_nodes=(NodeSpec("x", "leaf", inputs=("y",)),
                                                    NodeSpec("y", "leaf", inputs=("x",))))

    res = Runner(MemoryLog(), {"c": creator, "leaf": lambda c: {}}, max_retries=0).run([NodeSpec("a", "c")])
    rec = res.graph.nodes["a.g0"]
    assert rec.state == NodeState.FAILED and rec.error["type"] == "CycleError"
    assert list(res.graph.nodes) == ["a.g0"]


def test_dynamic_node_of_unknown_kind_fails_closed():
    res = Runner(MemoryLog(), {"c": lambda c: ExecutionResult({}, (NodeSpec("x", "nope"),))}).run(
        [NodeSpec("a", "c")]
    )
    assert res.graph.nodes["x.g1"].error["reason"] == "no_executor"


# ----------------------------------------------------------------------------- J5


class LossyLog(MemoryLog):
    """A storage layer that silently alters what it returns but keeps a valid chain --
    the failure mode of a store that ``str()``s values it cannot serialize."""

    def __init__(self, mangle):
        super().__init__()
        self.mangle = mangle

    def read(self, run_id):
        out, prev = [], "0" * 64
        for e in super().read(run_id):
            payload = self.mangle(e.type, json.loads(json.dumps(e.payload)))
            h = compute_event_hash(e.seq, e.run_id, e.type, e.node_id, payload, prev)
            out.append(Event(e.seq, e.run_id, e.type, e.node_id, payload, prev, h))
            prev = h
        return out


def _stringify_outputs(type_, payload):
    if type_ == EventType.NODE_COMPLETED:
        payload["output"] = {k: str(v) for k, v in payload["output"].items()}
    return payload


def _alter_activity(type_, payload):
    if type_ == EventType.ACTIVITY_RECORDED:
        payload["result"] = "<tensor>"
    return payload


def _alter_params(type_, payload):
    if type_ == EventType.NODE_CREATED:
        payload["params"] = {}
    return payload


@pytest.mark.parametrize(
    "mangle, flag",
    [(_stringify_outputs, "output_ok"), (_alter_activity, "activity_ok"), (_alter_params, "structural_ok")],
)
def test_strict_replay_mismatch_raises(mangle, flag):
    chat = Chat(answers_for([17, 42]))
    log = LossyLog(mangle)
    runner = Runner(log, {"prop": proposer(chat), "phi": majority_phi})
    with pytest.raises(ReplayMismatch) as info:
        runner.run(sc_specs(2))
    report = info.value.report
    assert report.chain_ok and not report.ok and getattr(report, flag) is False
    lenient = Runner(log, {"prop": proposer(chat), "phi": majority_phi}, strict_replay=False)
    res = lenient.run(sc_specs(2), run_id="lenient")
    assert not res.replay.ok and getattr(res.replay, flag) is False
    assert not verify_run(log, "lenient").ok
    with pytest.raises(ReplayMismatch):
        verify_run(log, "lenient", strict=True)


def test_output_hash_catches_what_a_structural_hash_misses():
    log = LossyLog(_stringify_outputs)
    with pytest.raises(ReplayMismatch) as info:
        Runner(log, {"prop": proposer(Chat(answers_for([1]))), "phi": majority_phi}).run(sc_specs(1))
    assert info.value.report.structural_ok and not info.value.report.output_ok


class ForgingLog(MemoryLog):
    def append(self, run_id, type, node_id, payload):
        e = super().append(run_id, type, node_id, payload)
        return dataclasses.replace(e, hash="0" * 64) if type == EventType.NODE_COMPLETED else e


def test_log_returning_a_wrong_hash_is_rejected_immediately():
    with pytest.raises(ChainError):
        Runner(ForgingLog(), {"k": lambda c: {}}).run([NodeSpec("a", "k")])


def test_offline_verification_and_reload_call_no_executor(tmp_path):
    path = str(tmp_path / "runs.db")
    with SQLiteLog(path) as log:
        _, _, res, *_ = _sc([5, 5, 13, 13, 7], log=log)
    with SQLiteLog(path) as fresh:
        report = verify_run(fresh, res.run_id)
        assert report.ok and report.digest == res.digest
        g = load_run(fresh, res.run_id)
    assert g.hashes() == res.graph.hashes()
    assert g.terminal_id == "phi.g1" and g.nodes["phi.g1"].output["answer"] == 5


def test_pure_reevaluation_of_phi_from_the_log_makes_zero_executor_calls():
    from itertools import combinations

    log, _, res, chat, prop, phi = _sc([17, 17, 17, 42, 42])
    before = (chat.total, prop.total, phi.total)
    g = load_run(log, res.run_id)
    phi_id = g.terminal_id
    contributors = list(g.nodes[phi_id].inputs)
    full = Context.from_graph(g, phi_id)
    assert canonical_dumps(majority_phi(full)) == canonical_dumps(g.nodes[phi_id].output)
    results = {}
    for k in range(1, len(contributors) + 1):
        for coalition in combinations(contributors, k):
            ctx = Context.from_graph(g, phi_id, include=coalition)
            results[coalition] = majority_phi(ctx)["answer"]
    assert results[tuple(contributors[3:])] == 42 and results[tuple(contributors[:3])] == 17
    assert len(results) == 31
    assert (chat.total, prop.total, phi.total) == before  # zero executor / model calls
    excl = Context.from_graph(g, phi_id, include=contributors[:2], excluded="sentinel")
    assert majority_phi(excl)["excluded"] == {c: "removed" for c in contributors[2:]}


def test_reevaluation_context_is_sealed():
    log, _, res, *_ = _sc([1])
    g = load_run(log, res.run_id)
    ctx = Context.from_graph(g, "prop_00.g0")
    assert ctx.record("llm", {"question": ctx.params["question"], "branch": "prop_00"}, exploding) == 1
    with pytest.raises(UnpinnedActivityError):
        ctx.record("llm", {"other": 1}, exploding)


def test_tree_hash_helper_matches_declared_hashes():
    log, _, res, *_ = _sc([3, 3])
    declared = res.graph.completion["hashes"]
    assert declared == res.graph.hashes()
    assert len(tree_sha256(declared)) == 64
    assert isinstance(Graph.replay(log.read(res.run_id)), Graph)

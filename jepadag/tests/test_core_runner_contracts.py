"""Runner contracts added with log format 2: do(params), declared executor identity,
fail-closed holes (dropped expansions, missing terminal), write-through activities and
interrupts, source-digest verification, world cost across counterfactual chains
(G2-03, G2-04, G2-05, G5-05, VERIFY-1-X01, VERIFY-2-X01)."""

from __future__ import annotations

import pytest

from jepadag.graph import Graph, NodeSpec, NodeState
from jepadag.log import ChainError, EventType, MemoryLog
from jepadag.runner import (
    ConfigurationError,
    ExecutionResult,
    ExpansionDropped,
    Runner,
    Target,
    _Session,
    verify_run,
)

from ._core_fixtures import events_of, refinement_registry, refinement_seeds
from ._golden import GOLDEN_FORMAT, GOLDEN_RUNS, golden_log, hybrid_runner


# ------------------------------------------------------------------ do(params)


def _routed():
    """root adds a router; the router escalates (adds an expensive s2 node) iff the score
    is below its threshold param; answer joins whatever exists."""
    calls = {"s1": 0, "s2": 0}

    def root(ctx):
        return ExecutionResult(
            {"score": 0.4},
            (NodeSpec("router", "router", inputs=(ctx.node_id,), params={"threshold": 0.5}),),
        )

    def router(ctx):
        (inp,) = ctx.inputs.values()
        if inp["score"] < ctx.params["threshold"]:
            return ExecutionResult(
                {"branch": "escalate", "threshold": ctx.params["threshold"]},
                (NodeSpec("s2", "s2", inputs=(ctx.node_id,)),),
            )
        return ExecutionResult(
            {"branch": "accept", "threshold": ctx.params["threshold"]},
            (NodeSpec("s1", "s1", inputs=(ctx.node_id,)),),
        )

    def s1(ctx):
        calls["s1"] += 1
        return {"answer": ctx.record("cheap", {"q": 1}, lambda: "fast", cost=1.0)}

    def s2(ctx):
        calls["s2"] += 1
        return {"answer": ctx.record("deep", {"q": 1}, lambda: "slow", cost=10.0)}

    log = MemoryLog()
    runner = Runner(log, {"root": root, "router": router, "s1": s1, "s2": s2})
    src = runner.run([NodeSpec("root", "root")], run_id="src")
    return log, runner, src, calls


def test_replace_params_flips_the_branch_and_is_logged_and_verified():
    log, runner, src, calls = _routed()
    assert src.output("router.g1")["branch"] == "escalate" and "s2.g2" in src.graph.nodes
    cf = runner.counterfactual("src", replace_params={"router.g1": {"threshold": 0.0}}, run_id="cf")
    assert cf.output("router.g1") == {"branch": "accept", "threshold": 0.0}
    assert "s1.g2" in cf.graph.nodes and "s2.g2" not in cf.graph.nodes and calls == {"s1": 1, "s2": 1}
    assert cf.graph.nodes["router.g1"].params == {"threshold": 0.0}
    (created,) = [e for e in events_of(log, "cf", EventType.NODE_CREATED) if e.node_id == "router.g1"]
    assert created.payload["params"] == {"threshold": 0.0}  # the log holds the params that ran
    spec = cf.graph.run_info["counterfactual"]
    assert spec["replace_params"] == {"router.g1": {"threshold": 0.0}}
    assert spec["targets"] == [{
        "op": "replace_params", "target": {"by": "id", "value": "router.g1"},
        "source_ids": ["router.g1"], "params": {"threshold": 0.0}}]
    assert cf.interventions[0]["bound_ids"] == ["router.g1"] and cf.interventions[0]["status"] == "applied"
    assert verify_run(log, "cf", strict=True, sources=True).ok
    assert cf.graph.world_cost() == 1.0 and src.graph.world_cost() == 10.0


def test_replace_params_is_inherited_by_a_counterfactual_of_the_counterfactual():
    log, runner, src, calls = _routed()
    runner.counterfactual("src", replace_params={Target.kind("router"): {"threshold": 0.0}}, run_id="cf")
    # re-executing the root re-creates the router: without inheritance it would get 0.5 again
    cf2 = runner.counterfactual("cf", resample=["root.g0"], run_id="cf2")
    assert cf2.graph.nodes["router.g1"].params == {"threshold": 0.0}
    assert cf2.output("router.g1")["branch"] == "accept" and "s2.g2" not in cf2.graph.nodes
    (inherited,) = [r for r in cf2.interventions if r.get("inherited")]
    assert inherited["op"] == "replace_params" and inherited["bound_ids"] == ["router.g1"]
    assert [t.get("inherited", False) for t in cf2.graph.run_info["counterfactual"]["targets"]] == [False, True]
    assert verify_run(log, "cf2", strict=True, sources=True).ok
    # a third link still carries it
    cf3 = runner.counterfactual("cf2", resample=["root.g0"], run_id="cf3")
    assert cf3.output("router.g1")["branch"] == "accept"
    # an explicit do(params) on top wins over the inherited one
    back = runner.counterfactual("cf", replace_params={"router.g1": {"threshold": 0.9}})
    assert back.output("router.g1")["branch"] == "escalate"
    with pytest.raises(TypeError):
        runner.counterfactual("src", replace_params={"router.g1": 3})


# ------------------------------------------------------------------ executor identity


class Policy:
    def __init__(self, tau, declare=True):
        self.tau = tau
        if declare:
            self.describe = lambda: {"policy": "threshold", "tau": tau}

    def __call__(self, ctx):
        return {"accept": ctx.params["score"] >= self.tau}


def _identity_runner(log, tau, declare=True):
    return Runner(log, {"policy": Policy(tau, declare), "tail": lambda ctx: {"n": len(ctx.inputs)}})


SPECS = [NodeSpec("p", "policy", params={"score": 0.5}), NodeSpec("t", "tail", inputs=("p",)),
         NodeSpec("q", "tail")]


def test_declared_descriptors_are_logged_and_distinguish_default_run_ids():
    log = MemoryLog()
    a = _identity_runner(log, 0.0).run(SPECS)
    b = _identity_runner(log, 1e9).run(SPECS)
    assert a.graph.run_info["executors"] == {"policy": {"policy": "threshold", "tau": 0.0}}
    assert b.graph.run_info["executors"] == {"policy": {"policy": "threshold", "tau": 1e9}}
    assert a.run_id.split("-")[1] != b.run_id.split("-")[1]  # not merely a "-1" suffix
    # undeclared executors: identical basis, as before (identity is not covered)
    c = _identity_runner(log, 0.0, declare=False).run(SPECS)
    d = _identity_runner(log, 1e9, declare=False).run(SPECS)
    assert "executors" not in c.graph.run_info and d.run_id == c.run_id + "-1"
    assert all(verify_run(log, r.run_id, strict=True).ok for r in (a, b, c, d))


def test_pinned_replay_under_a_changed_declared_descriptor_is_refused():
    log = MemoryLog()
    src = _identity_runner(log, 0.0).run(SPECS, run_id="src")
    swapped = _identity_runner(log, 1e9)
    with pytest.raises(ConfigurationError, match="descriptor"):
        swapped.counterfactual("src", resample=["q.g0"], run_id="cf")
    with pytest.raises(ConfigurationError, match="descriptor"):  # the executor no longer declares one
        _identity_runner(log, 0.0, declare=False).counterfactual("src", resample=["q.g0"], run_id="cf")
    assert not log.has_run("cf")
    # copying never runs the executor, and the same declared executor replays
    assert swapped.counterfactual("src", resample=["q.g0"], pinned_mode="copy").outputs == src.outputs
    assert _identity_runner(log, 0.0).counterfactual("src", resample=["q.g0"]).outputs == src.outputs
    # inside the cone the registered executor is what the caller asks to run: no refusal
    cf = swapped.counterfactual("src", resample=["p.g0"], pinned_mode="copy")
    assert cf.output("p.g0") == {"accept": False}
    assert cf.graph.run_info["executors"]["policy"]["tau"] == 1e9


def test_replacement_executor_descriptor_is_logged_next_to_its_name():
    log = MemoryLog()
    _identity_runner(log, 0.0).run(SPECS, run_id="src")
    runner = _identity_runner(log, 0.0)
    lo = runner.counterfactual("src", replace_executors={"p.g0": Policy(0.6)})
    hi = runner.counterfactual("src", replace_executors={"p.g0": Policy(0.4)})
    spec_lo, spec_hi = (r.graph.run_info["counterfactual"] for r in (lo, hi))
    assert spec_lo["replace_executors"] == spec_hi["replace_executors"]  # same class name
    assert spec_lo["executor_identities"] == {"p.g0": {"policy": "threshold", "tau": 0.6}}
    assert spec_hi["executor_identities"] == {"p.g0": {"policy": "threshold", "tau": 0.4}}
    assert spec_lo["targets"][0]["identity"]["tau"] == 0.6
    assert lo.run_id.split("-")[1] != hi.run_id.split("-")[1]
    assert lo.output("p.g0") == {"accept": False} and hi.output("p.g0") == {"accept": True}

    class Broken:
        def describe(self):
            return {"bad": object()}

        def __call__(self, ctx):
            return {}

    with pytest.raises(ConfigurationError, match="describe"):
        Runner(log, {"policy": Broken(), "tail": Broken()}).run(SPECS)


# ------------------------------------------------------------------ fail-closed holes


def test_plain_replace_outputs_on_an_expanding_node_raises_expansion_dropped():
    calls: list = []
    log = MemoryLog()
    runner = Runner(log, refinement_registry({0: 1}, calls))
    src = runner.run(refinement_seeds(1), run_id="src")
    assert src.graph.nodes["checker_0.g1"].added_specs  # the rejecting checker extended the loop
    accept = {"verdict": "accept", "answer": 0}
    with pytest.raises(ExpansionDropped, match="checker_0.g1"):
        runner.counterfactual("src", replace_outputs={"checker_0.g1": accept}, run_id="cf")
    with pytest.raises(ExpansionDropped):
        runner.counterfactual("src", replace_outputs={Target.key("checker_0"): accept}, run_id="cf")
    assert not log.has_run("cf") and issubclass(ExpansionDropped, ValueError)
    cf = runner.counterfactual("src", replace_outputs={"checker_0.g1": ExecutionResult(accept, ())})
    assert [n for n in cf.graph.nodes if n.startswith("checker_0")] == ["checker_0.g1"]
    # a node that did not expand still takes a plain dict
    ok = runner.counterfactual("src", replace_outputs={"checker_0.g3": {"verdict": "accept", "answer": 1}})
    assert ok.status == "completed"


def test_a_named_terminal_that_is_never_created_is_no_terminal():
    log, runner, src, calls = _routed()
    named = runner.run([NodeSpec("root", "root")], run_id="named", terminal="s2")
    assert named.status == "completed" and named.terminal_id == "s2.g2"
    cf = runner.counterfactual("named", replace_params={"router.g1": {"threshold": 0.0}}, run_id="cf")
    assert cf.status == "no_terminal" and cf.terminal_id is None and cf.terminal_output is None
    assert cf.graph.completion["status"] == "no_terminal"
    assert verify_run(log, "cf", strict=True).ok
    never = runner.run([NodeSpec("root", "root")], run_id="never", terminal="nowhere")
    assert never.status == "no_terminal" and verify_run(log, "never", strict=True).ok
    # an unnamed terminal, and a partial run, keep their meaning
    assert src.status == "completed"
    failing = Runner(log, {"root": lambda ctx: 1 / 0}, max_retries=0).run(
        [NodeSpec("root", "root")], run_id="partial", terminal="nowhere")
    assert failing.status == "partial"


def test_format_1_logs_keep_the_legacy_status_rule_and_still_verify():
    log, run_ids = golden_log()
    for name in GOLDEN_RUNS:
        graph = runner_graph = Graph.replay(log.read(run_ids[name]))
        assert runner_graph.log_format == GOLDEN_FORMAT
        assert verify_run(log, run_ids[name], strict=True).ok, name
        assert graph.completion.get("interventions") is None
    assert verify_run(log, run_ids["counterfactual"], strict=True, sources=True).ok
    # a format-1 run with a named terminal that does not exist declared "completed"
    old = MemoryLog()
    for e in MemoryLog.read(log, run_ids["refinement"]):
        payload = dict(e.payload, terminal="nowhere") if e.type == EventType.RUN_STARTED else e.payload
        if e.type == EventType.RUN_COMPLETED:
            payload = dict(e.payload, terminal_id=None)
        old.append("old", e.type, e.node_id, payload)
    assert verify_run(old, "old").ok
    # a counterfactual of a golden (format-1) source: state-based inheritance still works
    runner = hybrid_runner(log)
    cf = runner.counterfactual(run_ids["counterfactual"], remove=["prop_03.g0"], pinned_mode="copy")
    assert cf.graph.nodes["prop_02.g0"].state == NodeState.REMOVED
    assert cf.graph.run_info["format"] == "jepadag.log/2" and verify_run(log, cf.run_id, sources=True).ok


# ------------------------------------------------------------------ write-through, interrupts


def test_keyboard_interrupt_keeps_recorded_activities_and_aborts_as_interrupted():
    paid = []

    def long(ctx):
        ctx.record("step", {"i": 0}, lambda: paid.append(0) or "a", cost=1.0)
        ctx.record("step", {"i": 1}, lambda: paid.append(1) or "b", cost=1.0)
        raise KeyboardInterrupt

    log = MemoryLog()
    runner = Runner(log, {"long": long})
    with pytest.raises(KeyboardInterrupt):
        runner.run([NodeSpec("n", "long")], run_id="r")
    types = [e.type for e in log.read("r")]
    assert types == [
        EventType.RUN_STARTED, EventType.NODE_CREATED, EventType.NODE_STARTED,
        EventType.ACTIVITY_RECORDED, EventType.ACTIVITY_RECORDED, EventType.RUN_ABORTED]
    aborted = log.read("r")[-1].payload["error"]
    assert aborted["reason"] == "interrupted" and aborted["type"] == "KeyboardInterrupt"
    graph = runner.load("r")
    assert graph.status == "aborted" and graph.nodes["n.g0"].state == NodeState.RUNNING
    assert graph.billed_cost() == 2.0 and paid == [0, 1]
    with pytest.raises(SystemExit):
        Runner(log, {"long": lambda ctx: (_ for _ in ()).throw(SystemExit(3))}).run(
            [NodeSpec("n", "long")], run_id="exit")
    assert log.read("exit")[-1].payload["error"]["reason"] == "interrupted"


def test_activities_are_in_the_log_before_the_executor_sees_their_result():
    log = MemoryLog()
    seen = []

    def exe(ctx):
        ctx.record("step", {"i": 0}, lambda: "a")
        seen.append([e.type for e in log.read("r")])
        ctx.record("step", {"i": 0}, lambda: "never")  # a replay inside the same attempt
        seen.append([e.type for e in log.read("r")])
        return {"ok": True}

    res = Runner(log, {"k": exe}).run([NodeSpec("n", "k")], run_id="r")
    assert seen[0][-1] == EventType.ACTIVITY_RECORDED and seen[1][-1] == EventType.ACTIVITY_REPLAYED
    assert [e.type for e in log.read("r")] == [
        EventType.RUN_STARTED, EventType.NODE_CREATED, EventType.NODE_STARTED, EventType.ACTIVITY_RECORDED,
        EventType.ACTIVITY_REPLAYED, EventType.NODE_COMPLETED, EventType.RUN_COMPLETED]
    assert res.replay.ok and res.calls.fresh == {"n.g0": 1} and res.calls.replayed == {"n.g0": 1}


def test_a_failed_attempt_keeps_its_activities_and_the_retry_replays_them():
    log = MemoryLog()
    calls = []

    def flaky(ctx):
        v = ctx.record("step", {"i": 0}, lambda: calls.append(1) or 5, cost=2.0)
        if ctx.attempt == 1:
            raise RuntimeError("boom")
        return {"v": v}

    res = Runner(log, {"k": flaky}).run([NodeSpec("n", "k")], run_id="r")
    assert res.status == "completed" and calls == [1] and res.graph.billed_cost() == 2.0


class RefusingLog(MemoryLog):
    """Refuses the first ACTIVITY_RECORDED append."""

    def append(self, run_id, type, node_id, payload):
        if type == EventType.ACTIVITY_RECORDED:
            raise ChainError("disk full")
        return super().append(run_id, type, node_id, payload)


def test_a_sink_error_is_not_swallowed_by_the_executor():
    def greedy(ctx):
        try:
            ctx.record("step", {"i": 0}, lambda: 1)
        except Exception:
            pass
        return {"ok": True}

    log = RefusingLog()
    with pytest.raises(ChainError, match="disk full"):
        Runner(log, {"k": greedy}).run([NodeSpec("n", "k")], run_id="r")
    assert EventType.NODE_COMPLETED not in [e.type for e in log.read("r")]


def test_session_attach_and_complete_close_a_quiescent_fold():
    """The pieces a resume is built from: attach a session to a folded prefix, then let
    the runner close it."""
    log = MemoryLog()
    runner = Runner(log, {"k": lambda ctx: {"v": 1}})
    full = runner.run([NodeSpec("n", "k")], run_id="full")
    prefix = log.read("full")[:-1]  # everything but RUN_COMPLETED
    other = MemoryLog()
    for e in prefix:
        other.append("full", e.type, e.node_id, e.payload)
    session = _Session.attach(other, "full", 0, Graph.replay(prefix), len(prefix), prefix[-1].hash)
    assert session.plan is None and session.seq == len(prefix)
    result = Runner(other, runner.registry)._complete(session, None)
    assert result.status == "completed" and result.replay.ok
    assert result.digest == full.digest and other.digest("full") == log.digest("full")


# ------------------------------------------------------------------ sources and costs


def test_verify_run_with_sources_checks_the_digest_link():
    log, runner, src, calls = _routed()
    cf = runner.counterfactual("src", replace_params={"router.g1": {"threshold": 0.0}}, run_id="cf")
    cf2 = runner.counterfactual("cf", resample=["s1.g2"], run_id="cf2")
    assert verify_run(log, "cf2", strict=True, sources=True).ok
    assert runner.verify("cf2", sources=True).ok and verify_run(log, "src", sources=True).ok

    def copy(mutate_src=None, drop=()):
        other = MemoryLog()
        for run in ("src", "cf", "cf2"):
            if run in drop:
                continue
            for e in log.read(run):
                payload = e.payload
                if run == "src" and mutate_src is not None:
                    payload = mutate_src(e, payload)
                other.append(run, e.type, e.node_id, payload)
        return other

    assert verify_run(copy(), "cf2", sources=True).ok
    # the source run id now holds a different (self-consistent) chain
    def reseed(e, payload):
        return dict(payload, run_seed=123) if e.type == EventType.RUN_STARTED else payload

    forged = copy(reseed)
    assert verify_run(forged, "src").ok and verify_run(forged, "cf").ok  # each alone verifies
    report = verify_run(forged, "cf", sources=True)
    assert not report.ok and any("source digest mismatch" in p for p in report.problems)
    deep = verify_run(forged, "cf2", sources=True)  # found through the chain as well
    assert not deep.ok and any("source digest mismatch" in p for p in deep.problems)
    missing = verify_run(copy(drop=("src",)), "cf", sources=True)
    assert not missing.ok and any("is not in the log" in p for p in missing.problems)
    with pytest.raises(Exception, match="source digest mismatch"):
        verify_run(forged, "cf", strict=True, sources=True)


def test_world_cost_survives_a_chain_of_counterfactuals():
    cost = {"prop": 1.0, "judge": 4.0}

    def prop(ctx):
        return {"v": ctx.record("gen", {"k": ctx.key}, lambda: ctx.key, cost=cost["prop"])}

    def judge(ctx):
        return {"n": ctx.record("judge", {"inputs": sorted(ctx.inputs)}, lambda: len(ctx.inputs), cost=cost["judge"])}

    log = MemoryLog()
    runner = Runner(log, {"prop": prop, "judge": judge})
    specs = [NodeSpec("a", "prop"), NodeSpec("b", "prop"), NodeSpec("c", "prop"),
             NodeSpec("j", "judge", inputs=("a", "b", "c"))]
    src = runner.run(specs, run_id="src")
    assert src.graph.world_cost() == src.graph.billed_cost() == 7.0
    cf1 = runner.counterfactual("src", resample=["a.g0"], run_id="cf1")  # a and j fresh, b and c pinned
    assert cf1.graph.billed_cost() == 5.0 and cf1.graph.world_cost() == 7.0
    cf2 = runner.counterfactual("cf1", resample=["b.g0"], run_id="cf2")  # c is a pin of a pin
    assert cf2.graph.billed_cost() == 5.0 and cf2.graph.world_cost() == 7.0
    assert cf2.graph.world_cost("c.g0") == 1.0 and cf2.graph.billed_cost("c.g0") == 0.0
    pins = {e.node_id: e.payload for e in events_of(log, "cf2", EventType.ACTIVITY_PINNED)}
    assert pins["c.g0"]["source_cost"] == 1.0 and pins["c.g0"]["origin_run_id"] == "src"
    assert pins["a.g0"]["source_cost"] == 1.0 and pins["a.g0"]["origin_run_id"] == "cf1"
    cf3 = runner.counterfactual("cf2", remove=["a.g0"], pinned_mode="copy", run_id="cf3")
    assert cf3.graph.billed_cost() == 0.0 and cf3.graph.world_cost() == 2.0  # j is blocked: b + c
    assert all(verify_run(log, r, strict=True, sources=True).ok for r in ("cf1", "cf2", "cf3"))

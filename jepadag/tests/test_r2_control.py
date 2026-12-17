"""Control flow as data (jepadag.control): routers, gates/cascades, loops, budgets and
anytime activities.  Every scenario is checked for strict replay verification, and the
interventions are checked to bind to nodes that the counterfactual re-creates."""

from __future__ import annotations

import itertools
import subprocess
import sys
from fractions import Fraction

import pytest

from jepadag import control as C
from jepadag.games import verify_manifest
from jepadag.graph import GraphError, JoinSpec, NodeSpec, NodeState, spec_from_dict
from jepadag.log import MemoryLog, SQLiteLog
from jepadag.runner import (
    CounterfactualViolation,
    ExecutionResult,
    Runner,
    Target,
    load_run,
    verify_run,
)


# ---------------------------------------------------------------------- toy executors
class Calls:
    """Counts executor invocations per kind (to show what a counterfactual re-executes)."""

    def __init__(self):
        self.n = {}

    def hit(self, kind):
        self.n[kind] = self.n.get(kind, 0) + 1


def make_registry(calls=None, extra=None):
    calls = calls or Calls()

    def const(ctx):
        calls.hit("const")
        return dict(ctx.params["out"])

    def s1(ctx):
        calls.hit("s1")
        (problem,) = ctx.inputs.values()
        return {"answer": problem["guess"], "confidence": problem["conf"], "spent": 1}

    def s2(ctx):
        calls.hit("s2")
        problem = next(v for k, v in ctx.inputs.items() if k.startswith("problem."))
        return {"answer": problem["truth"], "confidence": 1.0, "spent": ctx.params.get("spent", 5)}

    def s3(ctx):
        calls.hit("s3")
        return {"answer": "s3", "confidence": 1.0, "spent": 7}

    def pick(ctx, view):
        (problem,) = ctx.inputs.values()
        out = {"branch": problem["route"]}
        if "propensities" in problem:
            out["propensities"] = problem["propensities"]
        return out

    def leaf(ctx):
        calls.hit("leaf")
        ins = list(ctx.inputs.values())
        return {"answer": ctx.params["answer"], "saw": ins[0].get("guess") if ins else None}

    # loop body: the state is {"x": number}
    def propose(ctx):
        calls.hit("propose")
        (state,) = ctx.inputs.values()
        x = state["x"] if "x" in state else state["value"]["x"]
        return {"draft": x + ctx.params.get("step", 3), "round": ctx.params["control"]["round"]}

    def critique(ctx):
        calls.hit("critique")
        (p,) = ctx.inputs.values()
        return {"score": p["draft"], "spent": 1}

    def revise(ctx):
        calls.hit("revise")
        draft = next(v for v in ctx.inputs.values() if "draft" in v)["draft"]
        return {"x": draft, "spent": ctx.params.get("spent", 2)}

    registry = {
        **C.control_executors(),
        "const": const,
        "s1": s1,
        "s2": s2,
        "s3": s3,
        "leaf": leaf,
        "pick": C.router_executor(pick),
        "propose": propose,
        "critique": critique,
        "revise": revise,
    }
    registry.update(extra or {})
    return registry, calls


def problem(**out):
    return NodeSpec("problem", "const", params={"out": out})


def route_specs(default="a", **out):
    route = C.RouteSpec(
        key="router",
        kind="pick",
        inputs=("problem",),
        default=default,
        address=["router"],
        branches={
            "a": [NodeSpec("ans", "leaf", inputs=("problem",), params={"answer": "A"})],
            "b": [
                NodeSpec("helper", "leaf", inputs=("problem",), params={"answer": "h"}),
                NodeSpec("ans", "leaf", inputs=("helper",), params={"answer": "B"}),
            ],
            "c": [NodeSpec("ans", "leaf", inputs=("problem",), params={"answer": "C"})],
        },
    )
    return [problem(**out), route.node()], route


def answer_value(result):
    return {"A": 1, "B": 4, "C": 2}[result.terminal_output["answer"]]


def ok(runner, result, sources=False):
    assert result.replay.ok
    report = verify_run(runner.log, result.run_id, strict=True, sources=sources)
    assert report.ok
    assert C.verify_control(result.graph) == []


# ====================================================================== routing
def test_route_decision_is_logged_and_expansion_is_the_declared_template():
    registry, _ = make_registry()
    runner = Runner(MemoryLog(), registry)
    specs, route = route_specs(route="b", guess=1, propensities={"a": 0.25, "b": 0.75})
    res = runner.run(specs, terminal="ans")
    ok(runner, res)
    assert res.status == "completed" and res.terminal_output["answer"] == "B"
    out = res.output("router.g1")
    assert out["route"]["branch"] == "b" and out["route"]["forced"] is False
    assert out["route"]["declared"] == ["a", "b", "c"] and out["route"]["default"] == "a"
    assert out["route"]["propensities"] == {"a": 0.25, "b": 0.75}
    (decision,) = C.route_decisions(res.graph)
    assert decision["branch"] == "b" and decision["address"] == ["router"]
    assert sorted(decision["added"]) == ["ans.g3", "helper.g2"]
    # the declaration is data in the node's params
    declared = res.graph.nodes["router.g1"].params["control"]
    assert sorted(declared["branches"]) == ["a", "b", "c"] and declared["force"] is None


def test_undeclared_branch_fails_closed_at_run_time_and_before_logging():
    registry, _ = make_registry()
    runner = Runner(MemoryLog(), registry)
    specs, _ = route_specs(route="zzz", guess=1)
    res = runner.run(specs, terminal="ans")
    rec = res.graph.nodes["router.g1"]
    assert rec.state == NodeState.FAILED and rec.error["reason"] == "undeclared_branch"
    assert rec.attempts == 1  # terminal: not retried
    assert res.status == "no_terminal" or res.status == "partial"
    assert "ans.g2" not in res.graph.nodes

    specs, _ = route_specs(route="a", guess=1)
    good = runner.run(specs, terminal="ans")
    before = list(runner.log.runs())
    with pytest.raises(C.UndeclaredBranch):
        C.force_branch(runner, good.run_id, "router", "zzz")
    assert list(runner.log.runs()) == before
    with pytest.raises(C.UndeclaredBranch):
        C.RouteSpec("r", "pick", branches={"a": []}, default="nope")


@pytest.mark.parametrize(
    "propensities,reason",
    [
        ({"a": 0.5, "b": 0.6}, "bad_propensities"),
        ({"a": 1.0, "b": 0.0}, "bad_propensities"),  # chosen branch b has probability 0
        ({"a": Fraction(1, 3), "b": Fraction(1, 3)}, "bad_propensities"),
        ({"b": 0.5, "nope": 0.5}, "undeclared_branch"),
    ],
)
def test_bad_propensities_fail_the_router(propensities, reason):
    registry, _ = make_registry()
    runner = Runner(MemoryLog(), registry)
    specs, _ = route_specs(route="b", guess=1, propensities=propensities)
    res = runner.run(specs, terminal="ans")
    assert res.graph.nodes["router.g1"].error["reason"] == reason


def test_force_branch_reruns_down_another_declared_branch():
    registry, calls = make_registry()
    runner = Runner(MemoryLog(), registry)
    specs, _ = route_specs(route="a", guess=1)
    src = runner.run(specs, terminal="ans")
    assert src.terminal_output["answer"] == "A"
    before = dict(calls.n)
    cf = C.force_branch(runner, src.run_id, "router", "b")
    ok(runner, cf, sources=True)
    assert cf.terminal_output["answer"] == "B"
    route = cf.output("router.g1")["route"]
    assert route == {
        "name": "router", "declared": ["a", "b", "c"], "default": "a",
        "branch": "b", "forced": True, "reason": "forced",
    }
    assert cf.graph.nodes["router.g1"].params["control"]["force"] == "b"
    assert {"helper.g2", "ans.g3"} <= set(cf.graph.nodes) and "ans.g2" not in cf.graph.nodes
    # the root was reproduced from the log (pinned replay), only the new branch ran fresh
    assert calls.n["leaf"] - before["leaf"] == 2
    (record,) = cf.interventions
    assert record["op"] == "replace_params" and record["status"] == "applied"
    assert record["bound_ids"] == ["router.g1"]
    assert cf.graph.nodes["router.g1"].interventions


def test_forced_branch_is_inherited_and_binds_to_the_recreated_router():
    registry, _ = make_registry()
    runner = Runner(MemoryLog(), registry)
    specs, _ = route_specs(route="a", guess=1)
    src = runner.run(specs, terminal="ans")
    forced = C.force_branch(runner, src.run_id, "router", "b")
    # World 2: another problem.  The router is re-created in the cone and the inherited
    # do(decision) binds to it; the branch-b nodes (absent from the original run) re-run.
    again = runner.counterfactual(forced.run_id, replace_outputs={"problem.g0": {"route": "c", "guess": 9}})
    ok(runner, again, sources=True)
    assert again.output("router.g1")["route"]["branch"] == "b"
    assert again.output("router.g1")["route"]["forced"] is True
    assert again.output("helper.g2")["saw"] == 9
    statuses = {(r["op"], r["status"]) for r in again.interventions}
    assert ("replace_params", "applied") in statuses and ("replace_outputs", "applied") in statuses


def test_force_branch_binds_when_the_router_moves_to_another_generation():
    """The router is re-created one generation later; an id target would miss it."""
    registry, _ = make_registry()

    def mid(ctx):
        (p,) = ctx.inputs.values()
        return dict(p.get("value", p))

    registry["mid"] = mid
    route = C.RouteSpec(
        "router", "pick", inputs=("x",), default="a",
        branches={"a": [NodeSpec("ans", "leaf", params={"answer": "A"})],
                  "b": [NodeSpec("ans", "leaf", params={"answer": "B"})]},
    )

    def spawn(ctx):
        return ExecutionResult({"spawned": True}, (NodeSpec("x", "const", params={"out": {"route": "a"}}), route.node()))

    registry["spawn"] = spawn
    runner = Runner(MemoryLog(), registry)
    src = runner.run([NodeSpec("start", "spawn")], terminal="ans")
    assert "router.g2" in src.graph.nodes and src.terminal_output["answer"] == "A"
    # do(start := an output that routes x through a helper): x and the router move up.
    replacement = ExecutionResult(
        {"spawned": True},
        (
            NodeSpec("pre", "const", params={"out": {"route": "a"}}),
            NodeSpec("x", "mid", inputs=("pre",)),
            route.node(),
        ),
    )
    force = C.branch_intervention(src.graph, "router", "b")
    assert force.target == Target.key("router")
    cf = runner.counterfactual(
        src.run_id, replace_outputs={"start.g0": replacement}, replace_params={force.target: force.value}
    )
    ok(runner, cf, sources=True)
    assert "router.g3" in cf.graph.nodes and "router.g2" not in cf.graph.nodes
    assert cf.output("router.g3")["route"] == {
        "name": "router", "declared": ["a", "b"], "default": "a", "branch": "b", "forced": True, "reason": "forced",
    }
    assert cf.terminal_output["answer"] == "B"
    record = next(r for r in cf.interventions if r["op"] == "replace_params")
    assert record["status"] == "applied" and record["bound_ids"] == ["router.g3"]


def test_router_game_values_every_branch_and_the_router_against_its_default():
    registry, _ = make_registry()
    runner = Runner(MemoryLog(), registry)
    specs, _ = route_specs(route="c", guess=1, propensities={"a": 0.5, "b": 0.25, "c": 0.25})
    src = runner.run(specs, terminal="ans")
    report = C.router_game(runner, src.run_id, "router", value=answer_value)
    assert report["chosen"] == "c" and report["default"] == "a"
    assert report["values"] == {"a": Fraction(1), "b": Fraction(4), "c": Fraction(2)}
    assert report["router_value"] == Fraction(1) and report["regret"] == Fraction(2)
    assert report["best"] == ["b"] and report["runs"]["c"] == src.run_id
    assert report["expected_value"] == Fraction(1, 2) + 1 + Fraction(1, 2)
    for branch, run_id in report["runs"].items():
        assert verify_run(runner.log, run_id, strict=True, sources=True).ok
        assert load_run(runner.log, run_id).nodes["router.g1"].output["route"]["branch"] == branch
    # the value depends on the declared default: it is an argument, not a constant
    assert C.router_game(runner, src.run_id, "router", value=answer_value, default="b")["router_value"] == -2
    # the same number as a one-player re-execution game
    game = C.routers_game(runner, src.run_id, ["router"], value=answer_value)
    assert game.shapley() == {"route:router": Fraction(1)}


def test_router_game_needs_a_default_and_refuses_failed_branches():
    registry, _ = make_registry()
    runner = Runner(MemoryLog(), registry)
    route = C.RouteSpec(
        "router", "pick", inputs=("problem",),
        branches={"a": [NodeSpec("ans", "leaf", params={"answer": "A"})], "dead": []},
    )
    src = runner.run([problem(route="a"), route.node()], terminal="ans")
    with pytest.raises(ValueError, match="default"):
        C.router_game(runner, src.run_id, "router", value=answer_value)
    with pytest.raises(C.BranchFailed) as info:
        C.router_game(runner, src.run_id, "router", value=answer_value, default="a")
    assert list(info.value.failures) == ["dead"]
    report = C.router_game(runner, src.run_id, "router", value=answer_value, default="dead", on_failure=0)
    assert report["values"] == {"a": 1, "dead": 0} and report["imputed"] == ["dead"]
    assert report["router_value"] == 1


def test_two_routers_game_is_efficient():
    registry, _ = make_registry()
    runner = Runner(MemoryLog(), registry)
    inner = C.RouteSpec(
        "inner", "pick", inputs=("problem",), default="a", address=["inner"],
        branches={"a": [NodeSpec("ans", "leaf", params={"answer": "A"})],
                  "b": [NodeSpec("ans", "leaf", params={"answer": "B"})]},
    )
    outer = C.RouteSpec(
        "outer", "pick", inputs=("problem",), default="a", address=["outer"],
        branches={"a": [NodeSpec("ans", "leaf", params={"answer": "C"})], "b": [inner.node()]},
    )
    src = runner.run([problem(route="b"), outer.node()], terminal="ans")
    assert src.terminal_output["answer"] == "B"
    game = C.routers_game(runner, src.run_id, [["outer"], ["inner"]], value=answer_value)
    phi = game.shapley()
    # v(N)=4 (B), v(outer only)=1 (inner default A), v(inner only)=v(empty)=2 (C)
    assert sum(phi.values()) == Fraction(4) - Fraction(2)
    assert phi == {"route:outer": Fraction(1, 2), "route:inner": Fraction(3, 2)}
    assert verify_manifest(runner.log, game.write_manifest())["ok"]


def test_verify_control_detects_a_hand_made_expansion():
    registry, _ = make_registry()
    runner = Runner(MemoryLog(), registry)
    specs, _ = route_specs(route="a", guess=1)
    src = runner.run(specs, terminal="ans")
    fused = ExecutionResult(
        {"route": {"branch": "a", "forced": False}},
        (NodeSpec("ans", "leaf", params={"answer": "C"}),),  # says "a", expands something else
    )
    cf = runner.counterfactual(src.run_id, replace_outputs={"router.g1": fused})
    assert cf.replay.ok
    with pytest.raises(C.ControlViolation, match="declared template"):
        C.verify_control(cf.graph)
    lying = runner.counterfactual(src.run_id, replace_outputs={"router.g1": ExecutionResult({"route": {"branch": "zzz"}}, ())})
    assert C.verify_control(lying.graph, raise_on_problem=False) == ["router.g1: logged branch 'zzz' is not declared"]


# ====================================================================== gates, cascades
def cascade(threshold=0.8, budget=None, reserves=None, stages=3):
    chain = [
        NodeSpec("s1", "s1", inputs=("problem",)),
        NodeSpec("s2", "s2", inputs=("problem", "s1")),
        NodeSpec("s3", "s3", inputs=("s2",)),
    ][:stages]
    return C.build_cascade(
        "c", chain, C.ThresholdRule("confidence", ">=", threshold), budget=budget, reserves=reserves
    )


def test_cascade_accepts_cheap_answer_or_escalates_by_a_logged_rule():
    registry, calls = make_registry()
    runner = Runner(MemoryLog(), registry)
    sure = runner.run([problem(guess="g", truth="t", conf=0.9), *cascade(stages=2)], terminal="c:out")
    ok(runner, sure)
    assert sure.terminal_output["value"]["answer"] == "g" and "s2" not in calls.n
    gate = sure.output("c:gate1.g2")["route"]
    assert gate["branch"] == "accept" and gate["reason"] == "rule"
    assert gate["detail"] == {"subject": "s1.g1", "observed": 0.9, "holds": True}
    assert sure.graph.nodes["c:gate1.g2"].params["control"]["rule"] == {
        "rule": "threshold", "version": 1, "field": ["confidence"], "op": ">=", "value": 0.8,
    }

    unsure = runner.run([problem(guess="g", truth="t", conf=0.3), *cascade(stages=2)], terminal="c:out")
    ok(runner, unsure)
    assert unsure.terminal_output["value"]["answer"] == "t" and calls.n["s2"] == 1
    assert unsure.output("c:gate1.g2")["route"]["branch"] == "escalate"

    # do(decision): what if the confident run had escalated anyway?
    forced = C.force_branch(runner, sure.run_id, ["cascade", "c", 1], "escalate")
    ok(runner, forced, sources=True)
    assert forced.terminal_output["value"]["answer"] == "t"
    # do(threshold): the rule is data, so it is an ordinary do(params)
    params = dict(sure.graph.nodes["c:gate1.g2"].params)
    params["control"] = dict(params["control"], rule=C.ThresholdRule("confidence", ">=", 0.95).describe())
    stricter = runner.counterfactual(sure.run_id, replace_params={Target.address(["cascade", "c", 1]): params})
    ok(runner, stricter, sources=True)
    assert stricter.output("c:gate1.g2")["route"]["branch"] == "escalate"
    assert stricter.output("c:gate1.g2")["route"]["forced"] is False

    # value of the gate: escalation is the declared default ("router absent" = always S2)
    report = C.router_game(
        runner, unsure.run_id, "c:gate1",
        value=lambda r: int(r.terminal_output["value"]["answer"] == "t"),
    )
    assert report["values"] == {"accept": 0, "escalate": 1} and report["router_value"] == 0
    assert C.build_gate("g", NodeSpec("a", "s1"), NodeSpec("b", "s2"), C.ThresholdRule("confidence", ">", 0))


def test_three_stage_cascade_with_budget_ledger():
    registry, calls = make_registry()
    runner = Runner(MemoryLog(), registry)
    seeds = [problem(guess="g", truth="t", conf=0.1), C.BudgetSpec("budget", "calls", 20).node(),
             *cascade(threshold=2.0, budget="budget")]
    res = runner.run(seeds, terminal="c:out")
    ok(runner, res)
    assert res.terminal_output["value"]["answer"] == "s3"
    g1 = res.output("c:gate1.g2")["budget"]
    assert (g1["consumed"], g1["remaining"], g1["charged"]) == (1, 19, [{"node": "s1.g1", "amount": 1}])
    g2 = next(v for k, v in res.outputs.items() if k.startswith("c:gate2."))["budget"]
    assert (g2["consumed"], g2["remaining"]) == (6, 14)
    final = next(v for k, v in res.outputs.items() if k.startswith("c:ledger."))["budget"]
    assert final["consumed"] == 13 and final["unit"] == "calls" and final["root"] == "budget.g0"


def test_gate_does_not_escalate_without_the_reserve_and_logs_why():
    registry, calls = make_registry()
    runner = Runner(MemoryLog(), registry)
    seeds = [problem(guess="g", truth="t", conf=0.1), C.BudgetSpec("budget", "cost", 4).node(),
             *cascade(budget="budget", reserves=[5], stages=2)]
    res = runner.run(seeds, terminal="c:out")
    ok(runner, res)
    route = res.output("c:gate1.g2")["route"]
    assert route["branch"] == "accept" and route["reason"] == "budget_exhausted"
    assert route["detail"]["needed"] == 5 and "s2" not in calls.n
    # do(budget := 10): the budget is a node, so this is an ordinary intervention
    richer = runner.counterfactual(
        res.run_id,
        replace_params={"budget.g0": {"control": {"type": "budget", "unit": "cost", "limit": 10}}},
    )
    ok(runner, richer, sources=True)
    assert richer.output("c:gate1.g2")["route"]["branch"] == "escalate"
    assert richer.terminal_output["value"]["answer"] == "t"
    # forcing the escalation without the reserve is refused by the node (fail closed)
    forced = C.force_branch(runner, res.run_id, "c:gate1", "escalate")
    gate = forced.graph.nodes["c:gate1.g2"]
    assert gate.state == NodeState.FAILED and gate.error["reason"] == "budget_overrun"
    assert forced.terminal_output is None


def test_budget_overrun_and_unreported_spend_fail_closed():
    registry, _ = make_registry()
    runner = Runner(MemoryLog(), registry)
    # no reserve declared: the gate escalates, S2 spends 5 of the 3 left, the ledger fails
    seeds = [problem(guess="g", truth="t", conf=0.1), C.BudgetSpec("budget", "calls", 4).node(),
             *cascade(budget="budget", stages=2)]
    res = runner.run(seeds, terminal="c:out")
    assert res.replay.ok
    ledger = next(r for k, r in res.graph.nodes.items() if k.startswith("c:ledger."))
    assert ledger.state == NodeState.FAILED and ledger.error["reason"] == "budget_overrun"
    assert ledger.error["type"] == "BudgetOverrun" and res.status == "partial"

    spec = C.ledger_node("ledger", "budget", ("problem",))
    res = runner.run([problem(guess=1), C.BudgetSpec(limit=3).node(), spec])
    assert res.graph.nodes["ledger.g1"].error["reason"] == "budget_unreported"
    res = runner.run([problem(spent=-1), C.BudgetSpec(limit=3).node(), spec])
    assert res.graph.nodes["ledger.g1"].error["reason"] == "budget_unreported"
    res = runner.run([problem(spent=Fraction(1, 3)), C.BudgetSpec(limit=Fraction(1, 2)).node(), spec])
    assert res.output("ledger.g1")["budget"]["remaining"] == Fraction(1, 6)
    with pytest.raises(ValueError):
        C.BudgetSpec(unit="apples", limit=1)
    with pytest.raises(ValueError):
        C.BudgetSpec(limit=-1)


# ====================================================================== loops
def loop_spec(cap=5, stop_at=9, unroll=None, **kw):
    kw.setdefault("stop", C.ThresholdRule("score", ">=", stop_at, step="critique"))
    return C.LoopSpec(
        name="refine",
        body=[
            NodeSpec("propose", "propose", inputs=("state",)),
            NodeSpec("critique", "critique", inputs=("propose",)),
            NodeSpec("revise", "revise", inputs=("propose", "critique")),
        ],
        carry="revise",
        init="start",
        cap=cap,
        unroll=unroll or C.UnrollPolicy("truncate"),
        **kw,
    )


def loop_seeds(spec, x=0):
    return [NodeSpec("start", "const", params={"out": {"x": x}}), *spec.nodes()]


def origins(result, key):
    return [result.graph.nodes[n].origin for n in result.graph.generations(key)]


def final_x(result):
    return result.terminal_output["value"]["x"]


def test_loop_rounds_are_explicit_generations_with_a_logged_stop_decision():
    registry, calls = make_registry()
    log = SQLiteLog(":memory:")
    runner = Runner(log, registry)
    res = runner.run(loop_seeds(loop_spec()), terminal="refine:out")
    ok(runner, res)
    assert final_x(res) == 9 and calls.n["propose"] == 3
    rounds = C.loop_rounds(res.graph, "refine")
    assert [(g["round"], g["decision"], g["reason"]) for g in rounds] == [
        (0, "continue", "min_rounds"), (1, "continue", "rule"), (2, "continue", "rule"), (3, "stop", "rule"),
    ]
    assert all(g["forced"] is False for g in rounds)
    # one generation of each body key per round, addressed by round
    assert len(res.graph.generations("revise")) == 3 and len(res.graph.generations("refine:gov")) == 4
    for r in (1, 2, 3):
        nid = res.graph.by_address(["loop", "refine", r, "revise"])
        assert res.graph.nodes[nid].params["control"] == {"type": "round", "loop": "refine", "round": r}
        assert res.output(nid)["x"] == 3 * r
    last = res.output(rounds[-1]["node"])["loop"]
    assert last["detail"] == {"step": "critique", "observed": 9, "holds": True}
    assert last["history"][0] == "start.g0" and len(last["history"]) == 4
    assert res.graph.nodes[res.terminal_id].inputs == (last["state"],)
    # offline: the log alone verifies, and so does the control audit
    assert verify_run(log, res.run_id, strict=True).ok
    assert C.verify_control(load_run(log, res.run_id)) == []


def test_loop_stops_at_the_cap_and_never_runs_past_it():
    registry, calls = make_registry(extra={"never": C.loop_executor(lambda ctx, view: False)})
    runner = Runner(MemoryLog(), registry)
    res = runner.run(loop_seeds(loop_spec(cap=2, stop=None)), terminal="refine:out")
    ok(runner, res)
    rounds = C.loop_rounds(res.graph, "refine")
    assert [(g["decision"], g["reason"]) for g in rounds][-1] == ("stop", "cap") and len(rounds) == 3
    assert calls.n["propose"] == 2

    # a stop rule that never stops cannot exceed the cap either
    res = runner.run(loop_seeds(loop_spec(cap=3, kind="never", stop={"rule": "never"})), terminal="refine:out")
    assert len(C.loop_rounds(res.graph, "refine")) == 4 and final_x(res) == 9


def test_cap_exceeded_fails_closed():
    registry, _ = make_registry()
    runner = Runner(MemoryLog(), registry)
    src = runner.run(loop_seeds(loop_spec(cap=3, stop=None)), terminal="refine:out")
    assert C.loop_rounds(src.graph, "refine")[-1]["reason"] == "cap"
    before = list(runner.log.runs())
    with pytest.raises(C.CapExceeded):
        C.run_more_rounds(runner, src.run_id, "refine", 1)
    with pytest.raises(C.CapExceeded):
        C.run_more_rounds(runner, src.run_id, "refine", 2, cap=4)
    assert list(runner.log.runs()) == before

    # a governor forced to continue at the cap fails its node; nothing is created after it
    gov = C.loop_rounds(src.graph, "refine")[-1]["node"]
    params = dict(src.graph.nodes[gov].params)
    params["control"] = dict(params["control"], force="continue")
    cf = runner.counterfactual(src.run_id, replace_params={Target.address(["loop", "refine", 3, "gov"]): params})
    rec = cf.graph.nodes[gov]
    assert rec.state == NodeState.FAILED and rec.error["reason"] == "cap_exceeded" and rec.added == []
    assert cf.terminal_output is None
    # a governor created for a round above the cap fails too
    params["control"] = dict(params["control"], force=None, round=4)
    res = runner.run([NodeSpec("start", "const", params={"out": {"x": 0}}),
                      NodeSpec("refine:gov", C.LOOP_KIND, inputs=("start",), params=params)])
    assert res.graph.nodes["refine:gov.g1"].error["reason"] == "cap_exceeded"
    with pytest.raises(ValueError):
        loop_spec(cap=0)


def test_stop_at_round_and_run_more_rounds():
    registry, calls = make_registry()
    runner = Runner(MemoryLog(), registry)
    src = runner.run(loop_seeds(loop_spec(cap=6)), terminal="refine:out")
    assert final_x(src) == 9
    before = dict(calls.n)

    early = C.stop_at_round(runner, src.run_id, "refine", 1)
    ok(runner, early, sources=True)
    assert final_x(early) == 3
    rounds = C.loop_rounds(early.graph, "refine")
    assert [(g["decision"], g["reason"], g["forced"]) for g in rounds] == [
        ("continue", "min_rounds", False), ("stop", "forced", True),
    ]
    # round 1 was reproduced from the source's pins; only the governor ran fresh
    assert origins(early, "propose") == ["pinned_replay"] and origins(early, "refine:gov") == ["pinned_replay", "executed"]
    assert early.interventions[0]["bound_ids"] == [rounds[1]["node"]]

    zero = C.stop_at_round(runner, src.run_id, "refine", 0)
    ok(runner, zero, sources=True)
    assert final_x(zero) == 0 and zero.graph.nodes[zero.terminal_id].inputs == ("start.g0",)

    more = C.run_more_rounds(runner, src.run_id, "refine", 2)
    ok(runner, more, sources=True)
    assert final_x(more) == 15
    rounds = C.loop_rounds(more.graph, "refine")
    assert [(g["round"], g["decision"], g["reason"]) for g in rounds][3:] == [
        (3, "continue", "extended"), (4, "continue", "extended"), (5, "stop", "extended"),
    ]
    assert origins(more, "propose") == ["pinned_replay"] * 3 + ["executed"] * 2  # only the new rounds ran fresh
    fresh = more.graph.by_address(["loop", "refine", 5, "revise"])
    assert fresh not in src.graph.nodes

    # then="rule": after the forced rounds the stop rule decides again (it holds at once)
    ruled = C.run_more_rounds(runner, src.run_id, "refine", 1, then="rule")
    assert [(g["round"], g["reason"]) for g in C.loop_rounds(ruled.graph, "refine")][3:] == [
        (3, "extended"), (4, "rule"),
    ]
    # do(cap) is explicit
    with pytest.raises(C.CapExceeded):
        C.run_more_rounds(runner, src.run_id, "refine", 4)
    longer = C.run_more_rounds(runner, src.run_id, "refine", 4, cap=7)
    ok(runner, longer, sources=True)
    assert final_x(longer) == 21 and C.loop_rounds(longer.graph, "refine")[-1]["round"] == 7
    with pytest.raises(ValueError):
        C.stop_at_round(runner, src.run_id, "refine", 4)  # no such round in the source
    with pytest.raises(ValueError):
        C.loop_rounds(src.graph, "nope")


def test_stop_intervention_binds_to_a_governor_recreated_under_another_id():
    registry, _ = make_registry()
    runner = Runner(MemoryLog(), registry)
    src = runner.run(loop_seeds(loop_spec(cap=6, stop_at=12)), terminal="refine:out")
    assert final_x(src) == 12 and len(C.loop_rounds(src.graph, "refine")) == 5
    source_gov2 = src.graph.by_address(["loop", "refine", 2, "gov"])
    # Skip round 1 (its body is not created, so round 2 moves to earlier generations) and
    # stop at round 2: the stop must bind to the re-created governor, by address.
    cf = C.apply_interventions(
        runner, src.run_id,
        [C.skip_intervention(src.graph, "refine", 1), C.stop_intervention(src.graph, "refine", 2)],
    )
    ok(runner, cf, sources=True)
    gov2 = cf.graph.by_address(["loop", "refine", 2, "gov"])
    assert gov2 != source_gov2 and gov2 not in src.graph.nodes
    assert cf.output(gov2)["loop"]["reason"] == "forced" and cf.output(gov2)["loop"]["decision"] == "stop"
    assert cf.graph.by_address(["loop", "refine", 1, "revise"]) is None
    gov1 = cf.output(cf.graph.by_address(["loop", "refine", 1, "gov"]))["loop"]
    assert gov1["skipped"] is True and gov1["reason"] == "skipped" and gov1["state"] == "start.g0"
    assert final_x(cf) == 3
    assert len(cf.interventions) == 2 and all(r["status"] == "applied" for r in cf.interventions)
    assert [gov2] in [r["bound_ids"] for r in cf.interventions]
    with pytest.raises(ValueError):
        C.apply_interventions(
            runner, src.run_id,
            [C.skip_intervention(src.graph, "refine", 3), C.stop_intervention(src.graph, "refine", 2)],
        )


def test_round_game_truncate_is_a_precedence_game():
    registry, _ = make_registry()
    runner = Runner(MemoryLog(), registry)
    src = runner.run(loop_seeds(loop_spec()), terminal="refine:out")
    game = C.round_game(runner, src.run_id, "refine", value=lambda r: final_x(r) ** 2)
    assert game.unroll_policy == {"absent": "truncate", "stops": "recorded"}
    assert game.source_run_id == src.run_id
    assert game(["round:1"]) == 9 and game(["round:2", "round:3"]) == 0 and game(["round:1", "round:3"]) == 9
    phi = game.shapley()
    # v depends only on the longest prefix inside the coalition: 0, 9, 36, 81
    prefix_value = [Fraction(0), Fraction(9), Fraction(36), Fraction(81)]

    def v(members):
        m = 0
        while m + 1 in members:
            m += 1
        return prefix_value[m]

    expected = {r: Fraction(0) for r in (1, 2, 3)}
    orders = list(itertools.permutations((1, 2, 3)))
    for order in orders:
        seen = set()
        for r in order:
            expected[r] += (v(seen | {r}) - v(seen)) / len(orders)
            seen.add(r)
    assert phi == {f"round:{r}": expected[r] for r in (1, 2, 3)}
    assert sum(phi.values()) == 81 and phi["round:1"] > phi["round:3"] > 0
    assert verify_manifest(runner.log, game.write_manifest())["ok"]


def test_round_game_passthrough_with_recorded_and_live_stops():
    registry, calls = make_registry()
    runner = Runner(MemoryLog(), registry)
    policy = C.UnrollPolicy("passthrough", "recorded")
    src = runner.run(loop_seeds(loop_spec(unroll=policy)), terminal="refine:out")
    before = calls.n["propose"]
    game = C.round_game(runner, src.run_id, "refine", value=final_x)
    assert game.source_run_id != src.run_id  # the unrolled base run
    base = load_run(runner.log, game.source_run_id)
    # unrolling re-ran the governors only; the body was reproduced from pins
    assert {base.nodes[n].origin for n in base.generations("propose")} == {"pinned_replay"}
    assert base.outputs()[base.terminal_id] == src.outputs[src.terminal_id] and calls.n["propose"] >= before
    assert [g["reason"] for g in C.loop_rounds(base, "refine")] == ["unrolled"] * 4
    assert verify_run(runner.log, game.source_run_id, strict=True, sources=True).ok
    # each round adds 3 wherever it runs, and the length is fixed: the game is additive
    assert game.shapley() == {"round:1": 3, "round:2": 3, "round:3": 3}
    assert game([]) == 0 and game(["round:2"]) == 3
    for entry in game.manifest()["entries"]:
        assert verify_run(runner.log, entry["run_id"], strict=True, sources=True).ok
    assert verify_manifest(runner.log, game.write_manifest())["ok"]

    # live stops: without round 1 the rule (score >= 9) is not yet met after round 3, so a
    # fourth round, which belongs to no player, runs and makes up for it.
    live = C.round_game(runner, src.run_id, "refine", value=final_x, policy=C.UnrollPolicy("passthrough", "rule"))
    assert live.source_run_id == src.run_id
    assert live(["round:2", "round:3"]) == 9
    skipped = C.apply_interventions(runner, src.run_id, [C.skip_intervention(src.graph, "refine", 1)])
    ok(runner, skipped, sources=True)
    assert [(g["round"], g["reason"]) for g in C.loop_rounds(skipped.graph, "refine")] == [
        (0, "min_rounds"), (1, "skipped"), (2, "rule"), (3, "rule"), (4, "rule"),
    ]
    # with no recorded round at all, rounds 4 and 5 (the cap) still run: v(empty) = 6
    assert live([]) == 6
    assert live.shapley() == {"round:1": 1, "round:2": 1, "round:3": 1}


def test_unroll_policy_must_be_declared():
    with pytest.raises(TypeError):
        C.LoopSpec("l", [NodeSpec("a", "revise", inputs=("state",))], "a", "start", 3)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="unroll"):
        C.LoopSpec("l", [NodeSpec("a", "revise", inputs=("state",))], "a", "start", 3, unroll="passthrough")
    with pytest.raises(ValueError):
        C.UnrollPolicy("frozen")
    with pytest.raises(GraphError):
        C.LoopSpec("l", [NodeSpec("a", "revise", address=["x"])], "a", "start", 3, unroll=C.UnrollPolicy("truncate"))
    with pytest.raises(GraphError):
        loop_spec(watch=("nope",))


def test_loop_exit_can_read_every_generation_and_custom_stop_rules_are_logged():
    seen = []

    def decide(ctx, view):
        seen.append((view.round, sorted(view.outputs), view.budget))
        return {"stop": view.outputs["critique"]["score"] >= 6, "detail": {"judge": "toy"}}

    decide.describe = lambda: {"name": "toy-judge", "version": 3}  # type: ignore[attr-defined]
    registry, _ = make_registry(extra={"judge": C.loop_executor(decide)})
    runner = Runner(MemoryLog(), registry)
    spec = loop_spec(kind="judge", stop={"name": "toy-judge"}, collect="all", watch=("critique",))
    res = runner.run(loop_seeds(spec), terminal="refine:out")
    ok(runner, res)
    assert res.terminal_output["values"] == [{"x": 0}, {"x": 3, "spent": 2}, {"x": 6, "spent": 2}]
    assert res.terminal_output["from"] == ["start.g0", *res.graph.generations("revise")]
    assert seen == [(1, ["critique", "revise"], None), (2, ["critique", "revise"], None)]
    last = res.output(C.loop_rounds(res.graph, "refine")[-1]["node"])["loop"]
    assert last["detail"] == {"judge": "toy"} and last["rule"] == {"name": "toy-judge"}
    assert res.graph.run_info["executors"]["judge"]["decide"] == {"name": "toy-judge", "version": 3}
    # pinned replay of the governors calls the rule again and must reproduce the decisions
    cf = runner.counterfactual(res.run_id, resample=[res.terminal_id])
    ok(runner, cf, sources=True)
    assert len(seen) == 4


def test_loop_reads_a_budget_stops_when_it_is_exhausted_and_overrun_fails():
    registry, calls = make_registry()
    runner = Runner(MemoryLog(), registry)
    spec = loop_spec(cap=6, stop_at=100, budget="budget", meter=("critique", "revise"), reserve=3)
    seeds = [C.BudgetSpec("budget", "work_units", 7).node(), *loop_seeds(spec)]
    res = runner.run(seeds, terminal="refine:out")
    ok(runner, res)
    rounds = C.loop_rounds(res.graph, "refine")
    assert [(g["round"], g["decision"], g["reason"]) for g in rounds] == [
        (0, "continue", "min_rounds"), (1, "continue", "rule"), (2, "stop", "budget_exhausted"),
    ]
    ledgers = [res.output(g["node"])["budget"] for g in rounds]
    assert [(b["consumed"], b["remaining"]) for b in ledgers] == [(0, 7), (3, 4), (6, 1)]
    assert [c["amount"] for c in ledgers[2]["charged"]] == [1, 2] and final_x(res) == 6

    # one more round would spend 3 with 1 left: the governor that charges it fails
    over = C.run_more_rounds(runner, res.run_id, "refine", 1)
    assert over.replay.ok
    gov3 = over.graph.nodes[over.graph.by_address(["loop", "refine", 3, "gov"])]
    assert gov3.state == NodeState.FAILED and gov3.error["reason"] == "budget_overrun"
    assert over.terminal_output is None and over.status == "partial"

    # do(budget := 20): the loop now runs to its cap, and the ledger shows it
    rich = runner.counterfactual(
        res.run_id,
        replace_params={"budget.g0": {"control": {"type": "budget", "unit": "work_units", "limit": 20}}},
    )
    ok(runner, rich, sources=True)
    rounds = C.loop_rounds(rich.graph, "refine")
    assert rounds[-1]["round"] == 6 and rounds[-1]["reason"] == "cap"
    assert rich.output(rounds[-1]["node"])["budget"]["consumed"] == 18


def test_loop_inside_a_branch_and_failed_body_blocks_the_loop():
    registry, _ = make_registry()

    def boom(ctx):
        raise RuntimeError("no critique")

    registry["boom"] = boom
    runner = Runner(MemoryLog(), registry, max_retries=0)
    loop = loop_spec(cap=3)
    route = C.RouteSpec(
        "router", "pick", inputs=("problem",), default="cheap",
        branches={"cheap": [NodeSpec("refine:out", "leaf", params={"answer": "A"})],
                  "refine": [NodeSpec("start", "const", params={"out": {"x": 0}}), *loop.nodes()]},
    )
    res = runner.run([problem(route="refine"), route.node()], terminal="refine:out")
    ok(runner, res)
    assert final_x(res) == 9
    cheap = C.force_branch(runner, res.run_id, "router", "cheap")
    ok(runner, cheap, sources=True)
    assert cheap.terminal_output["answer"] == "A"
    back = C.force_branch(runner, cheap.run_id, "router", "refine")
    ok(runner, back, sources=True)
    assert final_x(back) == 9

    broken = C.LoopSpec(
        "refine",
        [NodeSpec("propose", "propose", inputs=("state",)), NodeSpec("critique", "boom", inputs=("propose",)),
         NodeSpec("revise", "revise", inputs=("propose", "critique"))],
        "revise", "start", 3, C.UnrollPolicy("truncate"),
    )
    res = runner.run(loop_seeds(broken), terminal="refine:out")
    assert res.status == "no_terminal" or res.terminal_output is None
    assert len(C.loop_rounds(res.graph, "refine")) == 2  # round 1's governor exists but is blocked
    assert C.loop_rounds(res.graph, "refine")[1]["decision"] is None


# ====================================================================== joins over generations
def refining_registry():
    def worker(ctx):
        n = ctx.params["n"]
        if ctx.params.get("fail"):
            raise RuntimeError("refinement failed")
        nxt = ctx.params.get("then")
        add = () if nxt is None else (NodeSpec("w", "worker", inputs=(ctx.node_id,), params=nxt),)
        return ExecutionResult({"n": n}, add)

    def gather(ctx):
        return {"ids": list(ctx.inputs), "ok": sorted(ctx.completed_inputs()), "failed": sorted(ctx.failed_inputs())}

    return {"worker": worker, "gather": gather}


@pytest.mark.parametrize(
    "mode,ids,completed",
    [
        ("latest", ["w.g2"], []),
        ("latest_completed", ["w.g1"], ["w.g1"]),
        ("all", ["w.g0", "w.g1", "w.g2"], ["w.g0", "w.g1"]),
    ],
)
def test_join_generations_modes(mode, ids, completed):
    runner = Runner(MemoryLog(), refining_registry(), max_retries=0)
    chain = {"n": 0, "then": {"n": 1, "then": {"n": 2, "fail": True}}}
    join = JoinSpec("j", "gather", ("w",), allow_failed_inputs=True, generations=mode)
    assert ("generations" in join.to_dict()) == (mode != "latest")
    assert spec_from_dict(join.to_dict()) == join
    res = runner.run([NodeSpec("w", "worker", params=chain), join], terminal="j")
    assert res.replay.ok and verify_run(runner.log, res.run_id, strict=True).ok
    out = res.terminal_output
    assert out["ids"] == ids and out["ok"] == completed
    record = res.graph.nodes[res.terminal_id].join
    assert record.get("generations") == (None if mode == "latest" else mode)
    # the join survives a counterfactual: fix the failing refinement and it is re-joined
    cf = runner.counterfactual(res.run_id, replace_params={"w.g2": {"n": 5}})
    assert verify_run(runner.log, cf.run_id, strict=True, sources=True).ok
    assert cf.terminal_output["ok"] == {"latest": ["w.g2"], "latest_completed": ["w.g2"],
                                         "all": ["w.g0", "w.g1", "w.g2"]}[mode]


def test_join_generations_is_validated_and_absent_by_default():
    with pytest.raises(GraphError):
        JoinSpec("j", "gather", ("w",), generations="newest")
    runner = Runner(MemoryLog(), refining_registry())
    res = runner.run([NodeSpec("w", "worker", params={"n": 0}), JoinSpec("j", "gather", ("w",))], terminal="j")
    declared = [e for e in runner.log.read(res.run_id) if e.type == "JOIN_DECLARED"]
    assert declared and "generations" not in declared[0].payload
    assert "generations" not in res.graph.nodes["j.g1"].join


# ====================================================================== anytime
class FakeClock:
    """A clock that advances one tick per reading."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


def anytime_registry(clock, deadline=3.5, max_units=50, work_len=None, started=None):
    started = started if started is not None else []

    def solver(ctx):
        (inp,) = ctx.inputs.values()
        base = inp["x"]

        def work():
            started.append(base)
            total = base
            for _ in range(inp.get("len", work_len) if work_len is not None else 10 ** 6):
                total += 1
                yield {"best": total}

        got = C.record_anytime(ctx, "solve", {"x": base}, work, deadline=deadline, max_units=max_units, clock=clock,
                               cost_per_unit=0.5)
        return {"best": got["value"], "spent": got["work_units"], "stopped": got["stopped"]}

    registry, _ = make_registry(extra={"solver": solver})
    return registry, started


def anytime_seeds(x=10, **more):
    return [NodeSpec("inp", "const", params={"out": {"x": x, **more}}),
            NodeSpec("solve", "solver", inputs=("inp",), address=["solve"])]


def test_anytime_records_work_units_and_replays_without_working():
    registry, started = anytime_registry(FakeClock())
    runner = Runner(MemoryLog(), registry)
    res = runner.run(anytime_seeds(), terminal="solve")
    ok(runner, res)
    # the fake clock is read once at the start and before each unit: 3 units fit in 3.5 ticks
    assert res.terminal_output == {"best": {"best": 13}, "spent": 3, "stopped": "deadline"}
    acts = {a.kind: a for a in res.graph.activities["solve.g1"].values()}
    assert acts[C.ANYTIME_UNITS_KIND].result == {"work_units": 3, "stopped": "deadline"}
    assert acts[C.ANYTIME_UNITS_KIND].effect == "irreproducible"
    assert acts[C.ANYTIME_UNITS_KIND].request == {
        "activity": "solve", "slot": ["solve"], "deadline": 3.5, "max_units": 50,
    }
    assert acts["solve"].request == {"request": {"x": 10}, "allowed": 3, "stopped": "deadline"}
    assert acts["solve"].effect == "deterministic" and acts["solve"].cost == 1.5
    assert started == [10]
    # a counterfactual elsewhere replays the solver from its pins: work() is not called
    cf = runner.counterfactual(res.run_id, resample=["inp.g0"], reuse_unchanged=True)
    ok(runner, cf, sources=True)
    assert started == [10] and cf.terminal_output == res.terminal_output


def test_anytime_counterfactual_reexecutes_to_the_recorded_count_not_to_a_deadline():
    clock = FakeClock()
    registry, started = anytime_registry(clock)
    runner = Runner(MemoryLog(), registry)
    res = runner.run(anytime_seeds(), terminal="solve")
    change = {"inp.g0": {"x": 100}}
    # without the recorded allowance the runner refuses to take a new wall-clock measurement
    with pytest.raises(CounterfactualViolation):
        runner.counterfactual(res.run_id, replace_outputs=change)
    readings = clock.t
    cf = runner.counterfactual(
        res.run_id, replace_outputs=change, effect_handlers=C.anytime_handlers(runner, res.run_id)
    )
    ok(runner, cf, sources=True)
    assert cf.terminal_output == {"best": {"best": 103}, "spent": 3, "stopped": "deadline"}
    assert clock.t == readings  # the clock was never read: the count came from the log
    assert started == [10, 100]
    acts = {a.kind: a for a in cf.graph.activities["solve.g1"].values()}
    assert acts[C.ANYTIME_UNITS_KIND].result == {"work_units": 3, "stopped": "deadline"}
    spec = cf.graph.run_info["counterfactual"]
    assert spec["effect_handlers"][C.ANYTIME_UNITS_KIND]["identity"]["source_run_id"] == res.run_id
    # the result is itself a valid source: chained, with handlers read from it
    again = runner.counterfactual(
        cf.run_id, replace_outputs={"inp.g0": {"x": 7}}, effect_handlers=C.anytime_handlers(cf.graph)
    )
    ok(runner, again, sources=True)
    assert again.terminal_output["best"] == {"best": 10} and again.terminal_output["spent"] == 3


def test_anytime_work_that_ends_early_and_the_unknown_allowance_case():
    registry, started = anytime_registry(FakeClock(), deadline=1000.0, work_len=4)
    runner = Runner(MemoryLog(), registry)
    res = runner.run(anytime_seeds(len=4), terminal="solve")
    ok(runner, res)
    assert res.terminal_output["spent"] == 4 and res.terminal_output["stopped"] == "exhausted"
    handlers = C.anytime_handlers(res)
    # shorter work under the same allowance is reproducible
    shorter = runner.counterfactual(res.run_id, replace_outputs={"inp.g0": {"x": 1, "len": 2}}, effect_handlers=handlers)
    ok(runner, shorter, sources=True)
    assert shorter.terminal_output == {"best": {"best": 3}, "spent": 2, "stopped": "exhausted"}
    # longer work is not: the recorded deadline never bound, so its allowance is unknown
    longer = runner.counterfactual(res.run_id, replace_outputs={"inp.g0": {"x": 1, "len": 9}}, effect_handlers=handlers)
    rec = longer.graph.nodes["solve.g1"]
    assert rec.state == NodeState.FAILED and rec.error["reason"] == "anytime_unreplayable"
    assert rec.error["type"] == "AnytimeUnreplayable" and longer.terminal_output is None
    # a handler built from a run without the record never measures: the node fails
    other = Runner(MemoryLog(), registry)
    empty = other.run([NodeSpec("inp", "const", params={"out": {"x": 1}})])
    missing = runner.counterfactual(
        res.run_id, replace_outputs={"inp.g0": {"x": 1, "len": 2}}, effect_handlers=C.anytime_handlers(empty)
    )
    assert missing.graph.nodes["solve.g1"].error["reason"] == "anytime_unreplayable"


def test_anytime_stops_at_max_units_and_feeds_a_work_unit_budget():
    registry, _ = anytime_registry(FakeClock(), deadline=None, max_units=4)
    runner = Runner(MemoryLog(), registry)
    seeds = [*anytime_seeds(), C.BudgetSpec("budget", "work_units", 5).node(),
             C.ledger_node("ledger", "budget", ("solve",))]
    res = runner.run(seeds, terminal="ledger")
    ok(runner, res)
    assert res.output("solve.g1")["stopped"] == "max_units"
    assert res.terminal_output["budget"]["consumed"] == 4 and res.terminal_output["budget"]["remaining"] == 1
    # without a deadline nothing is irreproducible: an ordinary counterfactual re-executes it
    acts = {a.kind: a for a in res.graph.activities["solve.g1"].values()}
    assert acts[C.ANYTIME_UNITS_KIND].effect == "deterministic"
    cf = runner.counterfactual(res.run_id, replace_outputs={"inp.g0": {"x": 0}})
    ok(runner, cf, sources=True)
    assert cf.output("solve.g1")["best"] == {"best": 4}
    with pytest.raises(ValueError):
        C.record_anytime(None, "k", {}, lambda: iter(()), max_units=-1)  # type: ignore[arg-type]


# ====================================================================== packaging
def test_control_is_stdlib_only_and_not_imported_by_the_core():
    code = (
        "import sys, jepadag\n"
        "assert 'jepadag.control' not in sys.modules\n"
        "import jepadag.control\n"
        "assert 'torch' not in sys.modules and 'numpy' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_built_in_executors_have_a_logged_identity():
    registry, _ = make_registry()
    runner = Runner(MemoryLog(), registry)
    res = runner.run(loop_seeds(loop_spec(cap=1)), terminal="refine:out")
    executors = res.graph.run_info["executors"]
    assert executors[C.LOOP_KIND] == {"name": "jepadag.control.loop", "version": 1}
    assert executors[C.GATE_KIND]["decide"] == {"name": "jepadag.control.gate", "version": 1}
    assert C.EMIT_KIND in executors and "pick" not in executors

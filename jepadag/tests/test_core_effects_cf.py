"""Effect-safe counterfactuals (G5-02, IN-09, CR-02, CR-04 slice) and per-target seeds
(G3-02, AT-09, G1-05 remainder)."""

from __future__ import annotations

import pytest

from jepadag.activities import EffectRefused
from jepadag.graph import NodeSpec
from jepadag.log import EventType, MemoryLog
from jepadag.runner import CounterfactualViolation, ExecutionResult, Runner, Target, verify_run

from ._core_fixtures import events_of


class Actuator:
    """A stateful world: every command is counted and changes the state."""

    def __init__(self) -> None:
        self.commands = 0
        self.state = 0

    def step(self, action: int) -> dict:
        self.commands += 1
        self.state += action
        return {"state": self.state}


def _world(*, declare: str | None = "actuating", table=None, swallow=False, effect_kind="env.step"):
    """policy -> env (one actuator command) -> report; plus an unrelated side node."""
    actuator = Actuator()

    def policy(ctx):
        return {"action": ctx.rng().randrange(1, 1000)}

    def env(ctx):
        (inp,) = ctx.inputs.values()
        action = inp["action"]
        kwargs = {} if declare is None else {"effect": declare}
        try:
            out = ctx.record(effect_kind, {"action": action}, lambda: actuator.step(action), cost=1.0, **kwargs)
        except Exception:
            if not swallow:
                raise
            out = {"state": -1}
        return {"state": out["state"]}

    def report(ctx):
        (inp,) = ctx.inputs.values()
        return {"seen": inp["state"]}

    def side(ctx):
        return {"side": ctx.record("note", {"n": 1}, lambda: 7)}

    log = MemoryLog()
    runner = Runner(log, {"policy": policy, "env": env, "report": report, "side": side}, effects=table)
    specs = [
        NodeSpec("policy", "policy"),
        NodeSpec("env", "env", inputs=("policy",)),
        NodeSpec("report", "report", inputs=("env",)),
        NodeSpec("side", "side"),
    ]
    src = runner.run(specs, run_id="src")
    assert actuator.commands == 1
    return log, runner, src, actuator


@pytest.mark.parametrize("how", ["per_call", "table"])
def test_cone_reexecution_of_an_actuating_activity_is_refused_before_anything_is_logged(how):
    if how == "per_call":
        log, runner, src, actuator = _world()
        assert "effects" not in src.graph.run_info
    else:
        log, runner, src, actuator = _world(declare=None, table={"env.step": "actuating"})
        assert src.graph.run_info["effects"] == {"env.step": "actuating"}
    (act,) = src.graph.activities["env.g1"].values()
    assert act.effect == "actuating"
    with pytest.raises(CounterfactualViolation) as err:
        runner.counterfactual("src", resample=["policy.g0"], run_id="cf")
    message = str(err.value)
    assert "env.g1" in message and "'env'" in message and "'actuating'" in message and "'env.step'" in message
    assert actuator.commands == 1 and not log.has_run("cf") and log.runs() == ["src"]


def test_effect_table_of_the_counterfactual_runner_protects_an_undeclared_source():
    log, runner, src, actuator = _world(declare=None)
    (act,) = src.graph.activities["env.g1"].values()
    assert act.effect is None
    guarded = Runner(log, runner.registry, effects={"env.step": "irreproducible"})
    with pytest.raises(CounterfactualViolation, match="irreproducible"):
        guarded.counterfactual("src", resample=["policy.g0"], run_id="cf")
    assert actuator.commands == 1 and not log.has_run("cf")
    # Without any declaration nothing protects the activity: it is re-executed (documented limit).
    cf = runner.counterfactual("src", resample=["policy.g0"], run_seed=5)
    assert actuator.commands == 2 and cf.status == "completed"


@pytest.mark.parametrize("swallow", [False, True])
def test_runtime_guard_refuses_before_fn_even_if_the_executor_swallows(swallow):
    log, runner, src, actuator = _world(swallow=swallow)
    with pytest.raises(CounterfactualViolation, match="actuating"):
        runner.counterfactual(
            "src", replace_outputs={"policy.g0": {"action": 5}}, reuse_unchanged=True, run_id="cf")
    assert actuator.commands == 1  # the guard fired before the actuator function
    events = log.read("cf")
    assert events[-1].type == EventType.RUN_ABORTED
    failed = [e for e in events if e.type == EventType.NODE_FAILED and e.node_id == "env.g1"]
    assert len(failed) == 1 and failed[0].payload["terminal"] is True and failed[0].payload["retry"] is False
    assert failed[0].payload["error"]["reason"] == "effect_refused"
    assert not [e for e in events if e.type == EventType.ACTIVITY_RECORDED and e.node_id == "env.g1"]
    assert sum(1 for e in events if e.type == EventType.NODE_STARTED and e.node_id == "env.g1") == 1  # no retry


def test_unchanged_effectful_descendant_is_reused_from_its_pins():
    log, runner, src, actuator = _world()
    same = src.output("policy.g0")
    cf = runner.counterfactual("src", replace_outputs={"policy.g0": same}, reuse_unchanged=True)
    assert actuator.commands == 1 and cf.reused == {"env.g1", "report.g2"}
    assert cf.outputs == src.outputs and cf.calls.total_fresh == 0
    (pin,) = [e for e in events_of(log, cf.run_id, EventType.ACTIVITY_PINNED) if e.node_id == "env.g1"]
    assert pin.payload["effect"] == "actuating" and pin.payload["source_cost"] == 1.0
    assert verify_run(log, cf.run_id, strict=True).ok


def test_effect_handler_answers_instead_of_the_actuator_and_is_logged():
    log, runner, src, actuator = _world()
    seen = []

    def simulator(request):
        seen.append(request)
        return {"state": 1000 + request["action"]}

    cf = runner.counterfactual(
        "src", replace_outputs={"policy.g0": {"action": 5}}, effect_handlers={"env.step": simulator})
    assert actuator.commands == 1 and seen == [{"action": 5}]
    assert cf.output("env.g1") == {"state": 1005} and cf.output("report.g2") == {"seen": 1005}
    spec = cf.graph.run_info["counterfactual"]
    assert set(spec["effect_handlers"]) == {"env.step"}
    assert spec["effect_handlers"]["env.step"]["name"].endswith("simulator")
    (act,) = cf.graph.activities["env.g1"].values()
    assert act.effect == "actuating" and act.origin == "recorded"  # declared effect is kept
    assert verify_run(log, cf.run_id, strict=True).ok

    class Fork:
        def describe(self):
            return {"simulator": "fork", "version": 3}

        def __call__(self, request):
            return {"state": 0}

    cf2 = runner.counterfactual("src", resample=["policy.g0"], run_seed=9, effect_handlers={"env.step": Fork()})
    assert cf2.graph.run_info["counterfactual"]["effect_handlers"]["env.step"]["identity"] == {
        "simulator": "fork", "version": 3}
    assert actuator.commands == 1


def test_allow_effects_is_an_explicit_logged_opt_in():
    log, runner, src, actuator = _world(declare="stateful")
    with pytest.raises(CounterfactualViolation, match="stateful"):
        runner.counterfactual("src", resample=["policy.g0"])
    cf = runner.counterfactual("src", resample=["policy.g0"], run_seed=3, allow_effects=("stateful",))
    assert actuator.commands == 2 and cf.status == "completed"
    assert cf.graph.run_info["counterfactual"]["allow_effects"] == ["stateful"]
    assert verify_run(log, cf.run_id, strict=True).ok
    with pytest.raises(ValueError, match="allow_effects"):
        runner.counterfactual("src", resample=["policy.g0"], allow_effects=("stochastic",))
    with pytest.raises(TypeError):
        runner.counterfactual("src", resample=["policy.g0"], allow_effects="stateful")
    # allowing another effect does not lift the refusal of this one
    with pytest.raises(CounterfactualViolation, match="stateful"):
        runner.counterfactual("src", resample=["policy.g0"], allow_effects=("irreproducible",))


def test_normal_runs_and_pinned_replays_are_unaffected():
    log, runner, src, actuator = _world()
    assert src.status == "completed" and src.replay.ok
    # the effectful chain is outside the cone of `side`: it is replayed from sealed pins
    cf = runner.counterfactual("src", resample=["side.g0"])
    assert actuator.commands == 1 and cf.calls.pinned_executions["env.g1"] == 1
    assert cf.outputs == src.outputs
    # removing the node, or cutting it off, never executes it: no refusal
    cf = runner.counterfactual("src", remove=["policy.g0"])
    assert actuator.commands == 1 and cf.graph.state_of("env.g1") == "blocked"
    cf = runner.counterfactual("src", replace_outputs={"env.g1": {"state": 0}})
    assert actuator.commands == 1 and cf.output("report.g2") == {"seen": 0}
    # a second normal run with a table is an ordinary run: the actuator acts once more
    again = Runner(log, runner.registry, effects={"env.step": "actuating"}).run(
        [NodeSpec("policy", "policy"), NodeSpec("env", "env", inputs=("policy",))], run_id="again")
    assert actuator.commands == 2 and again.status == "completed"


def test_replacement_executor_on_an_effectful_node_is_guarded_at_run_time():
    log, runner, src, actuator = _world()

    def blind_env(ctx):
        return {"state": 0}

    cf = runner.counterfactual("src", replace_executors={"env.g1": blind_env})
    assert cf.output("report.g2") == {"seen": 0} and actuator.commands == 1

    def firing_env(ctx):
        return {"state": ctx.record("env.step", {"again": True}, lambda: actuator.step(1), effect="actuating")["state"]}

    with pytest.raises(CounterfactualViolation):
        runner.counterfactual("src", replace_executors={"env.g1": firing_env})
    assert actuator.commands == 1


def test_runner_effects_table_is_validated():
    with pytest.raises(ValueError):
        Runner(MemoryLog(), {}, effects={"env.step": "explosive"})
    with pytest.raises(ValueError):
        Runner(MemoryLog(), {}, effects={"": "pure"})
    assert issubclass(EffectRefused, Exception)


# ------------------------------------------------------------------ per-target seeds


def _noisy():
    """a (keyed RNG) -> b (keyed RNG, depends on a only through a constant) and c (keyed RNG)."""

    def draw(ctx):
        return {"draw": ctx.rng("noise").random(), "n_inputs": len(ctx.inputs)}

    def const_then_draw(ctx):
        # ignores the value of its input: its inputs change, its own stream must not
        return {"draw": ctx.rng("noise").random()}

    log = MemoryLog()
    runner = Runner(log, {"a": draw, "b": const_then_draw, "c": draw}, run_seed=11)
    specs = [NodeSpec("a", "a"), NodeSpec("b", "b", inputs=("a",)), NodeSpec("c", "c")]
    return log, runner, runner.run(specs, run_id="src")


def test_resample_seeds_changes_only_the_bound_nodes_stream():
    log, runner, src = _noisy()
    cf = runner.counterfactual("src", resample_seeds={"a.g0": 99})
    assert cf.output("a.g0")["draw"] != src.output("a.g0")["draw"]
    # b is re-executed (its input changed) under the source seed: same stream, same output
    assert cf.output("b.g1") == src.output("b.g1") and cf.graph.nodes["b.g1"].origin == "executed"
    assert cf.output("c.g0") == src.output("c.g0")
    assert cf.graph.nodes["a.g0"].seed == 99 and cf.graph.nodes["b.g1"].seed == 11
    assert cf.graph.run_info["run_seed"] == 11
    spec = cf.graph.run_info["counterfactual"]
    assert spec["resample_seeds"] == {"a.g0": 99} and spec["resample"] == ["a.g0"]
    assert spec["targets"] == [
        {"op": "resample", "target": {"by": "id", "value": "a.g0"}, "source_ids": ["a.g0"], "seed": 99}]
    started = {e.node_id: e.payload["seed"] for e in events_of(log, cf.run_id, EventType.NODE_STARTED)}
    assert started == {"a.g0": 99, "b.g1": 11, "c.g0": 11}
    assert verify_run(log, cf.run_id, strict=True).ok
    # the same seed reproduces, a different seed differs; a whole-run seed would move b too
    again = runner.counterfactual("src", resample_seeds={"a.g0": 99})
    assert again.output("a.g0") == cf.output("a.g0")
    assert runner.counterfactual("src", resample_seeds={"a.g0": 100}).output("a.g0") != cf.output("a.g0")
    moved = runner.counterfactual("src", resample=["a.g0"], run_seed=99)
    assert moved.output("b.g1") != src.output("b.g1")


def test_resample_seeds_with_reuse_keeps_descendant_pins():
    log, runner, src = _noisy()
    cf = runner.counterfactual("src", resample_seeds={Target.kind("a"): 5}, reuse_unchanged=True)
    assert cf.output("a.g0") != src.output("a.g0")
    assert cf.reused == frozenset()  # b saw a changed input, so it re-executed ...
    assert cf.output("b.g1") == src.output("b.g1")  # ... under its source stream
    same = runner.counterfactual("src", resample_seeds={"a.g0": 11}, reuse_unchanged=True)
    assert same.output("a.g0") == src.output("a.g0") and same.reused == {"b.g1"}


def test_address_keyed_rng_survives_recreation_at_another_generation():
    def root(ctx):
        return ExecutionResult({"route": "direct"}, (NodeSpec("leaf", "leaf", address=["leaf", 0]),))

    def helper(ctx):
        return {}

    def leaf(ctx):
        assert ctx.address == ["leaf", 0]
        return {"by_address": ctx.rng("u", address=True).random(), "by_id": ctx.rng("u").random()}

    log = MemoryLog()
    runner = Runner(log, {"root": root, "helper": helper, "leaf": leaf}, run_seed=4)
    src = runner.run([NodeSpec("root", "root")], run_id="src")
    via = ExecutionResult(
        {"route": "helper"},
        (NodeSpec("helper", "helper"), NodeSpec("leaf", "leaf", inputs=("helper",), address=["leaf", 0])),
    )
    cf = runner.counterfactual("src", replace_outputs={"root.g0": via})
    assert "leaf.g1" in src.graph.nodes and "leaf.g2" in cf.graph.nodes and "leaf.g1" not in cf.graph.nodes
    assert cf.output("leaf.g2")["by_address"] == src.output("leaf.g1")["by_address"]
    assert cf.output("leaf.g2")["by_id"] != src.output("leaf.g1")["by_id"]

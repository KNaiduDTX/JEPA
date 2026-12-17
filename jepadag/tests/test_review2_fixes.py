"""Regression tests for the second review round: thread-safe write-through, closed
contexts, the ``/1`` closed-run rule, manifest-to-run binding, chained counterfactuals
(do(params) composition, non-inheritable executors and seeds, ``None`` seeds, expansion
loops), intervention content in ``verify_run``, the game budget, the closed form under an
``_energy`` override, strict LLM score parsing and handler-served billing."""

from __future__ import annotations

import copy
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import pytest

from jepadag.activities import ActivityConflict, ActivityStore, Context, ContextClosed
from jepadag.attribution import selection_closed_form, selection_value_game
from jepadag.canonical import as_tree, tree_sha256
from jepadag.games import Absent, CounterfactualGame, GameBudgetExceeded, ManifestError, verify_manifest
from jepadag.graph import Graph, GraphError, NodeSpec
from jepadag.log import EventType, MemoryLog
from jepadag.runner import (
    CounterfactualViolation,
    ExecutionResult,
    Runner,
    Target,
    UnappliedIntervention,
    load_run,
    verify_run,
)
from jepadag.selectors import ArgminEnergy, Candidate


# ----------------------------------------------------------------- threads and late contexts
def test_activities_recorded_from_a_thread_pool_complete_and_verify():
    def fan(ctx):
        def one(i):
            return ctx.record("call", {"i": i}, lambda: i, cost=1.0)

        with ThreadPoolExecutor(8) as pool:
            return {"v": sum(pool.map(one, range(200)))}

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        for _ in range(5):
            log = MemoryLog()
            runner = Runner(log, {"fan": fan}, max_retries=0)
            res = runner.run([NodeSpec("n", "fan")], run_id="r")
            assert res.status == "completed" and res.replay.ok
            assert res.outputs["n.g0"] == {"v": sum(range(200))}
            assert res.calls.total_fresh == 200 and res.graph.billed_cost() == 200.0
            assert verify_run(log, "r").ok
            # the pins replay whatever order the threads logged
            cf = runner.counterfactual("r", resample=["n.g0"], reuse_unchanged=False, run_id="cf")
            assert cf.replay.ok and verify_run(log, "cf", sources=True).ok
    finally:
        sys.setswitchinterval(old)


def test_concurrent_misses_on_one_key_record_once_or_conflict():
    ctx = Context(run_id="r", node_id="n.g0", key="n", kind="k", generation=0, params={}, inputs={},
                  run_seed=0, attempt=1, store=ActivityStore())
    inner: list = []

    def racing():
        # another caller records the same content address while this fn is running
        inner.append(ctx.record("k", 1, lambda: "same"))
        return "same"

    assert ctx.record("k", 1, racing) == "same" and inner == ["same"]
    assert [t for t, _ in ctx.events] == [EventType.ACTIVITY_RECORDED, EventType.ACTIVITY_REPLAYED]
    assert ctx.fresh_calls == 1 and ctx.replayed_calls == 1

    def differing():
        ctx.record("k", 2, lambda: "first")
        return "second"

    with pytest.raises(ActivityConflict):
        ctx.record("k", 2, differing)


def test_a_context_used_after_its_executor_returned_records_nothing():
    leak: dict = {}
    seen: list = []

    def a(ctx):
        leak["ctx"] = ctx
        return {"v": ctx.record("m", 1, lambda: 1)}

    def b(ctx):
        with pytest.raises(ContextClosed, match="after its executor returned"):
            leak["ctx"].record("m", 2, lambda: seen.append("called") or 2)
        with pytest.raises(ContextClosed):  # a replay is refused as well
            leak["ctx"].record("m", 1, lambda: 1)
        return {"v": 2}

    log = MemoryLog()
    runner = Runner(log, {"a": a, "b": b})
    res = runner.run([NodeSpec("a", "a"), NodeSpec("b", "b", inputs=("a",))], run_id="r")
    assert res.status == "completed" and res.replay.ok and seen == []
    assert [e.node_id for e in log.read("r") if e.type.startswith("ACTIVITY")] == ["a.g0"]
    assert verify_run(log, "r").ok and load_run(log, "r").status == "completed"
    assert leak["ctx"].closed

    def failing(ctx):
        leak["failed"] = ctx
        raise RuntimeError("boom")

    Runner(MemoryLog(), {"f": failing}, max_retries=0).run([NodeSpec("f", "f")])
    assert leak["failed"].closed  # closed on failure too


# ----------------------------------------------------------------- closed runs per format
def _events(format_):
    start = {"mode": "run", "run_seed": 0, "seeds": [], "terminal": None}
    if format_ is not None:
        start["format"] = format_
    done = {"status": "completed", "terminal_id": None, "hashes": {}}
    return [(EventType.RUN_STARTED, None, start), (EventType.RUN_COMPLETED, None, done),
            ("ext:note", None, {"text": "late"})]


def _fold(items):
    log = MemoryLog()
    for t, n, p in items:
        log.append("r", t, n, p)
    return Graph.replay(log.read("r"))


def test_only_format_1_runs_accept_ext_events_after_the_close():
    g = _fold(_events("jepadag.log/1"))
    assert g.completion is not None and g.events_applied == 3
    for strict in ("jepadag.log/2", None):
        with pytest.raises(GraphError, match="closed"):
            _fold(_events(strict))
    with pytest.raises(GraphError, match="after the run closed"):  # graph events stay refused in /1
        _fold(_events("jepadag.log/1") + [(EventType.RUN_COMPLETED, None, {})])


def test_a_format_2_run_with_a_late_ext_event_does_not_verify_or_serve_as_a_source():
    log = MemoryLog()
    runner = Runner(log, {"k": lambda ctx: {"v": 1}})
    runner.run([NodeSpec("a", "k")], run_id="r")
    log.append("r", "ext:note", None, {"text": "late"})
    assert not verify_run(log, "r").ok
    with pytest.raises(GraphError):
        load_run(log, "r")
    with pytest.raises(GraphError):
        runner.counterfactual("r", resample=["a.g0"])


# ----------------------------------------------------------------- manifests
def _game(seeds=None):
    def p(ctx):
        return {"v": ctx.params["w"] + ctx.rng("d").randrange(10)}

    def agg(ctx):
        vs = [i["v"] for i in ctx.inputs.values() if "v" in i]
        return {"v": sum(vs) + max(vs, default=0) ** 2}

    log = MemoryLog()
    runner = Runner(log, {"p": p, "agg": agg}, run_seed=4)
    specs = [NodeSpec(k, "p", params={"w": w}) for k, w in (("a", 1), ("b", 2), ("c", 5))]
    specs.append(NodeSpec("agg", "agg", inputs=("a", "b", "c"), allow_failed_inputs=True))
    runner.run(specs, run_id="src")
    players = {"a": Absent.remove("a.g0"), "b": Absent.replace_params("b.g0", {"w": 0}),
               "c": Absent.replace_output("c.g0", {"v": 0})}
    kwargs = {} if seeds is None else {"resample": ["agg.g1"], "seeds": seeds}
    game = CounterfactualGame(runner, "src", players, value=lambda res: res.terminal_output["v"], **kwargs)
    return log, game


def _value(res):
    return res.terminal_output["v"]


def _redigest(manifest):
    manifest["manifest_digest"] = tree_sha256([as_tree(e) for e in manifest["entries"]])
    return manifest


def test_verify_manifest_rejects_relabelled_coalitions():
    log, game = _game()
    game.shapley()
    manifest = game.manifest()
    assert verify_manifest(log, manifest, value=_value)["ok"]
    forged = copy.deepcopy(manifest)
    entries = forged["entries"]
    ia = next(i for i, e in enumerate(entries) if e["coalition"] == ["a"])
    ic = next(i for i, e in enumerate(entries) if e["coalition"] == ["c"])
    entries[ia]["coalition"], entries[ic]["coalition"] = entries[ic]["coalition"], entries[ia]["coalition"]
    # keep the recomputed values consistent with the relabelled runs, as a forger would
    entries[ia]["value"], entries[ic]["value"] = entries[ia]["value"], entries[ic]["value"]
    report = verify_manifest(log, _redigest(forged), value=_value, strict=False)
    assert not report["ok"] and sum("logged interventions" in p for p in report["problems"]) == 2
    with pytest.raises(ManifestError):
        verify_manifest(log, forged)

    # an altered player table no longer describes the runs
    edited = copy.deepcopy(manifest)
    edited["players"]["b"][0]["params"] = {"w": 1}
    assert not verify_manifest(log, edited, strict=False)["ok"]
    # the source entry must be the grand coalition
    moved = copy.deepcopy(manifest)
    source = next(e for e in moved["entries"] if e.get("source"))
    source["coalition"] = ["a", "b"]
    report = verify_manifest(log, _redigest(moved), strict=False)
    assert any("grand coalition" in p for p in report["problems"])


def test_verify_manifest_rejects_relabelled_seeds():
    log, game = _game(seeds=[11, 12])
    game.shapley()
    manifest = game.manifest()
    assert verify_manifest(log, manifest, value=_value)["ok"]
    forged = copy.deepcopy(manifest)
    pair = [e for e in forged["entries"] if e["coalition"] == ["a", "b"]]
    assert len(pair) == 2 and pair[0]["run_id"] != pair[1]["run_id"]
    pair[0]["seed"], pair[1]["seed"] = pair[1]["seed"], pair[0]["seed"]
    report = verify_manifest(log, _redigest(forged), strict=False)
    assert not report["ok"] and sum("logged interventions" in p for p in report["problems"]) == 2
    alien = copy.deepcopy(manifest)
    alien["entries"][0]["seed"] = 99
    report = verify_manifest(log, _redigest(alien), strict=False)
    assert any("not one of the manifest's seeds" in p for p in report["problems"])


def test_a_game_over_budget_returns_no_value_at_all():
    def w(ctx):
        return {"v": ctx.record("draw", {"n": ctx.node_id, "a": ctx.attempt}, lambda: 1, cost=1.0)}

    def total(ctx):
        return {"v": sum(i.get("v", 0) for i in ctx.inputs.values()) + ctx.record("t", 0, lambda: 0)}

    log = MemoryLog()
    runner = Runner(log, {"w": w, "total": total})
    runner.run([NodeSpec("w0", "w"), NodeSpec("w1", "w"),
                NodeSpec("t", "total", inputs=("w0", "w1"), allow_failed_inputs=True)], run_id="s")
    game = CounterfactualGame(runner, "s", {"w0": Absent.remove("w0.g0"), "w1": Absent.remove("w1.g0")},
                              value=lambda res: res.terminal_output["v"], max_fresh_calls=1)
    assert game(game.grand) == 2  # the source run: no fresh call
    assert game({"w0"}) == 1  # one fresh call (the terminal re-executes): within budget
    with pytest.raises(GameBudgetExceeded):
        game({"w1"})
    for coalition in (game.grand, {"w0"}, {"w1"}, set()):  # valued earlier or not: all refused
        with pytest.raises(GameBudgetExceeded):
            game(coalition)
    assert len(game.manifest()["entries"]) == 3  # the entries remain readable


# ----------------------------------------------------------------- chained counterfactuals
def _xy():
    def x(ctx):
        return {"v": ctx.params.get("p", 0) * 1000 + ctx.rng("d").randrange(100)}

    def y(ctx):
        return {"v": sum(i["v"] for i in ctx.inputs.values()) + 1}

    log = MemoryLog()
    runner = Runner(log, {"x": x, "y": y}, run_seed=1)
    runner.run([NodeSpec("x", "x", params={"p": 1}), NodeSpec("y", "y", inputs=("x",))], run_id="src")
    return log, runner, x


def test_an_execution_level_intervention_keeps_an_inherited_do_params():
    log, runner, x = _xy()
    cf1 = runner.counterfactual("src", replace_params={"x.g0": {"p": 7}}, run_id="cf1")
    assert cf1.outputs["x.g0"]["v"] // 1000 == 7
    for name, kwargs in (
        ("resample", {"resample": ["x.g0"]}),
        ("seeded", {"resample_seeds": {"x.g0": 5}}),
        ("executor", {"replace_executors": {"x.g0": x}}),
    ):
        cf2 = runner.counterfactual("cf1", run_id=f"cf2-{name}", **kwargs)
        graph = load_run(log, cf2.run_id)
        assert graph.nodes["x.g0"].params == {"p": 7} and cf2.outputs["x.g0"]["v"] // 1000 == 7, name
        statuses = [(r["op"], r["status"], r.get("inherited", False)) for r in cf2.interventions]
        assert statuses == [(statuses[0][0], "applied", False), ("replace_params", "applied", True)]
        assert [r["op"] for r in graph.interventions()["x.g0"]] == [statuses[0][0], "replace_params"]
        assert verify_run(log, cf2.run_id, sources=True).ok
    # an explicit do(params) / do(X = x) / removal still overrides the inherited params
    cf3 = runner.counterfactual("cf1", replace_params={"x.g0": {"p": 2}}, run_id="cf3")
    assert load_run(log, "cf3").nodes["x.g0"].params == {"p": 2}
    assert [(r["op"], r["status"]) for r in cf3.interventions] == [
        ("replace_params", "applied"), ("replace_params", "overridden")]
    cf4 = runner.counterfactual("cf1", replace_outputs={"x.g0": {"v": 3}}, run_id="cf4")
    assert cf4.outputs["y.g1"] == {"v": 4} and cf4.interventions[1]["status"] == "overridden"


def _wxy(blind_calls):
    def w(ctx):
        return {"v": ctx.params.get("p", 1)}

    def x(ctx):
        return {"v": ctx.inputs["w.g0"]["v"] * 100 + ctx.rng("d").randrange(100)}

    def y(ctx):
        return {"v": ctx.inputs["x.g1"]["v"] + 1}

    def blind(ctx):
        blind_calls.append(ctx.node_id)
        return {"v": -1}

    log = MemoryLog()
    runner = Runner(log, {"w": w, "x": x, "y": y}, run_seed=1)
    runner.run([NodeSpec("w", "w"), NodeSpec("x", "x", inputs=("w",)), NodeSpec("y", "y", inputs=("x",))],
               run_id="src")
    return log, runner, blind


def test_a_replacement_executor_of_the_source_world_is_not_silently_dropped():
    calls: list = []
    log, runner, blind = _wxy(calls)
    cf1 = runner.counterfactual("src", replace_executors={"x.g1": blind}, run_id="cf1")
    assert cf1.outputs["x.g1"] == {"v": -1}
    # x outside the new cone: reproduced from the source, the record says so
    out = runner.counterfactual("cf1", resample=["y.g2"], run_id="cf-out")
    assert out.outputs["x.g1"] == {"v": -1}
    assert [(r["op"], r["status"], r.get("inherited", False)) for r in out.interventions] == [
        ("resample", "applied", False), ("replace_executors", "pinned", True)]
    assert out.interventions[1]["source_ids"] == ["x.g1"]
    # x inside the new cone and not re-targeted: refused by default
    with pytest.raises(UnappliedIntervention, match="not_inheritable") as exc:
        runner.counterfactual("cf1", replace_params={"w.g0": {"p": 2}}, run_id="cf-drop")
    assert [r["status"] for r in exc.value.records] == ["applied", "not_inheritable"]
    assert load_run(log, "cf-drop").aborted is not None
    recorded = runner.counterfactual("cf1", replace_params={"w.g0": {"p": 2}}, on_unapplied="record",
                                     run_id="cf-rec")
    assert recorded.interventions[1]["status"] == "not_inheritable"
    assert recorded.outputs["x.g1"]["v"] // 100 == 2 and verify_run(log, "cf-rec", sources=True).ok
    # supplying the executor again (or any superseding target) is the documented way out
    again = runner.counterfactual("cf1", replace_params={"w.g0": {"p": 2}},
                                  replace_executors={"x.g1": blind}, run_id="cf-again")
    assert again.outputs["x.g1"] == {"v": -1} and again.interventions[-1]["status"] == "overridden"
    assert runner.counterfactual("cf1", resample=["x.g1"], run_id="cf-res").interventions[-1]["status"] == "overridden"
    # two hops: the record survives a hop in which the node was only copied
    with pytest.raises(UnappliedIntervention, match="not_inheritable"):
        runner.counterfactual("cf-out", replace_params={"w.g0": {"p": 2}}, run_id="cf-hop")
    # an accepted drop is not carried further
    after = runner.counterfactual("cf-rec", resample=["x.g1"], run_id="cf-after")
    assert [r["op"] for r in after.interventions] == ["resample", "replace_params"]


def test_a_per_node_seed_of_the_source_world_is_not_silently_dropped():
    log, runner, _ = _wxy([])
    cf1 = runner.counterfactual("src", resample_seeds={"x.g1": 99}, run_id="cf1")
    with pytest.raises(UnappliedIntervention, match="not_inheritable"):
        runner.counterfactual("cf1", replace_params={"w.g0": {"p": 2}}, run_id="cf-drop")
    kept = runner.counterfactual("cf1", replace_params={"w.g0": {"p": 2}},
                                 resample_seeds={"x.g1": 99}, run_id="cf-kept")
    assert kept.outputs["x.g1"]["v"] % 100 == cf1.outputs["x.g1"]["v"] % 100
    assert kept.interventions[-1]["status"] == "overridden"
    # a reused, unchanged node replays under the seed the source gave it: nothing is dropped
    reused = runner.counterfactual("cf1", replace_params={"w.g0": {"p": 1}}, reuse_unchanged=True,
                                   run_id="cf-reuse")
    assert reused.outputs["x.g1"] == cf1.outputs["x.g1"] and "x.g1" in reused.reused
    assert reused.interventions[-1]["status"] == "pinned"


def test_a_counterfactual_run_under_a_none_seed_is_a_valid_source():
    def x(ctx):
        return {"v": ctx.rng("d").randrange(10 ** 6)}

    def y(ctx):
        return {"v": ctx.inputs["x.g0"]["v"] + ctx.rng("e").randrange(10 ** 6)}

    log = MemoryLog()
    runner = Runner(log, {"x": x, "y": y}, run_seed=1)
    src = runner.run([NodeSpec("x", "x"), NodeSpec("y", "y", inputs=("x",))], run_id="src")
    cf1 = runner.counterfactual("src", resample_seeds={"x.g0": None}, run_id="cf1")
    node = load_run(log, "cf1").nodes["x.g0"]
    assert node.seed is None and node.has_seed and cf1.outputs["x.g0"] != src.outputs["x.g0"]
    cf2 = runner.counterfactual("cf1", resample=["y.g1"], run_id="cf2")  # x replays under seed None
    assert cf2.outputs["x.g0"] == cf1.outputs["x.g0"] and cf2.replay.ok
    assert cf2.graph.nodes["x.g0"].origin == "pinned_replay"
    assert verify_run(log, "cf2", sources=True).ok


def test_a_self_expanding_replaced_output_is_refused_before_anything_is_logged():
    log = MemoryLog()
    runner = Runner(log, {"x": lambda ctx: {"v": 1}, "y": lambda ctx: {"v": 2}})
    runner.run([NodeSpec("x", "x", address=["A"]), NodeSpec("y", "y")], run_id="src")
    runs = set(log.runs())
    loops = {
        Target.kind("x"): NodeSpec("z", "x"),
        Target.key("x"): NodeSpec("x", "y"),
    }
    for target, spec in loops.items():
        with pytest.raises(ValueError, match="without bound"):
            runner.counterfactual("src", replace_outputs={target: ExecutionResult({"v": 1}, add_nodes=(spec,))})
    assert set(log.runs()) == runs
    # an id target binds one node only: the same expansion is finite
    ok = runner.counterfactual(
        "src", replace_outputs={"x.g0": ExecutionResult({"v": 1}, add_nodes=(NodeSpec("z", "x"),))}, run_id="ok")
    assert ok.status == "completed" and "z.g1" in ok.outputs
    # a loop through two targets is stopped at run time, with the run closed
    with pytest.raises(CounterfactualViolation, match="never end"):
        runner.counterfactual("src", run_id="loop", replace_outputs={
            Target.kind("x"): ExecutionResult({"v": 1}, add_nodes=(NodeSpec("u", "y"),)),
            Target.kind("y"): ExecutionResult({"v": 2}, add_nodes=(NodeSpec("t", "x"),)),
        })
    events = log.read("loop")
    assert events[-1].type == EventType.RUN_ABORTED and len(events) < 40


# ----------------------------------------------------------------- verify_run: content
def _forged(log, mutate):
    other = MemoryLog()
    for e in log.read("s"):
        other.append("s", e.type, e.node_id, e.payload)
    for e in log.read("cf"):
        payload = copy.deepcopy(e.payload)
        mutate(e, payload)
        other.append("cf", e.type, e.node_id, payload)
    return verify_run(other, "cf", sources=True)


def test_verify_run_compares_declared_intervention_content_with_the_bound_nodes():
    def a(ctx):
        return {"x": ctx.params.get("p", 1) + ctx.rng("r").randrange(2)}

    def b(ctx):
        return {"y": sum(v["x"] for v in ctx.inputs.values())}

    log = MemoryLog()
    runner = Runner(log, {"a": a, "b": b}, run_seed=1)
    runner.run([NodeSpec("a", "a"), NodeSpec("a2", "a"), NodeSpec("a3", "a"),
                NodeSpec("b", "b", inputs=("a", "a2", "a3"))], run_id="s")
    runner.counterfactual("s", replace_outputs={"a.g0": {"x": 100}}, replace_params={"a2.g0": {"p": 5}},
                          resample_seeds={"a3.g0": 7}, run_id="cf")
    assert _forged(log, lambda e, p: None).ok
    targets = log.read("cf")[0].payload["counterfactual"]["targets"]
    index = {t["op"]: i for i, t in enumerate(targets)}

    def edit(op, field, value):
        def mutate(e, payload):
            if e.type == EventType.RUN_STARTED:
                payload["counterfactual"]["targets"][index[op]][field] = value
        return mutate

    for op, field, value in (
        ("replace_outputs", "output", {"x": -1}),
        ("replace_outputs", "added", [NodeSpec("n", "a").to_dict()]),
        ("replace_params", "params", {"p": -7}),
        ("resample", "seed", 99),
    ):
        report = _forged(log, edit(op, field, value))
        assert not report.ok and any("intervention content mismatch" in p for p in report.problems), (op, field)

    def reseed(e, payload):
        if e.type == EventType.RUN_STARTED:
            payload["run_seed"] = 424242

    report = _forged(log, reseed)
    assert not report.ok and any("declared run_seed" in p for p in report.problems)

    pinned = runner.counterfactual("s", resample=["b.g1"], run_id="cf-pinned")
    assert pinned.graph.nodes["a.g0"].origin == "pinned_replay"
    other = MemoryLog()
    for run in ("s", "cf-pinned"):
        for e in log.read(run):
            payload = copy.deepcopy(e.payload)
            if run == "cf-pinned" and e.type == EventType.RUN_STARTED:
                payload["counterfactual"]["pinned_mode"] = "copy"
            other.append(run, e.type, e.node_id, payload)
    report = verify_run(other, "cf-pinned")
    assert not report.ok and any("pinned_mode 'copy'" in p for p in report.problems)


# ----------------------------------------------------------------- closed form
def test_the_closed_form_declines_a_selector_that_overrides_energy():
    class Neg(ArgminEnergy):
        name = "neg_argmin_review2"

        def _energy(self, candidate, energy_field):
            return -super()._energy(candidate, energy_field)

    pool = [Candidate("a", {"final_answer": "x", "energy": 0.1}),
            Candidate("b", {"final_answer": "y", "energy": 0.9})]
    values = {"a": 1, "b": 0}
    assert Neg().select(pool).chosen_id == "b"
    assert selection_closed_form(Neg(), pool, values) is None
    game = selection_value_game(Neg(), pool, values)
    assert game.shapley() == {"a": Fraction(1, 2), "b": Fraction(-1, 2)}
    assert selection_closed_form(ArgminEnergy(), pool, values) == selection_value_game(
        ArgminEnergy(), pool, values).shapley()


# ----------------------------------------------------------------- LLM adapter
def test_score_and_number_parsing_accept_ascii_digits_and_real_line_breaks_only():
    from jepadag.adapters.llm import EXTRACT_LAST_NUMBER, SCORE_LINE

    assert SCORE_LINE("SCORE: 7") == 7.0 and SCORE_LINE("reasoning\r\n  SCORE: 7.5 \t\nbye") == 7.5
    assert SCORE_LINE("a\rSCORE: -2\rb") == -2.0
    for text in (
        "SCORE: \u0667",  # ARABIC-INDIC DIGIT SEVEN
        "SCORE: \uff17.\uff15",  # FULLWIDTH 7.5
        "the answer is wrong\x0bSCORE: 10",  # one line for the model, two for str.splitlines
        "wrong\x0cSCORE: 10", "wrong\x1cSCORE: 10", "wrong\x85SCORE: 10", "wrong\u2028SCORE: 10",
        "\u00a0SCORE: 10",  # a no-break space is not indentation
        "SCORE: 1\nSCORE: 2",
    ):
        assert SCORE_LINE(text) is None, repr(text)
    assert EXTRACT_LAST_NUMBER("answer 12") == 12 and EXTRACT_LAST_NUMBER("x -1.5 y") == -1.5
    assert EXTRACT_LAST_NUMBER("answer \u0661\u0662") is None
    assert EXTRACT_LAST_NUMBER("3 then \u0661\u0662") == 3


def test_a_chat_served_by_an_effect_handler_is_not_billed():
    from jepadag.adapters.llm import (
        BILLING_KIND, LLMJudgeExecutor, LLMProposerExecutor, PriceTable, PromptTemplate, ScriptedClient,
    )
    from jepadag.hybrid import PhiExecutor, build_s1s2

    answers = {0: "13", 1: "5", 2: "13"}
    client = ScriptedClient(lambda req: {
        "text": answers[int(req["messages"][-1]["content"].split()[-1])],
        "usage": {"input_tokens": 10, "output_tokens": 5}, "model": "m"})
    judge_client = ScriptedClient(lambda req: "SCORE: 7" if "13" in req["messages"][-1]["content"] else "SCORE: 2")
    prices = PriceTable({"m": (1e6, 1e6)})
    prop = LLMProposerExecutor(client, model="m", template=PromptTemplate("p", "Solve {{params.index}}"),
                               prices=prices)
    judge = LLMJudgeExecutor(judge_client, model="m", template=PromptTemplate("j", "Rate {{answer}}"))
    phi = PhiExecutor(ArgminEnergy())
    log = MemoryLog()
    runner = Runner(log, {"prop": prop, "wm": judge, "phi": phi})
    res = runner.run(build_s1s2(3, proposer_kind="prop", verifier_kind="wm", selector=phi), run_id="s")
    assert res.status == "completed" and res.graph.billed_cost() == 45.0 and client.calls == 3

    def handler(request):
        if request["template"]["name"] == "j":  # one handler serves proposer and judge chats
            return {"ok": True, "text": "SCORE: 7", "finish_reason": "stop", "usage": {}, "model": "m"}
        return {"ok": True, "text": "13", "finish_reason": "stop",
                "usage": {"input_tokens": 10, "output_tokens": 5}, "model": "m"}

    cf = runner.counterfactual("s", resample=["prop_00.g0"], effect_handlers={"llm.chat": handler}, run_id="cf")
    assert cf.status == "completed" and (client.calls, judge_client.calls) == (3, 3)
    assert cf.graph.billed_cost() == 0.0  # nothing reached the provider
    bills = [a for a in cf.graph.activities["prop_00.g0"].values() if a.kind == BILLING_KIND]
    assert len(bills) == 1 and bills[0].origin == "recorded"
    assert bills[0].result["source"] == "effect_handler" and bills[0].result["cost"] == 0.0
    assert verify_run(log, "cf", sources=True).ok
    source_bill = next(a for a in res.graph.activities["prop_00.g0"].values() if a.kind == BILLING_KIND)
    assert source_bill.result["source"] == "price_table" and source_bill.cost == 15.0

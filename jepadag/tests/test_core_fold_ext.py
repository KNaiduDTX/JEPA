"""Core fold extensions of log format 2: format check, addresses, intervention and resume
records, closed runs, activity effect/numerics declarations, guard, write-through sink,
world cost, address-keyed randomness and the invariance probe (J0, J1, J2, J4, J5, J8)."""

from __future__ import annotations

import pytest

import jepadag
from jepadag import log as log_module
from jepadag._version import LOG_FORMAT, SUPPORTED_LOG_FORMATS, __version__
from jepadag.activities import (
    EFFECTS,
    NON_REEXECUTABLE_EFFECTS,
    ActivityError,
    ActivityRecord,
    ActivityStore,
    Context,
    EffectRefused,
    UnpinnedActivityError,
    activity_key,
)
from jepadag.canonical import SerializationError
from jepadag.determinism import invariance_probe, rng_for, rng_for_address, seed_for, seed_for_address
from jepadag.graph import (
    FormatError,
    Graph,
    GraphError,
    JoinSpec,
    NodeSpec,
    NodeState,
    WriteOnceError,
    spec_from_dict,
)
from jepadag.log import EventType, MemoryLog
from jepadag.runner import ExecutionResult, Runner, verify_run

HEAD_ACTIVITY_KEYS = {"key", "kind", "request", "result", "fingerprint", "cost", "attempt"}
HEAD_CREATED_KEYS = {"key", "kind", "generation", "inputs", "params", "allow_failed_inputs", "creator", "join"}


def start(**extra):
    return (EventType.RUN_STARTED, None, {"run_seed": 0, "seeds": [], "terminal": None, **extra})


START = start()


def created(key, gen, inputs=(), creator=None, *, join=None, address=None):
    payload = {
        "key": key, "kind": "k", "generation": gen, "inputs": list(inputs), "params": {},
        "allow_failed_inputs": False, "creator": creator, "join": join,
    }
    if address is not None:
        payload["address"] = address
    return (EventType.NODE_CREATED, f"{key}.g{gen}", payload)


def started(nid, attempt=1):
    return (EventType.NODE_STARTED, nid, {"attempt": attempt, "origin": "executed"})


def completed(nid):
    return (EventType.NODE_COMPLETED, nid, {"output": {"v": 1}, "added": [], "origin": "executed"})


def aborted(reason):
    return (EventType.RUN_ABORTED, None, {"error": {"type": "X", "message": "", "reason": reason}})


DONE = (EventType.RUN_COMPLETED, None, {"status": "completed", "terminal_id": None, "hashes": {}})
RESUMED = (EventType.RUN_RESUMED, None, {})


def fold(*items):
    log = MemoryLog()
    for t, n, p in items:
        log.append("r", t, n, p)
    return Graph.replay(log.read("r"))


def activity(kind="llm", request=None, *, result=1, cost=0.5, **extra):
    request = {"p": 1} if request is None else request
    payload = {"key": activity_key(kind, request), "kind": kind, "request": request, "result": result,
               "fingerprint": None, "cost": cost, "attempt": 1}
    payload.update(extra)
    return payload


def make_ctx(**kw):
    base = dict(run_id="r", node_id="a.g0", key="a", kind="k", generation=0, params={}, inputs={},
                run_seed=3, attempt=1)
    base.update(kw)
    return Context(**base)


# ----------------------------------------------------------------------------- versions
def test_version_constants_and_exports():
    assert LOG_FORMAT == "jepadag.log/2" and __version__ == "0.2.0"
    assert SUPPORTED_LOG_FORMATS == ("jepadag.log/1", "jepadag.log/2") and LOG_FORMAT in SUPPORTED_LOG_FORMATS
    for name in ("SUPPORTED_LOG_FORMATS", "EFFECTS", "NON_REEXECUTABLE_EFFECTS", "EffectRefused",
                 "invariance_probe", "rng_for_address", "seed_for_address", "FormatError"):
        assert name in jepadag.__all__ and hasattr(jepadag, name), name
    assert issubclass(FormatError, GraphError) and issubclass(EffectRefused, ActivityError)
    assert EventType.KNOWN == EventType.ALL | {EventType.INTERVENTION_BOUND, EventType.RUN_RESUMED}
    assert EventType.FORMAT_2.isdisjoint(EventType.ALL)


def test_log_docstring_states_the_chain_is_unkeyed():
    doc = " ".join(log_module.__doc__.split())
    assert "unkeyed" in doc and "consistent" in doc and "expected_digest" in doc


# ----------------------------------------------------------------------------- format
def test_unknown_declared_format_is_refused_before_anything_folds():
    log = MemoryLog()
    log.append("r", *start(format="jepadag.log/99"))
    log.append("r", *created("a", 0))
    g = Graph()
    with pytest.raises(FormatError, match="jepadag.log/99"):
        g.apply(log.read("r")[0])
    assert g.events_applied == 0 and g.run_info is None and g.log_format is None
    with pytest.raises(FormatError):
        Graph.replay(log.read("r"))
    assert not verify_run(log, "r").ok  # FormatError is a GraphError: reported as a fold problem


@pytest.mark.parametrize("fmt", ["jepadag.log/1", "jepadag.log/2", None])
def test_supported_formats_and_a_payload_without_format_fold(fmt):
    g = fold(start(format=fmt) if fmt is not None else START, created("a", 0))
    assert list(g.nodes) == ["a.g0"] and g.log_format == fmt


def test_runner_writes_the_current_format():
    log = MemoryLog()
    res = Runner(log, {"k": lambda ctx: {"v": 1}}).run([NodeSpec("a", "k")])
    assert res.graph.log_format == LOG_FORMAT and res.graph.run_info["version"] == __version__


# ----------------------------------------------------------------------------- addresses
def test_spec_without_address_is_byte_identical_to_the_old_record():
    assert NodeSpec("a", "k", inputs=("b",), params={"x": 1}).to_dict() == {
        "type": "node", "key": "a", "kind": "k", "inputs": ["b"], "params": {"x": 1},
        "allow_failed_inputs": False}
    assert JoinSpec("j", "k", join_keys=("a",)).to_dict() == {
        "type": "join", "key": "j", "kind": "k", "join_keys": ["a"], "params": {},
        "allow_failed_inputs": False}
    actions = Graph().plan_batch([NodeSpec("a", "k"), JoinSpec("j", "k", join_keys=("a",))])
    assert set(actions[0][2]) == HEAD_CREATED_KEYS
    assert set(actions[1][2]) == {"key", "kind", "join_keys", "params", "allow_failed_inputs", "creator"}
    g = fold(START, created("a", 0))
    assert set(g.nodes["a.g0"].creation_tree()) == HEAD_CREATED_KEYS
    assert g.address_of("a.g0") is None and g.by_address(["x"]) is None and g.by_address(None) is None


def test_address_round_trips_through_spec_records_and_plans():
    node = NodeSpec("a", "k", address=("token", 37))
    assert node.address == ["token", 37]  # stored as its canonical tree
    assert node.to_dict()["address"] == ["token", 37]
    assert spec_from_dict(node.to_dict()) == node
    join = JoinSpec("j", "k", join_keys=("a",), address={"role": "phi"})
    assert spec_from_dict(join.to_dict()) == join and join.to_dict()["address"] == {"role": "phi"}
    assert spec_from_dict(NodeSpec("a", "k").to_dict()).address is None
    actions = Graph().plan_batch([node, join])
    assert actions[0][2]["address"] == ["token", 37] and actions[1][2]["address"] == {"role": "phi"}
    with pytest.raises(SerializationError):
        NodeSpec("a", "k", address=object())
    with pytest.raises(SerializationError):
        JoinSpec("j", "k", join_keys=("a",), address={1: 2})


def test_fold_keeps_addresses_and_enforces_uniqueness():
    g = fold(START, created("a", 0, address=["t", 1]), created("b", 0, address=["t", 2]), created("c", 0))
    assert g.by_address(["t", 1]) == "a.g0" and g.by_address(("t", 2)) == "b.g0"
    assert g.address_of("a.g0") == ["t", 1] and g.address_of("c.g0") is None
    assert g.nodes["a.g0"].creation_tree()["address"] == ["t", 1]
    g.address_of("a.g0").append("mutated")  # a copy: the record is unaffected
    assert g.nodes["a.g0"].address == ["t", 1]
    with pytest.raises(WriteOnceError, match="already used by a.g0"):
        fold(START, created("a", 0, address=["t", 1]), created("b", 0, address=["t", 1]))
    with pytest.raises(WriteOnceError):  # also across generations of one key
        fold(START, created("a", 0, address="x"), created("a", 1, ["a.g0"], address="x"))
    # 1 and 1.0 and "1" are different canonical values, hence different addresses
    g2 = fold(START, created("a", 0, address=1), created("b", 0, address="1"), created("c", 0, address=[1]))
    assert (g2.by_address(1), g2.by_address("1"), g2.by_address([1])) == ("a.g0", "b.g0", "c.g0")


def test_address_is_covered_by_the_structural_hash_only_when_set():
    plain = fold(START, created("a", 0))
    addressed = fold(START, created("a", 0, address=["t", 1]))
    other = fold(START, created("a", 0, address=["t", 2]))
    hashes = {plain.structural_hash(), addressed.structural_hash(), other.structural_hash()}
    assert len(hashes) == 3
    assert plain.output_hash() == addressed.output_hash() and plain.activity_hash() == addressed.activity_hash()


def test_plan_batch_refuses_repeated_and_used_addresses():
    with pytest.raises(WriteOnceError, match="'a' and 'b'"):
        Graph().plan_batch([NodeSpec("a", "k", address="x"), NodeSpec("b", "k", address="x")])
    with pytest.raises(WriteOnceError):
        Graph().plan_batch([NodeSpec("a", "k", address="x"), JoinSpec("j", "k", join_keys=("a",), address="x")])
    g = fold(START, created("a", 0, address="x"))
    with pytest.raises(WriteOnceError, match="a.g0"):
        g.plan_batch([NodeSpec("b", "k", address="x")])
    assert g.plan_batch([NodeSpec("b", "k", address="y")])[0][2]["address"] == "y"


def test_join_address_is_reserved_at_declaration_and_bound_at_materialization():
    declare = (EventType.JOIN_DECLARED, None, {"key": "j", "kind": "k", "join_keys": ["a"], "params": {},
                                               "allow_failed_inputs": False, "creator": None, "address": ["phi"]})
    g = fold(START, created("a", 0), declare)
    assert g.joins["j"].address == ["phi"] and g.by_address(["phi"]) is None
    with pytest.raises(WriteOnceError, match="pending join"):
        g.plan_batch([NodeSpec("b", "k", address=["phi"])])
    with pytest.raises(WriteOnceError):
        fold(START, created("a", 0), declare, created("b", 0, address=["phi"]))
    with pytest.raises(WriteOnceError):
        fold(START, created("a", 0, address=["phi"]), declare)
    typ, nid, payload = g.plan_join(g.joins["j"])
    assert payload["address"] == ["phi"]
    g2 = fold(START, created("a", 0), declare, (typ, nid, payload))
    assert g2.by_address(["phi"]) == nid == "j.g1" and g2.address_of(nid) == ["phi"]
    bad = dict(payload, address=["other"])
    with pytest.raises(GraphError, match="differs"):
        fold(START, created("a", 0), declare, (typ, nid, bad))
    missing = {k: v for k, v in payload.items() if k != "address"}
    with pytest.raises(GraphError, match="differs"):
        fold(START, created("a", 0), declare, (typ, nid, missing))
    undeclared = (EventType.JOIN_DECLARED, None, {"key": "j", "kind": "k", "join_keys": ["a"], "params": {},
                                                  "allow_failed_inputs": False, "creator": None})
    plain = fold(START, created("a", 0), undeclared)
    assert "address" not in plain.plan_join(plain.joins["j"])[2]
    assert plain.structural_hash() != g.structural_hash()


def test_by_address_resolves_a_node_created_at_a_later_generation_by_the_untouched_runner():
    def root(ctx):
        return ExecutionResult(
            output={"v": 0},
            add_nodes=(NodeSpec("child", "leaf", inputs=(ctx.node_id,), address=["refine", ctx.params["slot"]]),),
        )

    seen = {}

    def leaf(ctx):
        seen[ctx.node_id] = ctx.address  # the untouched runner does not pass the address yet
        return {"v": 1}

    log = MemoryLog()
    runner = Runner(log, {"root": root, "leaf": leaf, "phi": lambda ctx: {"n": len(ctx.inputs)}})
    res = runner.run([
        NodeSpec("root", "root", params={"slot": 7}, address=["root"]),
        JoinSpec("phi", "phi", join_keys=("child",), address=["phi"]),
    ])
    g = res.graph
    assert res.replay.ok and res.status == "completed"
    assert g.by_address(["root"]) == "root.g0"
    assert g.by_address(["refine", 7]) == "child.g1" and g.nodes["child.g1"].generation == 1
    assert g.by_address(["phi"]) == "phi.g2"
    assert g.nodes["root.g0"].added_specs[0]["address"] == ["refine", 7]
    assert g.run_info["seeds"][0]["address"] == ["root"]
    assert verify_run(log, res.run_id, strict=True).ok
    # offline contexts see the logged address
    assert Context.from_graph(g, "child.g1").address == ["refine", 7]
    assert Context.from_graph(g, "root.g0").address == ["root"]
    # addresses survive a counterfactual (spec records and creation trees carry them)
    cf = runner.counterfactual(res.run_id, replace_outputs={"child.g1": {"v": 5}}, pinned_mode="copy")
    assert cf.replay.ok and cf.graph.by_address(["refine", 7]) == "child.g1"
    assert cf.graph.by_address(["phi"]) == "phi.g2"


def test_plan_batch_duplicate_key_error_names_only_the_duplicated_keys():
    specs = [NodeSpec("a", "k"), NodeSpec("b_10", "k"), NodeSpec("c", "k"), NodeSpec("b_10", "k"),
             NodeSpec("b_2", "k"), NodeSpec("b_2", "k")]
    with pytest.raises(GraphError) as exc:
        Graph().plan_batch(specs)
    message = str(exc.value)
    assert "['b_2', 'b_10']" in message and "'a'" not in message and "'c'" not in message


# ----------------------------------------------------------------------------- closed runs
def test_ext_events_are_refused_once_the_run_is_closed():
    note = ("ext:note", None, {"text": "audit only"})
    g = fold(START, note, created("a", 0), note)
    assert list(g.nodes) == ["a.g0"] and g.events_applied == 4
    with pytest.raises(GraphError):  # unchanged: RUN_STARTED must be the first folded event
        fold(note, START)
    with pytest.raises(GraphError, match="closed"):
        fold(START, DONE, note)
    with pytest.raises(GraphError, match="closed"):
        fold(START, aborted("failed"), note)
    with pytest.raises(GraphError, match="closed"):
        fold(START, aborted("interrupted"), note)
    assert fold(START, aborted("interrupted"), RESUMED, note).events_applied == 4


def test_a_late_ext_event_fails_verification_of_a_runner_written_run():
    log = MemoryLog()
    res = Runner(log, {"k": lambda ctx: {"v": 1}}).run([NodeSpec("a", "k")])
    before = log.digest(res.run_id)
    assert verify_run(log, res.run_id).ok
    log.append(res.run_id, "ext:annotation", None, {"text": "after the fact"})
    assert log.digest(res.run_id) != before
    report = verify_run(log, res.run_id)
    assert not report.ok and any("fold" in p for p in report.problems)


# ----------------------------------------------------------------------------- resume
def test_run_resumed_folds_on_an_open_run_and_reopens_an_interrupted_one():
    g = fold(START, created("a", 0), RESUMED)
    assert g.resumes == 1 and g.status == "running" and g.aborted is None
    g = fold(START, created("a", 0), started("a.g0"), aborted("interrupted"))
    assert g.status == "aborted"
    g = fold(START, created("a", 0), started("a.g0"), aborted("interrupted"), RESUMED)
    assert g.resumes == 1 and g.aborted is None and g.status == "running"
    assert g.nodes["a.g0"].state == NodeState.RUNNING  # left running until the runner retries it
    retry = (EventType.NODE_FAILED, "a.g0", {"attempt": 1, "error": {"reason": "interrupted"},
                                              "retry": True, "origin": "executed"})
    g = fold(START, created("a", 0), started("a.g0"), aborted("interrupted"), RESUMED, retry,
             started("a.g0", 2), completed("a.g0"), DONE)
    assert g.nodes["a.g0"].state == NodeState.COMPLETED and g.nodes["a.g0"].attempts == 2
    assert g.resumes == 1 and g.completion is not None
    twice = fold(START, aborted("interrupted"), RESUMED, aborted("interrupted"), RESUMED)
    assert twice.resumes == 2 and twice.aborted is None


def test_run_resumed_is_refused_where_it_is_not_a_continuation():
    with pytest.raises(GraphError, match="before RUN_STARTED"):
        fold(RESUMED)
    with pytest.raises(GraphError, match="after RUN_COMPLETED"):
        fold(START, DONE, RESUMED)
    with pytest.raises(GraphError, match="only 'interrupted'"):
        fold(START, aborted("failed"), RESUMED)
    with pytest.raises(GraphError, match="only 'interrupted'"):
        fold(START, (EventType.RUN_ABORTED, None, {}), RESUMED)
    with pytest.raises(GraphError):  # a resumed run that aborted for another reason stays closed
        fold(START, aborted("interrupted"), RESUMED, aborted("failed"), created("a", 0))


def test_resume_count_is_covered_by_the_structural_hash_only_when_positive():
    plain = fold(START, created("a", 0))
    once = fold(START, created("a", 0), RESUMED)
    twice = fold(START, created("a", 0), RESUMED, RESUMED)
    assert len({plain.structural_hash(), once.structural_hash(), twice.structural_hash()}) == 3


# ----------------------------------------------------------------------------- interventions
def test_intervention_bound_is_folded_per_node_in_event_order_and_hashed():
    def bound(nid, **payload):
        return (EventType.INTERVENTION_BOUND, nid, payload)

    base = [START, created("a", 0), created("b", 0)]
    g = fold(*base, bound("b.g0", op="remove", target=0),
             bound("a.g0", op="replace_executor", target=1, executor="mod.fn"),
             bound("a.g0", op="resample", target=2))
    assert g.nodes["a.g0"].interventions == [
        {"op": "replace_executor", "target": 1, "executor": "mod.fn"}, {"op": "resample", "target": 2}]
    assert g.interventions() == {
        "a.g0": [{"op": "replace_executor", "target": 1, "executor": "mod.fn"}, {"op": "resample", "target": 2}],
        "b.g0": [{"op": "remove", "target": 0}],
    }
    g.interventions()["a.g0"].clear()  # copies
    assert len(g.nodes["a.g0"].interventions) == 2
    plain = fold(*base)
    assert plain.interventions() == {}
    one = fold(*base, bound("b.g0", op="remove", target=0))
    other = fold(*base, bound("b.g0", op="remove", target=1))
    assert len({plain.structural_hash(), one.structural_hash(), other.structural_hash(),
                g.structural_hash()}) == 4
    # legal in any node state while the run is open
    settled = fold(*base, started("a.g0"), completed("a.g0"), bound("a.g0", op="note", target=0))
    assert settled.nodes["a.g0"].interventions == [{"op": "note", "target": 0}]


@pytest.mark.parametrize("node_id,payload", [
    ("zz.g0", {"op": "remove", "target": 0}),
    (None, {"op": "remove", "target": 0}),
    ("a.g0", {"target": 0}),
    ("a.g0", {"op": "", "target": 0}),
    ("a.g0", {"op": 3, "target": 0}),
    ("a.g0", {"op": "remove"}),
    ("a.g0", {"op": "remove", "target": -1}),
    ("a.g0", {"op": "remove", "target": True}),
    ("a.g0", {"op": "remove", "target": "0"}),
])
def test_malformed_intervention_bound_is_refused(node_id, payload):
    with pytest.raises(GraphError):
        fold(START, created("a", 0), (EventType.INTERVENTION_BOUND, node_id, payload))


def test_intervention_bound_is_refused_outside_an_open_run():
    with pytest.raises(GraphError):
        fold((EventType.INTERVENTION_BOUND, "a.g0", {"op": "remove", "target": 0}))
    with pytest.raises(GraphError):
        fold(START, created("a", 0), DONE, (EventType.INTERVENTION_BOUND, "a.g0", {"op": "remove", "target": 0}))


# ----------------------------------------------------------------------------- activity declarations
def test_effect_tables():
    assert EFFECTS == ("pure", "deterministic", "stochastic", "stateful", "actuating", "irreproducible")
    assert NON_REEXECUTABLE_EFFECTS == {"stateful", "actuating", "irreproducible"}
    assert NON_REEXECUTABLE_EFFECTS < set(EFFECTS)
    exc = EffectRefused("a.g0", "env_step", "actuating")
    assert (exc.node_id, exc.kind, exc.effect) == ("a.g0", "env_step", "actuating")
    assert "env_step" in str(exc) and "actuating" in str(exc)
    assert str(EffectRefused("a.g0", "k", None, "custom")) == "custom"


def test_default_keyword_arguments_leave_events_byte_identical():
    def drive(ctx):
        ctx.record("llm", {"p": 1}, lambda: {"text": "x"}, cost=0.25)
        ctx.record("llm", {"p": 1}, lambda: 1 / 0)  # replay
        ctx.record("wm", {"plan": 5}, lambda: 0.5, fingerprint={"checkpoint": "c"})
        return ctx.events

    old_style = drive(make_ctx())
    explicit = drive(make_ctx(default_effects=None, guard=None, sink=None, address=None))
    passed = make_ctx()
    passed.record("llm", {"p": 1}, lambda: {"text": "x"}, cost=0.25, effect=None, numerics=None)
    assert old_style == explicit and passed.events[0] == old_style[0]
    assert set(old_style[0][1]) == HEAD_ACTIVITY_KEYS and set(old_style[2][1]) == HEAD_ACTIVITY_KEYS
    assert set(old_style[1][1]) == {"key", "kind", "origin", "cost", "attempt"}
    rec = ActivityRecord(key="k", kind="llm", request={}, result=1, fingerprint=None, cost=0.0, origin="recorded")
    assert (rec.effect, rec.numerics, rec.source_cost) == (None, None, None)
    assert set(rec.recorded_payload()) == HEAD_ACTIVITY_KEYS


def test_runs_that_declare_nothing_have_the_same_digest_with_and_without_the_new_arguments():
    def plain(ctx):
        return {"v": ctx.record("llm", {"q": ctx.key}, lambda: 4, cost=0.5)}

    def explicit(ctx):
        return {"v": ctx.record("llm", {"q": ctx.key}, lambda: 4, cost=0.5, effect=None, numerics=None)}

    specs = [NodeSpec("a", "k"), NodeSpec("b", "k", inputs=("a",))]
    r1 = Runner(MemoryLog(), {"k": plain}).run(specs, run_id="same")
    r2 = Runner(MemoryLog(), {"k": explicit}).run(specs, run_id="same")
    assert r1.digest == r2.digest and r1.graph.hashes() == r2.graph.hashes()


def test_effect_and_numerics_are_outside_the_content_address_and_recorded():
    numerics = {"threads": 4, "device": "cpu", "kernel": "math"}
    bare, declared = make_ctx(), make_ctx()
    assert bare.record("env", {"a": 1}, lambda: 7, cost=1.0) == 7
    assert declared.record("env", {"a": 1}, lambda: 7, cost=1.0, effect="actuating", numerics=numerics) == 7
    (_, p0), (_, p1) = bare.events[0], declared.events[0]
    assert p0["key"] == p1["key"] == activity_key("env", {"a": 1})  # J4: key formula unchanged
    assert p1["effect"] == "actuating" and p1["numerics"] == numerics
    assert {k: v for k, v in p1.items() if k not in ("effect", "numerics")} == p0
    stored = declared.store.get(p1["key"])
    assert stored.effect == "actuating" and stored.numerics == numerics
    # a replay finds the record whatever the replaying call declares, and logs the old shape
    calls = []
    assert declared.record("env", {"a": 1}, lambda: calls.append(1), effect="pure", numerics={"threads": 1}) == 7
    assert calls == [] and set(declared.events[1][1]) == {"key", "kind", "origin", "cost", "attempt"}
    with pytest.raises(ValueError, match="effect"):
        bare.record("env", {"a": 2}, lambda: 1, effect="side-effecting")
    with pytest.raises(ValueError):
        bare.record("env", {"a": 2}, lambda: 1, effect=3)
    with pytest.raises(SerializationError):
        bare.record("env", {"a": 2}, lambda: 1, numerics=object())
    assert len(bare.events) == 1


def test_default_effects_apply_per_activity_kind_and_explicit_effect_wins():
    ctx = make_ctx(default_effects={"env_step": "actuating", "llm": "stochastic"})
    ctx.record("env_step", {"a": 1}, lambda: 1)
    ctx.record("env_step", {"a": 2}, lambda: 1, effect="stateful")
    ctx.record("other", {"a": 3}, lambda: 1)
    effects = [p.get("effect") for _, p in ctx.events]
    assert effects == ["actuating", "stateful", None] and "effect" not in ctx.events[2][1]
    with pytest.raises(ValueError):
        make_ctx(default_effects={"env_step": "explosive"})
    with pytest.raises(ValueError):
        make_ctx(default_effects={"env_step": None})
    with pytest.raises(ValueError):
        make_ctx(default_effects={"": "pure"})


def test_fold_keeps_effect_and_numerics_and_the_activity_hash_covers_them():
    base = [START, created("a", 0), started("a.g0")]
    plain = fold(*base, (EventType.ACTIVITY_RECORDED, "a.g0", activity()))
    declared = fold(*base, (EventType.ACTIVITY_RECORDED, "a.g0",
                            activity(effect="actuating", numerics={"threads": 4})))
    act = next(iter(declared.activities["a.g0"].values()))
    assert act.effect == "actuating" and act.numerics == {"threads": 4} and act.source_cost is None
    assert act.key == next(iter(plain.activities["a.g0"])) and declared.billed_cost() == 0.5
    other_effect = fold(*base, (EventType.ACTIVITY_RECORDED, "a.g0",
                                activity(effect="stateful", numerics={"threads": 4})))
    other_numerics = fold(*base, (EventType.ACTIVITY_RECORDED, "a.g0",
                                  activity(effect="actuating", numerics={"threads": 8})))
    assert len({g.activity_hash() for g in (plain, declared, other_effect, other_numerics)}) == 4
    assert plain.structural_hash() == declared.structural_hash()
    with pytest.raises(GraphError, match="effect"):
        fold(*base, (EventType.ACTIVITY_RECORDED, "a.g0", activity(effect="explosive")))
    with pytest.raises(GraphError, match="effect"):
        fold(*base, (EventType.ACTIVITY_RECORDED, "a.g0", activity(effect=1)))


def test_declared_effect_survives_a_run_and_replay_and_tampering_with_it_breaks_verification():
    attempts = []

    def flaky(ctx):
        value = ctx.record("env_step", {"cmd": "go"}, lambda: 11, cost=2.0, effect="actuating",
                           numerics={"threads": 2})
        attempts.append(ctx.attempt)
        if ctx.attempt == 1:
            raise RuntimeError("after the side effect")
        return {"v": value}

    log = MemoryLog()
    res = Runner(log, {"k": flaky}, max_retries=1).run([NodeSpec("a", "k")])
    assert attempts == [1, 2] and res.replay.ok and res.status == "completed"
    (act,) = res.graph.activities["a.g0"].values()
    assert act.effect == "actuating" and act.numerics == {"threads": 2}
    assert res.graph.nodes["a.g0"].fresh_calls == 1 and res.graph.nodes["a.g0"].replayed_calls == 1
    assert res.graph.billed_cost() == res.graph.world_cost() == 2.0
    recorded = [e for e in log.read(res.run_id) if e.type == EventType.ACTIVITY_RECORDED]
    assert recorded[0].payload["effect"] == "actuating"
    # re-evaluation from the fold replays the declared activity
    ctx = Context.from_graph(res.graph, "a.g0")
    assert ctx.store.get(act.key).effect == "actuating"
    assert ctx.record("env_step", {"cmd": "go"}, lambda: 1 / 0) == 11

    for field, value in (("effect", "pure"), ("numerics", {"threads": 64})):
        forged = MemoryLog()  # a consistent re-chaining with one declaration changed
        for e in log.read(res.run_id):
            payload = e.payload
            if e.type == EventType.ACTIVITY_RECORDED:
                payload = dict(payload, **{field: value})
            forged.append(e.run_id, e.type, e.node_id, payload)
        report = verify_run(forged, res.run_id)
        assert report.chain_ok and not report.ok and not report.activity_ok
        assert report.structural_ok and report.output_ok


# ----------------------------------------------------------------------------- guard
def test_guard_runs_on_a_miss_before_fn_and_never_on_a_replay():
    seen, calls = [], []
    ctx = make_ctx(guard=lambda kind, effect, node_id: seen.append((kind, effect, node_id, len(calls))),
                   default_effects={"env": "stateful"})
    ctx.record("env", {"a": 1}, lambda: calls.append("fn") or 1)
    ctx.record("env", {"a": 1}, lambda: calls.append("fn") or 1)  # replay: no guard, no fn
    ctx.record("llm", {"a": 1}, lambda: calls.append("fn") or 2, effect="stochastic")
    assert seen == [("env", "stateful", "a.g0", 0), ("llm", "stochastic", "a.g0", 1)]
    assert calls == ["fn", "fn"] and ctx.refused is None and ctx.replayed_calls == 1


def test_guard_refusal_prevents_fn_and_is_visible_even_if_the_executor_swallows_it():
    calls = []

    def guard(kind, effect, node_id):
        if effect in NON_REEXECUTABLE_EFFECTS:
            raise EffectRefused(node_id, kind, effect)

    ctx = make_ctx(guard=guard)

    def executor(c):
        try:
            c.record("env_step", {"cmd": "go"}, lambda: calls.append(1), effect="actuating")
        except Exception:  # an executor that swallows everything
            return {"v": "fallback"}
        return {"v": "acted"}

    assert executor(ctx) == {"v": "fallback"}
    assert calls == [] and ctx.fresh_calls == 0 and ctx.events == [] and len(ctx.store) == 0
    assert isinstance(ctx.refused, EffectRefused)
    assert (ctx.refused.node_id, ctx.refused.kind, ctx.refused.effect) == ("a.g0", "env_step", "actuating")
    with pytest.raises(EffectRefused):
        ctx.record("env_step", {"cmd": "go"}, lambda: calls.append(1), effect="irreproducible")
    assert ctx.record("llm", {"p": 1}, lambda: 3, effect="stochastic") == 3  # allowed effects still run
    assert calls == []


def test_other_guard_exceptions_propagate_without_marking_a_refusal():
    def guard(kind, effect, node_id):
        raise RuntimeError("guard bug")

    ctx = make_ctx(guard=guard)
    with pytest.raises(RuntimeError, match="guard bug"):
        ctx.record("env", {"a": 1}, lambda: 1)
    assert ctx.refused is None and ctx.events == []
    with pytest.raises(TypeError):
        make_ctx(guard="not callable")


def test_sealed_store_order_is_unchanged_by_a_guard():
    guard_calls = []
    pinned = ActivityRecord(key=activity_key("env", {"a": 1}), kind="env", request={"a": 1}, result=9,
                            fingerprint=None, cost=0.0, origin="pinned", source_run_id="src",
                            effect="actuating", source_cost=2.0)
    ctx = make_ctx(store=ActivityStore([pinned], sealed=True),
                   guard=lambda *a: guard_calls.append(a))
    assert ctx.record("env", {"a": 1}, lambda: 1 / 0, effect="actuating") == 9  # pinned: replayed
    with pytest.raises(UnpinnedActivityError):
        ctx.record("env", {"a": 2}, lambda: 1 / 0, effect="actuating")
    assert guard_calls == [] and ctx.refused is None


# ----------------------------------------------------------------------------- write-through
def script(ctx, seen=None):
    out = []
    for kind, request in (("llm", {"p": 1}), ("llm", {"p": 2}), ("llm", {"p": 1}), ("wm", {"plan": 5})):
        out.append(ctx.record(kind, request, lambda r=request: sorted(r.items()), cost=0.5, effect="stochastic"))
        if seen is not None:
            seen.append(len(out))
    return out


def test_sink_receives_each_event_before_record_returns_in_the_buffered_order():
    buffered = make_ctx()
    expected_results = script(buffered)
    delivered, progress = [], []
    through = make_ctx(sink=lambda typ, payload: delivered.append((typ, payload)))

    def checking_script():
        out = []
        for kind, request in (("llm", {"p": 1}), ("llm", {"p": 2}), ("llm", {"p": 1}), ("wm", {"plan": 5})):
            out.append(through.record(kind, request, lambda r=request: sorted(r.items()), cost=0.5,
                                      effect="stochastic"))
            progress.append(len(delivered))  # observed by the executor right after record() returned
        return out

    assert checking_script() == expected_results
    assert progress == [1, 2, 3, 4]
    assert delivered == buffered.events and through.events == []
    assert [t for t, _ in delivered] == [EventType.ACTIVITY_RECORDED, EventType.ACTIVITY_RECORDED,
                                         EventType.ACTIVITY_REPLAYED, EventType.ACTIVITY_RECORDED]
    assert (through.fresh_calls, through.replayed_calls) == (buffered.fresh_calls, buffered.replayed_calls) == (3, 1)
    assert through.sink_error is None


def test_sink_delivery_happens_after_fn_and_before_the_result_is_handed_back():
    order = []
    ctx = make_ctx(sink=lambda typ, payload: order.append("sink"))
    ctx.record("llm", {"p": 1}, lambda: order.append("fn") or 1)
    order.append("returned")
    assert order == ["fn", "sink", "returned"]


def test_interrupt_inside_the_executor_leaves_the_delivered_activities():
    delivered = []
    ctx = make_ctx(sink=lambda typ, payload: delivered.append((typ, payload)))

    def executor(c):
        c.record("llm", {"step": 1}, lambda: 1, cost=1.0)
        c.record("llm", {"step": 2}, lambda: 2, cost=1.0)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        executor(ctx)
    assert [p["request"] for _, p in delivered] == [{"step": 1}, {"step": 2}]
    assert all(t == EventType.ACTIVITY_RECORDED for t, _ in delivered)
    # the buffered path holds the same events, but only inside the context object
    buffered = make_ctx()
    with pytest.raises(KeyboardInterrupt):
        executor(buffered)
    assert buffered.events == delivered
    # folded as written through, a node interrupted mid-execution keeps its paid activities
    g = fold(START, created("a", 0), started("a.g0"),
             *[(t, "a.g0", p) for t, p in delivered], aborted("interrupted"))
    assert g.nodes["a.g0"].state == NodeState.RUNNING and g.billed_cost() == 2.0
    assert len(g.activities["a.g0"]) == 2


def test_sink_failure_is_stored_and_reraised():
    class Disk(Exception):
        pass

    def sink(typ, payload):
        raise Disk("full")

    ctx = make_ctx(sink=sink)
    with pytest.raises(Disk):
        ctx.record("llm", {"p": 1}, lambda: 1)
    assert isinstance(ctx.sink_error, Disk) and ctx.events == []
    with pytest.raises(TypeError):
        make_ctx(sink=3)


# ----------------------------------------------------------------------------- world cost
def pin(kind, request, *, source_cost=None, **extra):
    payload = {"key": activity_key(kind, request), "kind": kind, "request": request, "result": 1,
               "fingerprint": None, "source_run_id": "src", "origin_run_id": "src", "cost": 0.0}
    if source_cost is not None:
        payload["source_cost"] = source_cost
    payload.update(extra)
    return payload


def counterfactual_events(fmt=None):
    head = start(format=fmt) if fmt is not None else START
    return [
        head, created("a", 0), created("b", 0), created("c", 0),
        (EventType.ACTIVITY_PINNED, "a.g0", pin("llm", {"p": 1}, source_cost=0.25, effect="stochastic",
                                                numerics={"threads": 2})),
        (EventType.ACTIVITY_PINNED, "a.g0", pin("llm", {"p": 2}, source_cost=0.5)),
        (EventType.ACTIVITY_PINNED, "c.g0", pin("llm", {"p": 9})),  # a pin that declares no source cost
        (EventType.NODE_COMPLETED, "a.g0", {"output": {"v": 1}, "added": [], "origin": "pinned_copy"}),
        started("b.g0"),
        (EventType.ACTIVITY_RECORDED, "b.g0", activity("llm", {"p": 3}, cost=2.0)),
        (EventType.ACTIVITY_REPLAYED, "b.g0", {"key": activity_key("llm", {"p": 3}), "kind": "llm",
                                               "origin": "recorded", "cost": 0.0, "attempt": 1}),
        completed("b.g0"),
    ]


def test_world_cost_equals_billed_cost_on_runs_without_pins():
    def prop(ctx):
        return {"v": ctx.record("llm", {"q": ctx.key}, lambda: 1, cost=0.25)}

    res = Runner(MemoryLog(), {"k": prop, "phi": lambda ctx: {"n": len(ctx.inputs)}}).run(
        [NodeSpec("a", "k"), NodeSpec("b", "k"), NodeSpec("phi", "phi", inputs=("a", "b"))])
    g = res.graph
    assert g.world_cost() == g.billed_cost() == 0.5
    assert all(g.world_cost(n) == g.billed_cost(n) for n in g.nodes)
    with pytest.raises(GraphError):
        g.world_cost("nope.g0")


def test_world_cost_is_fresh_cost_plus_pinned_source_cost_on_a_hand_folded_counterfactual():
    g = fold(*counterfactual_events())
    assert g.billed_cost() == 2.0 and g.world_cost() == 2.75
    assert (g.world_cost("a.g0"), g.world_cost("b.g0"), g.world_cost("c.g0")) == (0.75, 2.0, 0.0)
    assert g.nodes["a.g0"].pinned_source_cost == 0.75 and g.nodes["a.g0"].cost == 0.0
    acts = g.activities["a.g0"]
    first = acts[activity_key("llm", {"p": 1})]
    assert first.cost == 0.0 and first.source_cost == 0.25  # the pin itself is never billed
    assert first.effect == "stochastic" and first.numerics == {"threads": 2} and first.origin == "pinned"
    assert g.activities["c.g0"][activity_key("llm", {"p": 9})].source_cost is None
    for bad in (-1.0, "0.5", True, float("nan")):
        events = counterfactual_events()
        events[4] = (EventType.ACTIVITY_PINNED, "a.g0", pin("llm", {"p": 1}, source_cost=bad))
        with pytest.raises((GraphError, SerializationError)):
            fold(*events)


def test_runner_counterfactual_world_cost_counts_the_pinned_work():
    def prop(ctx):
        return {"v": ctx.record("llm", {"q": ctx.key}, lambda: ctx.params["v"], cost=0.25)}

    log = MemoryLog()
    runner = Runner(log, {"k": prop, "phi": lambda ctx: {"s": sum(v["v"] for v in ctx.inputs.values())}})
    src = runner.run([NodeSpec("a", "k", params={"v": 1}), NodeSpec("b", "k", params={"v": 2}),
                      NodeSpec("c", "k", params={"v": 3}), NodeSpec("phi", "phi", inputs=("a", "b", "c"))])
    assert src.graph.world_cost() == 0.75
    cf = runner.counterfactual(src.run_id, resample=["c.g0"], pinned_mode="copy")
    assert cf.replay.ok and cf.graph.billed_cost() == 0.25  # only the resampled node is billed
    assert cf.graph.world_cost() == 0.75 and cf.graph.world_cost("a.g0") == 0.25


def test_pin_source_cost_enters_the_activity_hash_except_in_format_1_runs():
    def with_cost(fmt, value):
        events = counterfactual_events(fmt)
        events[5] = (EventType.ACTIVITY_PINNED, "a.g0", pin("llm", {"p": 2}, source_cost=value))
        return fold(*events).activity_hash()

    assert with_cost("jepadag.log/2", 0.5) != with_cost("jepadag.log/2", 0.75)
    assert with_cost(None, 0.5) != with_cost(None, 0.75)
    # format-1 runs declared their activity hash without the field (golden logs keep verifying)
    assert with_cost("jepadag.log/1", 0.5) == with_cost("jepadag.log/1", 0.75)
    # effect and numerics of a pin are covered in every format
    for fmt in ("jepadag.log/1", "jepadag.log/2"):
        events = counterfactual_events(fmt)
        base = fold(*events).activity_hash()
        events[4] = (EventType.ACTIVITY_PINNED, "a.g0", pin("llm", {"p": 1}, source_cost=0.25, effect="pure",
                                                            numerics={"threads": 2}))
        assert fold(*events).activity_hash() != base


# ----------------------------------------------------------------------------- randomness
def test_address_keyed_streams_are_independent_of_the_node_id():
    a, b = make_ctx(node_id="x.g0", key="x"), make_ctx(node_id="y.g7", key="y", generation=7)
    address = ["token", 37]

    def draws(rng):
        return [rng.random() for _ in range(4)]

    assert draws(a.rng("noise", address=address)) == draws(b.rng("noise", address=address))
    assert draws(a.rng("noise", address=address)) == draws(rng_for_address(3, ("token", 37), "noise"))
    assert draws(a.rng("noise", address=address)) != draws(a.rng("noise"))
    assert draws(a.rng("noise")) != draws(b.rng("noise"))  # default: keyed by node id, as before
    assert draws(a.rng("noise")) == draws(rng_for(3, "x.g0", "noise"))
    assert draws(a.rng("noise", address=address)) != draws(a.rng("other", address=address))
    assert draws(a.rng("noise", address=address)) != draws(a.rng("noise", address=["token", 38]))
    other_seed = make_ctx(node_id="x.g0", run_seed=4)
    assert draws(a.rng("noise", address=address)) != draws(other_seed.rng("noise", address=address))


def test_rng_address_true_uses_the_declared_node_address():
    declared = make_ctx(node_id="x.g0", address=("refine", 2))
    moved = make_ctx(node_id="x.g5", generation=5, address=["refine", 2])
    assert declared.address == ["refine", 2]
    assert declared.rng("m", address=True).random() == moved.rng("m", address=True).random()
    assert declared.rng("m", address=True).random() == rng_for_address(3, ["refine", 2], "m").random()
    assert declared.rng("m", address=True).random() != declared.rng("m").random()
    with pytest.raises(ValueError, match="no declared address"):
        make_ctx().rng("m", address=True)
    with pytest.raises(SerializationError):
        make_ctx(address=object())


def test_seed_for_address_is_a_separate_namespace_from_seed_for():
    assert seed_for_address(0, "a.g0", None) != seed_for(0, "a.g0", None)
    assert seed_for_address(0, ["t", 1], "m") == seed_for_address(0, ("t", 1), "m")
    assert seed_for_address(0, ["t", 1], "m") != seed_for_address(0, ["t", 1.0], "m")
    assert 0 <= seed_for_address(0, 1) < 2 ** 256
    with pytest.raises(ValueError):
        seed_for_address(0, None)
    with pytest.raises(SerializationError):
        rng_for_address(0, object())


# ----------------------------------------------------------------------------- invariance probe
def test_invariance_probe_reports_identical_variants_as_invariant():
    cert = invariance_probe({"batch_1": lambda: [0.1, 0.2], "batch_8": lambda: [0.1, 0.2],
                             "threads_4": lambda: (0.1, 0.2)})
    assert cert["reference"] == "batch_1" and cert["invariant"] is True
    assert all(row["identical"] for row in cert["variants"].values())
    assert len({row["sha256"] for row in cert["variants"].values()}) == 1
    assert list(cert["variants"]) == ["batch_1", "batch_8", "threads_4"]
    jepadag.canonical_dumps(cert)  # a canonical value: can be logged


def test_invariance_probe_names_the_differing_variant_and_runs_each_thunk_once():
    calls = []

    def variant(name, value):
        def thunk():
            calls.append(name)
            return {"energy": value}
        return thunk

    cert = invariance_probe(
        {"ref": variant("ref", 0.25), "threads_1": variant("threads_1", 0.25),
         "sdpa_flash": variant("sdpa_flash", 0.2500000000000001)},
        reference="threads_1")
    assert calls == ["ref", "threads_1", "sdpa_flash"]
    assert cert["reference"] == "threads_1" and cert["invariant"] is False
    assert [n for n, row in cert["variants"].items() if not row["identical"]] == ["sdpa_flash"]
    assert cert["variants"]["ref"]["sha256"] != cert["variants"]["sdpa_flash"]["sha256"]


def test_invariance_probe_rejects_bad_arguments():
    with pytest.raises(ValueError):
        invariance_probe({})
    with pytest.raises(ValueError):
        invariance_probe({"a": lambda: 1}, reference="b")
    with pytest.raises(ValueError):
        invariance_probe({"": lambda: 1})
    with pytest.raises(TypeError):
        invariance_probe({"a": 1})
    with pytest.raises(SerializationError):
        invariance_probe({"a": lambda: object()})
    assert invariance_probe({"only": lambda: 1})["invariant"] is True

"""Versioned state stores (backlog P-04 / CR-04): hash-chained versions, recorded reads,
snapshot binding, counterfactuals that read the source's version, do(state), verification.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from jepadag.activities import Context, StateUnavailable
from jepadag.canonical import tree_sha256
from jepadag.graph import NodeSpec
from jepadag.lifecycle import resume_run
from jepadag.log import EventType, MemoryLog, SQLiteLog
from jepadag.runner import ConfigurationError, CounterfactualViolation, Runner, verify_run
from jepadag.state import (
    STATE_READ,
    STATE_WRITE,
    MemoryStateStore,
    SQLiteStateStore,
    StateConflict,
    StateRef,
    StateRegistry,
    UnknownStore,
    UnknownVersion,
    state_accesses,
    state_counterfactual,
    verify_state,
)

from ._core_fixtures import events_of


def _stores(tmp_path):
    return [
        lambda: MemoryStateStore("mem"),
        lambda: SQLiteStateStore(str(tmp_path / "state.sqlite"), "mem"),
    ]


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    if request.param == "memory":
        return MemoryStateStore("mem")
    return SQLiteStateStore(str(tmp_path / "state.sqlite"), "mem")


# ============================================================ the store itself


def test_every_write_is_a_new_immutable_version_with_a_parent_digest(store):
    genesis = store.head
    assert genesis == store.genesis and store.record().parent is None and store.entries() == {}
    v1 = store.put("a", {"text": "alpha"})
    v2 = store.put("b", [1, 2.5, None])
    assert isinstance(v1, StateRef) and v1.store_id == "mem"
    assert len({genesis, v1.version, v2.version}) == 3
    assert store.record(v1.version).parent == genesis
    assert store.record(v2.version).parent == v1.version
    assert store.head == v2.version
    assert store.history() == [genesis, v1.version, v2.version]
    # Old versions are still readable and unchanged.
    assert store.entries(v1.version) == {"a": {"text": "alpha"}}
    assert store.entries(genesis) == {}
    assert store.entries() == {"a": {"text": "alpha"}, "b": [1, 2.5, None]}
    # The digest is the sha256 of the record: store id, parent, operations, content digest.
    record = store.record(v1.version)
    assert tree_sha256(record.tree()) == v1.version
    assert record.content == tree_sha256({"a": {"text": "alpha"}})
    assert store.verify() == []


def test_genesis_depends_on_the_store_id_only():
    assert MemoryStateStore("x").genesis == MemoryStateStore("x").genesis
    assert MemoryStateStore("x").genesis != MemoryStateStore("y").genesis


def test_writes_are_idempotent_by_content(store):
    v1 = store.put("a", 1)
    count = len(store.versions())
    # The same value again changes nothing: no version, same reference.
    assert store.put("a", 1) == v1 and len(store.versions()) == count
    assert store.delete("missing") == v1 and len(store.versions()) == count
    # The same operations on the same parent give the same digest and store nothing new.
    b1 = store.commit([{"op": "put", "key": "b", "value": 2}], parent=v1, advance=False)
    b2 = store.commit([{"op": "put", "key": "b", "value": 2}], parent=v1, advance=False)
    assert b1 == b2 and len(store.versions()) == count + 1
    assert store.head == v1.version  # advance=False never moves the head


def test_head_moves_only_by_fast_forward(store):
    v1 = store.put("a", 1)
    v2 = store.put("a", 2)
    # A commit on an old parent is a branch: stored, readable, head untouched.
    branch = store.commit([{"op": "put", "key": "a", "value": 99}], parent=v1)
    assert store.head == v2.version and store.entries(branch.version) == {"a": 99}
    assert store.record(branch.version).parent == v1.version
    store.set_head(branch)
    assert store.head == branch.version
    with pytest.raises(UnknownVersion):
        store.set_head("0" * 64)


def test_derive_builds_a_branch_and_never_moves_the_head(store):
    store.put("a", 1)
    v2 = store.put("b", 2)
    without = store.derive(remove=["a"])
    assert store.entries(without.version) == {"b": 2} and store.head == v2.version
    assert store.derive() == v2
    changed = store.derive(v2, put={"a": 5})
    assert store.entries(changed.version) == {"a": 5, "b": 2}
    with pytest.raises(TypeError):
        store.derive(remove="a")


def test_read_at_a_pinned_version_ignores_the_head(store):
    v1 = store.put("a", 1)
    store.put("a", 2)
    store.put("b", 3)
    assert store.read(v1.version, "a") == {"found": True, "value": 1}
    assert store.read(v1, {"op": "get", "key": "b"}) == {"found": False, "value": None}
    assert store.read(store.head, {"op": "keys"}) == ["a", "b"]
    assert store.read(store.head, {"op": "keys", "prefix": "b"}) == ["b"]
    assert store.read(store.head, {"op": "items", "prefix": "a"}) == {"a": 2}
    assert store.read(store.head, {"op": "all"}) == {"a": 2, "b": 3}
    assert store.read(store.head, {"op": "has", "key": "zz"}) is False
    with pytest.raises(UnknownVersion) as err:
        store.read("f" * 64, "a")
    assert err.value.store_id == "mem" and err.value.version == "f" * 64
    for bad in ({"op": "nope"}, {"op": "get"}, {"op": "all", "extra": 1}, 7, {"op": "call", "name": "x"}):
        with pytest.raises(ValueError):
            store.read(store.head, bad)
    with pytest.raises(ValueError):  # a reference to another store
        store.read(StateRef("other", store.head), "a")


def test_custom_queries_are_named_functions_of_the_entries():
    def top(entries, args):
        hits = sorted((k for k, v in entries.items() if args["word"] in v), key=lambda k: (len(entries[k]), k))
        return hits[: args["k"]]

    store = MemoryStateStore("docs", queries={"top": top})
    store.put("d1", "the cat sat")
    v = store.put("d2", "cat")
    store.put("d3", "dog")
    query = {"op": "call", "name": "top", "args": {"word": "cat", "k": 2}}
    assert store.read(store.head, query) == ["d2", "d1"]
    assert store.read(v, query) == ["d2", "d1"]
    assert store.read(store.genesis, query) == []


def test_malformed_operations_are_refused(store):
    for bad in ([{"op": "append", "key": "a"}], [{"op": "put", "key": "a"}], [{"op": "put", "key": "", "value": 1}],
                [{"op": "delete", "key": "a", "value": 1}], "put", [7]):
        with pytest.raises(ValueError):
            store.commit(bad)
    with pytest.raises((TypeError, ValueError)):
        store.put("a", object())
    assert store.versions() == [store.genesis]


def test_sqlite_store_survives_reopening_and_shares_a_file(tmp_path):
    path = str(tmp_path / "s.sqlite")
    first = SQLiteStateStore(path, "mem")
    other = SQLiteStateStore(path, "other")
    v1 = first.put("a", {"n": 1})
    v2 = first.put("b", 2)
    other.put("x", 1)
    first.close()
    again = SQLiteStateStore(path, "mem")
    assert again.head == v2.version and again.history() == [again.genesis, v1.version, v2.version]
    assert again.entries(v1.version) == {"a": {"n": 1}} and again.verify() == []
    assert other.entries() == {"x": 1} and len(again.versions()) == 3
    # The same writes in a memory store give the same digests (the backend is not hashed).
    mem = MemoryStateStore("mem")
    assert mem.put("a", {"n": 1}) == v1 and mem.put("b", 2) == v2


def test_store_verify_detects_a_tampered_chain(tmp_path):
    path = str(tmp_path / "s.sqlite")
    store = SQLiteStateStore(path, "mem")
    v1 = store.put("a", 1)
    store.put("b", 2)
    assert store.verify() == []
    store._conn.execute(
        "UPDATE state_versions SET ops = ? WHERE version = ?",
        ('[{"key":"a","op":"put","value":2}]', v1.version),
    )
    problems = store.verify()
    assert problems and any(v1.version in p for p in problems)
    # A read of the tampered version refuses instead of answering from changed content.
    with pytest.raises(StateConflict):
        SQLiteStateStore(path, "mem").read(v1.version, "a")


def test_state_ref_forms():
    ref = StateRef("mem", "a" * 64)
    assert ref.to_dict() == {"store": "mem", "version": "a" * 64}
    assert StateRef.coerce(ref.to_dict()) == ref and StateRef.coerce(ref) is ref
    for bad in ({"store": "mem"}, {"store": "mem", "version": "a" * 64, "x": 1}, "mem", None):
        with pytest.raises(ValueError):
            StateRef.coerce(bad)
    with pytest.raises(ValueError):
        StateRef("mem", "short")
    with pytest.raises(ValueError):
        StateRef("", "a" * 64)


def test_registry_contract():
    a, b = MemoryStateStore("a"), MemoryStateStore("b")
    registry = StateRegistry([b, a])
    assert list(registry) == ["a", "b"] and len(registry) == 2 and "a" in registry
    assert registry.heads() == {"a": a.head, "b": b.head}
    assert registry.add(a) is a
    with pytest.raises(ValueError):
        registry.add(MemoryStateStore("a"))
    with pytest.raises(TypeError):
        registry.add(object())
    with pytest.raises(UnknownStore) as err:
        registry.store("zz")
    assert err.value.store_id == "zz" and isinstance(err.value, StateUnavailable)
    with pytest.raises(UnknownVersion):
        registry.version_of("a", "0" * 64)
    assert registry.version_of("a", a.ref()) == a.head
    with pytest.raises(TypeError):
        Runner(MemoryLog(), {}, state=object())


# ============================================================ runs


class World:
    """retrieve (reads memory) -> answer -> report, plus an unrelated side node."""

    def __init__(self, store=None, *, log=None, registry=None):
        self.store = store if store is not None else MemoryStateStore("mem")
        self.calls = {"retrieve": 0, "answer": 0, "side": 0}
        self.state = registry if registry is not None else StateRegistry([self.store])
        self.log = log if log is not None else MemoryLog()
        self.runner = Runner(
            self.log,
            {"retrieve": self.retrieve, "answer": self.answer, "report": self.report, "side": self.side},
            state=self.state,
        )
        self.specs = [
            NodeSpec("retrieve", "retrieve", params={"key": "fact"}),
            NodeSpec("answer", "answer", inputs=("retrieve",)),
            NodeSpec("report", "report", inputs=("answer",)),
            NodeSpec("side", "side"),
        ]

    def retrieve(self, ctx):
        self.calls["retrieve"] += 1
        hit = ctx.read_state("mem", ctx.params["key"])
        return {"fact": hit["value"], "found": hit["found"], "keys": ctx.read_state("mem", {"op": "keys"})}

    def answer(self, ctx):
        self.calls["answer"] += 1
        (inp,) = ctx.inputs.values()
        text = ctx.record("llm", {"fact": inp["fact"]}, lambda: f"answer from {inp['fact']}", cost=1.0)
        return {"answer": text}

    def report(self, ctx):
        (inp,) = ctx.inputs.values()
        return {"final": inp["answer"]}

    def side(self, ctx):
        self.calls["side"] += 1
        return {"side": ctx.record("note", {"n": 1}, lambda: 7)}


def _reads(log, run_id):
    return [e for e in events_of(log, run_id, EventType.ACTIVITY_RECORDED) if e.payload["kind"] == STATE_READ]


def test_a_read_is_recorded_as_an_activity_naming_store_version_and_query():
    world = World()
    world.store.put("fact", "paris")
    bound = world.store.head
    result = world.runner.run(world.specs)
    assert result.status == "completed" and result.replay.ok
    assert result.output("report.g2") == {"final": "answer from paris"}
    start = events_of(world.log, result.run_id, EventType.RUN_STARTED)[0].payload
    assert start["state"] == {"mem": bound}
    reads = _reads(world.log, result.run_id)
    assert [e.payload["request"] for e in reads] == [
        {"store": "mem", "version": bound, "query": {"op": "get", "key": "fact"}, "at": "run"},
        {"store": "mem", "version": bound, "query": {"op": "keys"}, "at": "run"},
    ]
    assert reads[0].payload["result"] == {"value": {"found": True, "value": "paris"}}
    assert reads[0].payload["effect"] == "deterministic" and reads[0].payload["cost"] == 0.0
    report = verify_state(world.log, result.run_id, state=world.state)
    assert report.ok and report.reads == 2 and report.writes == 0 and report.stores == ("mem",)
    assert report.binding == {"mem": bound}
    assert verify_run(world.log, result.run_id, strict=True).ok


def test_a_run_reads_one_snapshot_whatever_is_written_meanwhile():
    store = MemoryStateStore("mem")
    store.put("fact", "old")
    bound = store.head
    seen = {}

    def first(ctx):
        seen["first"] = ctx.read_state("mem", "fact")["value"]
        store.put("fact", "new")  # an out-of-band write while the run is going
        return {"ok": True}

    def second(ctx):
        seen["second"] = ctx.read_state("mem", "fact")["value"]
        return {"ok": True}

    runner = Runner(MemoryLog(), {"first": first, "second": second}, state=StateRegistry([store]))
    result = runner.run([NodeSpec("a", "first"), NodeSpec("b", "second", inputs=("a",))])
    assert seen == {"first": "old", "second": "old"} and store.head != bound
    assert {e.payload["request"]["version"] for e in _reads(runner.log, result.run_id)} == {bound}


def test_without_a_registry_nothing_changes_and_state_reads_fail_closed():
    def plain(ctx):
        return {"v": ctx.record("note", {"n": 1}, lambda: 3)}

    with_state = Runner(MemoryLog(), {"plain": plain}, state=StateRegistry())
    without = Runner(MemoryLog(), {"plain": plain})
    a, b = with_state.run([NodeSpec("n", "plain")]), without.run([NodeSpec("n", "plain")])
    # An empty registry binds nothing: same run id, same digest, no "state" field.
    assert a.run_id == b.run_id and a.digest == b.digest
    assert "state" not in events_of(without.log, b.run_id, EventType.RUN_STARTED)[0].payload

    def reader(ctx):
        return {"v": ctx.read_state("mem", "k")}

    for runner in (Runner(MemoryLog(), {"reader": reader}),
                   Runner(MemoryLog(), {"reader": reader}, state=StateRegistry([MemoryStateStore("other")]))):
        result = runner.run([NodeSpec("n", "reader")])
        assert result.status == "partial"
        failed = events_of(runner.log, result.run_id, EventType.NODE_FAILED)[-1].payload
        assert failed["error"]["type"] in ("StateUnavailable", "UnknownStore")
        assert not _reads(runner.log, result.run_id)
    # The same on a hand-built context.
    ctx = Context(run_id="r", node_id="n.g0", key="n", kind="k", generation=1, params={}, inputs={},
                  run_seed=0, attempt=1)
    with pytest.raises(StateUnavailable):
        ctx.read_state("mem", "k")
    with pytest.raises(StateUnavailable):
        ctx.write_state("mem", [{"op": "put", "key": "a", "value": 1}])


def test_unversioned_stateful_reads_are_still_refused_by_counterfactuals():
    memory = {"fact": "paris"}

    def reader(ctx):
        return {"v": ctx.record("kv.get", {"key": "fact"}, lambda: memory["fact"], effect="stateful")}

    def up(ctx):
        return {"u": ctx.rng().random()}

    runner = Runner(MemoryLog(), {"reader": reader, "up": up}, state=StateRegistry([MemoryStateStore("mem")]))
    result = runner.run([NodeSpec("up", "up"), NodeSpec("r", "reader", inputs=("up",))])
    with pytest.raises(CounterfactualViolation):
        runner.counterfactual(result.run_id, resample=["up.g0"])


def test_the_binding_is_part_of_the_default_run_id():
    world = World()
    world.store.put("fact", "paris")
    first = world.runner.run(world.specs)
    world.store.put("fact", "rome")
    second = world.runner.run(world.specs)
    assert first.run_id.split("-")[1] != second.run_id.split("-")[1]
    assert second.output("report.g2") == {"final": "answer from rome"}
    # The first run still verifies against the store: its version is immutable.
    assert verify_state(world.log, first.run_id, state=world.state).ok


# ============================================================ counterfactual and replay


def test_counterfactual_reads_the_source_version_not_the_live_head():
    world = World()
    world.store.put("fact", "paris")
    bound = world.store.head
    source = world.runner.run(world.specs)
    world.store.put("fact", "rome")  # the memory moves on after the run
    assert world.store.head != bound

    # Replay of a node outside the cone: recorded read, executor re-run under its pins, no store access.
    world.calls = dict.fromkeys(world.calls, 0)
    cf = world.runner.counterfactual(source.run_id, resample=["side.g0"])
    assert cf.output("retrieve.g0")["fact"] == "paris" and cf.output("report.g2") == source.output("report.g2")
    start = events_of(world.log, cf.run_id, EventType.RUN_STARTED)[0].payload
    assert start["state"] == {"mem": bound}
    assert not _reads(world.log, cf.run_id)  # replayed from pins
    assert verify_state(world.log, cf.run_id, state=world.state).ok

    # Re-execution of the reader itself: it reads the version the source read.
    cf2 = world.runner.counterfactual(source.run_id, resample=["retrieve.g0"])
    assert cf2.output("retrieve.g0")["fact"] == "paris"
    assert {e.payload["request"]["version"] for e in _reads(world.log, cf2.run_id)} == {bound}
    assert cf2.output("report.g2") == source.output("report.g2")
    # A chained counterfactual keeps the binding of its source.
    cf3 = world.runner.counterfactual(cf2.run_id, resample=["retrieve.g0"])
    assert cf3.output("retrieve.g0")["fact"] == "paris"
    assert verify_run(world.log, cf3.run_id, strict=True, sources=True).ok


def test_sealed_replay_never_touches_the_store():
    world = World()
    world.store.put("fact", "paris")
    source = world.runner.run(world.specs)
    # A runner whose registry holds an *empty* store of the same id: replay must not need it.
    blank = World(MemoryStateStore("mem"), log=world.log)
    cf = blank.runner.counterfactual(source.run_id, resample=["side.g0"])
    assert cf.output("retrieve.g0")["fact"] == "paris"
    assert blank.store.versions() == [blank.store.genesis]
    # Re-executing the reader against a store that lost the version fails by name, up front.
    with pytest.raises(ConfigurationError, match="UnknownVersion"):
        blank.runner.counterfactual(source.run_id, resample=["retrieve.g0"])
    # ... and without any registry too.
    bare = Runner(world.log, dict(world.runner.registry))
    with pytest.raises(ConfigurationError, match="no state registry"):
        bare.counterfactual(source.run_id, resample=["retrieve.g0"])
    assert bare.counterfactual(source.run_id, resample=["side.g0"]).output("retrieve.g0")["fact"] == "paris"


def test_a_lost_version_fails_the_node_at_run_time_under_reuse_unchanged():
    world = World()
    world.store.put("fact", "paris")
    source = world.runner.run(world.specs)
    blank = World(MemoryStateStore("mem"), log=world.log)
    cf = blank.runner.counterfactual(source.run_id, resample=["retrieve.g0"], reuse_unchanged=True)
    assert cf.status == "partial"
    failed = [e.payload for e in events_of(world.log, cf.run_id, EventType.NODE_FAILED)]
    assert failed and failed[-1]["error"]["type"] == "UnknownVersion"


def test_do_state_with_memory_at_another_version():
    world = World()
    v1 = world.store.put("fact", "paris")
    v2 = world.store.put("fact", "rome")
    source = world.runner.run(world.specs)
    assert source.output("report.g2") == {"final": "answer from rome"}
    world.calls = dict.fromkeys(world.calls, 0)
    cf = world.runner.counterfactual(source.run_id, replace_state={"mem": v1.version})
    assert cf.output("report.g2") == {"final": "answer from paris"}
    assert world.calls == {"retrieve": 1, "answer": 1, "side": 1}  # side: replayed under its pins
    assert cf.calls.fresh.get("side.g0", 0) == 0
    start = events_of(world.log, cf.run_id, EventType.RUN_STARTED)[0].payload
    assert start["state"] == {"mem": v1.version}
    spec = start["counterfactual"]
    assert spec["replace_state"] == {"mem": v1.version} and spec["state_affected"] == ["retrieve.g0"]
    assert spec["resample"] == ["retrieve.g0"] and spec["affected"] == ["retrieve.g0"]
    assert {e.payload["request"]["version"] for e in _reads(world.log, cf.run_id)} == {v1.version}
    assert world.store.head == v2.version  # a counterfactual never moves the head
    assert verify_run(world.log, cf.run_id, strict=True, sources=True).ok
    assert verify_state(world.log, cf.run_id, state=world.state).ok
    # A reference works as well as a digest; the source binding is a no-op.
    same = world.runner.counterfactual(source.run_id, replace_state={"mem": v2.to_dict()})
    assert same.output("report.g2") == source.output("report.g2")
    assert "replace_state" not in events_of(world.log, same.run_id, EventType.RUN_STARTED)[0].payload["counterfactual"]
    # Chained on the do(state) world: the binding is inherited.
    chained = world.runner.counterfactual(cf.run_id, resample=["answer.g1"])
    assert chained.output("report.g2") == {"final": "answer from paris"}
    assert events_of(world.log, chained.run_id, EventType.RUN_STARTED)[0].payload["state"] == {"mem": v1.version}


def test_do_state_refuses_unknown_versions_and_stores():
    world = World()
    world.store.put("fact", "paris")
    source = world.runner.run(world.specs)
    with pytest.raises(UnknownVersion):
        world.runner.counterfactual(source.run_id, replace_state={"mem": "0" * 64})
    with pytest.raises(UnknownStore):
        world.runner.counterfactual(source.run_id, replace_state={"nope": world.store.head})
    with pytest.raises(ValueError):
        world.runner.counterfactual(source.run_id, replace_state={"mem": StateRef("other", world.store.head)})
    with pytest.raises(ConfigurationError):
        Runner(world.log, dict(world.runner.registry)).counterfactual(
            source.run_id, replace_state={"mem": world.store.head})
    with pytest.raises(TypeError):
        world.runner.counterfactual(source.run_id, replace_state=["mem"])


def test_do_state_with_an_entry_removed():
    def top(entries, args):
        return sorted(k for k, v in entries.items() if args["word"] in v)

    store = MemoryStateStore("mem", queries={"top": top})
    store.put("d1", "cats purr")
    store.put("d2", "cats hunt")
    store.put("d3", "dogs bark")
    head = store.head

    def retrieve(ctx):
        hits = ctx.read_state("mem", {"op": "call", "name": "top", "args": {"word": "cats"}})
        docs = ctx.read_state("mem", {"op": "items"})
        return {"hits": hits, "context": [docs[h] for h in hits]}

    def answer(ctx):
        (inp,) = ctx.inputs.values()
        return {"answer": " / ".join(inp["context"])}

    runner = Runner(MemoryLog(), {"retrieve": retrieve, "answer": answer}, state=StateRegistry([store]))
    source = runner.run([NodeSpec("retrieve", "retrieve"), NodeSpec("answer", "answer", inputs=("retrieve",))])
    assert source.output("answer.g1") == {"answer": "cats purr / cats hunt"}
    store.put("d4", "cats sleep")  # later memory: must not leak into the counterfactual

    cf = state_counterfactual(runner, source.run_id, "mem", remove_entries=["d1"])
    assert cf.output("retrieve.g0")["hits"] == ["d2"] and cf.output("answer.g1") == {"answer": "cats hunt"}
    bound = events_of(runner.log, cf.run_id, EventType.RUN_STARTED)[0].payload["state"]["mem"]
    assert store.record(bound).parent == head and store.entries(bound) == {"d2": "cats hunt", "d3": "dogs bark"}
    assert verify_state(runner.log, cf.run_id, state=runner.state).ok

    put = state_counterfactual(runner, source.run_id, "mem", put_entries={"d3": "cats bark"})
    assert put.output("retrieve.g0")["hits"] == ["d1", "d2", "d3"]
    # "With the memory at version X", X given explicitly.
    at_genesis = state_counterfactual(runner, source.run_id, "mem", version=store.genesis)
    assert at_genesis.output("retrieve.g0")["hits"] == []
    with pytest.raises(ValueError):
        state_counterfactual(runner, source.run_id, "mem", replace_state={})
    with pytest.raises(UnknownStore):
        state_counterfactual(runner, source.run_id, "nope")
    with pytest.raises(ValueError):
        state_counterfactual(Runner(runner.log, {}), source.run_id, "mem")


def test_do_state_leaves_reads_at_an_explicit_reference_alone():
    store = MemoryStateStore("mem")
    pinned = store.put("fact", "pinned")
    store.put("fact", "head")
    calls = {"fixed": 0, "bound": 0}

    def fixed(ctx):
        calls["fixed"] += 1
        return {"v": ctx.read_state("mem", "fact", at=ctx.params["ref"])["value"]}

    def bound(ctx):
        calls["bound"] += 1
        return {"v": ctx.read_state("mem", "fact")["value"]}

    runner = Runner(MemoryLog(), {"fixed": fixed, "bound": bound}, state=StateRegistry([store]))
    source = runner.run([NodeSpec("fixed", "fixed", params={"ref": pinned.to_dict()}), NodeSpec("bound", "bound")])
    assert source.output("fixed.g0") == {"v": "pinned"} and source.output("bound.g0") == {"v": "head"}
    other = store.derive(put={"fact": "other"})
    cf = runner.counterfactual(source.run_id, replace_state={"mem": other.version}, pinned_mode="copy")
    assert cf.output("fixed.g0") == {"v": "pinned"} and cf.output("bound.g0") == {"v": "other"}
    assert calls == {"fixed": 1, "bound": 2}
    accesses = {a["node_id"]: a for a in state_accesses(runner.load(cf.run_id))}
    assert accesses["fixed.g0"]["at"] == "ref" and accesses["fixed.g0"]["origin"] == "pinned"
    assert accesses["bound.g0"]["at"] == "run" and accesses["bound.g0"]["version"] == other.version


def test_do_state_does_not_fight_another_intervention_on_the_same_node():
    world = World()
    v1 = world.store.put("fact", "paris")
    world.store.put("fact", "rome")
    source = world.runner.run(world.specs)
    cf = world.runner.counterfactual(source.run_id, remove=["retrieve.g0"], replace_state={"mem": v1.version})
    spec = events_of(world.log, cf.run_id, EventType.RUN_STARTED)[0].payload["counterfactual"]
    assert spec["remove"] == ["retrieve.g0"] and spec["resample"] == []
    assert cf.status != "completed"


# ============================================================ writes


def _writer_world(store, log=None):
    def write(ctx):
        ref = ctx.write_state("mem", [{"op": "put", "key": "note", "value": ctx.params["text"]}])
        return {"memory": ref}

    def read(ctx):
        (inp,) = ctx.inputs.values()
        return {
            "through_ref": ctx.read_state("mem", "note", at=inp["memory"])["value"],
            "at_binding": ctx.read_state("mem", "note")["found"],
        }

    registry = StateRegistry([store])
    runner = Runner(log if log is not None else MemoryLog(), {"write": write, "read": read}, state=registry)
    specs = [NodeSpec("w", "write", params={"text": "hello"}), NodeSpec("r", "read", inputs=("w",))]
    return runner, specs


def test_a_write_is_recorded_and_reaches_other_nodes_only_as_a_reference(store):
    runner, specs = _writer_world(store)
    bound = store.head
    result = runner.run(specs)
    ref = result.output("w.g0")["memory"]
    assert ref == {"store": "mem", "version": store.head} and store.head != bound
    assert store.record(ref["version"]).parent == bound
    # The reader sees the write through the reference, not through the run binding.
    assert result.output("r.g1") == {"through_ref": "hello", "at_binding": False}
    writes = [e.payload for e in events_of(runner.log, result.run_id, EventType.ACTIVITY_RECORDED)
              if e.payload["kind"] == STATE_WRITE]
    assert len(writes) == 1
    assert writes[0]["request"] == {
        "store": "mem", "parent": bound, "at": "run",
        "ops": [{"op": "put", "key": "note", "value": "hello"}],
    }
    assert writes[0]["result"] == {"version": ref["version"], "content": store.record(ref["version"]).content}
    report = verify_state(runner.log, result.run_id, state=runner.state)
    assert report.ok and report.writes == 1 and report.reads == 2


def test_a_rerun_does_not_apply_a_write_twice(store):
    runner, specs = _writer_world(store)
    first = runner.run(specs)
    after_first = store.head
    count = len(store.versions())
    second = runner.run(specs)  # binds the new head; the same put is now a no-op
    assert store.head == after_first and len(store.versions()) == count
    assert second.output("w.g0")["memory"]["version"] == after_first
    assert second.output("r.g1") == {"through_ref": "hello", "at_binding": True}
    assert verify_state(runner.log, second.run_id, state=runner.state).ok
    assert first.run_id != second.run_id


def test_counterfactuals_replay_or_recommit_a_write_without_moving_the_head(store):
    runner, specs = _writer_world(store)
    source = runner.run(specs)
    head, count = store.head, len(store.versions())
    # Outside the cone: the write is replayed from its pin.
    cf = runner.counterfactual(source.run_id, resample=["r.g1"])
    assert cf.output("w.g0") == source.output("w.g0") and len(store.versions()) == count
    # Re-executed with the same content: the same digest, nothing new.
    cf2 = runner.counterfactual(source.run_id, resample=["w.g0"])
    assert cf2.output("w.g0") == source.output("w.g0") and len(store.versions()) == count
    # Re-executed with other content: a branch off the source's parent; the head stays.
    cf3 = runner.counterfactual(source.run_id, replace_params={"w.g0": {"text": "bye"}})
    branch = cf3.output("w.g0")["memory"]["version"]
    assert branch != head and store.head == head and len(store.versions()) == count + 1
    assert store.record(branch).parent == store.record(head).parent
    assert cf3.output("r.g1") == {"through_ref": "bye", "at_binding": False}
    for run_id in (cf.run_id, cf2.run_id, cf3.run_id):
        assert verify_state(runner.log, run_id, state=runner.state).ok
        assert verify_run(runner.log, run_id, strict=True, sources=True).ok


def test_a_write_recorded_on_a_failed_attempt_is_replayed_on_the_retry(store):
    attempts = []

    def flaky(ctx):
        ref = ctx.write_state("mem", [{"op": "put", "key": "k", "value": 1}])
        attempts.append(ctx.attempt)
        if ctx.attempt == 1:
            raise RuntimeError("boom")
        return {"memory": ref}

    runner = Runner(MemoryLog(), {"flaky": flaky}, state=StateRegistry([store]), max_retries=1)
    result = runner.run([NodeSpec("n", "flaky")])
    assert result.status == "completed" and attempts == [1, 2]
    assert result.calls.fresh["n.g0"] == 1 and result.calls.replayed["n.g0"] == 1
    assert len(store.versions()) == 2


def test_a_resumed_run_keeps_its_binding():
    store = MemoryStateStore("mem")
    store.put("fact", "paris")
    bound = store.head
    log = MemoryLog()
    stop = {"on": True}

    def first(ctx):
        return {"v": ctx.read_state("mem", "fact")["value"]}

    def second(ctx):
        if stop["on"]:
            raise KeyboardInterrupt
        return {"v": ctx.read_state("mem", "fact")["value"]}

    runner = Runner(log, {"first": first, "second": second}, state=StateRegistry([store]))
    with pytest.raises(KeyboardInterrupt):
        runner.run([NodeSpec("a", "first"), NodeSpec("b", "second", inputs=("a",))], run_id="r1")
    store.put("fact", "rome")
    stop["on"] = False
    result = resume_run(runner, "r1")
    assert result.status == "completed" and result.output("b.g1") == {"v": "paris"}
    assert {e.payload["request"]["version"] for e in _reads(log, "r1")} == {bound}
    assert verify_state(log, "r1", state=runner.state).ok


# ============================================================ verification


def test_verify_state_names_what_does_not_match(tmp_path):
    path = str(tmp_path / "s.sqlite")
    store = SQLiteStateStore(path, "mem")
    world = World(store, log=SQLiteLog(str(tmp_path / "log.sqlite")))
    store.put("fact", "paris")
    result = world.runner.run(world.specs)
    assert verify_state(world.log, result.run_id, state=world.state).ok

    # 1. The store is not registered.
    report = verify_state(world.log, result.run_id, state=StateRegistry())
    assert not report.ok and {p["code"] for p in report.problems} == {"unknown_store"}
    # 2. The store lost the version.
    report = verify_state(world.log, result.run_id, state=StateRegistry([MemoryStateStore("mem")]))
    assert {p["code"] for p in report.problems} == {"missing_version"}
    assert all(p["version"] == store.head for p in report.problems)
    # 3. A custom query whose code changed: the recorded value no longer matches.
    q1 = MemoryStateStore("mem", queries={"f": lambda entries, args: len(entries)})
    q1.put("a", 1)

    def node(ctx):
        return {"n": ctx.read_state("mem", {"op": "call", "name": "f"})}

    runner = Runner(MemoryLog(), {"node": node}, state=StateRegistry([q1]))
    run = runner.run([NodeSpec("n", "node")])
    q1.queries["f"] = lambda entries, args: len(entries) + 1
    report = verify_state(runner.log, run.run_id, state=runner.state)
    assert [p["code"] for p in report.problems] == ["read_mismatch"] and report.problems[0]["node_id"] == "n.g0"
    # 4. A tampered store: the chain check and the read both say so.
    store._conn.execute("UPDATE state_versions SET ops = ? WHERE version = ?",
                        ('[{"key":"fact","op":"put","value":"rome"}]', store.head))
    report = verify_state(world.log, result.run_id, state=StateRegistry([SQLiteStateStore(path, "mem")]))
    assert not report.ok and {"chain", "read_mismatch"} <= {p["code"] for p in report.problems}
    # Argument checks.
    with pytest.raises(TypeError):
        verify_state(world.log, result.run_id, state=object())
    with pytest.raises(ValueError):
        verify_state(world.log, "nope", state=world.state)
    with pytest.raises(ValueError):
        verify_state(world.log, state=world.state)


def test_verify_state_checks_a_recorded_write_against_the_store():
    store = MemoryStateStore("mem")
    runner, specs = _writer_world(store)
    result = runner.run(specs)
    # Another store with the same id but a different history: the written version is unknown.
    other = MemoryStateStore("mem")
    report = verify_state(runner.log, result.run_id, state=StateRegistry([other]))
    assert not report.ok and "missing_version" in {p["code"] for p in report.problems}
    graph = runner.load(result.run_id)
    assert verify_state(graph, state=runner.state).ok
    kinds = [a["kind"] for a in state_accesses(graph)]
    assert kinds.count(STATE_WRITE) == 1 and kinds.count(STATE_READ) == 2


def test_verify_state_catches_accesses_that_did_not_go_through_the_context():
    """An executor that forges a state activity by hand (wrong version for a bound read,
    or a value the store never held) is reported."""
    store = MemoryStateStore("mem")
    old = store.put("fact", "paris")
    store.put("fact", "rome")

    def forged(ctx):
        request = {"store": "mem", "version": old.version, "query": {"op": "get", "key": "fact"}, "at": "run"}
        a = ctx.record(STATE_READ, request, lambda: {"value": {"found": True, "value": "paris"}})
        request = {"store": "mem", "version": store.head, "query": {"op": "get", "key": "fact"}, "at": "ref"}
        b = ctx.record(STATE_READ, request, lambda: {"value": {"found": True, "value": "madrid"}})
        c = ctx.record(STATE_READ, {"store": "mem"}, lambda: {"value": 1})
        return {"a": a, "b": b, "c": c}

    runner = Runner(MemoryLog(), {"forged": forged}, state=StateRegistry([store]))
    run = runner.run([NodeSpec("n", "forged")])
    report = verify_state(runner.log, run.run_id, state=runner.state)
    assert [p["code"] for p in report.problems] == ["binding_mismatch", "read_mismatch", "malformed"]
    assert report.reads == 3 and not report.ok


def test_existing_logs_have_no_state_field_and_the_core_stays_stdlib_only():
    def plain(ctx):
        return {"v": 1}

    runner = Runner(MemoryLog(), {"plain": plain})
    result = runner.run([NodeSpec("n", "plain")])
    assert "state" not in events_of(runner.log, result.run_id, EventType.RUN_STARTED)[0].payload
    code = (
        "import sys, jepadag\n"
        "assert 'jepadag.state' not in sys.modules and 'jepadag.blobs' not in sys.modules\n"
        "import jepadag.state, jepadag.blobs\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'numpy'))\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)

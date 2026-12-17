"""J2/J3 at the graph level: SSA ids, natural order, write-once, acyclicity, pure fold."""

from __future__ import annotations

import pytest

from jepadag.activities import activity_key
from jepadag.graph import (
    CycleError,
    Graph,
    GraphError,
    JoinSpec,
    NodeSpec,
    NodeState,
    WriteOnceError,
    is_node_id,
    make_id,
    natural_sort_key,
    spec_from_dict,
    split_id,
)
from jepadag.log import EventType, MemoryLog
from jepadag.runner import Runner

START = (EventType.RUN_STARTED, None, {"run_seed": 0, "seeds": [], "terminal": None})


def created(key, gen, inputs=(), creator=None, *, kind="k", params=None, afi=False, join=None):
    return (
        EventType.NODE_CREATED,
        f"{key}.g{gen}",
        {
            "key": key,
            "kind": kind,
            "generation": gen,
            "inputs": list(inputs),
            "params": params or {},
            "allow_failed_inputs": afi,
            "creator": creator,
            "join": join,
        },
    )


def started(nid, origin="executed"):
    return (EventType.NODE_STARTED, nid, {"attempt": 1, "origin": origin})


def completed(nid, output=None, origin="executed"):
    return (EventType.NODE_COMPLETED, nid, {"output": output or {"v": 1}, "added": [], "origin": origin})


def fold(*items):
    log = MemoryLog()
    for t, n, p in items:
        log.append("r", t, n, p)
    return Graph.replay(log.read("r"))


# ----------------------------------------------------------------------------- ids/order


def test_natural_sort_orders_digit_runs_numerically():
    keys = ["solver_10", "solver_2", "solver_1", "solver_02", "b10", "b9", "a"]
    assert sorted(keys, key=lambda k: (natural_sort_key(k), k)) == [
        "a", "b9", "b10", "solver_1", "solver_02", "solver_2", "solver_10",
    ]
    assert sorted(["solver_10", "solver_2"]) == ["solver_10", "solver_2"]  # the DYNDAG trap


def test_ids_are_key_dot_g_generation():
    assert make_id("solver_10", 3) == "solver_10.g3"
    assert split_id("a:b-c.g12") == ("a:b-c", 12)
    assert is_node_id("x.g0") and not is_node_id("x") and not is_node_id("x.g01")
    for bad in ["a.b", "", "-x", "x y", "é"]:
        with pytest.raises(GraphError):
            make_id(bad, 0)
    with pytest.raises(GraphError):
        make_id("x", -1)
    with pytest.raises(GraphError):
        split_id("x")


def test_graph_natural_key_and_ready_order():
    g = fold(
        START,
        created("solver_10", 0),
        created("solver_2", 0),
        created("solver_1", 0),
        created("aa", 1, inputs=["solver_1.g0"]),
    )
    assert g.ready() == ["solver_1.g0", "solver_2.g0", "solver_10.g0"]
    assert g.natural_key("solver_2.g0") < g.natural_key("solver_10.g0")
    assert g.state_of("aa.g1") == NodeState.WAITING


def test_nodespec_validation():
    with pytest.raises(GraphError):
        NodeSpec("a", "k", inputs="b")  # a str is not a sequence of inputs
    with pytest.raises(GraphError):
        NodeSpec("a", "k", inputs=("b", "b"))
    with pytest.raises(GraphError):
        NodeSpec("a.b", "k")
    with pytest.raises(GraphError):
        NodeSpec("a", "")
    with pytest.raises(GraphError):
        JoinSpec("j", "k", join_keys=("j",))
    with pytest.raises(GraphError):
        JoinSpec("j", "k", join_keys=())
    spec = NodeSpec("a", "k", inputs=["x.g0", "y"], params={"p": (1, 2)}, allow_failed_inputs=True)
    assert spec.inputs == ("x.g0", "y")
    back = spec_from_dict(spec.to_dict())
    assert back.to_dict() == spec.to_dict()
    j = JoinSpec("j", "k", join_keys=["a", "b"])
    assert spec_from_dict(j.to_dict()) == JoinSpec("j", "k", join_keys=("a", "b"))


# ----------------------------------------------------------------------------- SSA fold


def test_generation_rule_and_write_once_creation():
    g = fold(START, created("a", 0), created("b", 1, ["a.g0"]), created("c", 2, ["b.g1"]))
    assert [g.nodes[n].generation for n in g.nodes] == [0, 1, 2]
    with pytest.raises(WriteOnceError):
        fold(START, created("a", 0), created("a", 0))
    with pytest.raises(GraphError):
        fold(START, created("a", 0), created("b", 2, ["a.g0"]))  # skips a generation


def test_edges_that_do_not_climb_are_cycle_errors():
    with pytest.raises(CycleError):
        fold(START, created("a", 0), created("b", 1, ["a.g0"]), created("c", 1, ["b.g1"]))
    with pytest.raises(CycleError):
        fold(START, created("a", 0), created("b", 0, ["a.g0"]))
    with pytest.raises(GraphError):
        fold(START, created("b", 1, ["missing.g0"]))


def test_creator_counts_as_a_parent_for_generation():
    g = fold(START, created("a", 0), started("a.g0"), completed("a.g0"), created("x", 1, (), creator="a.g0"))
    assert g.nodes["x.g1"].creator == "a.g0"
    assert g.descendants("a.g0") == {"x.g1"} and g.ancestors("x.g1") == {"a.g0"}
    with pytest.raises(CycleError):
        fold(START, created("a", 0), created("x", 0, (), creator="a.g0"))


def test_completion_is_write_once():
    with pytest.raises(WriteOnceError):
        fold(START, created("a", 0), started("a.g0"), completed("a.g0"), completed("a.g0"))
    with pytest.raises(WriteOnceError):
        fold(START, created("a", 0), started("a.g0"), completed("a.g0"),
             (EventType.NODE_FAILED, "a.g0", {"attempt": 1, "error": {}, "retry": False, "origin": "executed"}))


def test_fold_enforces_fail_closed_dispatch():
    with pytest.raises(GraphError):
        fold(START, created("a", 0), created("b", 1, ["a.g0"]), started("b.g1"))
    with pytest.raises(GraphError):
        fold(START, created("a", 0), completed("a.g0"))  # settled without NODE_STARTED


def test_fold_rejects_events_outside_a_run_and_unknown_types():
    with pytest.raises(GraphError):
        fold(created("a", 0))
    with pytest.raises(GraphError):
        fold(START, ("BOGUS", None, {}))
    g = fold(START, ("ext:note", None, {"text": "audit only"}), created("a", 0))
    assert list(g.nodes) == ["a.g0"]
    with pytest.raises(GraphError):
        fold(START, (EventType.RUN_COMPLETED, None, {"status": "completed"}), created("a", 0))


def test_activity_events_must_be_content_addressed():
    req = {"prompt": "p"}
    good = activity_key("llm", req)
    base = [START, created("a", 0), started("a.g0")]
    rec = {"key": good, "kind": "llm", "request": req, "result": 1, "fingerprint": None, "cost": 0.5, "attempt": 1}
    g = fold(*base, (EventType.ACTIVITY_RECORDED, "a.g0", rec))
    assert g.activities["a.g0"][good].result == 1 and g.billed_cost() == 0.5
    with pytest.raises(GraphError):
        fold(*base, (EventType.ACTIVITY_RECORDED, "a.g0", dict(rec, key="0" * 64)))
    with pytest.raises(WriteOnceError):
        fold(*base, (EventType.ACTIVITY_RECORDED, "a.g0", rec), (EventType.ACTIVITY_RECORDED, "a.g0", rec))
    with pytest.raises(GraphError):
        fold(*base, (EventType.ACTIVITY_REPLAYED, "a.g0", {"key": good, "kind": "llm", "cost": 0.0}))
    with pytest.raises(GraphError):  # a replay must never be billed
        fold(*base, (EventType.ACTIVITY_RECORDED, "a.g0", rec),
             (EventType.ACTIVITY_REPLAYED, "a.g0", {"key": good, "kind": "llm", "cost": 0.5}))


# ----------------------------------------------------------------------------- planning


def test_plan_batch_resolves_keys_siblings_and_detects_cycles():
    g = fold(START, created("a", 0), created("a", 1, ["a.g0"]))
    assert g.latest("a") == "a.g1"
    actions = g.plan_batch([NodeSpec("c", "k", inputs=("b",)), NodeSpec("b", "k", inputs=("a",))])
    ids = [nid for _, nid, _ in actions]
    assert ids == ["b.g2", "c.g3"]  # sibling resolution regardless of list order
    with pytest.raises(CycleError):
        g.plan_batch([NodeSpec("x", "k", inputs=("y",)), NodeSpec("y", "k", inputs=("x",))])
    with pytest.raises(CycleError):
        g.plan_batch([NodeSpec("x", "k", inputs=("x",))])
    with pytest.raises(GraphError):
        g.plan_batch([NodeSpec("x", "k", inputs=("nope",))])
    with pytest.raises(GraphError):
        g.plan_batch([NodeSpec("x", "k"), NodeSpec("x", "k")])
    with pytest.raises(WriteOnceError):
        g.plan_batch([NodeSpec("a", "k", inputs=("a.g0",))])  # would be a.g1 again
    assert len(g.nodes) == 2  # planning never mutates


def test_descendants_and_ancestors_are_dual_on_a_run_graph():
    def leaf(ctx):
        return {"v": 1}

    def mid(ctx):
        return {"v": sum(o["v"] for o in ctx.inputs.values())}

    log = MemoryLog()
    res = Runner(log, {"leaf": leaf, "mid": mid}).run(
        [
            NodeSpec("a", "leaf"),
            NodeSpec("b", "leaf"),
            NodeSpec("m", "mid", inputs=("a", "b")),
            NodeSpec("t", "mid", inputs=("m", "a")),
        ]
    )
    g = res.graph
    assert g.descendants("a.g0") == {"m.g1", "t.g2"}
    assert g.descendants("t.g2") == set()
    assert g.ancestors("t.g2") == {"a.g0", "b.g0", "m.g1"}
    for u in g.nodes:
        for v in g.descendants(u):
            assert u in g.ancestors(v)
            assert g.nodes[v].generation > g.nodes[u].generation
    assert g.cone(["b.g0"]) == {"b.g0", "m.g1", "t.g2"}
    assert g.sinks() == ["t.g2"]


def test_replay_reconstructs_identical_hashes():
    events = [START, created("a", 0), started("a.g0"), completed("a.g0", {"x": 0.1})]
    g1, g2 = fold(*events), fold(*events)
    assert g1.hashes() == g2.hashes()
    g3 = fold(*events[:-1], completed("a.g0", {"x": 0.30000000000000004}))
    assert g3.structural_hash() == g1.structural_hash()
    assert g3.output_hash() != g1.output_hash()


# ----------------------------------------------------------------------------- incremental readiness


def _brute_force(g: Graph) -> tuple[list[str], set[str]]:
    """Reference semantics of blocked/ready, recomputed from scratch."""
    blocked: set[str] = set()
    for nid in sorted(g.nodes, key=lambda n: g.nodes[n].generation):
        r = g.nodes[nid]
        if r.state == NodeState.CREATED and not r.allow_failed_inputs and any(
            g.nodes[i].state in (NodeState.FAILED, NodeState.REMOVED) or i in blocked for i in r.inputs
        ):
            blocked.add(nid)

    def settled(i):
        return g.nodes[i].state in (NodeState.COMPLETED, NodeState.FAILED, NodeState.REMOVED) or i in blocked

    ready = []
    for nid, r in g.nodes.items():
        if r.state != NodeState.CREATED or nid in blocked:
            continue
        if all(g.nodes[i].state == NodeState.COMPLETED for i in r.inputs) or (
            r.allow_failed_inputs and all(settled(i) for i in r.inputs)
        ):
            ready.append(nid)
    ready.sort(key=lambda n: (g.nodes[n].generation, g.natural_key(n)))
    return ready, blocked


def test_incremental_readiness_matches_brute_force_on_every_prefix():
    from jepadag.runner import ExecutionResult, TerminalError

    from ._core_fixtures import Chat, answers_for, majority_phi, proposer, refinement_registry, refinement_seeds

    log = MemoryLog()

    def boom(ctx):
        raise TerminalError("x")

    def mid(ctx):
        return {"answer": 1}

    def spawner(ctx):
        return ExecutionResult({"answer": 2}, add_nodes=(
            NodeSpec("late", "mid", inputs=(ctx.node_id,)),
            NodeSpec("late_phi", "phi", inputs=("late", "b"), allow_failed_inputs=True),
        ))

    reg = {"prop": proposer(Chat(answers_for([1, 2, 1]))), "phi": majority_phi, "boom": boom, "mid": mid,
           "spawn": spawner}
    runner = Runner(log, reg, max_retries=0)
    specs = [
        NodeSpec("prop_00", "prop", params={"question": "q"}),
        NodeSpec("prop_01", "prop", params={"question": "q"}),
        NodeSpec("prop_02", "prop", params={"question": "q"}),
        NodeSpec("b", "boom"),
        NodeSpec("c", "mid", inputs=("b",)),
        NodeSpec("d", "mid", inputs=("c",)),
        NodeSpec("s", "spawn", inputs=("prop_00",)),
        NodeSpec("phi", "phi", inputs=("prop_00", "prop_01", "prop_02", "d"), allow_failed_inputs=True),
    ]
    src = runner.run(specs)
    cf = runner.counterfactual(src.run_id, remove=("prop_01.g0",), replace_outputs={"c.g1": {"answer": 9}})
    lin = Runner(log, refinement_registry({0: 2, 1: 1}, [])).run(refinement_seeds(2))
    checked = 0
    for run_id in (src.run_id, cf.run_id, lin.run_id):
        g = Graph()
        for e in log.read(run_id):
            g.apply(e)
            ready, blocked = _brute_force(g)
            assert g.ready() == ready
            assert set(g.blocked()) == blocked
            assert g.next_ready() == (ready[0] if ready else None)
            checked += 1
    assert checked > 60
    assert cf.graph.state_of("d.g2") == NodeState.COMPLETED  # c was replaced: d unblocked

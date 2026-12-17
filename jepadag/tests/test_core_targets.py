"""Intervention targets (id / address / key / kind), binding at creation, application
records and their verification (gaps G2-02, G3-01)."""

from __future__ import annotations

import pytest

from jepadag.graph import JoinSpec, NodeSpec, NodeState
from jepadag.log import EventType, MemoryLog
from jepadag.runner import (
    CounterfactualViolation,
    ExecutionResult,
    InterventionAddressMismatch,
    Runner,
    Target,
    UnappliedIntervention,
    verify_run,
)

from ._core_fixtures import events_of, refinement_registry, refinement_seeds

PLANTED = {"value": "PLANTED"}


# ------------------------------------------------------------------ the Target value type


def test_target_is_a_hashable_value_with_a_canonical_record():
    assert Target.id("x.g1") == Target.id("x.g1") and hash(Target.key("x")) == hash(Target.key("x"))
    assert Target.id("x.g1") != Target.key("x.g1".split(".")[0])
    assert Target.id("x.g1").to_dict() == {"by": "id", "value": "x.g1"}
    assert Target.kind("checker").to_dict() == {"by": "kind", "value": "checker"}
    addr = Target.address({"b": 1, "a": ["t", 0]})
    assert addr == Target.address({"a": ["t", 0], "b": 1})  # canonical: key order is irrelevant
    assert addr.to_dict() == {"by": "address", "value": {"a": ["t", 0], "b": 1}}
    for t in (Target.id("x.g1"), Target.key("x"), Target.kind("k"), addr):
        assert Target.from_dict(t.to_dict()) == t
    assert addr.matches("n.g0", "n", "k", {"a": ["t", 0], "b": 1})
    assert not addr.matches("n.g0", "n", "k", None)
    with pytest.raises(ValueError):
        Target.id("not-an-id")
    with pytest.raises(ValueError):
        Target.address(None)
    with pytest.raises(ValueError):
        Target("slot", "x")


# ------------------------------------------------------------------ VERIFY-1 reproduction


def _three_node(addressed: bool = False):
    """a routes: it adds x directly (source).  A replaced output of a can route through a
    helper h, which re-creates x one generation later (x.g2 instead of x.g1)."""
    calls = {"x": 0, "h": 0}
    address = ["leaf", "x"] if addressed else None

    def a(ctx):
        return ExecutionResult({"route": "direct"}, (NodeSpec("x", "x", address=address),))

    def h(ctx):
        calls["h"] += 1
        return {"helped": True}

    def x(ctx):
        calls["x"] += 1
        return {"value": "real", "n_inputs": len(ctx.inputs)}

    log = MemoryLog()
    runner = Runner(log, {"a": a, "h": h, "x": x})
    src = runner.run([NodeSpec("a", "a")], run_id="src")
    via = ExecutionResult(
        {"route": "helper"},
        (NodeSpec("h", "h"), NodeSpec("x", "x", inputs=("h",), address=address)),
    )
    return log, runner, src, via, calls


def test_id_target_on_a_recreated_node_raises_instead_of_passing_silently():
    log, runner, src, via, calls = _three_node()
    assert set(src.graph.nodes) == {"a.g0", "x.g1"}
    with pytest.raises(UnappliedIntervention) as err:
        runner.counterfactual("src", replace_outputs={"a.g0": via, "x.g1": PLANTED}, run_id="cf")
    assert "x.g1" in str(err.value)
    (missed,) = [r for r in err.value.records if r["status"] == "missed"]
    assert missed["target"] == {"by": "id", "value": "x.g1"} and missed["unbound_ids"] == ["x.g2"]
    assert missed["bound_ids"] == []
    events = log.read("cf")  # the attempt is on record, closed as aborted
    assert events[-1].type == EventType.RUN_ABORTED
    assert events[-1].payload["error"]["type"] == "UnappliedIntervention"
    assert [r["status"] for r in events[-1].payload["interventions"]] == ["applied", "missed"]


@pytest.mark.parametrize("make_target", [lambda: Target.key("x"), lambda: Target.address(["leaf", "x"])])
def test_key_and_address_targets_follow_the_recreated_node(make_target):
    target = make_target()
    log, runner, src, via, calls = _three_node(addressed=True)
    before = dict(calls)
    cf = runner.counterfactual("src", replace_outputs={"a.g0": via, target: PLANTED})
    assert set(cf.graph.nodes) == {"a.g0", "h.g1", "x.g2"}
    assert cf.output("x.g2") == PLANTED and cf.graph.nodes["x.g2"].origin == "replaced"
    assert calls["x"] == before["x"]  # do(X = x): the real executor never ran
    completion = cf.graph.completion
    by_target = {(r["target"]["by"], r["op"]): r for r in completion["interventions"]}
    record = by_target[(target.by, "replace_outputs")]
    assert record["bound_ids"] == ["x.g2"] and record["status"] == "applied"
    assert record["source_ids"] == ["x.g1"] and record["target"] == target.to_dict()
    assert cf.interventions == tuple(completion["interventions"])
    bound = {e.node_id: e.payload for e in events_of(log, cf.run_id, EventType.INTERVENTION_BOUND)}
    assert set(bound) == {"a.g0", "x.g2"} and bound["x.g2"]["op"] == "replace_outputs"
    assert verify_run(log, cf.run_id, strict=True).ok
    spec = cf.graph.run_info["counterfactual"]
    assert spec["targets"][bound["x.g2"]["target"]]["target"] == target.to_dict()
    assert spec["affected"] == ["a.g0", "x.g1"]  # the source ids the targets resolve to
    assert spec["replace_outputs"].keys() == {"a.g0"}  # legacy key: plain ids only


def test_on_unapplied_record_completes_and_records_the_miss():
    log, runner, src, via, calls = _three_node()
    cf = runner.counterfactual(
        "src", replace_outputs={"a.g0": via, "x.g1": PLANTED}, on_unapplied="record")
    assert cf.status == "completed" and cf.output("x.g2")["value"] == "real"
    statuses = {r["target"]["value"]: r["status"] for r in cf.interventions}
    assert statuses == {"a.g0": "applied", "x.g1": "missed"}
    assert cf.graph.run_info["counterfactual"]["on_unapplied"] == "record"
    assert verify_run(log, cf.run_id, strict=True).ok


def test_not_created_target_is_recorded_and_strict_targets_raises():
    log, runner, src, via, calls = _three_node()
    gone = ExecutionResult({"route": "nowhere"}, ())
    cf = runner.counterfactual("src", replace_outputs={"a.g0": gone, "x.g1": PLANTED})
    assert set(cf.graph.nodes) == {"a.g0"}
    assert {r["target"]["value"]: r["status"] for r in cf.interventions} == {
        "a.g0": "applied", "x.g1": "not_created"}
    with pytest.raises(UnappliedIntervention, match="strict_targets"):
        runner.counterfactual("src", replace_outputs={"a.g0": gone, "x.g1": PLANTED}, strict_targets=True)


def test_target_matching_no_source_node_raises_before_anything_is_logged():
    log, runner, src, via, calls = _three_node()
    before = sorted(log.runs())
    for bad in (Target.key("nope"), Target.kind("nope"), Target.address(["nope"]), "nope.g0"):
        with pytest.raises(ValueError, match="is not a node of"):
            runner.counterfactual("src", remove=[bad], run_id="cf")
    with pytest.raises(ValueError, match="is not a node id"):
        runner.counterfactual("src", remove=["nope"], run_id="cf")
    with pytest.raises(TypeError):
        runner.counterfactual("src", remove=Target.key("x"), run_id="cf")
    assert sorted(log.runs()) == before and not log.has_run("cf")


def test_one_node_may_not_be_matched_by_two_groups():
    log, runner, src, via, calls = _three_node()
    with pytest.raises(ValueError, match="appear in both remove and resample"):
        runner.counterfactual("src", remove=[Target.key("x")], resample=["x.g1"])
    with pytest.raises(ValueError, match="given twice"):
        runner.counterfactual("src", replace_outputs={"x.g1": PLANTED, Target.id("x.g1"): PLANTED})


def test_tampering_with_an_application_record_fails_verification():
    log, runner, src, via, calls = _three_node()
    cf = runner.counterfactual("src", replace_outputs={"a.g0": via, Target.key("x"): PLANTED}, run_id="cf")
    assert verify_run(log, "cf").ok

    def forged(mutate):
        other = MemoryLog()
        for e in log.read("cf"):
            payload = e.payload
            if e.type == EventType.RUN_COMPLETED:
                payload = mutate(payload)
            other.append("cf", e.type, e.node_id, payload)
        return verify_run(other, "cf")

    def set_bound(payload):
        records = [dict(r) for r in payload["interventions"]]
        records[1] = dict(records[1], bound_ids=["x.g1"])
        return dict(payload, interventions=records)

    def set_status(payload):
        records = [dict(r) for r in payload["interventions"]]
        records[1] = dict(records[1], status="not_created")
        return dict(payload, interventions=records)

    def drop(payload):
        return {k: v for k, v in payload.items() if k != "interventions"}

    for mutate in (set_bound, set_status, drop):
        report = forged(mutate)
        assert report.chain_ok and not report.ok
        assert any("intervention records mismatch" in p for p in report.problems)
    assert forged(lambda payload: payload).ok  # the same events re-appended verify


# ------------------------------------------------------------------ kind-level ablation


def _loop(source_depth=1, blind_depth=3):
    calls: list = []
    registry = refinement_registry({0: source_depth}, calls)
    blind_calls: list = []
    blind = refinement_registry({0: blind_depth}, blind_calls)["checker"]

    def blind_checker(ctx):
        out = blind(ctx)
        if isinstance(out, ExecutionResult):
            return ExecutionResult(dict(out.output, by="blind"), out.add_nodes)
        return dict(out, by="blind")

    log = MemoryLog()
    runner = Runner(log, registry)
    src = runner.run(refinement_seeds(1), run_id="src")
    return log, runner, src, blind_checker


def _checkers(graph):
    return sorted((n for n, r in graph.nodes.items() if r.kind == "checker"), key=graph.natural_key)


def test_kind_target_ablates_every_round_including_rounds_absent_from_the_source():
    log, runner, src, blind = _loop()
    assert _checkers(src.graph) == ["checker_0.g1", "checker_0.g3"]
    cf = runner.counterfactual("src", replace_executors={Target.kind("checker"): blind})
    checkers = _checkers(cf.graph)
    assert checkers == ["checker_0.g1", "checker_0.g3", "checker_0.g5", "checker_0.g7"]
    assert all(cf.output(n)["by"] == "blind" for n in checkers)
    bound = {e.node_id: e.payload for e in events_of(log, cf.run_id, EventType.INTERVENTION_BOUND)}
    assert sorted(bound, key=cf.graph.natural_key) == checkers
    assert all(p == {"op": "replace_executors", "target": 0} for p in bound.values())
    spec = cf.graph.run_info["counterfactual"]
    (entry,) = spec["targets"]
    assert entry["target"] == {"by": "kind", "value": "checker"} and entry["op"] == "replace_executors"
    assert entry["executor"].endswith("blind_checker") and entry["source_ids"] == ["checker_0.g1", "checker_0.g3"]
    assert spec["replace_executors"] == {}  # legacy key holds plain ids only
    (record,) = cf.interventions
    assert record["bound_ids"] == checkers and record["status"] == "applied"
    assert verify_run(log, cf.run_id, strict=True).ok
    assert cf.graph.interventions().keys() == set(checkers)


def test_source_id_targets_leave_new_rounds_unbound_and_say_so():
    log, runner, src, blind = _loop()
    ids = {"checker_0.g1": blind, "checker_0.g3": blind}
    cf = runner.counterfactual("src", replace_executors=ids)
    checkers = _checkers(cf.graph)
    assert checkers == ["checker_0.g1", "checker_0.g3", "checker_0.g5"]
    assert "by" not in cf.output("checker_0.g5")  # the new round ran the registered checker
    assert [r["status"] for r in cf.interventions] == ["applied", "applied"]
    assert all(r["unbound_ids"] == ["checker_0.g5"] for r in cf.interventions)
    assert verify_run(log, cf.run_id, strict=True).ok
    with pytest.raises(UnappliedIntervention, match="checker_0.g5"):
        runner.counterfactual("src", replace_executors=ids, strict_targets=True)


def test_most_specific_target_wins_within_one_group():
    log, runner, src, blind = _loop()

    def other(ctx):
        return {"verdict": "accept", "answer": 0, "by": "other"}

    cf = runner.counterfactual(
        "src", replace_executors={Target.kind("checker"): blind, "checker_0.g3": other})
    assert cf.output("checker_0.g1")["by"] == "blind" and cf.output("checker_0.g3")["by"] == "other"
    assert _checkers(cf.graph) == ["checker_0.g1", "checker_0.g3"]


def test_key_target_removes_every_generation_of_a_lineage():
    log, runner, src, blind = _loop()
    cf = runner.counterfactual("src", remove=[Target.key("checker_0")])
    assert cf.graph.nodes["checker_0.g1"].state == NodeState.REMOVED
    assert _checkers(cf.graph) == ["checker_0.g1"]  # the removed checker no longer extends the loop
    (record,) = cf.interventions
    assert record["source_ids"] == ["checker_0.g1", "checker_0.g3"] and record["bound_ids"] == ["checker_0.g1"]
    assert cf.graph.run_info["counterfactual"]["remove"] == []


def test_legacy_spec_keys_are_unchanged_for_plain_id_targets():
    log, runner, src, blind = _loop()
    cf = runner.counterfactual("src", remove=["checker_0.g3"])
    spec = cf.graph.run_info["counterfactual"]
    assert spec["remove"] == ["checker_0.g3"] and spec["resample"] == []
    assert spec["replace_outputs"] == {} and spec["replace_executors"] == {}
    assert spec["inherited"] == {"remove": [], "replace_outputs": []}
    assert spec["affected"] == ["checker_0.g3"] and "checker_0.g3" in spec["cone"]
    assert spec["targets"] == [
        {"op": "remove", "target": {"by": "id", "value": "checker_0.g3"}, "source_ids": ["checker_0.g3"]}]
    assert spec["on_unapplied"] == "raise" and spec["strict_targets"] is False
    for optional in ("replace_params", "resample_seeds", "executor_identities", "allow_effects", "effect_handlers"):
        assert optional not in spec
    assert "executors" not in cf.graph.run_info and "effects" not in cf.graph.run_info


# ------------------------------------------------------------------ slot-keyed ids


def _beam():
    """root adds the beam slot 'ref' refining candidate p; a replaced root makes the same
    slot (same id ref.g1) refine candidate q instead."""

    def root(ctx):
        return ExecutionResult({"pick": "p"}, (NodeSpec("ref", "ref", params={"of": "p"}, address=["refine", "p"]),))

    def ref(ctx):
        return {"refined": ctx.params["of"]}

    log = MemoryLog()
    runner = Runner(log, {"root": root, "ref": ref})
    runner.run([NodeSpec("root", "root")], run_id="src")
    swapped = ExecutionResult(
        {"pick": "q"}, (NodeSpec("ref", "ref", params={"of": "q"}, address=["refine", "q"]),))
    return log, runner, swapped


def test_id_target_that_now_denotes_another_address_is_a_mismatch():
    log, runner, swapped = _beam()
    with pytest.raises(InterventionAddressMismatch, match="different logical node"):
        runner.counterfactual("src", replace_outputs={"root.g0": swapped}, remove=["ref.g1"], run_id="cf")
    assert log.read("cf")[-1].type == EventType.RUN_ABORTED
    assert issubclass(InterventionAddressMismatch, CounterfactualViolation)
    cf = runner.counterfactual(
        "src", replace_outputs={"root.g0": swapped}, remove=[Target.address(["refine", "p"])])
    assert cf.output("ref.g1") == {"refined": "q"}  # the q-refinement is not the target: it runs
    assert {r["op"]: r["status"] for r in cf.interventions} == {"remove": "not_created", "replace_outputs": "applied"}
    assert verify_run(log, cf.run_id, strict=True).ok


def test_a_fresh_node_matched_by_two_groups_at_run_time_is_a_violation():
    """The two targets resolve to different source nodes (no plan-time overlap), but the
    replaced root creates one node that carries the address of one and the kind of the
    other."""

    def root(ctx):
        return ExecutionResult({}, (NodeSpec("ref", "ref", address=["slot", 0]), NodeSpec("aux", "aux")))

    log = MemoryLog()
    runner = Runner(log, {"root": root, "ref": lambda ctx: {"v": 1}, "aux": lambda ctx: {"v": 2}})
    runner.run([NodeSpec("root", "root")], run_id="src")
    merged = ExecutionResult({}, (NodeSpec("both", "aux", address=["slot", 0]),))
    with pytest.raises(CounterfactualViolation, match="different kinds"):
        runner.counterfactual(
            "src", replace_outputs={"root.g0": merged},
            remove=[Target.address(["slot", 0])], resample=[Target.kind("aux")], run_id="cf")
    assert log.read("cf")[-1].type == EventType.RUN_ABORTED
    assert "both.g1" not in runner.load("cf").nodes  # refused before the node was created


# ------------------------------------------------------------------ chained counterfactuals


def test_logged_targets_are_inherited_and_reapply_to_a_recreated_node():
    log, runner, src, via, calls = _three_node()
    cf1 = runner.counterfactual("src", remove=[Target.key("x")], run_id="cf1")
    assert cf1.graph.nodes["x.g1"].state == NodeState.REMOVED
    # cf2 re-routes through the helper: x is re-created as x.g2 and must stay removed.
    cf2 = runner.counterfactual("cf1", replace_outputs={"a.g0": via}, run_id="cf2")
    assert cf2.graph.nodes["x.g2"].state == NodeState.REMOVED and calls["x"] == 1
    inherited = [r for r in cf2.interventions if r.get("inherited")]
    assert inherited == [{
        "op": "remove", "target": {"by": "key", "value": "x"}, "source_ids": ["x.g1"],
        "bound_ids": ["x.g2"], "status": "applied", "inherited": True}]
    assert cf2.graph.run_info["counterfactual"]["inherited"] == {"remove": ["x.g1"], "replace_outputs": []}
    assert verify_run(log, "cf2", strict=True, sources=True).ok
    # an id target logged by the source misses the re-created node: fail closed
    runner.counterfactual("src", remove=["x.g1"], run_id="cf1_id")
    with pytest.raises(UnappliedIntervention):
        runner.counterfactual("cf1_id", replace_outputs={"a.g0": via})


def test_retargeting_overrides_an_inherited_target_and_is_not_inherited_again():
    log, runner, src, via, calls = _three_node()
    runner.counterfactual("src", remove=["x.g1"], run_id="cf1")
    cf2 = runner.counterfactual("cf1", resample=["x.g1"], run_id="cf2")
    assert cf2.output("x.g1")["value"] == "real"
    assert [(r["op"], r["status"]) for r in cf2.interventions] == [("resample", "applied"), ("remove", "overridden")]
    cf3 = runner.counterfactual("cf2", resample=["a.g0"], run_id="cf3")
    assert cf3.graph.nodes["x.g1"].state == NodeState.COMPLETED  # the removal does not come back
    assert cf3.graph.run_info["counterfactual"]["inherited"] == {"remove": [], "replace_outputs": []}
    assert [r["op"] for r in cf3.interventions] == ["resample"]


def test_joined_node_can_be_targeted_by_kind():
    calls: list = []
    registry = refinement_registry({0: 0, 1: 0}, calls)
    log = MemoryLog()
    runner = Runner(log, registry)
    src = runner.run(refinement_seeds(2), run_id="src")
    assert isinstance(refinement_seeds(2)[-1], JoinSpec)
    cf = runner.counterfactual("src", replace_outputs={Target.kind("phi"): {"answers": {}}})
    (phi,) = [n for n, r in cf.graph.nodes.items() if r.kind == "phi"]
    assert cf.output(phi) == {"answers": {}} and cf.interventions[0]["bound_ids"] == [phi]
    assert cf.calls.total_fresh == 0 and verify_run(log, cf.run_id, strict=True).ok

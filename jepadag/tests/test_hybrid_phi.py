"""J7 validity filter + J6 selector identity at the phi node; the S1/S2 graph builder;
T2.4 (anchor preservation) and the math2 "3 of 5 valid" case."""

from __future__ import annotations

import random
from fractions import Fraction as F

import pytest

from jepadag.activities import failed_input_record
from jepadag.canonical import canonical_dumps
from jepadag.graph import NodeSpec
from jepadag.hybrid import (
    PhiError,
    PhiExecutor,
    ProposerExecutor,
    ValidityFilter,
    VerifierExecutor,
    build_s1s2,
    phi_game,
)
from jepadag.log import EventType, MemoryLog
from jepadag.runner import Runner
from jepadag.selectors import ArgminEnergy, EnergyAnchored, MajorityVote

from ._hybrid_fixtures import count_events, ids, run_s1s2, standard_validity

# ----------------------------------------------------------------------------- ValidityFilter


def test_validity_filter_reasons_in_documented_order():
    vf = ValidityFilter(required_fields=("final_answer",), finite_fields=("energy",), timeout_field="timed_out")
    assert vf.check({"final_answer": 5, "energy": 0.5}) is None
    assert vf.check({"final_answer": 5, "energy": 3}) is None  # ints are finite numbers
    assert vf.check({"timed_out": True}) == "timed_out"  # checked before required fields
    assert vf.check({"final_answer": 5, "energy": 0.5, "timed_out": False}) is None
    assert vf.check({"energy": 0.5}) == "missing:final_answer"
    assert vf.check({"final_answer": None, "energy": 0.5}) == "missing:final_answer"
    assert vf.check({"final_answer": 5}) == "missing:energy"
    assert vf.check({"final_answer": 5, "energy": "0.5"}) == "non_numeric:energy"
    assert vf.check({"final_answer": 5, "energy": True}) == "non_numeric:energy"
    assert vf.check({"final_answer": 5, "energy": float("nan")}) == "non_finite:energy"
    assert vf.check({"final_answer": 5, "energy": float("-inf")}) == "non_finite:energy"
    assert vf.check({"final_answer": 5, "energy": 0.5, "extra": float("nan")}) == "not_canonical"
    assert vf.check({"final_answer": 5, "energy": 0.5, "blob": object()}) == "not_canonical"
    assert vf.check(["not", "a", "dict"]) == "not_an_object"
    record = failed_input_record("wm_03.g1", "failed", "timed_out", "budget")
    assert vf.check(record) == "timed_out"
    assert vf.check(failed_input_record("wm_01.g1", "removed", "removed")) == "removed"


def test_validity_filter_partition_orders_valid_ids_naturally_and_keeps_declared_exclusions():
    vf = ValidityFilter(required_fields=("a",))
    inputs = {"s_10.g0": {"a": 1}, "s_2.g0": {"a": 2}, "s_3.g0": {},
              "s_1.g0": failed_input_record("s_1.g0", "removed", "removed")}
    report = vf.partition(inputs)
    assert report.inputs == ("s_10.g0", "s_2.g0", "s_3.g0", "s_1.g0")
    assert report.valid == ("s_2.g0", "s_10.g0")  # natural, not lexicographic
    assert dict(report.excluded) == {"s_3.g0": "missing:a", "s_1.g0": "removed"}
    assert (report.n_valid, report.n_excluded) == (2, 2)


def test_validity_filter_round_trips_and_validates_its_arguments():
    vf = ValidityFilter(required_fields=("x", "y"), finite_fields=("e",), timeout_field="t")
    assert ValidityFilter.from_dict(vf.to_dict()) == vf
    with pytest.raises(ValueError):
        ValidityFilter.from_dict({"required_fields": []})
    with pytest.raises(TypeError):
        ValidityFilter(required_fields="final_answer")
    with pytest.raises(ValueError):
        ValidityFilter(required_fields=("a", "a"))
    with pytest.raises(TypeError):
        ValidityFilter(timeout_field="")


# ----------------------------------------------------------------------------- PhiExecutor (pure)


def test_phi_output_logs_selector_identity_basis_and_validity():
    sel = EnergyAnchored(margin=0.5)
    phi = PhiExecutor(sel, standard_validity())
    inputs = {
        "wm_00.g1": {"final_answer": 5, "anchor": True, "energy": 0.9},
        "wm_01.g1": {"final_answer": 13, "energy": 0.2},
        "wm_02.g1": failed_input_record("wm_02.g1", "failed", "timed_out"),
        "wm_03.g1": {"final_answer": 7},
    }
    ev = phi.evaluate(inputs)
    out = ev.output
    assert out["final_answer"] == 13 and out["selected_from"] == "wm_01.g1"
    assert out["selected_output"] == inputs["wm_01.g1"]
    record = out["phi"]
    assert record["selector"] == sel.describe()
    assert record["selector"]["identity"] == sel.identity and record["selector"]["tie_break"] == "lowest_order"
    assert record["basis"]["candidate_ids"] == ["wm_00.g1", "wm_01.g1"]
    assert record["basis"]["identity"] == sel.identity and record["basis"]["decided_by_tie"] is False
    assert record["validity"] == {
        "filter": standard_validity().to_dict(), "min_valid": 1,
        "inputs": list(inputs), "valid": ["wm_00.g1", "wm_01.g1"],
        "excluded": {"wm_02.g1": "timed_out", "wm_03.g1": "missing:energy"},
        "n_valid": 2, "n_excluded": 2,
    }
    canonical_dumps(out)  # J1-valid


def test_phi_quorum_and_selector_errors_fail_closed_as_terminal_errors():
    phi = PhiExecutor(ArgminEnergy(), min_valid=2)
    with pytest.raises(PhiError) as err:
        phi.evaluate({"a.g0": {"final_answer": 1, "energy": 0.1},
                      "b.g0": failed_input_record("b.g0", "failed", "failed")})
    assert err.value.reason == "quorum_not_met"
    with pytest.raises(PhiError) as err:  # no validity filter: the selector refuses the missing energy
        PhiExecutor(ArgminEnergy()).evaluate({"a.g0": {"final_answer": 1}})
    assert err.value.reason == "malformed_candidate"
    with pytest.raises(PhiError) as err:
        PhiExecutor(MajorityVote()).evaluate({})
    assert err.value.reason == "quorum_not_met"


def test_phi_executor_argument_contract():
    with pytest.raises(TypeError):
        PhiExecutor("majority")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PhiExecutor(MajorityVote(), min_valid=0)
    with pytest.raises(ValueError):
        PhiExecutor(MajorityVote(key="phi"))


def test_phi_natural_order_tie_break_solver_2_before_solver_10():
    phi = PhiExecutor(MajorityVote())
    out = phi.merge({"solver_10.g0": {"final_answer": "13"}, "solver_2.g0": {"final_answer": "5"}})
    assert out["selected_from"] == "solver_2.g0" and out["phi"]["basis"]["decided_by_tie"] is True


# ----------------------------------------------------------------------------- build_s1s2


def test_build_s1s2_zero_padded_per_lineage_graph():
    phi = PhiExecutor(EnergyAnchored(margin=0.5), standard_validity(), min_valid=3)
    specs = build_s1s2(12, proposer_kind="llm", verifier_kind="jepa", selector=phi, anchor_index=4,
                       params={"question": "q"})
    keys = [s.key for s in specs]
    assert keys == [f"prop_{i:02d}" for i in range(12)] + [f"wm_{i:02d}" for i in range(12)] + ["phi"]
    assert sorted(keys[:12]) == keys[:12]  # zero padding: lexicographic == natural
    props, wms, phi_spec = specs[:12], specs[12:24], specs[24]
    assert [p.params["anchor"] for p in props] == [i == 4 for i in range(12)]
    assert props[3].params == {"question": "q", "index": 3, "anchor": False}
    assert wms[7].inputs == ("prop_07",) and wms[7].params == {"question": "q", "index": 7, "proposal": "prop_07"}
    assert phi_spec.inputs == tuple(f"wm_{i:02d}" for i in range(12))
    assert phi_spec.allow_failed_inputs is True and phi_spec.params == phi.node_params
    wide = build_s1s2(101, proposer_kind="p", verifier_kind=None, selector=MajorityVote())
    assert wide[0].key == "prop_000" and wide[-1].inputs[-1] == "prop_100"


def test_build_s1s2_batched_dependency_structure_widens_the_cone():
    plans, energy = [5, 5, 13], {5: 0.9, 13: 0.2}
    per = run_s1s2(plans, energy, EnergyAnchored(margin=0.5), validity=standard_validity())
    batched = run_s1s2(plans, energy, EnergyAnchored(margin=0.5), validity=standard_validity(), per_lineage=False)
    assert per.result.graph.cone(["prop_00.g0"]) == {"prop_00.g0", "wm_00.g1", "phi.g2"}
    assert batched.result.graph.cone(["prop_00.g0"]) == {"prop_00.g0", *ids("wm", 3, 1), "phi.g2"}
    assert batched.result.terminal_output == per.result.terminal_output  # same scores, wider cone


def test_build_s1s2_argument_contract():
    with pytest.raises(ValueError):
        build_s1s2(0, proposer_kind="p", verifier_kind="v", selector=MajorityVote())
    with pytest.raises(ValueError):
        build_s1s2(3, proposer_kind="p", verifier_kind="v", selector=MajorityVote(), anchor_index=3)
    with pytest.raises(ValueError):
        build_s1s2(3, proposer_kind="p", verifier_kind="v", selector=MajorityVote(), min_valid=4)
    with pytest.raises(ValueError):
        build_s1s2(3, proposer_kind="p", verifier_kind="v", selector=MajorityVote(), params={"index": 1})
    with pytest.raises(ValueError):
        build_s1s2(3, proposer_kind="p", verifier_kind="v", selector=PhiExecutor(MajorityVote()), min_valid=2)


# ----------------------------------------------------------------------------- J6 at runtime


def test_phi_node_declaring_another_selector_is_refused_without_retry():
    declared = PhiExecutor(EnergyAnchored(margin=0.5), standard_validity())
    applied = PhiExecutor(EnergyAnchored(margin=0.4), standard_validity())  # different identity
    log = MemoryLog()
    runner = Runner(log, {
        "prop": ProposerExecutor(lambda r: [5, 13][r["params"]["index"]]),
        "wm": VerifierExecutor(lambda r: {5: 0.9, 13: 0.2}[r["plan"]], checkpoint="c"),
        "phi": applied,
    }, max_retries=3)
    res = runner.run(build_s1s2(2, proposer_kind="prop", verifier_kind="wm", selector=declared))
    rec = res.graph.nodes["phi.g2"]
    assert rec.state == "failed" and rec.attempts == 1  # terminal: never retried
    assert rec.error["reason"] == "selector_mismatch" and rec.error["type"] == "PhiError"
    assert res.status == "partial" and res.terminal_output is None


def test_phi_without_declared_params_still_logs_its_policy_in_the_output():
    log = MemoryLog()
    runner = Runner(log, {"p": ProposerExecutor(lambda r: r["key"][-1]), "phi": PhiExecutor(MajorityVote())})
    res = runner.run([NodeSpec("p_0", "p"), NodeSpec("p_1", "p"), NodeSpec("phi", "phi", inputs=("p_0", "p_1"))])
    assert res.terminal_output["phi"]["selector"]["identity"] == MajorityVote().identity
    assert res.terminal_output["final_answer"] == "0"


# ----------------------------------------------------------------------------- T2.4


def test_t24_anchor_preserved_unless_strictly_better_by_margin():
    phi = PhiExecutor(EnergyAnchored(margin=0.5), standard_validity())
    A = lambda a, e, anc=False: {"final_answer": a, "energy": e, **({"anchor": True} if anc else {})}  # noqa: E731
    assert phi.merge({"a.g1": A(5, 0.9, True), "b.g1": A(13, 0.4)})["final_answer"] == 5  # 0.4 < 0.4: keep
    assert phi.merge({"a.g1": A(5, 0.9, True), "b.g1": A(13, 0.39)})["final_answer"] == 13
    tie = phi.merge({"a.g1": A(5, 0.9, True), "c.g1": A(13, 0.2), "b.g1": A(13, 0.2)})
    assert tie["selected_from"] == "b.g1"  # equal alternatives -> lowest natural id


def test_t24_guarded_select_never_worse_than_the_anchor_in_energy():
    phi = PhiExecutor(EnergyAnchored(margin=0.0), standard_validity())
    rng = random.Random(0)
    for _ in range(1000):
        inputs = {f"wm_{i:02d}.g1": {"final_answer": i, "energy": rng.random(), **({"anchor": True} if i == 0 else {})}
                  for i in range(5)}
        out = phi.merge(inputs)
        assert out["selected_output"]["energy"] <= inputs["wm_00.g1"]["energy"]


def test_t24_anchor_preservation_in_full_runs_at_the_margin_boundary():
    keep = run_s1s2([5, 13], {5: 0.9, 13: 0.4}, EnergyAnchored(margin=0.5), validity=standard_validity())
    switch = run_s1s2([5, 13], {5: 0.9, 13: 0.39}, EnergyAnchored(margin=0.5), validity=standard_validity())
    assert keep.result.terminal_output["final_answer"] == 5
    assert keep.result.terminal_output["phi"]["basis"]["overridden"] is False
    assert switch.result.terminal_output["final_answer"] == 13
    anchor_elsewhere = run_s1s2([13, 5], {5: 0.9, 13: 0.4}, EnergyAnchored(margin=0.5),
                                validity=standard_validity(), anchor_index=1)
    assert anchor_elsewhere.result.terminal_output["selected_from"] == "wm_01.g1"  # flagged anchor, not first id


# ----------------------------------------------------------------------------- math2 "3 of 5"


def test_math2_three_of_five_valid_gives_minus_half_half_zero():
    """Two branches time out; the validity filter merges the 3 valid ones (A, G, X; gold G):
    the 3-way tie goes to A by declared order and Shapley is [-1/2, 1/2, 0]."""
    run = run_s1s2(["A", "G", "X", "G", "G"], None, MajorityVote(),
                   validity=ValidityFilter(required_fields=("final_answer",)), timeouts=(3, 4), max_retries=3)
    res = run.result
    assert res.status == "partial"  # two proposers failed (terminal, never retried)
    for nid in ("prop_03.g0", "prop_04.g0"):
        assert res.graph.nodes[nid].state == "failed" and res.graph.nodes[nid].attempts == 1
    assert run.proposer.calls == {0: 1, 1: 1, 2: 1, 3: 1, 4: 1}
    assert count_events(run.log, run.run_id, EventType.ACTIVITY_RECORDED) == 3  # failures record nothing
    out = res.terminal_output
    assert out["final_answer"] == "A" and out["phi"]["basis"]["decided_by_tie"] is True
    assert out["phi"]["validity"]["excluded"] == {"prop_03.g0": "timed_out", "prop_04.g0": "timed_out"}
    game = phi_game(run.log, run.run_id, "phi.g1", "G")
    assert game.players == ("prop_00.g0", "prop_01.g0", "prop_02.g0")
    report = game.report()
    assert [report["shapley"][p] for p in game.players] == [F(-1, 2), F(1, 2), F(0)]
    assert report["loo"] == {"prop_00.g0": F(1), "prop_01.g0": F(0), "prop_02.g0": F(0)}
    assert (report["n_valid"], report["n_excluded"]) == (3, 2)
    assert report["excluded"] == {"prop_03.g0": "timed_out", "prop_04.g0": "timed_out"}
    assert report["efficiency"] and report["symmetry"] and report["null_player"]


def test_math2_timeout_flag_in_the_output_is_excluded_by_the_filter():
    def propose(request):
        index = request["params"]["index"]
        return {"timed_out": True} if index >= 3 else {"final_answer": ["A", "G", "X"][index]}

    phi = PhiExecutor(MajorityVote(), ValidityFilter(required_fields=("final_answer",), timeout_field="timed_out"))
    log = MemoryLog()
    runner = Runner(log, {"prop": ProposerExecutor(propose), "phi": phi})
    res = runner.run(build_s1s2(5, proposer_kind="prop", verifier_kind=None, selector=phi))
    assert res.status == "completed"
    assert res.terminal_output["phi"]["validity"]["excluded"] == {"prop_03.g0": "timed_out", "prop_04.g0": "timed_out"}
    game = phi_game(log, res.run_id, "phi.g1", "G")
    assert [game.shapley()[p] for p in game.players] == [F(-1, 2), F(1, 2), F(0)]

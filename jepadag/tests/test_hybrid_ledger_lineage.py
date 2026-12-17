"""The verifier ledger with explicit lineages (gap G1-01): an S2 failure must not remove a
proposal from the verifier-absent (S1-only) world, and the legacy computation refuses in
exactly the case in which its number is wrong."""

from __future__ import annotations

import math
import random
from fractions import Fraction as F

import pytest

from jepadag.attribution import verifier_player_game
from jepadag.graph import NodeSpec
from jepadag.hybrid import (
    FallbackAbstained,
    PhiExecutor,
    PhiView,
    UnseparableVerifier,
    ValidityFilter,
    verifier_ledger,
)
from jepadag.log import MemoryLog
from jepadag.runner import Runner, TerminalError
from jepadag.selectors import ArgminEnergy, Candidate, MajorityVote, ThresholdAccept

from ._hybrid_fixtures import EnergyTable, ids, run_s1s2, standard_validity

A, B = 13, 5  # gold is A
NAN = float("nan")


def hero(plans, energies, **kw):
    """A K-branch run whose verifier energy is given per lineage index (NaN = S2 failure)."""
    return run_s1s2(plans, EnergyTable(dict(enumerate(energies)), by="index"), ArgminEnergy(),
                    validity=standard_validity(), **kw)


def ledger(run, gold=A, fallback=None, **kw):
    return verifier_ledger(run.log, run.run_id, run.phi_id, gold, fallback or MajorityVote(), **kw)


def legacy_numbers(run, gold=A):
    """What the ledger computed before lineages: both worlds from the phi's valid inputs."""
    view = PhiView.load(run.log, run.run_id, run.phi_id)
    return verifier_player_game(view.candidates(), view.selector, MajorityVote(), gold)


# ------------------------------------------------------------------ the two planted fixtures


def test_s2_failure_keeps_the_proposal_in_the_s1_only_world_neutral_not_rescued():
    # S1 majority over all five proposals is A (correct).  The S2 call of one A returns NaN.
    run = hero([B, A, A, A, B], [0.9, 0.1, NAN, 0.2, 0.8])
    assert run.result.graph.nodes["wm_02.g1"].state == "failed"
    old = legacy_numbers(run)
    assert (old["v_without_verifier"], old["delta_v"]) == (0, 1)  # the wrong legacy answer: "rescued"
    calls = (run.proposer.total, run.verifier.total)
    led = ledger(run)
    assert led["ledger_mode"] == "lineage"
    assert led["excluded_by_s2"] == {"wm_02.g1": "non_finite_energy"} and led["excluded_by_s1"] == {}
    assert led["v_without_verifier"] == 1 and led["v_full"] == 1
    assert led["delta_v"] == 0 and led["verdict"] == "neutral"
    assert led["players"] == ids("wm", 5, 1) + ["V"]  # the S2-failed lineage is a player
    assert led["lineage"] == {f"wm_{i:02d}.g1": f"prop_{i:02d}.g0" for i in range(5)}
    assert led["excluded"] == {"wm_02.g1": "non_finite_energy"} and led["n_valid"] == 4
    assert all(isinstance(x, F) for x in led["shapley"].values())
    assert sum(led["shapley"].values()) == led["v_full"]
    assert "energy" not in led["fallback_keys"] and "final_answer" in led["fallback_keys"]
    assert (run.proposer.total, run.verifier.total) == calls  # zero executor calls
    with pytest.raises(UnseparableVerifier) as err:
        ledger(run, lineage=False)
    assert err.value.inputs == ("wm_02.g1",)


def test_s2_failure_mirrored_rescued_not_neutral():
    # S1 majority over all five proposals is B (wrong); the S2 call of one B returns NaN.
    run = hero([B, A, A, B, B], [NAN, 0.1, 0.2, 0.8, 0.9])
    old = legacy_numbers(run)
    assert (old["v_without_verifier"], old["delta_v"]) == (1, 0)  # the wrong legacy answer: "neutral"
    led = ledger(run)
    assert led["ledger_mode"] == "lineage" and led["excluded_by_s2"] == {"wm_00.g1": "non_finite_energy"}
    assert (led["v_full"], led["v_without_verifier"]) == (1, 0)
    assert led["delta_v"] == 1 and led["verdict"] == "rescued"
    with pytest.raises(UnseparableVerifier):
        ledger(run, lineage=False)


def test_lineage_game_values_coalition_by_coalition():
    run = hero([B, A, A, A, B], [0.9, 0.1, NAN, 0.2, 0.8])
    game = ledger(run)["game"]
    w = ids("wm", 5, 1)
    # verifier-absent: majority over the PROPOSER outputs of the lineages present
    assert game({w[0], w[2]}) == 0 and game({w[2]}) == 1 and game({w[1], w[2], w[0], w[4]}) == 0
    assert game({w[1], w[2], w[0]}) == 1
    # verifier-present: the S2-failed lineage contributes nothing (its verifier output does not exist)
    assert game({"V", w[2]}) == 0 and game({"V", w[2], w[0]}) == 0 and game({"V", w[2], w[1]}) == 1
    assert game({"V"}) == 0 and game(()) == 0


# ------------------------------------------------------------------------- unchanged cases


def test_without_s2_failures_the_result_equals_the_legacy_computation():
    run = hero([B, A, A, A, B], [0.9, 0.1, 0.3, 0.2, 0.8])
    old = legacy_numbers(run)
    for kwargs in ({}, {"lineage": False}):
        led = ledger(run, **kwargs)
        assert led["ledger_mode"] == "legacy"
        assert led["excluded_by_s1"] == {} and led["excluded_by_s2"] == {}
        for name in ("players", "shapley", "delta_v", "loo", "v_full", "v_without_verifier", "fallback_keys"):
            assert led[name] == old[name], name
        assert led["semantics"] == "pin" and led["separable"] is True


def test_s1_failure_is_not_an_s2_failure_and_stays_legacy():
    run = hero([B, A, A, A, B], [0.9, 0.1, 0.3, 0.2, 0.8], timeouts=(2,))
    assert run.result.graph.nodes["prop_02.g0"].state == "failed"
    old = legacy_numbers(run)
    for kwargs in ({}, {"lineage": False}):
        led = ledger(run, **kwargs)
        assert led["ledger_mode"] == "legacy"
        assert led["excluded_by_s1"] == {"wm_02.g1": "timed_out"} and led["excluded_by_s2"] == {}
        assert led["shapley"] == old["shapley"] and led["delta_v"] == old["delta_v"]


def test_custom_s1_validity_moves_the_s1_s2_boundary():
    run = hero([B, A, A, A, B], [0.9, 0.1, NAN, 0.2, 0.8])
    # an S1 filter under which proposal 2 is itself invalid: the exclusion is then S1's
    strict = ValidityFilter(required_fields=("final_answer", "rationale"))
    # (every proposal lacks "rationale": no S2 failure remains, so the legacy world -- the 4
    # valid verifier outputs -- is computed, not refused)
    led = ledger(run, s1_validity=strict)
    assert led["ledger_mode"] == "legacy"
    assert led["excluded_by_s1"] == {"wm_02.g1": "missing:rationale"} and led["excluded_by_s2"] == {}
    with pytest.raises(TypeError):
        ledger(run, s1_validity={"required_fields": ["final_answer"]})
    with pytest.raises(ValueError):
        ledger(run, lineage=True)


def test_self_consistency_phi_has_no_s2_and_reports_null_origins():
    run = run_s1s2([A, A, B], None, MajorityVote(), timeouts=(2,))
    led = ledger(run)
    assert led["ledger_mode"] == "legacy"
    assert led["lineage"] == {"prop_00.g0": None, "prop_01.g0": None, "prop_02.g0": None}
    assert led["excluded_by_s1"] == {"prop_02.g0": "timed_out"} and led["excluded_by_s2"] == {}


def test_all_s2_calls_failed_the_verifier_broke_a_correct_s1_majority():
    run = hero([A, A, B], [NAN, NAN, NAN])
    assert run.result.graph.nodes[run.result.graph.latest("phi")].state == "failed"
    led = verifier_ledger(run.log, run.run_id, "phi.g2", A, MajorityVote())
    assert led["ledger_mode"] == "lineage" and len(led["excluded_by_s2"]) == 3
    assert (led["v_full"], led["v_without_verifier"], led["verdict"]) == (0, 1, "broke")


def test_quorum_counts_proposals_in_the_s1_world_and_verifier_outputs_in_the_s2_world():
    run = hero([A, A, B, B], [0.1, NAN, 0.5, 0.6], min_valid=3)
    led = ledger(run)
    game, w = led["game"], ids("wm", 4, 1)
    assert led["ledger_mode"] == "lineage"
    assert game({"V", *w}) == 1 and game({"V", w[0], w[1], w[2]}) == 0  # only 2 verifier outputs
    assert game({w[0], w[1], w[2]}) == 1 and game({w[0], w[1]}) == 0  # 3 proposals / 2 proposals


def test_value_ans_in_lineage_mode():
    run = hero([B, A, A, A, B], [0.9, 0.1, NAN, 0.2, 0.8])
    led = ledger(run, gold=None, value="ans")
    assert led["ledger_mode"] == "lineage" and (led["v_full"], led["v_without_verifier"]) == (1, 1)


# ------------------------------------------------------------------------ refusals


def test_fallback_that_abstains_is_a_clear_error_in_both_modes():
    # the fallback reads an S1-written confidence, so it works on proposer outputs too
    abstaining = ThresholdAccept(energy_field="conf", tau=0.0, fallback="abstain")
    plans = [{"final_answer": x, "conf": 0.7} for x in (B, A, A)]
    for energies, mode in (([0.9, 0.1, 0.3], "legacy"), ([0.9, 0.1, NAN], "lineage")):
        run = hero(plans, energies)
        assert ledger(run)["ledger_mode"] == mode
        with pytest.raises(FallbackAbstained, match="always answers"):
            ledger(run, fallback=abstaining)


def _listwise_run(fail_index=None):
    """Judges that read a proposal *and* a shared context node, with no ``proposal`` param."""
    def prop(ctx):
        return {"final_answer": [A, B][ctx.params["i"]]}

    def judge(ctx):
        if ctx.params["i"] == fail_index:
            raise TerminalError("judge refused", reason="judge_refused")
        answer = next(o["final_answer"] for k, o in ctx.inputs.items() if k.startswith("p"))
        return {"final_answer": answer, "energy": 0.1 * (ctx.params["i"] + 1)}

    phi = PhiExecutor(ArgminEnergy(), standard_validity())
    runner = Runner(MemoryLog(), {"prop": prop, "ctx": lambda ctx: {"doc": "x"}, "judge": judge, "phi": phi})
    result = runner.run([
        NodeSpec("c", "ctx"),
        NodeSpec("p0", "prop", params={"i": 0}), NodeSpec("p1", "prop", params={"i": 1}),
        NodeSpec("j0", "judge", inputs=("p0", "c"), params={"i": 0}),
        NodeSpec("j1", "judge", inputs=("p1", "c"), params={"i": 1}),
        NodeSpec("phi", "phi", inputs=("j0", "j1"), params=phi.node_params, allow_failed_inputs=True),
    ])
    return runner, result


def test_unidentifiable_proposal_behind_an_excluded_input_is_refused():
    runner, result = _listwise_run(fail_index=1)
    phi_id = result.graph.latest("phi")
    view = PhiView.load(runner.log, result.run_id, phi_id)
    assert view.lineage() == {"j0.g1": None, "j1.g1": None}
    with pytest.raises(UnseparableVerifier, match="cannot identify") as err:
        verifier_ledger(runner.log, result.run_id, phi_id, A, MajorityVote(), semantics="pin")
    assert err.value.inputs == ("j1.g1",)
    led = verifier_ledger(runner.log, result.run_id, phi_id, A, MajorityVote(), semantics="pin", lineage=False)
    assert led["ledger_mode"] == "legacy" and led["players"] == ["j0.g1", "V"]


# ------------------------------------------------------------------------ property test


@pytest.mark.parametrize("case", range(60))
def test_property_s1_only_world_is_the_fallback_over_all_completed_proposals(case):
    rng = random.Random(1000 + case)
    k = rng.randint(2, 6)
    plans = [rng.choice([A, B, 7]) for _ in range(k)]
    energies = [NAN if rng.random() < 0.35 else rng.choice([0.1, 0.2, 0.3, 0.4]) for _ in range(k)]
    timeouts = tuple(i for i in range(k) if rng.random() < 0.15)
    run = hero(plans, energies, timeouts=timeouts)
    graph = run.result.graph
    completed = [
        Candidate(f"wm_{i:02d}.g1", graph.nodes[f"prop_{i:02d}.g0"].output)
        for i in range(k) if graph.nodes[f"prop_{i:02d}.g0"].state == "completed"
    ]
    s2_failed = {f"wm_{i:02d}.g1" for i in range(k) if i not in timeouts and math.isnan(energies[i])}
    phi_id = graph.latest("phi")
    if not completed:
        with pytest.raises(ValueError, match="no valid contributors"):
            verifier_ledger(run.log, run.run_id, phi_id, A, MajorityVote())
        return
    led = verifier_ledger(run.log, run.run_id, phi_id, A, MajorityVote())
    expected = int(MajorityVote().select(completed).winner == "13")
    assert led["v_without_verifier"] == expected
    assert set(led["excluded_by_s2"]) == s2_failed
    assert set(led["excluded_by_s1"]) == {f"wm_{i:02d}.g1" for i in timeouts}
    assert led["ledger_mode"] == ("lineage" if s2_failed else "legacy")
    assert sum(led["shapley"].values()) == led["v_full"]
    if s2_failed:
        with pytest.raises(UnseparableVerifier):
            verifier_ledger(run.log, run.run_id, phi_id, A, MajorityVote(), lineage=False)

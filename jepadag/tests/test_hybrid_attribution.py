"""Exact attribution read from the log (zero executor calls): the merge game of a stored
phi (:func:`phi_game`) and the verifier as a Shapley player (:func:`verifier_ledger`),
reproducing the planted T2.5 / T2.6 / argmin values end to end through real runs."""

from __future__ import annotations

from fractions import Fraction as F

import pytest

from jepadag.attribution import Game, argmin_closed_form, shapley
from jepadag.audit import numeric_judge
from jepadag.hybrid import phi_game, verifier_ledger
from jepadag.selectors import ArgminEnergy, EnergyAnchored, MajorityVote, MalformedCandidate, SelectorRegistry

from ._hybrid_fixtures import EnergyTable, ids, run_s1s2, standard_validity

WM = ids("wm", 5, 1)


def vector(values, players=WM):
    return [values[p] for p in players]


def ledger_of(run, gold, fallback, **kw):
    return verifier_ledger(run.log, run.run_id, run.phi_id, gold, fallback, **kw)


# ----------------------------------------------------------------------------- T2.5 / T2.6


def test_t25_clean_verifier_player_through_the_log():
    run = run_s1s2([5, 5, 13, 13, 7], {5: 0.9, 13: 0.2, 7: 0.8}, EnergyAnchored(margin=0.5),
                   validity=standard_validity())
    calls = (run.proposer.total, run.verifier.total)
    led = ledger_of(run, 13, MajorityVote())
    assert vector(led["shapley"]) == [F(-3, 20), F(-3, 20), F(13, 30), F(13, 30), F(0)]
    assert led["phi_v"] == F(13, 30) and led["delta_v"] == 1 and led["verdict"] == "rescued"
    assert (led["v_full"], led["v_without_verifier"]) == (1, 0)
    assert led["loo"] == {**{p: F(0) for p in WM}, "V": F(-1)}  # V is the only LOO-decisive player
    # regression: verifier-absent coalitions see neither energy nor score
    assert "energy" not in led["fallback_keys"] and "score" not in led["fallback_keys"]
    assert led["fallback"] == MajorityVote().describe()
    assert led["selector"] == EnergyAnchored(margin=0.5).describe()
    assert (led["n_valid"], led["n_excluded"]) == (5, 0)
    assert (run.proposer.total, run.verifier.total) == calls  # zero executor/model calls


def test_t25_leaky_verifier_writing_score_is_visible_in_the_attribution():
    run = run_s1s2([5, 5, 13, 13, 7], {5: 0.9, 13: 0.2, 7: 0.8}, EnergyAnchored(margin=0.5),
                   validity=standard_validity(), verifier_kwargs={"score_field": "score"})
    assert run.result.outputs["wm_02.g1"]["score"] == -0.2
    leaky = ledger_of(run, 13, MajorityVote(score_field="score"), strip_fields=("energy",))
    assert vector(leaky["shapley"]) == [F(-1, 15), F(-1, 15), F(31, 60), F(31, 60), F(0)]
    assert leaky["phi_v"] == F(1, 10) and leaky["delta_v"] == 0 and "score" in leaky["fallback_keys"]
    # stripping the score as well restores the clean game
    clean = ledger_of(run, 13, MajorityVote(score_field="score"))
    assert vector(clean["shapley"]) == [F(-3, 20), F(-3, 20), F(13, 30), F(13, 30), F(0)]
    assert clean["phi_v"] == F(13, 30)
    with pytest.raises(MalformedCandidate):  # a fallback that needs a stripped field fails closed
        ledger_of(run, 13, ArgminEnergy())


def test_t26_verifier_failure_and_the_margin_control():
    bad = run_s1s2([13, 13, 13, 5, 7], {13: 0.8, 5: 0.5, 7: 0.1}, EnergyAnchored(margin=0.5),
                   validity=standard_validity())
    assert bad.result.terminal_output["final_answer"] == 7
    led = ledger_of(bad, 13, MajorityVote())
    assert vector(led["shapley"]) == [F(3, 10), F(3, 10), F(3, 10), F(0), F(-9, 20)]
    assert led["phi_v"] == F(-9, 20) and led["delta_v"] == -1 and led["verdict"] == "broke"
    control = run_s1s2([13, 13, 13, 5, 7], {13: 0.3, 5: 0.5, 7: 0.1}, EnergyAnchored(margin=0.5),
                       validity=standard_validity())
    led = ledger_of(control, 13, MajorityVote())
    assert vector(led["shapley"]) == [F(1, 3), F(1, 3), F(1, 3), F(0), F(0)]
    assert led["phi_v"] == 0 and led["verdict"] == "neutral"


def test_argmin_verifier_player_rankings_from_the_explainer():
    rank = EnergyTable({3: 0.1, 4: 0.2, 0: 0.3, 1: 0.4, 2: 0.5}, by="index")
    dil = run_s1s2([17, 17, 17, 42, 42], rank, ArgminEnergy(), validity=standard_validity())
    led = ledger_of(dil, 42, MajorityVote())
    assert vector(led["shapley"]) == [F(-1, 10), F(-1, 10), F(-1, 10), F(23, 60), F(23, 60)]
    assert led["phi_v"] == F(8, 15)
    over = EnergyTable({3: 0.1, 0: 0.2, 1: 0.3, 2: 0.4, 4: 0.5}, by="index")
    vote_ok = run_s1s2([42, 42, 42, 17, 9], over, ArgminEnergy(), validity=standard_validity())
    led = ledger_of(vote_ok, 42, MajorityVote())
    assert vector(led["shapley"]) == [F(3, 10), F(3, 10), F(3, 10), F(-9, 20), F(0)]
    assert led["phi_v"] == F(-9, 20) and led["delta_v"] == -1


# ----------------------------------------------------------------------------- phi_game


def test_phi_game_under_argmin_matches_the_closed_form():
    ranking = [2, 4, 0, 1, 3]  # best first
    rank = EnergyTable({b: 0.1 * (r + 1) for r, b in enumerate(ranking)}, by="index")
    plans = [5, 5, 13, 13, 7]
    run = run_s1s2(plans, rank, ArgminEnergy(), validity=standard_validity())
    game = phi_game(run.log, run.run_id, run.phi_id, 13)
    values = game.shapley()
    assert vector(values) == [F(-1, 20), F(-1, 20), F(19, 20), F(1, 5), F(-1, 20)]
    closed = argmin_closed_form([int(plans[b] == 13) for b in ranking])
    assert [values[WM[b]] for b in ranking] == closed


def test_phi_game_value_ans_and_report():
    run = run_s1s2([5, 5, 13, 13, 7], None, MajorityVote())
    players = ids("prop", 5, 0)
    ans = phi_game(run.log, run.run_id, "phi.g1", value="ans")
    assert vector(ans.shapley(), players) == [F(2, 3), F(2, 3), F(-1, 6), F(-1, 6), F(0)]
    corr = phi_game(run.log, run.run_id, "phi.g1", 13, registry=SelectorRegistry([MajorityVote()]))
    report = corr.report()
    assert vector(report["shapley"], players) == [F(-5, 12), F(-5, 12), F(5, 12), F(5, 12), F(0)]
    assert report["v_full"] == 0 and report["efficiency"] and report["null_player"]
    assert report["symmetric_pairs"] == [("prop_00.g0", "prop_01.g0"), ("prop_02.g0", "prop_03.g0")]
    assert report["null_players"] == ["prop_04.g0"]
    assert report["selector"]["name"] == "majority_vote" and report["value"] == "corr"
    assert corr(frozenset()) == 0 and corr(["prop_02.g0"]) == 1
    with pytest.raises(ValueError):
        corr(["prop_09.g0"])
    with pytest.raises(ValueError):
        phi_game(run.log, run.run_id, "phi.g1")  # 'corr' needs gold


def test_phi_game_uses_the_judge_for_correctness():
    run = run_s1s2(["18.90", "18.90", "7"], None, MajorityVote())
    assert phi_game(run.log, run.run_id, "phi.g1", "18.9")(ids("prop", 3, 0)) == 0
    assert phi_game(run.log, run.run_id, "phi.g1", "18.9", judge=numeric_judge)(ids("prop", 3, 0)) == 1


def test_phi_game_and_ledger_respect_the_quorum():
    run = run_s1s2([5, 5, 13, 13, 7], {5: 0.9, 13: 0.2, 7: 0.8}, EnergyAnchored(margin=0.5),
                   validity=standard_validity(), min_valid=2)
    game = phi_game(run.log, run.run_id, run.phi_id, 13)
    assert game(["wm_02.g1"]) == 0  # a single contributor is below quorum: the merge fails closed
    assert game(["wm_02.g1", "wm_04.g1"]) == 1
    led = ledger_of(run, 13, MajorityVote())
    base = ledger_of(run_s1s2([5, 5, 13, 13, 7], {5: 0.9, 13: 0.2, 7: 0.8}, EnergyAnchored(margin=0.5),
                              validity=standard_validity()), 13, MajorityVote())["game"]
    players = tuple(WM) + ("V",)
    expected = shapley(players, lambda s: 0 if len(s - {"V"}) < 2 else base(s))
    assert led["shapley"] == expected and isinstance(led["game"], Game)
    assert sum(led["shapley"].values()) == led["v_full"] == 1

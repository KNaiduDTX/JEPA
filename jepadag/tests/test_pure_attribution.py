"""Tests for jepadag.attribution: exact Shapley / LOO / axioms / closed form / verifier game."""

from __future__ import annotations

from fractions import Fraction as F
from itertools import product

import pytest

from jepadag.attribution import (
    Game,
    argmin_closed_form,
    check_axioms,
    efficiency_ok,
    game_from_selector,
    help_hurt,
    loo,
    net_identity_check,
    null_player_ok,
    null_players,
    rank_game,
    shapley,
    symmetric_pairs,
    symmetry_ok,
    verifier_player_game,
)
from jepadag.selectors import (
    ArgminEnergy,
    Candidate,
    EnergyAnchored,
    EnergyTieBreakMajority,
    MajorityVote,
    MalformedCandidate,
)


def cands(answers, extra=None):
    """Candidates ``b0..`` (natural order = position) with ``final_answer``."""
    return [Candidate(f"b{i}", {"final_answer": a, **(extra(i, a) if extra else {})})
            for i, a in enumerate(answers)]


def vector(values, players):
    return [values[p] for p in players]


def energy_pool(answers, energy_by_answer, *, anchor=0, leak_score=False):
    """Plans with per-answer energies; candidate ``anchor`` is flagged; optional score=-E."""
    def extra(i, a):
        out = {"energy": energy_by_answer[a]}
        if leak_score:
            out["score"] = -energy_by_answer[a]
        if i == anchor:
            out["anchor"] = True
        return out
    return cands(answers, extra)


def ranked_pool(answers, ranking):
    """Plans whose energies realize ``ranking`` (list of branch indices, best first)."""
    energy = {b: (r + 1) / 10 for r, b in enumerate(ranking)}
    return cands(answers, lambda i, a: {"energy": energy[i]})


# ------------------------------------------------------------ planted majority cases

PLANTED = [
    # answers, gold, phi(v_corr), phi(v_ans) or None
    ([17, 17, 17, 42, 42], 42, [F(-1, 5)] * 3 + [F(3, 10)] * 2, [F(2, 5)] * 3 + [F(-1, 10)] * 2),
    ([42, 42, 42, 17, 9], 42, [F(1, 3)] * 3 + [F(0), F(0)], [F(1, 3)] * 3 + [F(0), F(0)]),
    ([5, 5, 13, 13, 7], 13, [F(-5, 12)] * 2 + [F(5, 12)] * 2 + [F(0)],
     [F(2, 3)] * 2 + [F(-1, 6)] * 2 + [F(0)]),
    ([42, 42, 17, 17, 17], 42, [F(1, 2)] * 2 + [F(-1, 3)] * 3, None),
    ([17, 42, 42, 17, 9], 42, [F(-7, 12), F(5, 12), F(5, 12), F(-1, 4), F(0)], None),
]


@pytest.mark.parametrize("answers,gold,want_corr,want_ans", PLANTED)
def test_planted_majority_shapley_exact_with_axioms(answers, gold, want_corr, want_ans):
    pool = cands(answers)
    game = game_from_selector(pool, MajorityVote(), gold, "corr")
    players = list(game.players)
    phi = game.shapley()
    assert vector(phi, players) == want_corr
    assert all(isinstance(x, F) for x in phi.values())
    assert sum(phi.values()) == game(game.grand)  # efficiency, v(empty) = 0
    report = game.axioms(phi)
    assert report["efficiency"] and report["symmetry"] and report["null_player"]
    for i, j in symmetric_pairs(players, game):  # symmetry in AXIOM form
        assert phi[i] == phi[j]
    for i in null_players(players, game):
        assert phi[i] == 0
    if want_ans is not None:
        game_ans = game_from_selector(pool, MajorityVote(), value="ans")
        phi_ans = game_ans.shapley()
        assert vector(phi_ans, players) == want_ans and sum(phi_ans.values()) == 1


def test_relabelled_hero_majority_is_correct():
    game = game_from_selector(cands([13, 13, 5, 5, 7]), MajorityVote(), 13)
    assert game(game.grand) == 1
    assert MajorityVote().select(cands([13, 13, 5, 5, 7])).winner == "13"


def test_same_answer_does_not_imply_axiom_symmetry():
    game = game_from_selector(cands([17, 42, 42, 17, 9]), MajorityVote(), 42)
    pairs = symmetric_pairs(game.players, game)
    assert ("b1", "b2") in pairs
    assert ("b0", "b3") not in pairs  # both answer 17, but positional tie-breaks differ
    phi = game.shapley()
    assert phi["b0"] != phi["b3"]
    assert null_players(game.players, game) == ["b4"]
    assert symmetry_ok(game.players, game, phi) and null_player_ok(game.players, game, phi)
    assert not symmetry_ok(game.players, game, {**phi, "b2": phi["b2"] + 1})
    assert not efficiency_ok(game.players, game, {**phi, "b4": F(1, 7)})


def test_loo_certificate_and_label_sensitivity():
    for answers, want_loo, want_sh in [
        (["A", "G", "X"], {"b0": 1, "b1": 0, "b2": 0}, [F(-1, 2), F(1, 2), F(0)]),
        (["A", "X", "G"], {"b0": 0, "b1": 0, "b2": 0}, [F(-1, 6), F(-1, 6), F(1, 3)]),
    ]:
        game = game_from_selector(cands(answers), MajorityVote(), "G")
        assert game.loo() == want_loo == loo(game.players, game)
        assert vector(shapley(game.players, game), game.players) == want_sh


# ------------------------------------------------------------ argmin closed form


def test_argmin_closed_form_equals_brute_force_for_all_binary_c():
    checked = 0
    for k in range(1, 7):
        for c in product([0, 1], repeat=k):
            closed = argmin_closed_form(c)
            brute = rank_game(c).shapley()
            assert closed == [brute[r] for r in range(1, k + 1)], c
            assert sum(closed) == c[0]
            checked += 1
    assert checked == sum(2 ** k for k in range(1, 7)) == 126


def test_argmin_closed_form_signature_and_linearity():
    # exactly one correct branch at rank r gets 1/r; better-ranked wrong ones -1/(r(r-1))
    assert argmin_closed_form([0, 0, 1, 0]) == [F(-1, 6), F(-1, 6), F(1, 3), F(0)]
    assert argmin_closed_form([1, 0, 0, 0, 0]) == [F(1), F(0), F(0), F(0), F(0)]
    assert argmin_closed_form([]) == []
    general = [F(1, 2), F(-3), F(2, 7)]
    brute = rank_game(general).shapley()
    assert argmin_closed_form(general) == [brute[r] for r in (1, 2, 3)]
    with pytest.raises(TypeError):
        argmin_closed_form([0.5, 1])


@pytest.mark.parametrize("answers,gold,ranking,want", [
    ([17, 17, 17, 42, 42], 42, [3, 4, 0, 1, 2], [F(0), F(0), F(0), F(1, 2), F(1, 2)]),
    ([17, 17, 17, 42, 42], 42, [0, 3, 4, 1, 2], [F(-2, 3), F(0), F(0), F(1, 3), F(1, 3)]),
    (["A", "G", "X"], "G", [0, 1, 2], [F(-1, 2), F(1, 2), F(0)]),
    (["A", "G", "X"], "G", [1, 0, 2], [F(0), F(1), F(0)]),
    ([5, 5, 13, 13, 7], 13, [2, 4, 0, 1, 3], [F(-1, 20), F(-1, 20), F(19, 20), F(1, 5), F(-1, 20)]),
])
def test_argmin_selector_game_matches_closed_form(answers, gold, ranking, want):
    pool = ranked_pool(answers, ranking)
    game = game_from_selector(pool, ArgminEnergy(), gold)
    phi = game.shapley()
    assert vector(phi, game.players) == want
    correct_by_rank = [int(str(answers[b]) == str(gold)) for b in ranking]
    closed = argmin_closed_form(correct_by_rank)
    assert [phi[f"b{b}"] for b in ranking] == closed


# ------------------------------------------------------------ verifier as a player


def _vec(result):
    return [result["shapley"][p] for p in result["players"]]


def test_t25_clean_verifier_game():
    pool = energy_pool([5, 5, 13, 13, 7], {5: 0.9, 13: 0.2, 7: 0.8}, leak_score=True)
    res = verifier_player_game(pool, EnergyAnchored(margin=0.5), MajorityVote(score_field=None), 13)
    assert res["players"] == ["b0", "b1", "b2", "b3", "b4", "V"]
    assert _vec(res) == [F(-3, 20), F(-3, 20), F(13, 30), F(13, 30), F(0), F(13, 30)]
    assert res["v_full"] == 1 and res["v_without_verifier"] == 0 and res["delta_v"] == 1
    # V is the only LOO-decisive player
    assert res["loo"] == {"b0": 0, "b1": 0, "b2": 0, "b3": 0, "b4": 0, "V": -1}
    # regression: verifier-absent coalitions never see energy or score
    assert "energy" not in res["fallback_keys"] and "score" not in res["fallback_keys"]
    assert res["game"].axioms()["efficiency"]


def test_t25_leaky_verifier_game_two_ways():
    want = [F(-1, 15), F(-1, 15), F(31, 60), F(31, 60), F(0), F(1, 10)]
    leaky_pool = energy_pool([5, 5, 13, 13, 7], {5: 0.9, 13: 0.2, 7: 0.8}, leak_score=True)
    # (a) fallback majority reads score = -E, which was not stripped
    res = verifier_player_game(leaky_pool, EnergyAnchored(margin=0.5),
                               MajorityVote(score_field="score"), 13, strip_fields=("energy",))
    assert _vec(res) == want and res["delta_v"] == 0 and res["v_without_verifier"] == 1
    assert "score" in res["fallback_keys"]
    assert all(v == 0 for v in res["loo"].values())  # no one is LOO-decisive
    # (b) fallback is the energy tie-break majority and nothing is stripped
    pool = energy_pool([5, 5, 13, 13, 7], {5: 0.9, 13: 0.2, 7: 0.8})
    res_b = verifier_player_game(pool, EnergyAnchored(margin=0.5), EnergyTieBreakMajority(), 13,
                                 strip_fields=())
    assert _vec(res_b) == want
    # default stripping neutralizes a score-reading fallback: back to the clean vector
    res_c = verifier_player_game(leaky_pool, EnergyAnchored(margin=0.5),
                                 MajorityVote(score_field="score"), 13)
    assert _vec(res_c) == [F(-3, 20), F(-3, 20), F(13, 30), F(13, 30), F(0), F(13, 30)]


def test_t26_verifier_failure_and_margin_control():
    clean = verifier_player_game(energy_pool([13, 13, 13, 5, 7], {13: 0.8, 5: 0.5, 7: 0.1}),
                                 EnergyAnchored(margin=0.5), MajorityVote(), 13)
    assert _vec(clean) == [F(3, 10), F(3, 10), F(3, 10), F(0), F(-9, 20), F(-9, 20)]
    assert clean["v_full"] == 0 and clean["v_without_verifier"] == 1 and clean["delta_v"] == -1
    leaky = verifier_player_game(
        energy_pool([13, 13, 13, 5, 7], {13: 0.8, 5: 0.5, 7: 0.1}, leak_score=True),
        EnergyAnchored(margin=0.5), MajorityVote(score_field="score"), 13, strip_fields=("energy",))
    assert _vec(leaky) == [F(19, 60), F(19, 60), F(19, 60), F(-1, 10), F(-11, 20), F(-3, 10)]
    control = verifier_player_game(energy_pool([13, 13, 13, 5, 7], {13: 0.3, 5: 0.5, 7: 0.1}),
                                   EnergyAnchored(margin=0.5), MajorityVote(), 13)
    assert _vec(control) == [F(1, 3), F(1, 3), F(1, 3), F(0), F(0), F(0)]
    assert control["delta_v"] == 0


@pytest.mark.parametrize("answers,gold,ranking,want", [
    ([17, 17, 17, 42, 42], 42, [3, 4, 0, 1, 2],
     [F(-1, 10), F(-1, 10), F(-1, 10), F(23, 60), F(23, 60), F(8, 15)]),
    ([17, 17, 17, 42, 42], 42, [3, 0, 1, 2, 4],
     [F(-7, 60), F(-7, 60), F(-7, 60), F(7, 10), F(1, 4), F(2, 5)]),
    ([42, 42, 42, 17, 9], 42, [3, 0, 1, 2, 4],
     [F(3, 10), F(3, 10), F(3, 10), F(-9, 20), F(0), F(-9, 20)]),
    ([5, 5, 13, 13, 7], 13, [2, 3, 0, 1, 4],
     [F(-3, 20), F(-3, 20), F(13, 30), F(13, 30), F(0), F(13, 30)]),
])
def test_argmin_verifier_games_with_explicit_rankings(answers, gold, ranking, want):
    res = verifier_player_game(ranked_pool(answers, ranking), ArgminEnergy(), MajorityVote(), gold)
    assert _vec(res) == want
    assert sum(res["shapley"].values()) == res["v_full"]


def test_dilution_rescue_ledger_8_15():
    res = verifier_player_game(ranked_pool([17, 17, 17, 42, 42], [3, 4, 0, 1, 2]),
                               ArgminEnergy(), MajorityVote(score_field=None), 42)
    assert res["shapley"]["V"] == F(8, 15)
    assert [res["shapley"][f"b{i}"] for i in range(5)] == [F(-1, 10)] * 3 + [F(23, 60)] * 2
    assert res["delta_v"] == 1 and res["loo"]["V"] == -1


def test_verifier_game_fail_closed_and_validation():
    pool = energy_pool([5, 5, 13], {5: 0.9, 13: 0.2})
    with pytest.raises(MalformedCandidate):  # fallback needs a stripped field -> refuse
        verifier_player_game(pool, EnergyAnchored(), ArgminEnergy(), 13)
    with pytest.raises(ValueError):
        verifier_player_game(pool, EnergyAnchored(), MajorityVote(), 13, verifier="b0")
    with pytest.raises(ValueError):
        verifier_player_game(pool, EnergyAnchored(), MajorityVote(key="answer"), 13)
    with pytest.raises(TypeError):
        verifier_player_game(pool, EnergyAnchored(), MajorityVote(), 13, strip_fields="energy")
    ans = verifier_player_game(pool, EnergyAnchored(margin=0.5), MajorityVote(), None, value="ans")
    assert sum(ans["shapley"].values()) == 1


def test_game_from_selector_with_judge_and_validation():
    pool = cands(["18.90", "7", "7"])
    judge = lambda a, b: a.strip() == b.strip() or (a.replace("0", "") == b.replace("0", ""))  # noqa: E731
    game = game_from_selector(pool, MajorityVote(), "18.9", judge=judge)
    assert game(["b0"]) == 1 and game(game.grand) == 0
    with pytest.raises(ValueError):
        game_from_selector(pool, MajorityVote(), None)
    with pytest.raises(ValueError):
        game_from_selector(pool, MajorityVote(), "7", value="bogus")
    with pytest.raises(ValueError):
        game(["nope"])


# ------------------------------------------------------------ Shapley mechanics


def test_shapley_validation_and_exactness():
    assert shapley([], lambda s: 0) == {}
    with pytest.raises(TypeError):
        shapley(["a", "b"], lambda s: 0.5 * len(s))
    with pytest.raises(ValueError):
        shapley(["a", "a"], lambda s: len(s))
    with pytest.raises(ValueError):
        shapley(list(range(5)), lambda s: len(s), max_players=4)
    glove = {"L1", "L2", "R"}
    v = lambda s: int("R" in s and bool(s & {"L1", "L2"}))  # noqa: E731
    phi = shapley(sorted(glove), v)
    assert phi == {"L1": F(1, 6), "L2": F(1, 6), "R": F(2, 3)}
    axioms = check_axioms(sorted(glove), v)
    assert axioms["efficiency"] and axioms["symmetry"] and axioms["null_player"]
    assert axioms["symmetric_pairs"] == [("L1", "L2")] and axioms["null_players"] == []
    shifted = shapley(["a"], lambda s: 5 if s else 2)  # v(empty) is evaluated, not assumed 0
    assert shifted == {"a": F(3)}
    game = Game(["x", "y"], lambda s: F(len(s), 3))
    assert game.shapley() == {"x": F(1, 3), "y": F(1, 3)}


# ------------------------------------------------------------ help/hurt ledger


def test_help_hurt_outcomes():
    h = help_hurt(True, [True, False, False])
    assert h.outcome == "help" and h.net == F(2, 3) and h.branch_accuracy == F(1, 3)
    hurt = help_hurt(False, [False, True, False, False, False])
    assert hurt.outcome == "hurt" and hurt.net == F(-1, 5) and hurt.n_correct_branches == 1
    assert help_hurt(True, [True, True]).outcome == "neutral"
    assert help_hurt(False, [False, False]).outcome == "neutral"
    with pytest.raises(ValueError):
        help_hurt(True, [])
    with pytest.raises(TypeError):
        help_hurt(1.0, [True])  # type: ignore[arg-type]


def test_net_identity_exact():
    runs = [(True, [True, False, False, True, False]), (False, [False, True, False, True, False]),
            (True, [True] * 5), (False, [False] * 5), (True, [False, False, True])]
    report = net_identity_check(runs)
    assert report["ok"] and report["net"] == report["net_from_ledger"]
    assert report["help"] == 2 and report["hurt"] == 1 and report["neutral"] == 2
    assert report["merge_accuracy"] == F(3, 5)
    assert report["branch_accuracy"] == (F(2, 5) + F(2, 5) + 1 + 0 + F(1, 3)) / 5
    with pytest.raises(ValueError):
        net_identity_check([])
    with pytest.raises(TypeError):
        net_identity_check([help_hurt(True, [True])])

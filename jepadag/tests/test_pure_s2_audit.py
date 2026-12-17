"""S2 failure taxonomy for energy-ranked merges (audit.classify_s2_failure): exact, from
recorded energies, zero model calls."""

from __future__ import annotations

import json
import random
from fractions import Fraction

import pytest

from jepadag.adapters.intact import GuardedSelect
from jepadag.audit import S2_FAILURE_KINDS, classify_s2_failure, numeric_judge
from jepadag.selectors import (
    ArgminEnergy,
    Candidate,
    EnergyAnchored,
    FirstAccept,
    MajorityVote,
    MalformedCandidate,
    ThresholdAccept,
)


def pool(answers, energies, anchor=0):
    return [Candidate(f"b{i}", {"final_answer": a, "energy": e,
                                **({"anchor": True} if i == anchor else {})})
            for i, (a, e) in enumerate(zip(answers, energies))]


def brute_rank(cands, target, tie_break="lowest_order"):
    """1 + number of candidates the energy comparison puts strictly before ``target``."""
    index = {c.id: i for i, c in enumerate(cands)}
    sign = 1 if tie_break == "lowest_order" else -1
    energy = {c.id: c.output["energy"] for c in cands}
    return 1 + sum(1 for c in cands
                   if (energy[c.id], sign * index[c.id]) < (energy[target], sign * index[target]))


T26 = pool([13, 13, 13, 5, 7], [0.8, 0.8, 0.8, 0.5, 0.1])


def test_planted_t26_verifier_failure_is_a_mis_rank_with_the_brute_force_rank():
    selector = EnergyAnchored(margin=0.5)
    report = classify_s2_failure(T26, selector, 13)
    assert report["kind"] == "mis_rank" and report["kind"] in S2_FAILURE_KINDS
    assert report["selected_id"] == "b4" and report["selected_correct"] is False
    assert report["gold_present"] and report["correct_ids"] == ["b0", "b1", "b2"]
    assert report["best_correct_id"] == "b0"
    assert report["best_correct_rank"] == brute_rank(T26, "b0") == 3
    assert report["best_correct_energy"] == 0.8 and report["selected_rank"] == 1
    assert report["ranking"] == ["b4", "b3", "b0", "b1", "b2"]
    # the verifier broke a correct anchor: the override passed the exact margin test
    assert report["anchor"] == "b0" and report["anchor_correct"] is True and report["overridden"]
    assert report["margin_test"] == {"lhs": 0.1, "threshold": str(Fraction(0.8) - Fraction(0.5))}
    assert Fraction(0.1) < Fraction(report["margin_test"]["threshold"])
    assert report["selector_identity"] == selector.identity and report["n_candidates"] == 5
    json.dumps(report, allow_nan=False)
    # the T2.6 control (anchor energy 0.3): 0.1 < 0.3 - 0.5 is False, the anchor survives
    control = classify_s2_failure(pool([13, 13, 13, 5, 7], [0.3, 0.3, 0.3, 0.5, 0.1]), selector, 13)
    assert control["kind"] == "none" and control["selected_id"] == "b0"
    assert control["selected_correct"] and not control["overridden"]
    assert control["best_correct_rank"] == 2  # still out-ranked by the wrong b4, but guarded
    # plain argmin on the same pool: the same mis-rank
    argmin = classify_s2_failure(T26, ArgminEnergy(), 13)
    assert argmin["kind"] == "mis_rank" and argmin["best_correct_rank"] == 3
    assert "anchor" not in argmin


def test_margin_blocked_rescue_and_anchor_retained_although_wrong():
    # anchor wrong at 0.5; the correct alternative at 0.3 is better but not by the margin
    blocked = pool(["5", "13", "7"], [0.5, 0.3, 0.9])
    report = classify_s2_failure(blocked, EnergyAnchored(margin=0.5), "13")
    assert report["kind"] == "margin_blocked"
    assert report["selected_id"] == "b0" and not report["overridden"] and not report["anchor_correct"]
    assert report["best_alternative"] == "b1" and report["best_correct_rank"] == 1
    assert EnergyAnchored(margin=0.0).select(blocked).chosen_id == "b1"  # margin 0 rescues
    assert classify_s2_failure(blocked, EnergyAnchored(margin=0.0), "13")["kind"] == "none"
    # exact boundary: 0.4 < 0.9 - 0.5 is False -> blocked by the margin, not by rounding
    edge = pool(["5", "13"], [0.9, 0.4])
    assert classify_s2_failure(edge, EnergyAnchored(margin=0.5), "13")["kind"] == "margin_blocked"
    # anchor wrong and the correct alternative has a HIGHER energy: no margin would rescue
    retained = pool(["5", "13", "7"], [0.2, 0.6, 0.9])
    report = classify_s2_failure(retained, EnergyAnchored(margin=0.5), "13")
    assert report["kind"] == "anchor_retained_wrong" and report["best_correct_rank"] == 2
    assert classify_s2_failure(retained, GuardedSelect(key="final_answer"), "13")["kind"] \
        == "anchor_retained_wrong"
    # a correct alternative inside the margin band, but a wrong one is lower still:
    # margin 0 would select the wrong one, so this is not a margin-blocked rescue
    shadowed = pool(["5", "13", "7"], [0.5, 0.4, 0.3])
    report = classify_s2_failure(shadowed, EnergyAnchored(margin=0.5), "13")
    assert report["kind"] == "anchor_retained_wrong" and report["best_alternative"] == "b2"
    assert EnergyAnchored(margin=0.0).select(shadowed).chosen_id == "b2"
    # equal energy does not beat the anchor even at margin 0
    equal = pool(["5", "13"], [0.4, 0.4])
    assert classify_s2_failure(equal, EnergyAnchored(), "13")["kind"] == "anchor_retained_wrong"


def test_none_no_correct_and_abstained():
    good = pool(["13", "5", "7"], [0.1, 0.5, 0.9])
    for selector in (ArgminEnergy(), EnergyAnchored(), ThresholdAccept(tau=0.2)):
        report = classify_s2_failure(good, selector, "13")
        assert report["kind"] == "none" and report["selected_correct"] and report["selected_id"] == "b0"
        assert report["best_correct_rank"] == 1
    for selector in (ArgminEnergy(), EnergyAnchored(margin=0.2), ThresholdAccept(tau=0.2)):
        report = classify_s2_failure(good, selector, "42")
        assert report["kind"] == "no_correct" and not report["gold_present"]
        assert report["correct_ids"] == [] and report["best_correct_id"] is None
        assert report["best_correct_rank"] is None and report["best_correct_energy"] is None
    abstain = ThresholdAccept(tau=0.05, fallback="abstain")
    report = classify_s2_failure(good, abstain, "13")
    assert report["kind"] == "abstained" and report["selected_id"] is None
    assert report["reason"] == "no_acceptable_candidate" and report["gold_present"]
    assert report["selected_correct"] is False and report["selected_rank"] is None
    assert report["accepted"] is False and report["fallback_used"] and report["tau"] == 0.05
    assert classify_s2_failure(good, abstain, "42")["kind"] == "abstained"
    json.dumps(report, allow_nan=False)


def test_threshold_accept_failures():
    cands = pool(["5", "13", "7"], [0.6, 0.5, 0.4], anchor=0)
    accepted_wrong = classify_s2_failure(cands, ThresholdAccept(tau=0.45), "13")
    assert accepted_wrong["kind"] == "mis_rank" and accepted_wrong["accepted"] is True
    assert accepted_wrong["best_correct_rank"] == 2 and accepted_wrong["selected_id"] == "b2"
    fallback_wrong = classify_s2_failure(cands, ThresholdAccept(tau=0.1), "13")
    assert fallback_wrong["kind"] == "mis_rank" and fallback_wrong["fallback_used"] is True
    anchored = classify_s2_failure(cands, ThresholdAccept(tau=0.1, fallback="anchor"), "13")
    assert anchored["kind"] == "anchor_retained_wrong" and anchored["selected_id"] == "b0"
    ok = classify_s2_failure(cands, ThresholdAccept(tau=0.1, fallback="anchor"), "5")
    assert ok["kind"] == "none"


def test_argmin_mis_rank_depth_equals_brute_force_on_random_pools():
    rng = random.Random(14)
    kinds = set()
    for _ in range(400):
        k = rng.randint(1, 8)
        answers = [rng.choice(["13", "5", "7"]) for _ in range(k)]
        energies = [rng.choice([0.1, 0.2, 0.3, 0.9 - 0.5]) for _ in range(k)]
        cands = pool(answers, energies, anchor=rng.randrange(k))
        tie_break = rng.choice(["lowest_order", "highest_order"])
        selector = rng.choice([ArgminEnergy(tie_break=tie_break),
                               EnergyAnchored(margin=rng.choice([0.0, 0.1, 0.25]), tie_break=tie_break),
                               EnergyAnchored(margin=0.1, anchor_by="content", tie_break=tie_break)])
        report = classify_s2_failure(cands, selector, "13")
        kinds.add(report["kind"])
        selected = selector.select(cands)
        assert report["selected_id"] == selected.chosen_id
        correct = [c.id for c in cands if c.output["final_answer"] == "13"]
        assert report["correct_ids"] == correct
        if correct:
            ranks = {cid: brute_rank(cands, cid, tie_break) for cid in correct}
            assert report["best_correct_rank"] == min(ranks.values())
            assert ranks[report["best_correct_id"]] == report["best_correct_rank"]
        assert sorted(report["ranking"]) == sorted(c.id for c in cands)
        assert (report["kind"] == "none") == (selected.winner == "13")
        assert (report["kind"] == "no_correct") == (not correct)
        if isinstance(selector, ArgminEnergy):
            assert report["kind"] in ("none", "no_correct", "mis_rank")
            if report["kind"] == "mis_rank":
                assert report["best_correct_rank"] > 1 and report["selected_rank"] == 1
        elif report["kind"] in ("margin_blocked", "anchor_retained_wrong"):
            assert not report["overridden"] and not report["anchor_correct"]
            params = {**selector.params, "margin": 0.0}
            margin_free = type(selector)(**params).select(cands)
            # margin_blocked iff the same policy at margin 0 would have been correct
            assert (report["kind"] == "margin_blocked") == (margin_free.winner == "13")
        elif report["kind"] == "mis_rank":
            assert report["overridden"]
    assert kinds == {"none", "no_correct", "mis_rank", "margin_blocked", "anchor_retained_wrong"}


def test_judge_and_normalization_decide_correctness():
    cands = pool(["18.90", "7"], [0.5, 0.1])
    assert classify_s2_failure(cands, ArgminEnergy(), "18.9")["kind"] == "no_correct"
    judged = classify_s2_failure(cands, ArgminEnergy(), "18.9", judge=numeric_judge)
    assert judged["kind"] == "mis_rank" and judged["correct_ids"] == ["b0"]
    assert classify_s2_failure(cands, ArgminEnergy(norm="numeric"), "18.9")["kind"] == "mis_rank"
    ints = pool([13, 7], [0.1, 0.5])
    assert classify_s2_failure(ints, ArgminEnergy(), "13")["kind"] == "none"  # 13 ~ "13" as text


def test_unsupported_selectors_and_bad_input_are_refused():
    cands = pool(["13", "5"], [0.1, 0.5])
    for selector in (MajorityVote(), FirstAccept(tau=0.3)):
        with pytest.raises(ValueError, match="supports ArgminEnergy"):
            classify_s2_failure(cands, selector, "13")
    with pytest.raises(ValueError, match="gold"):
        classify_s2_failure(cands, ArgminEnergy(), None)
    with pytest.raises(MalformedCandidate):
        classify_s2_failure([Candidate("x", {"final_answer": "13"})], ArgminEnergy(), "13")
    # order independence
    a = classify_s2_failure(T26, EnergyAnchored(margin=0.5), 13)
    b = classify_s2_failure(T26[::-1], EnergyAnchored(margin=0.5), 13)
    assert a == b

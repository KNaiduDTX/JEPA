"""Regression tests for the dilution audit (adversarial review).

``strict_plurality`` must mean what it says -- a wrong answer strictly out-voted gold.  A
dilution in which gold strictly out-voted every wrong answer (only possible under a
non-voting selector: argmin, anchored, greedy) is ``policy_override``, and it is counted
among the dilutions (so ``tie_share`` keeps its denominator).
"""

from __future__ import annotations

from fractions import Fraction as F
from itertools import product

from jepadag.audit import DILUTION_KINDS, audit_runs, classify_dilution
from jepadag.selectors import ArgminEnergy, EnergyAnchored, GreedyAnchored, MajorityVote


def test_argmin_dilution_with_gold_majority_is_a_policy_override():
    branches = [{"answer": 42, "energy": 0.5}, {"answer": 42, "energy": 0.6},
                {"answer": 42, "energy": 0.7}, {"answer": 17, "energy": 0.1}]
    r = classify_dilution(branches, 42, selector=ArgminEnergy(key="answer"))
    assert r.kind == "policy_override" and r.is_dilution
    assert (r.gold_count, r.max_wrong_count) == (3, 1) and r.merged_answer == "17"


def test_anchored_dilution_with_gold_majority_is_a_policy_override():
    branches = [{"answer": 9, "energy": 0.4, "anchor": True},
                {"answer": 42, "energy": 0.3}, {"answer": 42, "energy": 0.35}]
    r = classify_dilution(branches, 42, selector=EnergyAnchored(key="answer", margin=0.5))
    assert r.kind == "policy_override" and (r.gold_count, r.max_wrong_count) == (2, 1)
    greedy = GreedyAnchored(key="answer", score_field="score", margin=1.0)
    kept = classify_dilution([{"answer": 5, "score": 1.0, "anchor": True},
                              {"answer": 13, "score": 0.9}, {"answer": 13, "score": 0.9}], 13, selector=greedy)
    assert kept.is_dilution and kept.kind == "policy_override"


def test_vote_based_kinds_keep_their_meaning_under_a_non_voting_selector():
    sel = ArgminEnergy(key="answer")
    strict = classify_dilution([{"answer": 17, "energy": 0.1}, {"answer": 17, "energy": 0.2},
                                {"answer": 42, "energy": 0.3}], 42, selector=sel)
    assert strict.kind == "strict_plurality" and strict.max_wrong_count > strict.gold_count
    tie = classify_dilution([{"answer": 17, "energy": 0.1}, {"answer": 42, "energy": 0.3}], 42, selector=sel)
    assert tie.kind == "tie_break"


def test_majority_vote_never_produces_a_policy_override():
    for k in range(1, 6):
        for answers in product((1, 2, 3), repeat=k):
            for gold in (1, 2):
                r = classify_dilution(list(answers), gold, selector=MajorityVote(key="answer"))
                assert r.kind != "policy_override"
                if r.kind == "strict_plurality":
                    assert r.max_wrong_count > r.gold_count
                if r.kind == "tie_break":
                    assert r.max_wrong_count == r.gold_count


def test_policy_overrides_count_as_dilutions_in_the_summary():
    sel = ArgminEnergy(key="answer")
    runs = [
        classify_dilution([{"answer": 42, "energy": 0.5}, {"answer": 42, "energy": 0.6},
                           {"answer": 17, "energy": 0.1}], 42, selector=sel),   # policy_override
        classify_dilution([{"answer": 17, "energy": 0.1}, {"answer": 42, "energy": 0.3}], 42, selector=sel),  # tie
        classify_dilution([{"answer": 42, "energy": 0.1}], 42, selector=sel),  # none
    ]
    summary = audit_runs(runs)
    assert "policy_override" in DILUTION_KINDS
    assert summary["policy_override"] == 1 and summary["strict_plurality"] == 0
    assert summary["dilutions"] == 2 and summary["tie_share"] == F(1, 2)

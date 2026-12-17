"""Tests for jepadag.audit: exact dilution classification (open question 4)."""

from __future__ import annotations

import json
import random
from fractions import Fraction as F
from itertools import permutations

import pytest

from jepadag.audit import (
    DILUTION_KINDS,
    DilutionClass,
    audit_runs,
    classify_dilution,
    count_distinct_orderings,
    distinct_orderings,
    numeric_judge,
)
from jepadag.selectors import ArgminEnergy, Candidate, MajorityVote


def brute_force_relabel(answers, gold, selector=None):
    """Fraction of all K! orderings (with repetition) whose majority answer is correct."""
    merge = selector or MajorityVote(key="answer")
    total = correct = 0
    for perm in permutations(answers):
        pool = [Candidate(f"r{i}", {"answer": a}) for i, a in enumerate(perm)]
        correct += merge.select(pool).winner == merge.normalize_value(gold)
        total += 1
    return F(correct, total)


def closed_form_relabel(answers, gold):
    """Exchangeability shortcut: among the top-count answers, each wins equally often."""
    counts = {}
    for a in answers:
        counts[str(a)] = counts.get(str(a), 0) + 1
    top = max(counts.values())
    tied = [a for a, n in counts.items() if n == top]
    return F(int(str(gold) in tied), len(tied))


# ------------------------------------------------------------ the required cases


def test_hero_2_2_1_is_a_tie_break_with_half_relabel_probability():
    r = classify_dilution([5, 5, 13, 13, 7], 13)
    assert r.kind == "tie_break" and r.is_dilution
    assert r.p_correct_under_relabel == F(1, 2)
    assert r.merged_answer == "5" and r.merged_id == "b0" and not r.merge_correct
    assert r.gold_present and r.gold_count == 2 and r.max_wrong_count == 2
    assert r.votes == (("5", 2), ("13", 2), ("7", 1))
    assert r.n_orderings == 30 and r.decided_by_tie
    assert r.branch_correct == (False, False, True, True, False)


def test_math2_three_way_tie_one_third():
    r = classify_dilution(["A", "G", "X"], "G")
    assert r.kind == "tie_break" and r.p_correct_under_relabel == F(1, 3)
    assert r.merged_answer == "A" and r.gold_count == 1 and r.max_wrong_count == 1
    assert r.n_orderings == 6


def test_strict_wrong_plurality_has_zero_relabel_probability():
    r = classify_dilution([17, 17, 17, 42, 42], 42)
    assert r.kind == "strict_plurality" and r.p_correct_under_relabel == 0
    assert r.gold_count == 2 and r.max_wrong_count == 3 and r.n_orderings == 10
    assert not r.decided_by_tie


def test_normalization_artifact_judge_consistent_grouping_repairs_the_merge():
    answers = ["18.9", "18.90", "7", "7", "x"]
    r = classify_dilution(answers, "18.9", judge_equiv=numeric_judge)
    assert r.kind == "normalization_artifact"
    assert r.merged_answer == "7" and not r.merge_correct
    assert r.branch_correct == (True, True, False, False, False)
    assert r.gold_count == 1 and r.max_wrong_count == 2  # the merge partition split gold
    assert r.judge_merged_answer == "18.9" and r.judge_merge_correct is True
    assert r.p_correct_under_relabel == 0  # under the merge's own partition 7 always wins
    # without a judge the same run reads as a strict wrong plurality
    plain = classify_dilution(answers, "18.9")
    assert plain.kind == "strict_plurality" and plain.judge_merge_correct is None
    assert plain.branch_correct == (True, False, False, False, False)
    # with a judge-consistent normalizer in the merge itself, there is no dilution
    normed = classify_dilution(answers, "18.9", norm="numeric")
    assert normed.kind == "none" and normed.merge_correct and normed.merged_answer == "18.9"
    assert normed.p_correct_under_relabel == F(1, 2)


def test_judge_that_cannot_repair_falls_through_to_counts():
    r = classify_dilution(["18.9", "7", "7", "x", "y"], "18.9", judge_equiv=numeric_judge)
    assert r.kind == "strict_plurality" and r.judge_merge_correct is False
    t = classify_dilution(["7", "18.90", "x"], "18.9", judge_equiv=numeric_judge)
    assert t.kind == "tie_break" and t.judge_merge_correct is False
    assert t.branch_correct == (False, True, False) and t.p_correct_under_relabel == F(1, 3)


# ------------------------------------------------------------ the rule's other branches


def test_none_cases():
    correct = classify_dilution([42, 42, 42, 17, 9], 42)
    assert correct.kind == "none" and correct.merge_correct and correct.p_correct_under_relabel == 1
    absent = classify_dilution([1, 2, 3], 9)
    assert absent.kind == "none" and not absent.gold_present and absent.p_correct_under_relabel == 0
    empty = classify_dilution([None, None], 9)
    assert empty.kind == "none" and empty.n_valid == 0 and empty.n_excluded == 2
    assert empty.merged_id is None and empty.p_correct_under_relabel == 0


def test_tie_patterns_versus_strict_patterns():
    # 2-2-1 with gold the single -> strict wrong plurality
    assert classify_dilution([5, 5, 13, 13, 7], 7).kind == "strict_plurality"
    # 1-1-1-1-1 with gold present -> tie; wrong with probability 4/5 under relabelling
    five = classify_dilution([1, 2, 3, 4, 5], 3)
    assert five.kind == "tie_break" and five.p_correct_under_relabel == F(1, 5)
    assert five.n_orderings == 120
    # 2-1-1-1 with gold single, 3-1-1, 4-1 -> strict
    assert classify_dilution([1, 1, 2, 3, 4], 3).kind == "strict_plurality"
    assert classify_dilution([1, 1, 1, 2, 3], 3).kind == "strict_plurality"
    assert classify_dilution([1, 1, 1, 1, 3], 3).kind == "strict_plurality"


def test_excluded_branches_three_of_five_valid():
    r = classify_dilution(["A", "G", "X", None, None], "G")
    assert r.kind == "tie_break" and r.n_valid == 3 and r.n_excluded == 2
    assert r.branch_ids == ("b0", "b1", "b2") and r.p_correct_under_relabel == F(1, 3)
    gaps = classify_dilution([5, None, 13, None, 7], 13)
    assert gaps.branch_ids == ("b0", "b2", "b4") and gaps.merged_id == "b0"


def test_selector_variants_and_validation():
    high = classify_dilution([5, 5, 13, 13, 7], 13,
                             selector=MajorityVote(key="answer", tie_break="highest_order"))
    assert high.kind == "none" and high.merged_answer == "13" and high.merged_id == "b3"
    assert high.p_correct_under_relabel == F(1, 2)
    with pytest.raises(ValueError):
        classify_dilution([1, 2], 1, norm="numeric", selector=MajorityVote(key="answer"))
    with pytest.raises(ValueError):
        classify_dilution(list(range(9)), 3, max_orderings=1000)
    with pytest.raises(ValueError):
        classify_dilution([1, 2], None)


def test_full_outputs_with_an_energy_selector():
    outs = [{"final_answer": 5, "energy": 0.9}, {"final_answer": 5, "energy": 0.8},
            {"final_answer": 13, "energy": 0.2}, {"final_answer": 13, "energy": 0.3},
            {"final_answer": 7, "energy": 0.85}]
    r = classify_dilution(outs, 13, selector=ArgminEnergy())
    assert r.kind == "none" and r.merged_id == "b2" and r.merge_correct
    assert r.p_correct_under_relabel == 1 and r.n_orderings == 120  # argmin ignores positions
    bad = [dict(o, energy=0.1) if o["final_answer"] == 7 else o for o in outs]
    wrong = classify_dilution(bad, 13, selector=ArgminEnergy())
    # the kind describes the vote pattern (2-2-1, gold in a pair), whatever the selector
    assert wrong.kind == "tie_break" and wrong.merged_answer == "7"
    assert wrong.p_correct_under_relabel == 0


# ------------------------------------------------------------ enumeration is exact


def test_relabel_probability_matches_brute_force_and_closed_form():
    rng = random.Random(4)
    for _ in range(60):
        k = rng.randint(1, 6)
        answers = [rng.choice([1, 2, 3, 4]) for _ in range(k)]
        gold = rng.choice([1, 2, 3, 4])
        r = classify_dilution(answers, gold)
        assert r.p_correct_under_relabel == brute_force_relabel(answers, gold) \
            == closed_form_relabel(answers, gold), (answers, gold)
        assert r.n_orderings == count_distinct_orderings(answers)


def test_distinct_orderings_are_unique_and_complete():
    labels = [0, 1, 1, 2, 2, 2]
    orders = list(distinct_orderings(labels))
    assert len(orders) == len(set(orders)) == 60 == count_distinct_orderings(labels)
    assert set(orders) == set(permutations(labels))
    assert list(distinct_orderings([])) == [()]
    assert list(distinct_orderings([3])) == [(3,)]


def test_numeric_judge():
    assert numeric_judge("18.9", "18.90") and numeric_judge("1,024", "1024")
    assert numeric_judge(" x ", "x") and not numeric_judge("1,2", "12")
    assert not numeric_judge("0.5", "\\frac{1}{2}")


# ------------------------------------------------------------ batch audit


def test_audit_runs_summary_counts():
    runs = [
        ([5, 5, 13, 13, 7], 13),                          # tie_break, p = 1/2
        {"answers": ["A", "G", "X", None, None], "gold": "G"},  # tie_break, p = 1/3
        ([17, 17, 17, 42, 42], 42),                       # strict, p = 0
        (["18.9", "18.90", "7", "7", "x"], "18.9"),       # artifact (judge), p = 0
        ([42, 42, 42, 17, 9], 42),                        # none
        ([1, 2, 3], 9),                                   # none, gold absent
    ]
    summary = audit_runs(runs, judge_equiv=numeric_judge)
    assert summary["runs"] == 6 and summary["dilutions"] == 4
    assert {k: summary[k] for k in DILUTION_KINDS} == {
        "none": 2, "strict_plurality": 1, "tie_break": 2, "normalization_artifact": 1, "policy_override": 0}
    assert summary["tie_share"] == F(1, 2)
    assert summary["expected_rescued_under_relabel"] == F(5, 6)
    assert summary["gold_present"] == 5 and summary["merge_correct"] == 1
    pre = [classify_dilution([5, 5, 13, 13, 7], 13)]
    assert audit_runs(pre)["tie_break"] == 1
    assert audit_runs([])["tie_share"] is None
    with pytest.raises(TypeError):
        audit_runs([42])
    with pytest.raises(ValueError):
        audit_runs([{"answers": [1]}])


def test_to_dict_is_json_safe():
    r = classify_dilution([5, 5, 13, 13, 7], 13)
    d = r.to_dict()
    assert json.loads(json.dumps(d, allow_nan=False)) == d
    assert d["p_correct_under_relabel"] == "1/2" and d["kind"] == "tie_break"
    assert isinstance(r, DilutionClass)

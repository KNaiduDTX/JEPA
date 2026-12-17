"""DYNDAG store adapter: a synthetic SQLite store written in DYNDAG's exact schema and event
shapes (``dyndag/store.py``, ``graph.py``, ``phi.py``, ``scheduler.py``, ``tasks_gsm8k.py``)
-- DYNDAG itself is never imported or run -- audited for merge dilution."""

from __future__ import annotations

import json
import sqlite3
import sys
from fractions import Fraction as F

import pytest

from jepadag.adapters.dyndag import (
    ConfidenceWeightedVote,
    DyndagStoreError,
    UnsupportedPolicy,
    audit_dyndag_store,
    load_gold,
    read_events,
    read_runs,
    selector_for_policy,
)
from jepadag.audit import numeric_judge
from jepadag.log import SQLiteLog
from jepadag.selectors import Candidate, GreedyAnchored, MajorityVote

from ._dyndag_fixtures import DYNDAG_DDL, FOUR_RUNS, DyndagStoreWriter

@pytest.fixture
def four_run_store(tmp_path):
    path = str(tmp_path / "dyndag.db")
    w = DyndagStoreWriter(path)
    for run_id, (pid, answers, _) in FOUR_RUNS.items():
        w.sc_run(run_id, pid, answers)
    w.close()
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps({str(pid): g for pid, _, g in FOUR_RUNS.values()}))
    return path, str(gold)


# ----------------------------------------------------------------------------- reading


def test_reader_folds_dyndag_events_without_importing_dyndag(four_run_store):
    path, _ = four_run_store
    events = read_events(path)
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    assert {e.type for e in events} >= {"run_started", "node_created", "edge_created", "node_completed",
                                        "activity_recorded", "goal_satisfied", "run_terminated"}
    runs = read_runs(path)
    assert [r.run_id for r in runs] == list(FOUR_RUNS)
    tie = runs[0]
    assert tie.problem_id == 0 and tie.terminated_reason == "goal_satisfied" and tie.terminal_node == "phi.g3"
    assert tie.terminal_phi() == "phi.g3" and tie.phi_nodes() == ["phi.g3"]
    assert tie.candidate_ids("phi.g3") == [f"solver_{i}.g2" for i in range(5)]
    assert sorted(tie.in_edges["phi.g3"]) == tie.candidate_ids("phi.g3")
    assert tie.nodes["solver_2.g2"].output["final_answer"] == "13" and tie.nodes["solver_2.g2"].generation == 2
    assert tie.phi_basis("phi.g3")["winner"] == "5" and tie.unknown_types == []
    assert not any(name == "dyndag" or name.startswith("dyndag.") for name in sys.modules)


def test_audit_counts_tie_strict_none_and_normalization_artifact(four_run_store):
    path, gold = four_run_store
    audit = audit_dyndag_store(path, gold, judge=numeric_judge)
    rows = {r.run_id: r for r in audit.rows}
    assert {r: rows[r].dilution.kind for r in rows} == {
        "run-tie": "tie_break", "run-strict": "strict_plurality",
        "run-clean": "none", "run-normart": "normalization_artifact",
    }
    tie = rows["run-tie"]
    assert tie.answers == ("5", "5", "13", "13", "7") and tie.gold == "13"
    assert tie.dilution.p_correct_under_relabel == F(1, 2) and tie.dilution.decided_by_tie
    assert tie.recorded_selected_from == tie.recomputed_selected_from == "solver_0.g2" and tie.consistent
    assert rows["run-strict"].dilution.p_correct_under_relabel == 0
    assert rows["run-normart"].dilution.judge_merged_answer == "18.9"
    s = audit.summary
    assert (s["runs_total"], s["runs_audited"], s["runs_skipped"], s["inconsistent"]) == (4, 4, 0, 0)
    assert (s["tie_break"], s["strict_plurality"], s["normalization_artifact"], s["none"]) == (1, 1, 1, 1)
    assert s["dilutions"] == 3 and s["tie_share"] == F(1, 3)
    assert s["gold_present"] == 4 and s["merge_correct"] == 1 and s["policies"] == {"majority_vote": 4}
    assert s["expected_rescued_under_relabel"] == F(1, 2) + 0 + rows["run-normart"].dilution.p_correct_under_relabel
    text = audit.format_table()
    for token in ("run-tie", "tie_break", "strict_plurality", "normalization_artifact", "[5,5,13,13,7]", "1/2"):
        assert token in text
    dumped = json.loads(json.dumps(audit.to_dict()))
    assert dumped["summary"]["tie_share"] == "1/3" and len(dumped["runs"]) == 4


def test_audit_without_judge_and_with_a_normalizer(four_run_store):
    path, gold = four_run_store
    plain = audit_dyndag_store(path, gold)
    kinds = {r.run_id: r.dilution.kind for r in plain.rows}
    assert kinds["run-normart"] == "strict_plurality"  # without a judge 18.9 and 18.90 are different
    assert plain.summary["tie_share"] == F(1, 3) and plain.summary["inconsistent"] == 0
    numeric = audit_dyndag_store(path, gold, norm="numeric")
    row = next(r for r in numeric.rows if r.run_id == "run-normart")
    assert row.dilution.kind == "none" and row.dilution.merge_correct  # 2-2 tie now won by 18.9
    assert row.consistent is False and row.recomputed_selected_from == "solver_0.g2"
    assert row.recorded_selected_from == "solver_2.g2"  # DYNDAG merged without normalization
    assert numeric.summary["inconsistent"] == 1


def test_lexicographic_candidate_order_is_reproduced_faithfully(tmp_path):
    """DYNDAG sorts id strings, so solver_10 is read before solver_2.  With a 4-4 tie between
    solver_10's answer G and solver_2's answer W, the recorded merge chose G; the audit must
    use the logged order (and therefore agree with the log), not natural order (which would
    have chosen W, the gold answer)."""
    path = str(tmp_path / "k11.db")
    w = DyndagStoreWriter(path)
    answers = ["y", "y", "W", "W", "W", "W", "G", "G", "G", "y", "G"]
    out = w.sc_run("run-k11", 5, answers)
    w.close()
    assert out["phi"]["candidates"][:4] == ["solver_0.g2", "solver_1.g2", "solver_10.g2", "solver_2.g2"]
    assert out["phi"]["selected_from"] == "solver_10.g2" and out["phi"]["winner"] == "G"
    audit = audit_dyndag_store(path, {"5": "W"})
    (row,) = audit.rows
    assert row.candidate_ids[2] == "solver_10.g2" and row.answers[2] == "G"
    assert row.consistent and row.recomputed_selected_from == "solver_10.g2"
    assert row.dilution.kind == "tie_break" and row.dilution.p_correct_under_relabel == F(1, 2)
    assert row.dilution.n_orderings == 11550  # 11! / (4! 4! 3!): reasoning text is projected away
    natural = MajorityVote().select(Candidate(f"solver_{i}.g2", {"final_answer": a}) for i, a in enumerate(answers))
    assert natural.chosen_id == "solver_2.g2"  # what jepadag's natural order would have merged


def test_runs_beyond_the_enumeration_bound_are_skipped_not_crashed(tmp_path, four_run_store):
    path = str(tmp_path / "wide.db")
    w = DyndagStoreWriter(path)
    w.sc_run("run-wide", 0, list("abcdefghijk"))  # 11 distinct answers: 11! orderings
    w.close()
    (row,) = audit_dyndag_store(path, {"0": "a"}).rows
    assert row.status == "skipped" and row.reason == "too_many_orderings" and "39916800" in row.detail
    small, gold = four_run_store
    capped = audit_dyndag_store(small, gold, max_orderings=10)  # only [17,17,17,42,42] has <= 10
    assert capped.summary["skipped"] == {"too_many_orderings": 3}
    assert capped.summary["runs_audited"] == 1 and capped.summary["strict_plurality"] == 1
    assert capped.summary["tie_share"] == 0
    with pytest.raises(ValueError):
        audit_dyndag_store(small, gold, max_orderings=0)


def test_other_policies_and_skip_reasons(tmp_path):
    path = str(tmp_path / "mixed.db")
    w = DyndagStoreWriter(path)
    # confidence-weighted: two low-confidence 5s lose to one confident 13 (gold 5)
    w.sc_run("run-cwv", 10, [5, 5, 13], policy="confidence_weighted_vote", scores=[0.2, 0.2, 0.9])
    # greedy anchored: 13's corroboration 1.8 does not beat the anchor's 1.0 + margin 1.0
    w.sc_run("run-greedy", 11, [5, 13, 13], policy="greedy_anchored_select", scores=[1.0, 0.9, 0.9], anchor=0)
    # majority with scores: the summed score breaks the 2-2 count tie toward 13
    w.sc_run("run-scored", 12, [5, 5, 13, 13], scores=[0.1, 0.1, 0.4, 0.4])
    w.single_run("run-single", 13, "9")
    w.sc_run("run-nogold", 99, [1, 1, 2])
    w.sc_run("run-unterminated", 14, [3, 3, 4], terminate=False)  # no goal_satisfied: last completed phi
    w.close()
    gold = {"10": "5", "11": "13", "12": "13", "13": "9", "14": "3"}
    audit = audit_dyndag_store(path, gold)
    rows = {r.run_id: r for r in audit.rows}
    assert rows["run-cwv"].policy == "confidence_weighted_vote" and rows["run-cwv"].consistent
    assert rows["run-cwv"].recomputed_selected_from == "solver_2.g2" and not rows["run-cwv"].dilution.merge_correct
    assert rows["run-greedy"].consistent and rows["run-greedy"].dilution.merged_answer == "5"
    # gold 13 had 2 votes vs 1 for the kept anchor 5: the policy, not the votes, decided
    greedy = rows["run-greedy"].dilution
    assert greedy.kind == "policy_override" and (greedy.gold_count, greedy.max_wrong_count) == (2, 1)
    assert rows["run-scored"].consistent and rows["run-scored"].dilution.merge_correct
    assert rows["run-single"].status == "skipped" and rows["run-single"].reason == "no_completed_phi"
    assert rows["run-nogold"].reason == "no_gold"
    assert rows["run-unterminated"].status == "audited" and rows["run-unterminated"].phi_id == "phi.g3"
    s = audit.summary
    assert (s["runs_total"], s["runs_audited"], s["runs_skipped"]) == (6, 4, 2)
    assert s["skipped"] == {"no_completed_phi": 1, "no_gold": 1} and s["inconsistent"] == 0
    assert s["policies"] == {"confidence_weighted_vote": 1, "greedy_anchored_select": 1, "majority_vote": 2}


def test_selector_for_policy_mapping():
    assert selector_for_policy({"policy": "majority_vote", "key": "final_answer"}) == \
        MajorityVote(key="final_answer", score_field="score")
    assert isinstance(selector_for_policy({"policy": "confidence_weighted_vote"}), ConfidenceWeightedVote)
    assert selector_for_policy({"policy": "greedy_anchored_select", "margin": 0.5}) == \
        GreedyAnchored(score_field="score", margin=0.5)
    with pytest.raises(UnsupportedPolicy):
        selector_for_policy({"policy": "argmax_score"})
    cwv = ConfidenceWeightedVote()
    sel = cwv.select([Candidate("a", {"final_answer": "5"}), Candidate("b", {"final_answer": "13", "score": 0.5})])
    assert sel.chosen_id == "a" and sel.basis["weights"] == {"5": 1.0, "13": 0.5}


def test_reader_refuses_non_dyndag_files(tmp_path):
    with pytest.raises(DyndagStoreError):
        read_runs(str(tmp_path / "missing.db"))
    junk = tmp_path / "junk.db"
    junk.write_bytes(b"not a database at all, just bytes" * 10)
    with pytest.raises(DyndagStoreError):
        read_runs(str(junk))
    jlog = SQLiteLog(str(tmp_path / "jepadag.db"))
    jlog.append("r", "RUN_STARTED", None, {})
    jlog.close()
    with pytest.raises(DyndagStoreError, match="jepadag log"):
        read_runs(str(tmp_path / "jepadag.db"))
    bad = str(tmp_path / "bad.db")
    db = sqlite3.connect(bad)
    db.execute(DYNDAG_DDL)
    db.execute("INSERT INTO events (run_id, type, node_id, payload, created_at) "
               "VALUES ('r', 'node_completed', 'x', '{}', 't')")
    db.commit()
    db.close()
    with pytest.raises(DyndagStoreError, match="unknown node"):
        read_runs(bad)


def test_reader_does_not_modify_the_store(four_run_store):
    path, gold = four_run_store
    before = open(path, "rb").read()
    audit_dyndag_store(path, gold, judge=numeric_judge)
    assert open(path, "rb").read() == before


def test_load_gold_forms(tmp_path):
    assert load_gold({0: "13", "1": 42}) == {"0": "13", "1": 42}
    p = tmp_path / "gold_list.json"
    p.write_text(json.dumps(["7", "12"]))
    assert load_gold(str(p)) == {"0": "7", "1": "12"}
    with pytest.raises(ValueError):
        load_gold({"0": None})

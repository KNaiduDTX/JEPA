"""The experiment layer (backlog P-20 / CR-06, AT-11): a hash-chained record over
(arm, problem, seed), resumable execution, verification, exact paired statistics, cost,
attribution across problems and JSON export."""

from __future__ import annotations

import ast
import json
import sqlite3
import subprocess
import sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

import pytest

from jepadag import (
    ArgminEnergy,
    ChainError,
    MajorityVote,
    MemoryLog,
    PhiExecutor,
    ProposerExecutor,
    SQLiteLog,
    VerifierExecutor,
    build_s1s2,
    verify_run,
)
from jepadag.experiment import (
    ATTRIBUTION_EVENT,
    CELL_EVENT,
    DECLARED_EVENT,
    EXPERIMENT_KIND,
    AnswerMatches,
    Arm,
    Experiment,
    ExperimentError,
    IncompleteExperiment,
    aggregate_attribution,
    attribution_stats,
    bootstrap_mean_interval,
    experiment_chain_id,
    holm,
    mcnemar_exact,
    paired_comparison,
    sign_test,
    to_plain,
)
from jepadag.games import Absent, CounterfactualGame

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parent


# ---------------------------------------------------------------- fixtures
class Counting:
    """Counts every real proposer / verifier call, per problem."""

    def __init__(self) -> None:
        self.calls: Counter = Counter()

    @property
    def total(self) -> int:
        return sum(self.calls.values())


def make_arm(name: str, selector, counter: Counting, *, verifier: bool = True, interrupt_once: set | None = None):
    """A K-branch S1/S2 arm whose proposals and energies come from the problem payload."""
    phi = PhiExecutor(selector, None)

    def build(problem, seed):
        return build_s1s2(len(problem["plans"]), proposer_kind="prop",
                          verifier_kind="wm" if verifier else None, selector=phi, anchor_index=0)

    def registry(problem, seed):
        def propose(request):
            index = request["params"]["index"]
            counter.calls[(name, problem["id"], "prop", index)] += 1
            if interrupt_once is not None and (problem["id"], index) in interrupt_once:
                interrupt_once.discard((problem["id"], index))
                raise KeyboardInterrupt
            return problem["plans"][index]

        def energy(request):
            counter.calls[(name, problem["id"], "wm", request["params"]["index"])] += 1
            return problem["energy"][request["plan"]]

        table = {"prop": ProposerExecutor(propose, cost=0.5), "phi": phi}
        if verifier:
            table["wm"] = VerifierExecutor(energy, checkpoint="ckpt")
        return table

    return Arm(name, build, registry, config={"selector": selector.describe(), "k": 3})


def make_problems(n: int = 6) -> dict:
    """Gold is "a".  The verifier prefers "a" on odd problems; the majority always says "b"."""
    return {
        f"p{i}": {"id": f"p{i}", "plans": ["a", "b", "b"],
                  "energy": {"a": 0.125 if i % 2 else 0.875, "b": 0.5}, "gold": "a"}
        for i in range(n)
    }


def make_experiment(log=None, *, name="demo", n=6, seeds=(0,), counter=None, score=AnswerMatches(), **kwargs):
    counter = counter if counter is not None else Counting()
    log = log if log is not None else MemoryLog()
    arms = [make_arm("verified", ArgminEnergy(), counter, **kwargs), make_arm("vote", MajorityVote(), counter, verifier=False)]
    exp = Experiment(log, name, arms=arms, problems=make_problems(n), seeds=seeds, score=score)
    return exp, counter


# ---------------------------------------------------------------- the record
def test_declaration_is_the_first_event_of_a_hash_chained_record():
    exp, _ = make_experiment()
    events = exp.log.read(experiment_chain_id("demo"))
    assert [e.type for e in events] == [DECLARED_EVENT]
    decl = events[0].payload
    assert decl["kind"] == EXPERIMENT_KIND and decl["arm_order"] == ["verified", "vote"]
    assert decl["problem_order"] == [f"p{i}" for i in range(6)] and decl["seeds"] == [0]
    assert decl["scorer"] == {"descriptor": AnswerMatches().describe()}
    assert set(decl["arms"]["verified"]) == {"descriptor", "identity"}
    assert all(len(d) == 64 for d in decl["problems"].values())
    exp.run()
    events = exp.log.read(exp.chain_id)
    assert [e.type for e in events[1:]] == [CELL_EVENT] * 12
    assert exp.log.verify_chain(exp.chain_id) == exp.digest() == events[-1].hash


def test_arm_identity_follows_the_declared_configuration_only():
    counter = Counting()
    a = make_arm("x", ArgminEnergy(), counter)
    b = make_arm("x", ArgminEnergy(), counter)
    assert a.describe()["executors"] == {"per_cell": {"name": a.describe()["executors"]["per_cell"]["name"]}}
    assert a.identity == b.identity and len(a.identity) == 64
    assert make_arm("x", ArgminEnergy(tie_break="highest_order"), counter).identity != a.identity
    assert make_arm("y", ArgminEnergy(), counter).identity != a.identity

    class Described:
        def describe(self):
            return {"executor": "test.Described", "model": "m-1"}

        def __call__(self, ctx):
            return {}

    fixed = Arm("fixed", lambda p, s: [], {"phi": Described(), "plain": lambda ctx: {}}, max_retries=2, terminal="phi")
    described = fixed.describe()
    assert described["executors"]["phi"] == {"descriptor": {"executor": "test.Described", "model": "m-1"}}
    assert set(described["executors"]["plain"]) == {"name"}
    assert described["max_retries"] == 2 and described["terminal"] == "phi" and described["state"] is False


def test_reopening_needs_a_byte_identical_declaration():
    log = MemoryLog()
    exp, counter = make_experiment(log)
    exp.run(max_cells=3)
    again, _ = make_experiment(log, counter=counter)
    assert again.declaration == exp.declaration and len(again.cells()) == 3
    with pytest.raises(ExperimentError, match="already declared differently.*problem"):
        make_experiment(log, n=7)
    with pytest.raises(ExperimentError, match="seeds"):
        make_experiment(log, seeds=(0, 1))
    with pytest.raises(ExperimentError, match="scorer"):
        make_experiment(log, score=None)
    assert len(log.read(exp.chain_id)) == 4  # nothing was appended by the refused declarations


@pytest.mark.parametrize("bad", ["", "a/b", "a b", ".x"])
def test_names_that_could_collide_in_run_ids_are_refused(bad):
    counter = Counting()
    with pytest.raises(ExperimentError):
        Experiment(MemoryLog(), bad, arms=[make_arm("a", MajorityVote(), counter)], problems=make_problems(1))
    with pytest.raises(ExperimentError):
        Experiment(MemoryLog(), "ok", arms=[make_arm("a", MajorityVote(), counter)], problems={bad: {}})
    with pytest.raises(ExperimentError):
        make_arm(bad, MajorityVote(), counter)


def test_declaration_argument_checks():
    counter = Counting()
    arm = make_arm("a", MajorityVote(), counter)
    with pytest.raises(ExperimentError, match="duplicate arm"):
        Experiment(MemoryLog(), "e", arms=[arm, arm], problems=make_problems(1))
    with pytest.raises(ExperimentError, match="at least one arm"):
        Experiment(MemoryLog(), "e", arms=[], problems=make_problems(1))
    with pytest.raises(ExperimentError, match="at least one problem"):
        Experiment(MemoryLog(), "e", arms=[arm], problems={})
    with pytest.raises(ExperimentError, match="distinct"):
        Experiment(MemoryLog(), "e", arms=[arm], problems=make_problems(1), seeds=[1, 1])
    with pytest.raises(ExperimentError, match="no experiment"):
        Experiment.open(MemoryLog(), "missing")


# ---------------------------------------------------------------- execution and resumption
def test_cells_map_to_run_ids_and_digests_and_every_run_verifies():
    exp, _ = make_experiment(seeds=(0, 7))
    out = exp.run()
    assert len(out["ran"]) == 24 and out["skipped"] == [] and out["remaining"] == 0
    assert out["ran"][0] == ["verified", "p0", 0] and out["ran"][1] == ["verified", "p0", 7]
    for cell in exp.cells():
        assert cell["run_id"] == exp.cell_run_id(cell["arm"], cell["problem"], cell["seed"])
        assert cell["run_id"] == f"demo/{cell['arm']}/{cell['problem']}/{cell['seed']}"
        report = verify_run(exp.run_log, cell["run_id"])
        assert report.ok and report.digest == cell["run_digest"] == exp.run_log.digest(cell["run_id"])
        assert cell["status"] == "completed" and cell["mode"] == "ran" and cell["terminal_id"] == "phi.g2" \
            or cell["terminal_id"] == "phi.g1"
    assert exp.cell("verified", "p1", 7)["score"] == F(1) and exp.cell("vote", "p1", 7)["score"] == F(0)
    assert exp.cell("vote", "p1", 99) is None and exp.pending() == []


def test_a_finished_cell_is_never_rerun():
    exp, counter = make_experiment()
    first = exp.run(max_cells=5)
    assert len(first["ran"]) == 5 and first["remaining"] == 7 and len(exp.pending()) == 7
    calls_after_five = counter.total
    digest_after_five = exp.digest()
    second = exp.run()
    assert len(second["skipped"]) == 5 and len(second["ran"]) == 7 and second["remaining"] == 0
    assert all(count == 1 for count in counter.calls.values())  # every model call was made exactly once
    assert counter.total > calls_after_five and exp.digest() != digest_after_five
    total = counter.total
    third = exp.run()
    assert third["ran"] == [] and len(third["skipped"]) == 12 and counter.total == total
    assert len(exp.log.read(exp.chain_id)) == 13


def test_run_can_be_restricted_and_unknown_names_are_refused():
    exp, _ = make_experiment(seeds=(0, 1))
    out = exp.run(arms=["vote"], problems=["p0", "p3"], seeds=[1])
    assert out["ran"] == [["vote", "p0", 1], ["vote", "p3", 1]]
    with pytest.raises(ExperimentError, match="unknown arm"):
        exp.run(arms=["nope"])
    with pytest.raises(ExperimentError, match="unknown problem"):
        exp.run(problems=["p99"])
    with pytest.raises(ExperimentError, match="not declared"):
        exp.run(seeds=[5])


def test_a_completed_run_without_a_record_is_adopted_not_rerun():
    log = MemoryLog()
    exp, counter = make_experiment(log)
    arm, problem = exp._arms["verified"], exp._problems["p0"]
    # The process "stopped" after the run finished and before the cell was recorded.
    done = arm.runner(log, problem, 0).run(arm.build(problem, 0), run_id=exp.cell_run_id("verified", "p0", 0))
    calls = counter.total
    out = exp.run(max_cells=1)
    assert out["adopted"] == [["verified", "p0", 0]] and out["ran"] == [] and counter.total == calls
    cell = exp.cell("verified", "p0", 0)
    assert cell["mode"] == "adopted" and cell["run_digest"] == done.digest and cell["score"] == F(0)


def test_an_existing_run_that_does_not_match_the_cell_is_not_adopted():
    log = MemoryLog()
    exp, _ = make_experiment(log)
    arm, problem = exp._arms["verified"], exp._problems["p0"]
    other = dict(problem, plans=["a", "b"])
    arm.runner(log, other, 0).run(arm.build(other, 0), run_id=exp.cell_run_id("verified", "p0", 0))
    with pytest.raises(ExperimentError, match="not made by this arm.*seeds"):
        exp.run(max_cells=1)
    arm.runner(log, problem, 5).run(arm.build(problem, 5), run_id=exp.cell_run_id("verified", "p1", 0))
    with pytest.raises(ExperimentError, match="run_seed"):
        exp.run(problems=["p1"], arms=["verified"])
    assert exp.cells() == []


def test_an_interrupted_run_is_resumed_and_keeps_the_calls_it_already_made():
    interrupt = {("p0", 2)}
    exp, counter = make_experiment(interrupt_once=interrupt)
    with pytest.raises(KeyboardInterrupt):
        exp.run()
    assert exp.cells() == [] and counter.calls[("verified", "p0", "prop", 0)] == 1
    out = exp.run()
    assert out["resumed"] == [["verified", "p0", 0]] and len(out["ran"]) == 11
    cell = exp.cell("verified", "p0", 0)
    assert cell["mode"] == "resumed" and cell["status"] == "completed"
    assert counter.calls[("verified", "p0", "prop", 0)] == 1  # finished before the interrupt: not repeated
    assert counter.calls[("verified", "p0", "prop", 2)] == 2  # the interrupted call ran again
    assert exp.verify()["ok"]


def test_an_aborted_run_blocks_the_cell_unless_a_rerun_is_asked_for():
    log = MemoryLog()
    exp, _ = make_experiment(log)
    run_id = exp.cell_run_id("verified", "p0", 0)
    arm, problem = exp._arms["verified"], exp._problems["p0"]
    log.append(run_id, "RUN_STARTED", None, {
        "format": "jepadag.log/2", "version": "0.2.0", "mode": "run", "run_seed": 0, "max_retries": 1,
        "seeds": [s.to_dict() for s in arm.build(problem, 0)], "terminal": None,
    })
    log.append(run_id, "RUN_ABORTED", None, {"error": {"type": "RunnerError", "message": "boom", "reason": "boom"}})
    with pytest.raises(ExperimentError, match="aborted.*rerun_aborted"):
        exp.run(max_cells=1)
    out = exp.run(max_cells=1, rerun_aborted=True)
    assert out["ran"] == [["verified", "p0", 0]]
    cell = exp.cell("verified", "p0", 0)
    assert cell["run_id"] == run_id + "~1" and cell["superseded"] == [run_id]
    exp.run()
    assert exp.verify()["ok"]


def test_failed_nodes_make_a_finished_cell_with_a_recorded_status():
    counter = Counting()
    phi = PhiExecutor(MajorityVote(), None)

    def build(problem, seed):
        return build_s1s2(2, proposer_kind="prop", verifier_kind=None, selector=phi, anchor_index=0)

    def boom(request):
        raise RuntimeError("no model")

    arm = Arm("broken", build, {"prop": ProposerExecutor(boom), "phi": phi}, max_retries=0)
    exp = Experiment(MemoryLog(), "fail", arms=[arm], problems=make_problems(2), score=AnswerMatches())
    assert len(exp.run()["ran"]) == 2 and counter.total == 0
    assert [c["status"] for c in exp.cells()] == ["partial", "partial"]
    assert exp.accuracy("broken")["accuracy"] == 0 and exp.verify()["ok"]


def test_sqlite_record_survives_reopening_the_file(tmp_path):
    path = str(tmp_path / "exp.db")
    with SQLiteLog(path) as log:
        exp, counter = make_experiment(log)
        exp.run(max_cells=4)
        digest = exp.digest()
    with SQLiteLog(path) as log:
        exp, counter = make_experiment(log)
        assert exp.digest() == digest and len(exp.cells()) == 4
        out = exp.run()
        assert len(out["skipped"]) == 4 and len(out["ran"]) == 8
        assert not any(key[1] == "p0" and key[0] == "verified" for key in counter.calls)
        assert exp.verify(strict=True)["ok"]
        readonly = Experiment.open(log, "demo")
        assert readonly.export() == exp.export()
        with pytest.raises(ExperimentError, match="read-only"):
            readonly.run()


def test_runs_may_live_in_another_log_than_the_record():
    record, runs = MemoryLog(), MemoryLog()
    counter = Counting()
    exp = Experiment(record, "split", arms=[make_arm("vote", MajorityVote(), counter, verifier=False)],
                     problems=make_problems(2), score=AnswerMatches(), run_log=runs)
    exp.run()
    assert record.runs() == ["experiment-split"] and len(runs.runs()) == 2
    assert exp.verify()["ok"]
    assert Experiment.open(record, "split", run_log=runs).verify()["cells"] == 2
    assert not Experiment.open(record, "split").verify()["ok"]  # the runs are not in the record's log


# ---------------------------------------------------------------- verification
def test_verify_checks_every_cell_against_its_run():
    exp, _ = make_experiment()
    exp.run()
    report = exp.verify()
    assert report == {"ok": True, "problems": [], "cells": 12, "pending": 0, "scores_rechecked": 12,
                      "attributions": 0, "manifests_checked": 0, "digest": exp.digest()}
    assert exp.verify(expected_digest=exp.digest())["ok"]
    stale = exp.verify(expected_digest="0" * 64)
    assert not stale["ok"] and "record:" in stale["problems"][0]
    with pytest.raises(ExperimentError, match="does not verify"):
        exp.verify(expected_digest="0" * 64, strict=True)
    readonly = Experiment.open(exp.log, "demo")
    assert readonly.verify()["scores_rechecked"] == 0 and readonly.verify()["ok"]


def test_verify_reports_pending_cells_without_failing():
    exp, _ = make_experiment()
    exp.run(max_cells=2)
    report = exp.verify()
    assert report["ok"] and report["cells"] == 2 and report["pending"] == 10


def test_a_tampered_run_fails_the_experiment_verification(tmp_path):
    path = str(tmp_path / "exp.db")
    log = SQLiteLog(path)
    exp, _ = make_experiment(log)
    exp.run()
    victim = exp.cell_run_id("vote", "p2", 0)
    db = sqlite3.connect(path)
    db.execute("UPDATE jepadag_events SET payload = replace(payload, '\"b\"', '\"a\"') "
               "WHERE run_id = ? AND type = 'NODE_COMPLETED' AND node_id = 'phi.g1'", (victim,))
    db.commit()
    db.close()
    report = exp.verify()
    assert not report["ok"] and len(report["problems"]) == 1
    assert "cell (vote, p2, 0)" in report["problems"][0] and "does not verify" in report["problems"][0]
    log.close()


def test_a_tampered_record_is_a_broken_chain(tmp_path):
    path = str(tmp_path / "exp.db")
    log = SQLiteLog(path)
    exp, _ = make_experiment(log)
    exp.run()
    db = sqlite3.connect(path)
    db.execute("UPDATE jepadag_events SET payload = replace(payload, '\"status\":\"completed\"', "
               "'\"status\":\"partial\"') WHERE run_id = ? AND seq = 3", (exp.chain_id,))
    db.commit()
    db.close()
    report = exp.verify()
    assert not report["ok"] and "record:" in report["problems"][0]
    with pytest.raises(ChainError):
        exp.cells()
    with pytest.raises(ChainError):
        exp.accuracy("vote")
    log.close()


def test_a_cell_that_names_a_wrong_digest_score_or_cost_is_reported():
    log = MemoryLog()
    exp, _ = make_experiment(log)
    exp.run()
    cell = dict(log.read(exp.chain_id)[1].payload)
    forged, counter = MemoryLog(), Counting()
    arms = [make_arm("verified", ArgminEnergy(), counter), make_arm("vote", MajorityVote(), counter, verifier=False)]
    copy = Experiment(forged, "demo", arms=arms, problems=make_problems(), score=AnswerMatches(), run_log=log)
    forged.append(copy.chain_id, CELL_EVENT, None, dict(cell, run_digest="f" * 64))
    forged.append(copy.chain_id, CELL_EVENT, None, dict(cell, problem="p1", problem_digest=copy.declaration["problems"]["p1"]))
    cost = dict(cell["cost"], fresh_calls=99)
    forged.append(copy.chain_id, CELL_EVENT, None, dict(
        cell, arm="vote", arm_identity="0" * 64, run_id=exp.cell_run_id("vote", "p0", 0),
        run_digest=log.digest(exp.cell_run_id("vote", "p0", 0)), cost=cost, score=1))
    problems = copy.verify()["problems"]
    assert any("another digest than recorded" in p for p in problems)
    assert any("cell (vote, p0, 0): arm identity differs" in p for p in problems)
    assert any("another cost than recorded" in p for p in problems)
    assert any("recomputed score differs" in p for p in problems)
    assert any("cell (verified, p1, 0): run 'demo/verified/p0/0' is not the run of this cell" in p for p in problems)


def test_the_record_fold_refuses_undeclared_and_duplicate_cells():
    log = MemoryLog()
    exp, _ = make_experiment(log)
    exp.run(max_cells=1)
    cell = dict(log.read(exp.chain_id)[1].payload)
    log.append(exp.chain_id, CELL_EVENT, None, cell)
    with pytest.raises(ExperimentError, match="recorded twice"):
        exp.cells()
    log2 = MemoryLog()
    exp2, _ = make_experiment(log2)
    log2.append(exp2.chain_id, CELL_EVENT, None, dict(cell, problem="p77"))
    with pytest.raises(ExperimentError, match="not declared"):
        exp2.pending()
    log3 = MemoryLog()
    exp3, _ = make_experiment(log3)
    log3.append(exp3.chain_id, "ext:something_else", None, {})
    with pytest.raises(ExperimentError, match="unexpected type"):
        exp3.run()


# ---------------------------------------------------------------- exact statistics
def test_sign_test_is_the_exact_two_sided_binomial():
    assert sign_test(0, 0) == 1 and sign_test(3, 0) == F(1, 4) and sign_test(0, 3) == F(1, 4)
    assert sign_test(5, 1) == F(2 * (1 + 6), 64) == F(7, 32)
    assert sign_test(4, 4) == 1 and sign_test(10, 0) == F(2, 1024)
    assert mcnemar_exact(8, 1) == sign_test(8, 1) == F(2 * (1 + 9), 512)
    assert isinstance(sign_test(7, 2), F)
    for bad in ((-1, 2), (1.0, 2), (True, 2)):
        with pytest.raises(ValueError):
            sign_test(*bad)


def test_holm_is_exact_monotone_and_keeps_the_input_order():
    adjusted = holm({"a": F(1, 100), "b": F(1, 25), "c": F(3, 100), "d": F(1, 2)})
    assert list(adjusted) == ["a", "b", "c", "d"]
    assert adjusted == {"a": F(4, 100), "b": F(9, 100), "c": F(9, 100), "d": F(1, 2)}
    assert holm({"x": F(2, 3), "y": F(3, 4)}) == {"x": 1, "y": 1}
    assert holm({}) == {}
    with pytest.raises(ValueError):
        holm({"x": F(3, 2)})


def test_bootstrap_interval_is_exact_and_a_function_of_the_declared_seed():
    values = [F(1), F(0), F(1), F(1), F(0), F(1, 2), F(0), F(1)]
    one = bootstrap_mean_interval(values, seed=7, n_boot=500)
    two = bootstrap_mean_interval(values, seed=7, n_boot=500)
    assert one == two and one["seed"] == 7 and one["n_boot"] == 500 and one["confidence"] == F(19, 20)
    assert isinstance(one["low"], F) and isinstance(one["high"], F) and one["mean"] == F(9, 16)
    assert 0 <= one["low"] <= one["mean"] <= one["high"] <= 1 and one["low"] < one["high"]
    assert one["low"].denominator in (1, 2, 4, 8, 16)  # a mean of 8 values that are multiples of 1/2
    others = [bootstrap_mean_interval(values, seed=s, n_boot=500) for s in range(8, 14)]
    assert any((o["low"], o["high"]) != (one["low"], one["high"]) for o in others)
    labelled = [bootstrap_mean_interval(values, seed=7, n_boot=500, label=k) for k in ("a", "b", "c", "d")]
    assert any((o["low"], o["high"]) != (one["low"], one["high"]) for o in labelled)
    wide = bootstrap_mean_interval(values, seed=7, n_boot=500, confidence=F(99, 100))
    assert wide["low"] <= one["low"] and wide["high"] >= one["high"]
    constant = bootstrap_mean_interval([F(1, 3)] * 5, seed=0, n_boot=50)
    assert constant["low"] == constant["high"] == F(1, 3)


def test_bootstrap_interval_is_identical_in_another_process():
    code = (
        "from fractions import Fraction as F\n"
        "from jepadag.experiment import bootstrap_mean_interval as b\n"
        "r = b([F(1), F(0), F(1, 3), F(1)], seed=['s', 3], n_boot=200)\n"
        "print(r['low'], r['high'])\n"
    )
    here = bootstrap_mean_interval([F(1), F(0), F(1, 3), F(1)], seed=["s", 3], n_boot=200)
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    assert out.stdout.split() == [str(here["low"]), str(here["high"])]


def test_bootstrap_argument_checks():
    with pytest.raises(ValueError):
        bootstrap_mean_interval([], seed=0)
    with pytest.raises(ValueError):
        bootstrap_mean_interval([1], seed=0, n_boot=0)
    with pytest.raises(ExperimentError, match="exact"):
        bootstrap_mean_interval([1], seed=0, confidence=0.95)
    with pytest.raises(ExperimentError):
        bootstrap_mean_interval([1], seed=0, confidence=F(1))
    with pytest.raises(ExperimentError, match="not finite"):
        bootstrap_mean_interval([float("nan")], seed=0)


def test_paired_comparison_of_binary_scores_is_exact_mcnemar():
    a = {"p0": 1, "p1": 1, "p2": 1, "p3": 0, "p4": 1, "p5": 0, "p6": 1}
    b = {"p0": 0, "p1": 0, "p2": 1, "p3": 0, "p4": 0, "p5": 1, "p6": 0}
    out = paired_comparison(a, b, seed=1, n_boot=300)
    assert out["test"] == "mcnemar_exact" and out["table"] == {"both": 1, "a_only": 4, "b_only": 1, "neither": 1}
    assert (out["n"], out["n_positive"], out["n_negative"], out["n_ties"]) == (7, 4, 1, 2)
    assert out["p_value"] == mcnemar_exact(4, 1) == F(2 * (1 + 5), 32)
    assert out["mean_a"] == F(5, 7) and out["mean_b"] == F(2, 7) and out["mean_difference"] == F(3, 7)
    assert out["interval"]["mean"] == F(3, 7) and out["interval"]["low"] <= F(3, 7) <= out["interval"]["high"]
    flipped = paired_comparison(b, a, seed=1, n_boot=300)
    assert flipped["mean_difference"] == F(-3, 7) and flipped["p_value"] == out["p_value"]


def test_paired_comparison_of_graded_scores_uses_the_sign_test_and_refuses_unpaired_problems():
    a = {"x": F(1, 2), "y": F(1), "z": F(1, 3)}
    b = {"x": F(1, 2), "y": F(1, 2), "z": F(0)}
    out = paired_comparison(a, b, seed=0, n_boot=100)
    assert out["test"] == "sign_exact" and "table" not in out
    assert out["p_value"] == sign_test(2, 0) == F(1, 2) and out["mean_difference"] == F(5, 18)
    with pytest.raises(ExperimentError, match="unpaired"):
        paired_comparison(a, {"x": 1, "y": 1}, seed=0)
    with pytest.raises(ExperimentError, match="at least one"):
        paired_comparison({}, {}, seed=0)


# ---------------------------------------------------------------- experiment statistics
def test_accuracy_per_arm_is_exact():
    exp, _ = make_experiment()
    exp.run()
    verified = exp.accuracy("verified", seed=3, n_boot=400)
    assert verified["accuracy"] == F(1, 2) and verified["n_correct"] == 3 and verified["n_problems"] == 6
    assert verified["n_dropped"] == 0 and verified["n_seeds"] == 1
    assert verified["interval"]["seed"] == 3 and verified["interval"]["n_boot"] == 400
    assert exp.accuracy("vote")["accuracy"] == 0 and exp.accuracy("vote")["interval"]["high"] == 0
    assert exp.scores("verified") == {f"p{i}": F(i % 2) for i in range(6)}
    with pytest.raises(ExperimentError, match="unknown arm"):
        exp.accuracy("nope")


def test_scores_average_over_seeds_before_pairing_problems():
    counter = Counting()
    phi = PhiExecutor(MajorityVote(), None)

    def build(problem, seed):
        return build_s1s2(1, proposer_kind="prop", verifier_kind=None, selector=phi, anchor_index=0)

    def registry(problem, seed):
        return {"prop": ProposerExecutor(lambda request: problem["by_seed"][seed]), "phi": phi}

    problems = {"p0": {"by_seed": ["a", "a", "b"], "gold": "a"}, "p1": {"by_seed": ["b", "b", "b"], "gold": "a"}}
    exp = Experiment(MemoryLog(), "seeds", arms=[Arm("only", build, registry)], problems=problems,
                     seeds=[0, 1, 2], score=AnswerMatches())
    exp.run()
    assert counter.total == 0 and exp.scores("only") == {"p0": F(2, 3), "p1": F(0)}
    accuracy = exp.accuracy("only")
    assert accuracy["accuracy"] == F(1, 3) and accuracy["n_correct"] is None and accuracy["n_seeds"] == 3


def test_compare_pairs_problems_and_compare_all_adjusts_with_holm():
    exp, _ = make_experiment(n=10)
    exp.run()
    out = exp.compare("verified", "vote", seed=5, n_boot=300)
    assert out["arm_a"] == "verified" and out["arm_b"] == "vote" and out["n"] == 10 and out["n_dropped"] == 0
    assert out["test"] == "mcnemar_exact" and out["table"] == {"both": 0, "a_only": 5, "b_only": 0, "neither": 5}
    assert out["p_value"] == F(1, 16) and out["mean_difference"] == F(1, 2)
    rows = exp.compare_all(seed=5, n_boot=300)
    assert len(rows) == 1 and rows[0]["p_adjusted"] == F(1, 16) and rows[0]["correction"] == "holm"
    assert {k: v for k, v in rows[0].items() if k not in ("p_adjusted", "correction")} == out
    against = exp.compare_all(baseline="vote", correction=None, seed=5, n_boot=300)
    assert [(r["arm_a"], r["arm_b"]) for r in against] == [("verified", "vote")]
    with pytest.raises(ExperimentError, match="unknown baseline"):
        exp.compare_all(baseline="nope")


def test_statistics_over_an_incomplete_grid_are_refused_or_labelled():
    exp, _ = make_experiment()
    exp.run(max_cells=9)  # verified complete, vote has p0..p2
    assert exp.accuracy("verified")["n_problems"] == 6
    with pytest.raises(IncompleteExperiment, match="3 problem"):
        exp.accuracy("vote")
    with pytest.raises(IncompleteExperiment):
        exp.compare("verified", "vote")
    with pytest.raises(IncompleteExperiment):
        exp.report()
    partial = exp.accuracy("vote", on_missing="complete")
    assert partial["n_problems"] == 3 and partial["n_dropped"] == 3
    paired = exp.compare("verified", "vote", on_missing="complete")
    assert paired["n"] == 3 and paired["n_dropped"] == 3 and paired["table"]["a_only"] == 1
    assert exp.report(on_missing="complete")["n_pending"] == 3
    with pytest.raises(ValueError):
        exp.accuracy("vote", on_missing="zero")


def test_statistics_need_a_scorer():
    exp, _ = make_experiment(score=None)
    exp.run()
    assert all(cell["score"] is None for cell in exp.cells())
    with pytest.raises(ExperimentError, match="without a score"):
        exp.accuracy("vote")
    report = exp.report()
    assert report["accuracy"] is None and report["comparisons"] is None and report["cost"]["vote"]["n_cells"] == 6


def test_float_scores_are_converted_exactly_and_flagged():
    exp, _ = make_experiment(score=lambda result, problem: 0.25, name="floats")
    exp.run(max_cells=1)
    cell = exp.cells()[0]
    assert cell["score"] == F(1, 4) and cell["float_score"] is True
    bad, _ = make_experiment(score=lambda result, problem: "yes", name="bad")
    with pytest.raises(ExperimentError, match="score must be"):
        bad.run(max_cells=1)
    assert bad.cells() == []  # the run exists, the cell is not recorded with a guessed score


def test_per_arm_cost_is_read_from_the_recorded_cells():
    exp, counter = make_experiment()
    exp.run()
    verified, vote = exp.cost("verified"), exp.cost("vote")
    # per cell: 3 proposals at 0.5 each; the verified arm adds 3 verifier calls at cost 0
    assert verified["billed"] == 9.0 and vote["billed"] == 9.0 and verified["billed_per_cell"] == 1.5
    assert verified["fresh_calls"] == 36 and vote["fresh_calls"] == 18
    assert verified["fresh_calls_per_cell"] == F(6) and vote["fresh_calls_per_cell"] == F(3)
    assert verified["executor_calls"] == 6 * 7 and vote["executor_calls"] == 6 * 4
    assert verified["replayed_calls"] == 0 and verified["n_cells"] == 6 and verified["n_pending"] == 0
    assert verified["fresh_calls"] + vote["fresh_calls"] == counter.total
    empty, _ = make_experiment(name="empty")
    assert empty.cost("vote") == {"arm": "vote", "n_cells": 0, "n_pending": 6, "billed": 0.0, "fresh_calls": 0,
                                  "replayed_calls": 0, "executor_calls": 0, "billed_per_cell": None,
                                  "fresh_calls_per_cell": None}


# ---------------------------------------------------------------- attribution across problems
def correct_a(result):
    output = result.terminal_output
    return int(output is not None and output.get("final_answer") == "a")


def game_report(exp: Experiment, arm: str, problem: str, seed=0, *, manifest: bool = False) -> dict:
    runner = exp._arms[arm].runner(exp.run_log, exp._problems[problem], seed)
    players = {f"prop_{i:02d}.g0": Absent.remove(f"prop_{i:02d}.g0") for i in range(3)}
    game = CounterfactualGame(runner, exp.cell_run_id(arm, problem, seed), players, value=correct_a,
                              empty_value=0, on_failure=0)
    report = game.report()
    if manifest:
        game.write_manifest()
    return report


def test_attribution_is_recorded_per_cell_and_aggregated_across_problems():
    exp, _ = make_experiment()
    exp.run(arms=["verified"])
    roles = {"prop_00.g0": "anchor", "prop_01.g0": "others", "prop_02.g0": "others"}
    for problem in exp.problem_ids:
        record = exp.record_attribution("verified", problem, 0, game_report(exp, "verified", problem, manifest=True),
                                        roles=roles)
        assert record["run_id"] == exp.cell_run_id("verified", problem, 0) and record["source_checked"] is True
        assert sum(record["roles"].values()) == record["v_full"] - record["v_empty"]
    # odd problems: "a" wins only with the anchor present -> the anchor holds the whole value
    assert exp.attributions("verified")[1]["roles"] == {"anchor": F(1), "others": F(0)}
    # even problems: "a" wins only when both "b" proposals are absent
    assert exp.attributions("verified")[0]["roles"] == {"anchor": F(1, 3), "others": F(-1, 3)}
    out = exp.attribution("verified", seed=2, n_boot=300)
    assert out["n_problems"] == 6 and out["n_without_attribution"] == 0 and out["n_dropped"] == 0
    anchor, others = out["roles"]["anchor"], out["roles"]["others"]
    assert anchor["mean"] == F(2, 3) and others["mean"] == F(-1, 6)
    assert (anchor["n_positive"], anchor["n_negative"], anchor["n_zero"]) == (6, 0, 0)
    assert (others["n_positive"], others["n_negative"], others["n_zero"]) == (0, 3, 3)
    assert anchor["p_value"] == F(1, 32) and others["p_value"] == F(1, 4)
    assert anchor["p_adjusted"] == F(1, 16) and others["p_adjusted"] == F(1, 4)
    assert F(1, 3) <= anchor["interval"]["low"] <= F(2, 3) <= anchor["interval"]["high"] <= 1
    assert F(-1, 3) <= others["interval"]["low"] <= F(-1, 6) <= others["interval"]["high"] <= 0
    report = exp.verify()
    assert report["ok"] and report["attributions"] == 6 and report["manifests_checked"] == 6
    assert [e.type for e in exp.log.read(exp.chain_id)].count(ATTRIBUTION_EVENT) == 6
    assert exp.report(on_missing="complete")["attribution"]["verified"]["roles"]["anchor"]["mean"] == F(2, 3)


def test_attribution_records_are_bound_to_their_cell():
    exp, _ = make_experiment()
    exp.run(arms=["verified"], problems=["p0", "p1"])
    report = game_report(exp, "verified", "p1")
    with pytest.raises(ExperimentError, match="is about run"):
        exp.record_attribution("verified", "p0", 0, report)
    with pytest.raises(ExperimentError, match="has no record"):
        exp.record_attribution("vote", "p0", 0, report)
    with pytest.raises(ExperimentError, match="efficiency"):
        exp.record_attribution("verified", "p1", 0, dict(report, v_full=F(5)))
    with pytest.raises(ExperimentError, match="no role"):
        exp.record_attribution("verified", "p1", 0, report, roles={"prop_00.g0": "anchor"})
    with pytest.raises(ExperimentError, match="'shapley'"):
        exp.record_attribution("verified", "p1", 0, {"values": {}})
    assert exp.attributions() == []
    exp.record_attribution("verified", "p1", 0, report)
    with pytest.raises(ExperimentError, match="already has an attribution"):
        exp.record_attribution("verified", "p1", 0, report)
    # a named manifest that was never written to the log is reported by verify
    assert report["manifest_digest"] and not exp.verify()["ok"]
    assert "manifest" in exp.verify()["problems"][0]
    plain = exp.record_attribution("verified", "p0", 0, {"shapley": {"x": 1, "y": F(1, 2)}})
    assert plain["source_checked"] is False and plain["roles"] == {"x": F(1), "y": F(1, 2)}


def test_attribution_over_a_subset_of_problems_and_seeds_is_labelled():
    exp, _ = make_experiment(seeds=(0, 1))
    exp.run(arms=["verified"])
    for problem in ("p0", "p1"):
        for seed in (0, 1):
            exp.record_attribution("verified", problem, seed, game_report(exp, "verified", problem, seed))
    exp.record_attribution("verified", "p2", 0, game_report(exp, "verified", "p2", 0))
    with pytest.raises(IncompleteExperiment, match="some declared seeds only"):
        exp.attribution("verified")
    out = exp.attribution("verified", on_missing="complete", n_boot=100)
    assert out["n_problems"] == 2 and out["n_dropped"] == 1 and out["n_without_attribution"] == 3
    with pytest.raises(IncompleteExperiment, match="no attribution"):
        exp.attribution("vote")


def test_aggregate_attribution_refuses_problems_with_different_roles():
    vectors = {"p0": {"s1": F(1, 2), "s2": F(1, 2)}, "p1": {"s1": 1, "s2": 0}, "p2": {"s1": F(-1, 4), "s2": F(1, 4)}}
    out = aggregate_attribution(vectors, seed=0, n_boot=200, correction=None)
    assert out["roles"]["s1"]["mean"] == F(5, 12) and out["roles"]["s2"]["mean"] == F(1, 4)
    assert out["roles"]["s1"]["p_value"] == out["roles"]["s1"]["p_adjusted"] == sign_test(2, 1) == 1
    assert out["roles"]["s2"]["n_zero"] == 1 and out["correction"] is None and out["n_problems"] == 3
    with pytest.raises(ExperimentError, match="roles"):
        aggregate_attribution({"p0": {"s1": 1}, "p1": {"s1": 1, "s2": 0}}, seed=0)
    with pytest.raises(ExperimentError):
        aggregate_attribution({}, seed=0)
    with pytest.raises(ValueError):
        aggregate_attribution(vectors, seed=0, correction="bonferroni")


def test_attribution_stats_reads_game_reports_and_applies_holm():
    reports = [{"shapley": {"a": F(1, 2), "b": F(1, 2), "j": F(0)}} for _ in range(5)]
    reports.append({"a": F(1), "b": F(-1), "j": F(0)})  # a plain vector is accepted too
    out = attribution_stats(reports, correction="holm", roles={"a": "s1", "b": "s1", "j": "s2"}, n_boot=100)
    assert out["n_problems"] == 6 and out["roles"]["s1"]["mean"] == F(5, 6) and out["roles"]["s2"]["mean"] == 0
    assert out["roles"]["s1"]["p_value"] == F(1, 16) and out["roles"]["s1"]["p_adjusted"] == F(1, 8)
    assert out["roles"]["s2"]["p_value"] == 1 == out["roles"]["s2"]["p_adjusted"]
    named = attribution_stats({"q1": reports[0], "q2": reports[5]}, n_boot=50)
    assert named["n_problems"] == 2 and set(named["roles"]) == {"a", "b", "j"}


# ---------------------------------------------------------------- export
def test_export_is_plain_json_exact_and_deterministic(tmp_path):
    exp, _ = make_experiment()
    exp.run()
    exp.record_attribution("verified", "p1", 0, {"shapley": {"x": F(1, 3), "y": F(2, 3)}})
    path = tmp_path / "experiment.json"
    text = exp.export_json(str(path), seed=4, n_boot=200)
    assert path.read_text(encoding="utf-8") == text + "\n" and text == exp.export_json(seed=4, n_boot=200)
    data = json.loads(text)
    assert data == exp.export(seed=4, n_boot=200)
    assert data["kind"] == EXPERIMENT_KIND and data["name"] == "demo" and data["digest"] == exp.digest()
    assert data["n_cells"] == 12 and data["n_pending"] == 0 and len(data["cells"]) == 12
    assert data["accuracy"]["verified"]["accuracy"] == "1/2" and data["accuracy"]["vote"]["accuracy"] == 0
    assert F(data["accuracy"]["verified"]["accuracy"]) == exp.accuracy("verified")["accuracy"]
    assert data["comparisons"][0]["p_value"] == "1/4" and data["comparisons"][0]["test"] == "mcnemar_exact"
    assert data["statistics"] == {"seed": 4, "n_boot": 200, "confidence": "19/20", "correction": "holm",
                                  "on_missing": "raise"}
    assert data["cost"]["verified"]["fresh_calls_per_cell"] == 6
    assert data["attribution"]["verified"]["roles"]["x"]["mean"] == "1/3"
    assert data["cells"][0]["run_id"] == "demo/verified/p0/0" and len(data["cells"][0]["run_digest"]) == 64
    assert exp.export_json(seed=5, n_boot=200) != text or data["accuracy"]["verified"]["interval"]["seed"] == 4


def test_to_plain_is_exact_and_refuses_what_json_cannot_hold():
    assert to_plain({"a": F(3, 1), "b": F(1, 3), 3: (1, 2), "s": {"y", "x"}}) == \
        {"a": 3, "b": "1/3", "3": [1, 2], "s": ["x", "y"]}
    assert to_plain(0.1) == 0.1 and to_plain(None) is None and to_plain(True) is True
    with pytest.raises(ValueError):
        to_plain(float("inf"))
    with pytest.raises(ValueError):
        to_plain(object())


def test_seeds_that_are_not_simple_tokens_get_a_hashed_run_id_tag():
    counter = Counting()
    exp = Experiment(MemoryLog(), "tags", arms=[make_arm("vote", MajorityVote(), counter, verifier=False)],
                     problems=make_problems(1), seeds=[-3, "s 1", ["a", 2]], score=AnswerMatches())
    assert exp.cell_run_id("vote", "p0", -3) == "tags/vote/p0/-3"
    tags = [exp.cell_run_id("vote", "p0", s).rsplit("/", 1)[1] for s in ("s 1", ["a", 2])]
    assert all(t.startswith("h") and len(t) == 13 for t in tags) and tags[0] != tags[1]
    exp.run()
    assert [c["seed"] for c in exp.cells()] == [-3, "s 1", ["a", 2]] and exp.verify()["ok"]


# ---------------------------------------------------------------- import hygiene
def test_experiment_module_is_stdlib_only_and_not_imported_by_the_package():
    tree = ast.parse((PACKAGE / "experiment.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in sys.stdlib_module_names, alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            assert node.module == "__future__" or node.module.split(".")[0] in sys.stdlib_module_names, node.module
    code = (
        "import sys, jepadag\n"
        "assert 'jepadag.experiment' not in sys.modules\n"
        "import jepadag.experiment\n"
        "assert 'torch' not in sys.modules and 'numpy' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=REPO, check=True)

"""T2.7: the hybrid fails closed.  A NaN energy is a terminal verifier failure that records
nothing and is never retried; the phi's validity filter and quorum decide what happens
next; a candidate with no energy is refused by the policy; and a changed checkpoint
fingerprint under a counterfactual pin refuses instead of silently re-scoring."""

from __future__ import annotations

from fractions import Fraction as F

import pytest

from jepadag.hybrid import PhiExecutor, ProposerExecutor, VerifierExecutor, phi_game
from jepadag.log import EventType
from jepadag.runner import CounterfactualViolation, Runner
from jepadag.selectors import EnergyAnchored, MajorityVote

from ._hybrid_fixtures import (
    CHECKPOINT,
    EnergyTable,
    PlantedProposer,
    count_events,
    ids,
    run_s1s2,
    standard_validity,
)

HERO = [5, 5, 13, 13, 7]
WM = ids("wm", 5, 1)


def nan_energy():
    return EnergyTable({5: 0.9, 13: 0.2, 7: float("nan")})


def test_t27_nan_energy_is_terminal_records_nothing_and_is_excluded_at_phi():
    run = run_s1s2(HERO, nan_energy(), EnergyAnchored(margin=0.5), validity=standard_validity(), max_retries=3)
    res = run.result
    rec = res.graph.nodes["wm_04.g1"]
    assert rec.state == "failed" and rec.attempts == 1  # never retried despite max_retries=3
    assert rec.error["reason"] == "non_finite_energy" and rec.error["type"] == "TerminalError"
    assert run.verifier.calls[7] == 1
    assert count_events(run.log, run.run_id, EventType.ACTIVITY_RECORDED, "wm_04.g1") == 0  # nothing recorded
    out = res.terminal_output  # quorum 1: the merge proceeds over the 4 valid contributors
    assert out["final_answer"] == 13
    assert out["phi"]["validity"]["excluded"] == {"wm_04.g1": "non_finite_energy"}
    assert out["phi"]["validity"]["n_valid"] == 4
    game = phi_game(run.log, run.run_id, "phi.g2", 13)
    assert game.players == tuple(WM[:4]) and (game.n_valid, game.n_excluded) == (4, 1)
    assert sum(game.shapley().values()) == F(1)


def test_t27_nan_energy_with_full_quorum_fails_the_merge_closed():
    run = run_s1s2(HERO, nan_energy(), EnergyAnchored(margin=0.5), validity=standard_validity(), min_valid=5,
                   max_retries=3)
    res = run.result
    phi = res.graph.nodes["phi.g2"]
    assert phi.state == "failed" and phi.attempts == 1
    assert phi.error["reason"] == "quorum_not_met"
    assert res.status == "partial" and res.terminal_output is None
    assert res.replay.ok  # a fail-closed run is still a verified run
    with pytest.raises(ValueError):  # no answer to agree with: the 'ans' game is undefined
        phi_game(run.log, run.run_id, "phi.g2", value="ans")
    game = phi_game(run.log, run.run_id, "phi.g2", 13)  # every coalition is below quorum
    assert game.players == tuple(WM[:4]) and set(game.shapley().values()) == {F(0)}


def test_t27_non_numeric_and_infinite_energies_fail_closed_too():
    for bad in (float("inf"), "0.3", True, None):
        run = run_s1s2([5, 13], EnergyTable({5: 0.9, 13: bad}), EnergyAnchored(margin=0.5),
                       validity=standard_validity())
        assert run.result.graph.nodes["wm_01.g1"].error["reason"] == "non_finite_energy", bad
        assert run.result.terminal_output["final_answer"] == 5


def test_t27_candidate_without_energy_is_refused_by_the_policy():
    def no_energy_verifier(ctx):
        (prop,) = ctx.inputs.values()
        return dict(prop)  # forgets to score

    run = run_s1s2(HERO, {5: 0.9}, EnergyAnchored(margin=0.5), overrides={"wm": no_energy_verifier}, max_retries=2)
    phi = run.result.graph.nodes["phi.g2"]
    assert phi.state == "failed" and phi.attempts == 1
    assert phi.error["reason"] == "malformed_candidate" and "energy" in phi.error["message"]
    # an explicit validity filter turns the same situation into a logged exclusion instead
    filtered = run_s1s2(HERO, {5: 0.9}, EnergyAnchored(margin=0.5), validity=standard_validity(),
                        overrides={"wm": no_energy_verifier}, min_valid=1)
    assert filtered.result.graph.nodes["phi.g2"].error["reason"] == "quorum_not_met"
    assert filtered.result.graph.nodes["phi.g2"].error["message"].count("missing:energy") == 5


def test_t27_checkpoint_change_under_pin_refuses_without_scoring_pinned_nodes():
    run = run_s1s2(HERO, {5: 0.9, 13: 0.2, 7: 0.8}, EnergyAnchored(margin=0.5), validity=standard_validity())
    src = run.result
    energy_b = EnergyTable({5: 0.9, 13: 0.2, 7: 0.8})
    runner_b = Runner(run.log, {
        "prop": ProposerExecutor(PlantedProposer(HERO)),
        "wm": VerifierExecutor(energy_b, checkpoint="ckpt-B"),
        "phi": run.phi,
    })
    with pytest.raises(CounterfactualViolation, match="not pinned"):
        runner_b.counterfactual(src.run_id, resample=("prop_00.g0",))
    assert energy_b.total == 1  # only the cone's wm_00 was scored under ckpt-B; no pinned node was
    (cf_id,) = [r for r in run.log.runs() if r != src.run_id]
    assert count_events(run.log, cf_id, EventType.RUN_ABORTED) == 1
    # copy mode never re-executes non-descendants, so nothing is silently re-scored either
    copied = runner_b.counterfactual(src.run_id, resample=("prop_00.g0",), pinned_mode="copy")
    assert energy_b.total == 2
    assert {copied.graph.nodes[n].origin for n in WM[1:]} == {"pinned_copy"}
    fp = copied.graph.activities["wm_00.g1"]
    assert {a.fingerprint["checkpoint"] for a in fp.values()} == {"ckpt-B"}
    assert {a.fingerprint["checkpoint"] for n in WM[1:] for a in copied.graph.activities[n].values()} == {CHECKPOINT}


def test_t27_proposer_returning_no_answer_is_a_terminal_failure():
    run = run_s1s2(["A", "B"], None, MajorityVote(), overrides={
        "prop": ProposerExecutor(lambda r: {"reasoning": "..."}),
    }, max_retries=2)
    rec = run.result.graph.nodes["prop_00.g0"]
    assert rec.state == "failed" and rec.attempts == 1 and rec.error["reason"] == "malformed_proposal"
    phi = run.result.graph.nodes["phi.g1"]  # both proposers failed: nothing valid to merge
    assert phi.error["reason"] == "quorum_not_met"
    assert "'prop_00.g0': 'malformed_proposal'" in phi.error["message"]


def test_verifier_executor_argument_contract():
    with pytest.raises(ValueError):
        VerifierExecutor(lambda r: 0.0, checkpoint="")
    with pytest.raises(ValueError):
        VerifierExecutor(lambda r: 0.0, checkpoint="c", fingerprint={"checkpoint": "d"})
    with pytest.raises(ValueError):
        VerifierExecutor(lambda r: 0.0, checkpoint="c", score_field="energy")
    with pytest.raises(TypeError):
        VerifierExecutor(5, checkpoint="c")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ProposerExecutor(lambda r: 1, cost=-1.0)
    with pytest.raises(TypeError):
        PhiExecutor(EnergyAnchored(), validity={"required_fields": []})  # type: ignore[arg-type]

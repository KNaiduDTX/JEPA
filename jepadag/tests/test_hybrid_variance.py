"""Thesis B node variance by exact counterfactual resampling: T2.10 (a deterministic
verifier has flip rate exactly 0; a history-dependent one does not; a keyed RNG restores 0)
and the T1.9 equivalent (phi has flip rate 0; proposer variance is positional in a tie
regime)."""

from __future__ import annotations

import random
from fractions import Fraction as F
from itertools import cycle

import pytest

from jepadag.determinism import rng_for
from jepadag.hybrid import ProposerExecutor, VerifierExecutor
from jepadag.runner import Runner
from jepadag.selectors import Candidate, EnergyAnchored, MajorityVote
from jepadag.variance import FlipRate, ResampleOutcome, node_flip_rate, terminal_outcome

from ._hybrid_fixtures import PlantedProposer, exploding, run_s1s2, standard_validity

PLANS = [5, 7, 13, 7, 5]          # only lineage 2 proposes 13
BASE = {5: 0.9, 7: 0.8, 13: 0.35}  # 0.35 < 0.9 - 0.5: the verifier overrides the anchor -> 13


def verifier_run(energy, **kw):
    return run_s1s2(PLANS, energy, EnergyAnchored(margin=0.5), validity=standard_validity(), **kw)


# ----------------------------------------------------------------------------- T2.10


def test_t210_deterministic_verifier_has_flip_rate_exactly_zero():
    run = verifier_run(dict(BASE))
    assert run.result.terminal_output["final_answer"] == 13
    proposer_calls, verifier_calls = run.proposer.total, run.verifier.total
    rate, fresh, outcomes = node_flip_rate(run.runner, run.run_id, "wm_02.g1", 8)
    assert rate == F(0) and isinstance(rate, F)
    assert fresh == 8  # one verifier call per resample ...
    assert run.verifier.total - verifier_calls == 8 and run.verifier.calls[13] == 9
    assert run.proposer.total == proposer_calls  # ... and zero proposer calls
    assert [o.outcome for o in outcomes] == ["13"] * 8 and not any(o.flipped for o in outcomes)
    assert len({o.run_id for o in outcomes}) == 8 and all(isinstance(o, ResampleOutcome) for o in outcomes)
    assert all(o.fresh_calls == 1 for o in outcomes)


def test_t210_history_dependent_verifier_flips():
    """Energy depends on how many calls came before (Guarded A's persistent generator)."""
    state = {"calls": 0}

    def parity_energy(request):
        bump = 0.3 if state["calls"] % 2 else 0.0
        state["calls"] += 1
        return BASE[request["plan"]] + bump

    run = verifier_run(parity_energy)
    assert run.result.terminal_output["final_answer"] == 13  # wm_02 was call #2 (no bump)
    result = node_flip_rate(run.runner, run.run_id, "wm_02.g1", 8)
    assert isinstance(result, FlipRate)
    assert result.rate == F(1, 2)  # odd calls bump wm_02 above the margin and keep the anchor
    assert [o.flipped for o in result.outcomes] == [True, False] * 4
    assert [o.outcome for o in result.outcomes] == ["5", "13"] * 4


def test_t210_persistent_generator_flip_rate_matches_its_draws():
    gen = random.Random(2026)

    def drifting_energy(request):
        return BASE[request["plan"]] + 0.6 * gen.random()

    run = verifier_run(drifting_energy)
    result = node_flip_rate(run.runner, run.run_id, "wm_02.g1", 12)
    # replay the generator: 5 draws in the source run (wm_00..wm_04), then one per resample
    draws = random.Random(2026)
    u = [draws.random() for _ in range(5 + 12)]
    energies = [BASE[p] + 0.6 * u[i] for i, p in enumerate(PLANS)]
    sel = EnergyAnchored(margin=0.5)

    def winner(e2):
        es = energies[:2] + [e2] + energies[3:]
        cands = [Candidate(f"wm_{i:02d}.g1",
                           {"final_answer": p, "energy": es[i], **({"anchor": True} if i == 0 else {})})
                 for i, p in enumerate(PLANS)]
        return sel.select(cands).basis["winner"]

    baseline = winner(energies[2])
    expected = [winner(BASE[13] + 0.6 * u[5 + s]) for s in range(12)]
    assert [o.outcome for o in result.outcomes] == expected
    assert result.rate == F(sum(e != baseline for e in expected), 12)
    assert result.rate > 0


def test_t210_keyed_rng_verifier_has_flip_rate_zero_and_fresh_seeds_resample_it():
    def keyed_verifier(ctx):
        (prop,) = ctx.inputs.values()
        noise = ctx.rng("verifier-noise")  # sha256(run_seed, node_id, material): no shared state
        energy = ctx.record("wm_energy", {"plan": prop["final_answer"]},
                            lambda: BASE[prop["final_answer"]] + 0.6 * noise.random(),
                            fingerprint={"checkpoint": "keyed"})
        return {**prop, "energy": energy}

    run = verifier_run(dict(BASE), overrides={"wm": keyed_verifier}, run_seed=7)
    same = node_flip_rate(run.runner, run.run_id, "wm_02.g1", 8)
    assert same.rate == 0 and same.fresh_calls == 8
    # varying the run seed per resample draws fresh keyed streams; the flips are exactly predictable
    seeds = list(range(100, 116))
    fresh = node_flip_rate(run.runner, run.run_id, "wm_02.g1", 16, seeds=seeds)
    wm_outputs = {n: o for n, o in run.result.outputs.items() if n.startswith("wm_")}
    baseline = terminal_outcome(run.result.terminal_output)
    expected = []
    for seed in seeds:
        e2 = BASE[13] + 0.6 * rng_for(seed, "wm_02.g1", "verifier-noise").random()
        cands = [Candidate(n, {**o, "energy": e2} if n == "wm_02.g1" else o) for n, o in wm_outputs.items()]
        expected.append(EnergyAnchored(margin=0.5).select(cands).basis["winner"])
    assert [o.outcome for o in fresh.outcomes] == expected
    assert fresh.rate == F(sum(e != baseline for e in expected), 16)
    assert 0 < fresh.rate < 1  # fresh keyed streams do resample the verifier


def test_t210_phi_resample_is_free_and_never_flips():
    run = verifier_run(dict(BASE))
    rate, fresh, outcomes = node_flip_rate(run.runner, run.run_id, "phi.g2", 5)
    assert (rate, fresh) == (F(0), 0)
    assert all(o.fresh_calls == 0 for o in outcomes)


def test_flip_rate_in_copy_mode_never_calls_non_descendant_executors():
    run = verifier_run(dict(BASE))
    guard = Runner(run.log, {"prop": exploding, "wm": run.runner.registry["wm"], "phi": run.phi})
    rate, fresh, _ = node_flip_rate(guard, run.run_id, "wm_02.g1", 3, pinned_mode="copy")
    assert (rate, fresh) == (F(0), 3)


# ----------------------------------------------------------------------------- T1.9 equivalent


def test_t19_majority_node_variance_is_positional_in_a_tie_regime():
    """[5,5,13,13,7] merges to 5.  Resampling with the planted cycle [13, 7, 5] x 8:
    prop_00 flips 6/8 (13 wins outright; 7 ties 13 and comes first); prop_02 never flips
    (a 13-holder cannot break the tie that 5 wins by coming first); phi flips 0 at 0 calls."""
    run = run_s1s2([5, 5, 13, 13, 7], None, MajorityVote())
    assert run.result.terminal_output["final_answer"] == 5

    def cycling():
        answers = cycle([13, 7, 5])
        return ProposerExecutor(lambda request: next(answers))

    r0 = node_flip_rate(run.runner, run.run_id, "prop_00.g0", 8, executor=cycling())
    assert (r0.rate, r0.fresh_calls) == (F(6, 8), 8)
    assert [o.flipped for o in r0.outcomes] == [True, True, False, True, True, False, True, True]
    assert [o.outcome for o in r0.outcomes] == ["13", "7", "5", "13", "7", "5", "13", "7"]
    r2 = node_flip_rate(run.runner, run.run_id, "prop_02.g0", 8, executor=cycling())
    assert (r2.rate, r2.fresh_calls) == (F(0), 8)
    rphi = node_flip_rate(run.runner, run.run_id, "phi.g1", 8)
    assert (rphi.rate, rphi.fresh_calls) == (F(0), 0)


def test_custom_outcome_and_argument_contract():
    run = run_s1s2([5, 5, 13], None, MajorityVote())
    by_votes = node_flip_rate(run.runner, run.run_id, "prop_02.g0", 2,
                              executor=ProposerExecutor(lambda r: 5),
                              outcome=lambda out: out["phi"]["basis"]["votes"])
    assert by_votes.rate == 1  # the winner stays 5 but the vote pattern changes
    with pytest.raises(ValueError):
        node_flip_rate(run.runner, run.run_id, "prop_00.g0", 0)
    with pytest.raises(ValueError):
        node_flip_rate(run.runner, run.run_id, "prop_00.g0", 2, seeds=[1])
    with pytest.raises(ValueError):
        node_flip_rate(run.runner, run.run_id, "prop_09.g0", 2)
    assert terminal_outcome(None) is None and terminal_outcome({"answer": 1}) == {"answer": 1}
    assert PlantedProposer([1]).total == 0
    assert VerifierExecutor(lambda r: 0.0, checkpoint="c").fingerprint == {"checkpoint": "c"}

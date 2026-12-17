"""The INTACT experiments: the pairing-gap measurement (torch) and the tie-share MODEL
ESTIMATE (standard library), checked for their exact parts and internal consistency."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

from jepadag.experiments import tie_share_model as tsm

# ===================================================================== tie-share model


def test_tie_patterns_have_exact_exchangeable_break_probabilities():
    rows = {row["pattern"]: row for row in tsm.tie_pattern_table()}
    assert rows["2*-2-1"]["p_break_to_wrong"] == Fraction(1, 2)
    assert rows["1*-1-1-1-1"]["p_break_to_wrong"] == Fraction(4, 5)
    assert rows["1*-1-1-1"]["p_break_to_wrong"] == Fraction(3, 4)
    assert rows["1*-1-1"]["p_break_to_wrong"] == Fraction(2, 3)
    assert rows["2*-2"]["p_break_to_wrong"] == rows["1*-1"]["p_break_to_wrong"] == Fraction(1, 2)
    assert rows["1*-1-1-1-1"]["orderings"] == 120 and rows["2*-2-1"]["orderings"] == 30
    assert set(rows) == {"1*-1", "1*-1-1", "2*-2", "1*-1-1-1", "2*-2-1", "1*-1-1-1-1"}
    with pytest.raises(ValueError):
        tsm.tie_break_probability(0)


def test_ewens_and_beta_binomial_are_normalized_distributions():
    for alpha in (1e-3, 0.5, 1.0, 7.0, 1e4):
        for n in range(6):
            pmf = tsm.ewens_pmf(n, alpha)
            assert math.isclose(math.fsum(p for _, p in pmf), 1.0, rel_tol=1e-12)
        two = dict(tsm.ewens_pmf(2, alpha))
        assert math.isclose(two[(2,)], 1 / (1 + alpha)) and math.isclose(two[(1, 1)], alpha / (1 + alpha))
    for kappa in (0.1, 1.0, 50.0, math.inf):
        pmf = tsm.correct_count_pmf(0.3, kappa)
        assert math.isclose(math.fsum(pmf), 1.0, rel_tol=1e-12)
        assert math.isclose(math.fsum(c * p for c, p in enumerate(pmf)), tsm.K * 0.3, rel_tol=1e-9)
    assert tsm.correct_count_pmf(0.3, math.inf)[2] == pytest.approx(math.comb(5, 2) * 0.09 * 0.343)


def test_exact_model_limits():
    # alpha -> 0: all wrong branches agree, so K=5 can never tie (5 = c + (5 - c), odd).
    assert tsm.exact_stats(0.5, math.inf, 1e-9).p_tie_dilution < 1e-8
    # alpha -> inf: all wrong answers distinct; with exactly one correct branch gold ties
    # four singletons and breaks to wrong with probability 4/5.
    stats = tsm.exact_stats(0.5, math.inf, 1e9)
    one_correct = math.comb(5, 1) * 0.5 ** 5
    assert stats.p_tie_11111 == pytest.approx(one_correct * 4 / 5, rel=1e-6)
    assert stats.p_strict_dilution == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("target", tsm.TARGETS, ids=lambda t: t.name)
def test_calibration_reproduces_the_reported_targets(target):
    events, n = target.math_dilutions
    fit, boundary = tsm.calibrate_kappa(target, events / n)
    assert fit.exact.mean_distinct == pytest.approx(target.mean_distinct, abs=1e-6)
    assert fit.exact.merge_accuracy == pytest.approx(target.merge_accuracy, abs=1e-6)
    if not boundary:
        assert fit.exact.p_dilution == pytest.approx(events / n, abs=1e-6)
    lo, hi = tsm.feasible_kappa_interval(target)
    assert lo <= fit.kappa <= hi


def test_dilution_probability_increases_with_kappa_on_the_fitted_family():
    target = tsm.TARGETS[2]  # qwen2.5: feasible over a wide kappa range
    rates = [tsm.fit_alpha(target, kappa).exact.p_dilution for kappa in (0.5, 1.0, 2.0, 8.0, math.inf)]
    assert rates == sorted(rates)
    assert tsm.fit_alpha(tsm.TARGETS[0], math.inf) is None  # homogeneous p cannot fit deepseek


def test_simulation_matches_the_exact_model_within_monte_carlo_error():
    target = tsm.TARGETS[1]
    fit, _ = tsm.calibrate_kappa(target, target.math_dilutions[0] / target.math_dilutions[1])
    sim = tsm.simulate(fit, 30_000, seed=11, check=500)
    assert sim.checked_against_selector == 500
    p, se = sim.mean_and_se(sim.dilution)
    assert abs(p - fit.exact.p_dilution) <= 5 * se
    share, share_se = sim.tie_share()
    assert abs(share - fit.exact.tie_share) <= 5 * share_se
    mean, mean_se = sim.mean_distinct()
    assert abs(mean - fit.exact.mean_distinct) <= 5 * mean_se
    again = tsm.simulate(fit, 2_000, seed=11, check=0)
    assert again.dilution == tsm.simulate(fit, 2_000, seed=11, check=0).dilution


def test_wilson_interval():
    lo, hi = tsm.wilson_interval(7, 80)
    assert 0 < lo < 7 / 80 < hi < 1
    assert tsm.wilson_interval(0, 10)[0] == 0.0
    with pytest.raises(ValueError):
        tsm.wilson_interval(11, 10)


def test_tie_share_report_labels_model_estimates(capsys):
    assert tsm.main(["--problems", "2000"]) == 0
    text = capsys.readouterr().out
    assert text.count("MODEL ESTIMATE") >= 5
    assert "2*-2-1" in text and "4/5" in text and "pooled" in text


# ===================================================================== pairing gap


def test_pairing_gap_measurements_separate_the_semantics():
    pytest.importorskip("torch")
    pytest.importorskip("jepa")
    from jepadag.experiments.pairing_gap import measure, parse_horizons, summarize

    rows = measure(2, [1, 2, 3], batch=2, seed=0)
    assert len(rows) == 2 * 3 * 2
    for row in rows:
        assert row.aligned_rel_gap <= 1e-5 and row.aligned_latent_gap <= 1e-5
        if row.horizon == 1:
            assert row.legacy_rel_gap <= 1e-5 and row.plan_l2 == 0.0
        else:
            assert row.legacy_latent_gap > 1e-3
        if row.horizon == 2:
            assert row.plan_l2 == 0.0  # same plan, different imagined terminal latent
        if row.horizon == 3:
            assert row.plan_l2 > 0.0
    summary = summarize(rows)
    assert [s.horizon for s in summary] == [1, 2, 3]
    assert summary[2].plans_differ == 1.0 and summary[0].plans_differ == 0.0
    assert parse_horizons("1-3,5") == [1, 2, 3, 5]
    with pytest.raises(ValueError):
        parse_horizons("0-2")


def test_pairing_gap_cli_prints_the_table(capsys):
    pytest.importorskip("torch")
    pytest.importorskip("jepa")
    from jepadag.experiments.pairing_gap import main

    assert main(["--models", "1", "--horizons", "1-2", "--batch", "1"]) == 0
    text = capsys.readouterr().out
    assert "legacy   step 1: (z_t,h-1) (zhat1,a1)" in text
    assert "aligned  step 1: (z_t,a0) (zhat1,a1)" in text
    assert "UNTRAINED" in text


def test_sensitivity_band_pairs_each_wilson_end_with_its_own_fit():
    """Regression: the band used to sort shares and kappas independently (reversing the
    pairing) and did not flag ends clamped at the feasibility boundary."""
    deepseek = tsm.TARGETS[0]
    lo, hi = tsm.sensitivity_band(deepseek)
    assert (lo.rate, hi.rate) == tsm.wilson_interval(*deepseek.math_dilutions) and lo.rate < hi.rate
    for end in (lo, hi):
        fit, boundary = tsm.calibrate_kappa(deepseek, end.rate)
        assert (end.kappa, end.tie_share, end.at_boundary) == (fit.kappa, fit.exact.tie_share, boundary)
    # the low-rate end has the smaller kappa and the LARGER share; the high end is clamped
    assert lo.kappa < hi.kappa and lo.tie_share > hi.tie_share
    assert not lo.at_boundary and hi.at_boundary
    text = tsm.format_band((lo, hi))
    assert text.count("*") == 1 and text.endswith("*")
    assert text.index(f"rate {lo.rate:.3f}") < text.index(f"rate {hi.rate:.3f}")

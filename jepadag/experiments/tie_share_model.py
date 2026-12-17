"""MODEL ESTIMATE: what share of majority-vote dilutions are tie-decided?

A *dilution* is a merged run whose majority vote is wrong although some branch was
correct (``jepadag.audit``).  It is *tie-decided* when gold's vote count equals the
largest wrong count (the declared lowest-order tie-break, not the votes, chose against
gold: patterns 2*-2-1 and 1*-1-1-1-1 at K = 5) and *strict* when a wrong answer out-voted
gold.  The paper reports 41 dilutions but not this split; this script estimates it under
an explicit generative model.  Every number it prints except section [1] is a MODEL
ESTIMATE, not a measurement.

Generative model (K = 5 branches per problem)
  * per-problem branch accuracy ``p ~ Beta(mu*kappa, (1-mu)*kappa)`` (``kappa = inf``:
    every problem has ``p = mu``); each branch is independently correct with probability
    ``p``;
  * the wrong branches' answers follow a Chinese-restaurant process with concentration
    ``alpha`` (a new wrong answer with probability ``alpha / (alpha + n)`` for the
    ``(n+1)``-th wrong branch, else an existing wrong answer chosen by popularity);
  * the merge is majority vote with the lowest-order tie-break (``jepadag.selectors.
    MajorityVote``), branch positions being exchangeable.

Calibration per model (exact, no simulation noise)
  The model's expectations are computed in closed form: the number of correct branches is
  beta-binomial, the wrong-answer partition follows the Ewens sampling formula, and a tie
  between gold and ``t`` wrong groups of the same size breaks to gold with probability
  ``1/(t+1)`` (exchangeable positions).  For a given ``kappa``:
    - ``mu`` is set by bisection so the exact merge accuracy equals the reported MATH-500
      merge accuracy;
    - ``alpha`` is set by bisection (on ``log alpha``, with ``mu`` re-fitted at every
      step) so the exact mean number of distinct answers among all 5 branches equals the
      reported Table-3 value.
  ``kappa`` (the spread of problem difficulty) is not identified by those two targets.  A
  single shared ``kappa`` cannot fit all four models, and ``kappa = inf`` cannot fit
  deepseek at all, so ``kappa`` is calibrated per model by bisection to the observed
  MATH dilution rate (e.g. 7/80); when that rate lies outside the model's feasible range the
  nearest feasible ``kappa`` is used and flagged.  The same calibration at both ends of the
  rate's 95% Wilson interval gives the band shown under "sensitivity".

Simulation
  With the calibrated parameters, ``--problems`` (default 200000) problems per model are
  simulated with a fixed seed; P(dilution), the tie/strict shares and their Monte-Carlo
  standard errors are reported next to the exact model values (which they must match
  within a few SE).  The simulator's merge is checked against ``MajorityVote`` on a
  sample of problems.

Run from the INTACT repository root: ``python -m jepadag.experiments.tie_share_model``.
Standard library only.
"""

from __future__ import annotations

import argparse
import functools
import math
import random
import sys
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterator, Sequence

from ..audit import classify_dilution
from ..selectors import Candidate, MajorityVote

__all__ = [
    "K",
    "ModelTarget",
    "TARGETS",
    "integer_partitions",
    "ewens_pmf",
    "correct_count_pmf",
    "ExactStats",
    "conditional_table",
    "exact_stats",
    "fit_mu",
    "fit_alpha",
    "Fit",
    "feasible_kappa_interval",
    "calibrate_kappa",
    "SimStats",
    "simulate",
    "tie_break_probability",
    "tie_pattern_table",
    "wilson_interval",
    "BandEnd",
    "sensitivity_band",
    "format_band",
    "main",
]

#: Branches per problem.
K = 5

_ALPHA_RANGE = (1e-8, 1e6)
_KAPPA_RANGE = (1e-2, 1e4)
#: Bisection steps: mu to ~1e-12 absolute, log(alpha) and log(kappa) to ~1e-10.
_MU_STEPS = 42
_LOG_STEPS = 48
_KAPPA_GRID = 25


@dataclass(frozen=True)
class ModelTarget:
    """Reported statistics of one model (paper Tables 2/3 and the dilution sweep counts).

    ``math_dilutions`` is ``(events, problems)`` on MATH; ``other_dilutions`` maps another
    benchmark to its ``(events, problems)`` (used only for the extrapolated totals).
    """

    name: str
    mean_distinct: float
    merge_accuracy: float
    math_dilutions: tuple[int, int]
    other_dilutions: tuple[tuple[str, int, int], ...]


#: Inputs from the paper (Table 3 mean distinct answers, MATH-500 merge accuracy, and the
#: dilution events per sweep; 41 events in total).
TARGETS: tuple[ModelTarget, ...] = (
    ModelTarget("deepseek-v4-flash", 1.13, 0.96, (1, 80), (("AIME", 0, 30), ("APEX", 1, 12))),
    ModelTarget("qwen3-30b-a3b", 2.12, 0.88, (7, 80), (("AIME", 3, 30),)),
    ModelTarget("qwen2.5-72b", 2.95, 0.59, (13, 80), (("AIME", 1, 30),)),
    ModelTarget("hermes-4-70b", 3.69, 0.65, (9, 79), (("AIME", 6, 30),)),
)


# =============================================================================== exact model


def integer_partitions(n: int, largest: int | None = None) -> Iterator[tuple[int, ...]]:
    """Yield the integer partitions of ``n`` as non-increasing tuples (``()`` for 0)."""
    if largest is None:
        largest = n
    if n == 0:
        yield ()
        return
    for first in range(min(n, largest), 0, -1):
        for rest in integer_partitions(n - first, first):
            yield (first,) + rest


def ewens_pmf(n: int, alpha: float) -> list[tuple[tuple[int, ...], float]]:
    """Return ``[(block sizes, probability)]`` of the CRP(``alpha``) partition of ``n``
    customers (Ewens sampling formula: ``n! / alpha^(n) * prod_j alpha^m_j /
    (j^m_j m_j!)``, ``alpha^(n)`` the rising factorial).  Probabilities sum to 1."""
    if not alpha > 0:
        raise ValueError("alpha must be > 0")
    if n == 0:
        return [((), 1.0)]
    log_rising = sum(math.log(alpha + i) for i in range(n))
    out = []
    for blocks in integer_partitions(n):
        multiplicity: dict[int, int] = {}
        for size in blocks:
            multiplicity[size] = multiplicity.get(size, 0) + 1
        log_p = math.lgamma(n + 1) - log_rising
        for size, m in multiplicity.items():
            log_p += m * math.log(alpha) - m * math.log(size) - math.lgamma(m + 1)
        out.append((blocks, math.exp(log_p)))
    return out


def correct_count_pmf(mu: float, kappa: float) -> list[float]:
    """Return ``P(c correct of K)`` for ``c = 0..K``: beta-binomial with ``p ~ Beta(mu*kappa,
    (1-mu)*kappa)``, or binomial(``K``, ``mu``) when ``kappa`` is ``math.inf``."""
    if not 0.0 < mu < 1.0:
        raise ValueError("mu must be in (0, 1)")
    if math.isinf(kappa):
        return [math.comb(K, c) * mu ** c * (1.0 - mu) ** (K - c) for c in range(K + 1)]
    if not kappa > 0:
        raise ValueError("kappa must be > 0")
    a, b = mu * kappa, (1.0 - mu) * kappa
    log_norm = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    pmf = []
    for c in range(K + 1):
        log_term = math.lgamma(a + c) + math.lgamma(b + K - c) - math.lgamma(a + b + K)
        pmf.append(math.comb(K, c) * math.exp(log_term - log_norm))
    return pmf


@dataclass(frozen=True)
class ExactStats:
    """Exact expectations of the model (per problem).

    ``p_tie_221`` / ``p_tie_11111`` split ``p_tie_dilution`` by pattern (2*-2-1 and
    1*-1-1-1-1); ``rescue`` is ``E[P(correct under a uniformly random re-ordering);
    dilution]`` (1/2 for 2*-2-1, 1/5 for 1*-1-1-1-1, 0 for strict).
    """

    mean_distinct: float
    merge_accuracy: float
    p_dilution: float
    p_tie_dilution: float
    p_strict_dilution: float
    p_tie_221: float
    p_tie_11111: float
    rescue: float

    @property
    def tie_share(self) -> float:
        """``P(tie-decided | dilution)`` (NaN without dilutions)."""
        return self.p_tie_dilution / self.p_dilution if self.p_dilution > 0 else math.nan


def conditional_table(alpha: float) -> list[tuple[float, ...]]:
    """For ``c = 0..K`` correct branches, the conditional expectations given ``c``:
    ``(distinct, correct, dilution, tie, tie_221, tie_11111, rescue)`` under CRP(alpha)."""
    table = []
    for c in range(K + 1):
        distinct = correct = dilution = tie = tie221 = tie11111 = rescue = 0.0
        for blocks, prob in ewens_pmf(K - c, alpha):
            distinct += prob * ((c > 0) + len(blocks))
            largest = blocks[0] if blocks else 0
            if c > largest:
                correct += prob
            elif c == largest and c > 0:
                tied = blocks.count(c)
                correct += prob / (tied + 1)
                broken = prob * tied / (tied + 1)
                dilution += broken
                tie += broken
                rescue += broken / (tied + 1)  # a random re-ordering rescues w.p. 1/(t+1)
                if c == 2:
                    tie221 += broken
                elif c == 1:
                    tie11111 += broken
            elif c > 0:
                dilution += prob
        table.append((distinct, correct, dilution, tie, tie221, tie11111, rescue))
    return table


def _combine(pmf: Sequence[float], table: Sequence[tuple[float, ...]]) -> ExactStats:
    sums = [math.fsum(pmf[c] * table[c][i] for c in range(K + 1)) for i in range(7)]
    distinct, correct, dilution, tie, tie221, tie11111, rescue = sums
    return ExactStats(distinct, correct, dilution, tie, dilution - tie, tie221, tie11111, rescue)


def exact_stats(mu: float, kappa: float, alpha: float) -> ExactStats:
    """Exact model expectations for parameters ``(mu, kappa, alpha)``."""
    return _combine(correct_count_pmf(mu, kappa), conditional_table(alpha))


def fit_mu(merge_accuracy: float, kappa: float, table: Sequence[tuple[float, ...]]) -> float:
    """Bisection for ``mu`` with exact merge accuracy ``merge_accuracy`` (given the CRP
    table of a fixed ``alpha``).  Merge accuracy increases with ``mu``."""
    if not 0.0 < merge_accuracy < 1.0:
        raise ValueError("merge accuracy must be in (0, 1)")
    lo, hi = 1e-12, 1.0 - 1e-12
    for _ in range(_MU_STEPS):
        mid = 0.5 * (lo + hi)
        if _combine(correct_count_pmf(mid, kappa), table).merge_accuracy < merge_accuracy:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class Fit:
    """A calibrated parameter set and its exact statistics."""

    mu: float
    kappa: float
    alpha: float
    exact: ExactStats


def _fit_at(target: ModelTarget, kappa: float, alpha: float) -> Fit:
    table = conditional_table(alpha)
    mu = fit_mu(target.merge_accuracy, kappa, table)
    return Fit(mu, kappa, alpha, _combine(correct_count_pmf(mu, kappa), table))


@functools.lru_cache(maxsize=None)
def fit_alpha(target: ModelTarget, kappa: float) -> Fit | None:
    """Fit ``alpha`` (bisection on ``log alpha``, ``mu`` re-fitted to the merge accuracy at
    every step) so the exact mean distinct count equals the target.  Returns ``None`` when
    the target lies outside what ``alpha`` in ``[1e-8, 1e6]`` can reach at this ``kappa``."""
    lo, hi = math.log(_ALPHA_RANGE[0]), math.log(_ALPHA_RANGE[1])
    low_fit, high_fit = _fit_at(target, kappa, math.exp(lo)), _fit_at(target, kappa, math.exp(hi))
    goal = target.mean_distinct
    if not low_fit.exact.mean_distinct <= goal <= high_fit.exact.mean_distinct:
        return None
    for _ in range(_LOG_STEPS):
        mid = 0.5 * (lo + hi)
        if _fit_at(target, kappa, math.exp(mid)).exact.mean_distinct < goal:
            lo = mid
        else:
            hi = mid
    return _fit_at(target, kappa, math.exp(0.5 * (lo + hi)))



@functools.lru_cache(maxsize=None)
def feasible_kappa_interval(target: ModelTarget) -> tuple[float, float]:
    """The interval of ``kappa`` in ``[1e-2, 1e4]`` for which :func:`fit_alpha` succeeds.

    Located on a log grid and refined by bisection at each edge that lies inside the
    range (the feasible set is an interval: low ``kappa`` cannot produce many distinct
    answers, high ``kappa`` cannot produce few).  Raises ``ValueError`` if it is empty.
    """
    lo_log, hi_log = math.log(_KAPPA_RANGE[0]), math.log(_KAPPA_RANGE[1])
    grid = [math.exp(lo_log + i * (hi_log - lo_log) / (_KAPPA_GRID - 1)) for i in range(_KAPPA_GRID)]
    feasible = [i for i, k in enumerate(grid) if fit_alpha(target, k) is not None]
    if not feasible:
        raise ValueError(f"no kappa in {_KAPPA_RANGE} fits {target.name}")
    if feasible != list(range(feasible[0], feasible[-1] + 1)):
        raise ValueError(f"feasible kappa set of {target.name} is not an interval")

    def refine(inside: float, outside: float) -> float:
        a, b = math.log(inside), math.log(outside)
        for _ in range(_LOG_STEPS // 2):
            mid = 0.5 * (a + b)
            if fit_alpha(target, math.exp(mid)) is not None:
                a = mid
            else:
                b = mid
        return math.exp(a)

    first, last = feasible[0], feasible[-1]
    lo_k = refine(grid[first], grid[first - 1]) if first > 0 else grid[first]
    hi_k = refine(grid[last], grid[last + 1]) if last < len(grid) - 1 else grid[last]
    return lo_k, hi_k


def calibrate_kappa(target: ModelTarget, dilution_rate: float) -> tuple[Fit, bool]:
    """Choose ``kappa`` so the fitted model's exact P(dilution) equals ``dilution_rate``.

    P(dilution) increases with ``kappa`` along the fitted family (more problems of
    intermediate difficulty), so a bisection on ``log kappa`` over
    :func:`feasible_kappa_interval` is used.  Returns ``(fit, at_boundary)``;
    ``at_boundary`` is True when the rate is outside the feasible range and the nearest
    feasible ``kappa`` was used.
    """
    lo_k, hi_k = feasible_kappa_interval(target)
    low, high = fit_alpha(target, lo_k), fit_alpha(target, hi_k)
    assert low is not None and high is not None
    if dilution_rate <= low.exact.p_dilution:
        return low, True
    if dilution_rate >= high.exact.p_dilution:
        return high, True
    a, b = math.log(lo_k), math.log(hi_k)
    for _ in range(_LOG_STEPS):
        mid = 0.5 * (a + b)
        fit = fit_alpha(target, math.exp(mid))
        assert fit is not None
        if fit.exact.p_dilution < dilution_rate:
            a = mid
        else:
            b = mid
    final = fit_alpha(target, math.exp(0.5 * (a + b)))
    assert final is not None
    return final, False


@dataclass(frozen=True)
class BandEnd:
    """One end of the calibrated sensitivity band: the dilution ``rate`` (a Wilson end),
    the ``kappa`` it calibrates to, the resulting exact ``tie_share``, and ``at_boundary``
    (the rate lies outside the model's feasible range, so ``kappa`` was clamped to the
    nearest feasible value and the share is that boundary fit's, not the rate's)."""

    rate: float
    kappa: float
    tie_share: float
    at_boundary: bool


def sensitivity_band(target: ModelTarget) -> tuple[BandEnd, BandEnd]:
    """Calibrate ``kappa`` at both ends of the 95% Wilson interval of the target's MATH
    dilution rate.  Returns the two :class:`BandEnd` in increasing rate order, each with
    its own kappa and tie share (they are never sorted independently)."""
    lo_rate, hi_rate = wilson_interval(*target.math_dilutions)
    ends = []
    for rate in (lo_rate, hi_rate):
        fit, boundary = calibrate_kappa(target, rate)
        ends.append(BandEnd(rate, fit.kappa, fit.exact.tie_share, boundary))
    return ends[0], ends[1]


def format_band(band: Sequence[BandEnd]) -> str:
    """Render a band as ``rate -> kappa, share`` pairs in rate order; a ``*`` marks an end
    whose rate was outside the feasible range (kappa clamped)."""
    return "; ".join(
        f"rate {end.rate:.3f} -> kappa {end.kappa:.3g}, share {end.tie_share:.3f}"
        f"{'*' if end.at_boundary else ''}"
        for end in band
    )


def wilson_interval(events: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default)."""
    if n <= 0 or not 0 <= events <= n:
        raise ValueError("need 0 <= events <= n and n > 0")
    p = events / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


# =============================================================================== simulation


@dataclass
class SimStats:
    """Counts from :func:`simulate` (all per-problem indicators summed)."""

    problems: int = 0
    distinct_sum: int = 0
    distinct_sq_sum: int = 0
    correct: int = 0
    dilution: int = 0
    tie: int = 0
    tie_221: int = 0
    tie_11111: int = 0
    rescue: float = 0.0
    checked_against_selector: int = 0

    def mean_and_se(self, count: int) -> tuple[float, float]:
        """Proportion ``count / problems`` and its binomial standard error."""
        p = count / self.problems
        return p, math.sqrt(p * (1 - p) / self.problems)

    def mean_distinct(self) -> tuple[float, float]:
        """Mean distinct answers and its standard error."""
        n = self.problems
        mean = self.distinct_sum / n
        var = max(0.0, self.distinct_sq_sum / n - mean * mean) * n / (n - 1)
        return mean, math.sqrt(var / n)

    def tie_share(self) -> tuple[float, float]:
        """``ties / dilutions`` and its standard error (binomial within dilutions)."""
        if self.dilution == 0:
            return math.nan, math.nan
        share = self.tie / self.dilution
        return share, math.sqrt(share * (1 - share) / self.dilution)


def _majority_winner(labels: Sequence[str]) -> str:
    """Majority vote with the lowest-order tie-break: among the labels with the highest
    count, the one whose first occurrence is earliest."""
    counts: dict[str, int] = {}
    first: dict[str, int] = {}
    for position, label in enumerate(labels):
        counts[label] = counts.get(label, 0) + 1
        first.setdefault(label, position)
    best = max(counts.values())
    return min((label for label in counts if counts[label] == best), key=first.__getitem__)


def _pick_table(tables: Sequence[int], pick: float) -> int:
    """Index of the table whose cumulative-size interval contains ``pick`` (``0 <= pick <
    sum(tables)``): an existing CRP table chosen with probability proportional to its size."""
    running = 0
    for index, size in enumerate(tables):
        running += size
        if pick < running:
            return index
    raise ValueError("pick must be < sum(tables)")


def simulate(fit: Fit, problems: int, seed: int, *, check: int = 2000) -> SimStats:
    """Simulate ``problems`` problems from the calibrated model with ``random.Random(seed)``.

    The first ``check`` problems are also merged by ``jepadag.selectors.MajorityVote``
    (lowest-order tie-break, ids ``b0..b4``) and must agree with the simulator's merge
    (``AssertionError`` otherwise).  Deterministic for a given seed.
    """
    rng = random.Random(seed)
    a, b = fit.mu * fit.kappa, (1.0 - fit.mu) * fit.kappa
    homogeneous = math.isinf(fit.kappa)
    selector = MajorityVote(key="answer")
    stats = SimStats()
    for index in range(problems):
        p = fit.mu if homogeneous else rng.betavariate(a, b)
        labels: list[str] = []
        tables: list[int] = []
        wrong = 0
        for _ in range(K):
            if rng.random() < p:
                labels.append("G")
                continue
            if wrong == 0 or rng.random() < fit.alpha / (fit.alpha + wrong):
                tables.append(1)
                labels.append(f"W{len(tables) - 1}")
            else:
                table = _pick_table(tables, rng.random() * wrong)
                tables[table] += 1
                labels.append(f"W{table}")
            wrong += 1
        winner = _majority_winner(labels)
        if index < check:
            chosen = selector.select(Candidate(f"b{i}", {"answer": label})
                                     for i, label in enumerate(labels))
            assert chosen.basis["winner"] == winner, (labels, chosen.basis["winner"], winner)
            stats.checked_against_selector += 1
        gold = labels.count("G")
        distinct = len(set(labels))
        largest_wrong = max(tables, default=0)
        stats.problems += 1
        stats.distinct_sum += distinct
        stats.distinct_sq_sum += distinct * distinct
        if winner == "G":
            stats.correct += 1
        elif gold > 0:
            stats.dilution += 1
            if gold == largest_wrong:
                tied = tables.count(gold)
                stats.tie += 1
                stats.rescue += 1.0 / (tied + 1)
                if gold == 2:
                    stats.tie_221 += 1
                elif gold == 1:
                    stats.tie_11111 += 1
    return stats


# =============================================================================== tie patterns


def tie_break_probability(tied_wrong_groups: int) -> Fraction:
    """Closed form: with ``t`` wrong groups tied with gold at the top vote count and
    exchangeable positions, the lowest-order tie-break picks a wrong answer with
    probability ``t / (t + 1)``."""
    if type(tied_wrong_groups) is not int or tied_wrong_groups < 1:
        raise ValueError("need at least one tied wrong group")
    return Fraction(tied_wrong_groups, tied_wrong_groups + 1)


def tie_pattern_table(max_branches: int = K) -> list[dict]:
    """Every vote pattern with gold tied at the top, for 2..``max_branches`` valid
    branches, with its exact break-to-wrong probability computed by enumerating all
    distinct orderings (``jepadag.audit.classify_dilution``) and checked against
    :func:`tie_break_probability`.  Rows: ``pattern`` (gold group starred), ``branches``,
    ``tied_wrong``, ``orderings``, ``p_break_to_wrong`` (Fraction)."""
    rows = []
    for n in range(2, max_branches + 1):
        for blocks in integer_partitions(n):
            top = blocks[0]
            tied = blocks.count(top) - 1
            if tied < 1:
                continue
            answers: list[str] = ["gold"] * top
            for group, size in enumerate(blocks[1:]):
                answers += [f"wrong{group}"] * size
            result = classify_dilution(answers, "gold")
            p_wrong = 1 - result.p_correct_under_relabel
            if p_wrong != tie_break_probability(tied):
                raise AssertionError(f"enumeration {p_wrong} != closed form for {blocks}")
            label = "-".join([f"{top}*"] + [str(s) for s in blocks[1:]])
            rows.append({"pattern": label, "branches": n, "tied_wrong": tied,
                         "orderings": result.n_orderings, "p_break_to_wrong": p_wrong})
    return rows


# =============================================================================== report


def _pct(x: float) -> str:
    return f"{100 * x:6.2f}%"


def _pooled_ratio(weights: Sequence[float], ties: Sequence[float], dils: Sequence[float],
                  problems: int) -> tuple[float, float]:
    """Pooled ``sum w*t / sum w*d`` over independent simulations and its delta-method SE
    (``t``, ``d``: per-problem tie and dilution rates; ties are a subset of dilutions)."""
    x = math.fsum(w * t for w, t in zip(weights, ties, strict=True))
    y = math.fsum(w * d for w, d in zip(weights, dils, strict=True))
    ratio = x / y
    var_x = math.fsum(w * w * t * (1 - t) / problems for w, t in zip(weights, ties, strict=True))
    var_y = math.fsum(w * w * d * (1 - d) / problems for w, d in zip(weights, dils, strict=True))
    cov = math.fsum(w * w * t * (1 - d) / problems for w, t, d in zip(weights, ties, dils, strict=True))
    var = (var_x - 2 * ratio * cov + ratio * ratio * var_y) / (y * y)
    return ratio, math.sqrt(max(var, 0.0))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the calibration and simulation and print the MODEL ESTIMATE report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--problems", type=int, default=200_000,
                        help="simulated problems per model (default 200000)")
    parser.add_argument("--seed", type=int, default=20261217, help="base RNG seed")
    args = parser.parse_args(argv)
    if args.problems < 1000:
        parser.error("--problems must be >= 1000")
    out = sys.stdout.write

    out("MODEL ESTIMATE -- tie-decided vs strict majority-vote dilutions (K = 5 branches)\n")
    out("Everything below except section [1] is a MODEL ESTIMATE under the generative model in\n"
        "the module docstring (beta-distributed branch accuracy, CRP wrong answers, majority\n"
        "vote with lowest-order tie-break); it is not a measurement of the paper's runs.\n\n")

    out("[1] Exact exchangeable-label break-to-wrong probability per tie pattern (no model;\n"
        "    enumeration of every distinct ordering via jepadag.audit, = t/(t+1))\n")
    out(f"    {'pattern':<12}{'branches':>9}{'tied wrong t':>14}{'orderings':>11}{'P(break to wrong)':>19}\n")
    for row in tie_pattern_table():
        p = row["p_break_to_wrong"]
        out(f"    {row['pattern']:<12}{row['branches']:>9}{row['tied_wrong']:>14}{row['orderings']:>11}"
            f"{str(p):>12} = {float(p):.4f}\n")
    out("    Strict patterns (a wrong group strictly larger than gold's) break to wrong with\n"
        "    probability 1 under any ordering; gold strictly largest never breaks.\n\n")

    out("[2] Calibration (exact model expectations; targets from the paper, MATH-500)\n")
    out(f"    {'model':<19}{'distinct':>9}{'merge acc':>10}{'MATH dil.':>10}"
        f"{'alpha':>10}{'mu':>8}{'kappa':>9}  note\n")
    fits = []
    for target in TARGETS:
        events, n = target.math_dilutions
        fit, boundary = calibrate_kappa(target, events / n)
        fits.append((target, fit, boundary))
        e = fit.exact
        note = "nearest feasible kappa (rate outside model range)" if boundary else "all three matched"
        out(f"    {target.name:<19}{target.mean_distinct:>9.2f}{target.merge_accuracy:>10.2f}"
            f"{f'{events}/{n}':>10}{fit.alpha:>10.4g}{fit.mu:>8.4f}{fit.kappa:>9.4g}  {note}\n")
        out(f"    {'  achieved':<19}{e.mean_distinct:>9.4f}{e.merge_accuracy:>10.4f}"
            f"{e.p_dilution:>10.4f}\n")
    out("\n")

    out(f"[3] MODEL ESTIMATE per model: {args.problems} simulated problems each "
        f"(seed {args.seed}+i), +- = 1 Monte-Carlo SE; [exact model value]\n")
    sims = []
    for index, (target, fit, _boundary) in enumerate(fits):
        sim = simulate(fit, args.problems, args.seed + index)
        sims.append(sim)
        e = fit.exact
        md, md_se = sim.mean_distinct()
        acc, acc_se = sim.mean_and_se(sim.correct)
        pd, pd_se = sim.mean_and_se(sim.dilution)
        share, share_se = sim.tie_share()
        events, n = target.math_dilutions
        out(f"    {target.name}  (merge checked against MajorityVote on "
            f"{sim.checked_against_selector} problems)\n")
        out(f"      mean distinct      {md:.4f} +- {md_se:.4f}   [{e.mean_distinct:.4f}]   target {target.mean_distinct}\n")
        out(f"      merge accuracy     {_pct(acc)} +- {_pct(acc_se).strip()}   [{_pct(e.merge_accuracy).strip()}]   target {_pct(target.merge_accuracy).strip()}\n")
        out(f"      P(dilution)        {_pct(pd)} +- {_pct(pd_se).strip()}   [{_pct(e.p_dilution).strip()}]   observed MATH {events}/{n} = {_pct(events / n).strip()}\n")
        out(f"      tie-decided share  {_pct(share)} +- {_pct(share_se).strip()}   [{_pct(e.tie_share).strip()}]\n")
        out(f"      strict share       {_pct(1 - share)} +- {_pct(share_se).strip()}   [{_pct(1 - e.tie_share).strip()}]\n")
        if sim.dilution:
            out(f"      ties by pattern    2*-2-1 {_pct(sim.tie_221 / sim.dilution).strip()}, "
                f"1*-1-1-1-1 {_pct(sim.tie_11111 / sim.dilution).strip()} of dilutions   "
                f"[{_pct(e.p_tie_221 / e.p_dilution).strip()}, {_pct(e.p_tie_11111 / e.p_dilution).strip()}]\n")
            out(f"      E[rescued by a random re-ordering | dilution]  "
                f"{_pct(sim.rescue / sim.dilution).strip()}   [{_pct(e.rescue / e.p_dilution).strip()}]\n")
    out("\n")

    weights = [float(t.math_dilutions[1]) for t, _, _ in fits]
    ties = [s.tie / s.problems for s in sims]
    dils = [s.dilution / s.problems for s in sims]
    pooled_share, pooled_se = _pooled_ratio(weights, ties, dils, args.problems)
    pooled_dil = math.fsum(w * d for w, d in zip(weights, dils, strict=True)) / math.fsum(weights)
    pooled_dil_se = math.sqrt(math.fsum(w * w * d * (1 - d) / args.problems
                                        for w, d in zip(weights, dils, strict=True))) / math.fsum(weights)
    exact_share = (math.fsum(w * f.exact.p_tie_dilution for w, (_, f, _) in zip(weights, fits, strict=True))
                   / math.fsum(w * f.exact.p_dilution for w, (_, f, _) in zip(weights, fits, strict=True)))
    boundary_names = [t.name for t, _, b in fits if b]
    boundary_note = (
        "      (* boundary fit: the observed MATH rate is outside the model's feasible range,\n"
        "       so kappa is clamped and the share is the boundary fit's: "
        + ", ".join(boundary_names) + ")\n"
    ) if boundary_names else ""
    out("[4] MODEL ESTIMATE pooled over the four models (weights = MATH problems per sweep)\n")
    out(f"      P(dilution)        {_pct(pooled_dil)} +- {_pct(pooled_dil_se).strip()}   observed MATH "
        f"{sum(t.math_dilutions[0] for t in TARGETS)}/{sum(t.math_dilutions[1] for t in TARGETS)}\n")
    out(f"      tie-decided share  {_pct(pooled_share)} +- {_pct(pooled_se).strip()}   [{_pct(exact_share).strip()}]\n")
    out(f"      strict share       {_pct(1 - pooled_share)} +- {_pct(pooled_se).strip()}   [{_pct(1 - exact_share).strip()}]\n")
    if boundary_names:
        out("      includes boundary fits (see [2]): " + ", ".join(boundary_names) + "\n")
    out("\n")

    out("[5] MODEL ESTIMATE of tie-decided events among the observed dilutions\n")
    math_total = sum(t.math_dilutions[0] for t in TARGETS)
    expected_math = math.fsum(t.math_dilutions[0] * f.exact.tie_share for t, f, _ in fits)
    all_events = [(t, f, t.math_dilutions[0] + sum(e for _, e, _ in t.other_dilutions)) for t, f, _ in fits]
    total = sum(c for _, _, c in all_events)
    expected_all = math.fsum(c * f.exact.tie_share for _, f, c in all_events)
    out(f"      MATH ({math_total} events): expected tie-decided {expected_math:.1f}, strict "
        f"{math_total - expected_math:.1f}\n")
    out(f"      all sweeps ({total} events; MATH calibration extrapolated to AIME/APEX): expected "
        f"tie-decided {expected_all:.1f}, strict {total - expected_all:.1f}\n")
    boundary_of = {t.name: b for t, _, b in fits}
    for t, f, c in all_events:
        mark = "*" if boundary_of[t.name] else ""
        out(f"        {t.name:<19} {c:>2} events x tie share {f.exact.tie_share:.3f}{mark:<1} = "
            f"{c * f.exact.tie_share:5.2f}\n")
    out(boundary_note)
    out("\n")

    out("[6] Sensitivity (exact model): tie-decided share of dilutions vs the difficulty spread\n"
        "    kappa ('-' = infeasible: no alpha reproduces both targets).  The calibrated band\n"
        "    re-calibrates kappa at each end of the 95% Wilson interval of the MATH dilution\n"
        "    rate, listed in rate order as 'rate -> kappa, share'; '*' = that rate is outside\n"
        "    the feasible range, so kappa is clamped to the nearest feasible value.\n")
    grid = [math.inf, 16.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.25]
    header = "".join(f"{('inf' if math.isinf(k) else f'{k:g}'):>8}" for k in grid)
    out(f"    {'model':<19}{header}\n")
    for target, _fit, _ in fits:
        cells = []
        for kappa in grid:
            fit = fit_alpha(target, kappa)
            cells.append(f"{fit.exact.tie_share:>8.3f}" if fit is not None else f"{'-':>8}")
        out(f"    {target.name:<19}{''.join(cells)}\n")
        out(f"    {'':<19}band: {format_band(sensitivity_band(target))}\n")
    out("\nMODEL ESTIMATE caveats: branch independence given p, exchangeable positions, exact\n"
        "answer labels (no normalization artifacts), a single CRP per model, and kappa\n"
        "calibrated to small dilution counts. Classify the recorded runs with\n"
        "jepadag.audit.classify_dilution to replace these estimates with measurements.\n")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())

"""Per-node variance localization by exact counterfactual resampling (Thesis B).

:func:`node_flip_rate` measures how often re-executing *one* node changes a run's terminal
outcome (:meth:`jepadag.runner.Runner.counterfactual`).  Everything outside the node's
counterfactual cone replays its pins, and -- with ``localize=True``, the default -- so does
every descendant whose inputs come out byte-identical to the source run
(``reuse_unchanged=True``).  What that guarantees, exactly:

* a resample can flip the outcome only through a change of the resampled node's *own*
  output: if that output is byte-identical to the source, every descendant reuses its
  pins and the outcome is the source outcome, whatever the descendants' own
  stochasticity.  A node that is deterministic given its inputs therefore has flip rate
  exactly 0 even when a stochastic node sits downstream of it;
* when the node's output does change, the descendants that see a changed input must
  re-execute fresh on it (they have no recorded answer for it), so their response to the
  change -- including their own stochasticity -- is part of the measured effect.  The rate
  is the node's variance *as propagated through its cone*, not an isolation of the
  descendants' independent variance.

With ``localize=False`` every descendant re-executes fresh on every resample, so a
stochastic descendant contributes its own variance even when the node's output never
changes (the rate then measures the node together with its whole descendant cone).

Typical readings:

* a pure node (a phi merge) has flip rate exactly 0 and costs zero fresh calls;
* a deterministic verifier (a fixed checkpoint, a keyed RNG) has flip rate exactly 0;
* a node with hidden, history-dependent state (a persistent generator) shows a positive
  flip rate -- the variance leak the regime analysis (J8) warns about;
* a stochastic proposer shows the variance it actually carries, positionally resolved
  (in a tie regime a node's flip rate depends on its place in the declared order).

Several nodes can be resampled jointly (a list of ids or targets), and ``resample_seeds``
gives only the resampled node(s) a new seed per resample while every descendant keeps the
source seed.  :func:`node_variance` adds the evidence for reading a rate: a
Clopper-Pearson interval (:func:`flip_rate_interval`), how often the resampled node's own
output changed, and which nodes executed fresh.

Every resample is a stored, verified, self-contained counterfactual run in the runner's
log.  Standard library only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, NamedTuple, Sequence

from .canonical import canonical_dumps, decode, dumps_tree
from .graph import Graph
from .runner import Executor, Runner, RunResult, Target, load_run, verify_run

__all__ = [
    "ResampleOutcome",
    "FlipRate",
    "VarianceReport",
    "terminal_outcome",
    "node_flip_rate",
    "node_variance",
    "flip_rate_interval",
]


def terminal_outcome(output: Any) -> Any:
    """The decision a terminal output stands for.

    For a :class:`jepadag.hybrid.PhiExecutor` output (a ``"phi"`` record with a selection
    basis) this is the normalized winning answer ``output["phi"]["basis"]["winner"]``;
    for ``None`` (the terminal node did not complete) it is ``None``; for any other output
    it is the whole output.
    """
    if output is None:
        return None
    if isinstance(output, dict):
        phi = output.get("phi")
        if isinstance(phi, dict) and isinstance(phi.get("basis"), dict) and "winner" in phi["basis"]:
            return phi["basis"]["winner"]
    return output


@dataclass(frozen=True)
class ResampleOutcome:
    """One resample: the counterfactual ``run_id``, its terminal ``outcome``, whether it
    ``flipped`` relative to the source run, and its ``fresh_calls`` (billed activities)."""

    run_id: str
    outcome: Any
    flipped: bool
    fresh_calls: int


class FlipRate(NamedTuple):
    """Result of :func:`node_flip_rate`; unpacks as ``(rate, fresh_calls, outcomes)``.

    ``rate`` -- exact fraction of resamples whose terminal outcome differs from the source;
    ``fresh_calls`` -- total fresh (billed) activity calls over all resamples;
    ``outcomes`` -- one :class:`ResampleOutcome` per resample, in order.
    """

    rate: Fraction
    fresh_calls: int
    outcomes: tuple[ResampleOutcome, ...]


_RESERVED = frozenset({
    "resample", "replace_executors", "run_seed", "pinned_mode", "reuse_unchanged", "resample_seeds", "run_id",
})


def _targets(source: Graph, source_run_id: str, node_id: Any) -> tuple[list[Any], list[str]]:
    """The resample targets (ids or :class:`Target` objects) and the source node ids they
    match, in natural order.  ``ValueError`` for an empty list or a target without a node."""
    raw = [node_id] if isinstance(node_id, (str, Target)) else list(node_id)
    if not raw:
        raise ValueError("node_id must name at least one node")
    targets: list[Any] = []
    ids: set[str] = set()
    for item in raw:
        if isinstance(item, Target):
            matched = {n for n, r in source.nodes.items() if item.matches(n, r.key, r.kind, r.address)}
            if not matched:
                raise ValueError(f"target {item} is not a node of run {source_run_id!r}")
        elif isinstance(item, str):
            if item not in source.nodes:
                raise ValueError(f"{item!r} is not a node of run {source_run_id!r}")
            matched = {item}
        else:
            raise TypeError(f"node ids must be str or Target, got {type(item).__name__}")
        if item not in targets:
            targets.append(item)
        ids |= matched
    return targets, sorted(ids, key=source.natural_key)


def _own_changed(source: Graph, result: RunResult, ids: Sequence[str]) -> bool:
    """True iff some resampled source node is missing from the resample, settled in another
    state, or has output bytes or added-node records that differ from the source's."""
    for nid in ids:
        src = source.nodes[nid]
        rec = result.graph.nodes.get(nid)
        if rec is None or result.graph.state_of(nid) != source.state_of(nid):
            return True
        if dumps_tree(rec.output) != dumps_tree(src.output):
            return True
        if dumps_tree(rec.added_specs) != dumps_tree(src.added_specs):
            return True
    return False


def _resample(
    runner: Runner,
    source_run_id: str,
    node_id: Any,
    S: int,
    *,
    executor: Executor | None,
    outcome: Callable[[Any], Any] | None,
    pinned_mode: str,
    seeds: Sequence[Any] | None,
    localize: bool,
    resample_seeds: Sequence[Any] | None,
    counterfactual_kwargs: dict[str, Any],
) -> tuple[list[ResampleOutcome], list[RunResult], Graph, list[str]]:
    if type(S) is not int or S < 1:
        raise ValueError("S must be an int >= 1")
    if type(localize) is not bool:
        raise TypeError("localize must be a bool")
    if seeds is not None:
        seeds = list(seeds)
        if len(seeds) != S:
            raise ValueError(f"seeds has {len(seeds)} entries, expected S={S}")
    if resample_seeds is not None:
        if isinstance(resample_seeds, (str, bytes)) or not isinstance(resample_seeds, Sequence):
            raise TypeError("resample_seeds must be a sequence of S seeds")
        resample_seeds = list(resample_seeds)
        if len(resample_seeds) != S:
            raise ValueError(f"resample_seeds has {len(resample_seeds)} entries, expected S={S}")
        if executor is not None:
            raise ValueError("resample_seeds seeds the registered executor; it cannot be combined with executor=")
    if executor is not None and not callable(executor):
        raise TypeError("executor must be callable")
    reserved = sorted(_RESERVED & set(counterfactual_kwargs))
    if reserved:
        raise TypeError(f"node_flip_rate controls {reserved}; they cannot be passed through")
    extract = terminal_outcome if outcome is None else outcome
    if not callable(extract):
        raise TypeError("outcome must be callable")
    source = load_run(runner.log, source_run_id)
    verify_run(runner.log, source_run_id, strict=True)
    targets, ids = _targets(source, source_run_id, node_id)
    tid = source.terminal_id
    source_output = None
    if tid is not None and tid in source.nodes and source.nodes[tid].output is not None:
        source_output = decode(source.nodes[tid].output)
    baseline = canonical_dumps(extract(source_output))

    outcomes: list[ResampleOutcome] = []
    results: list[RunResult] = []
    for s in range(S):
        kwargs: dict[str, Any] = {"pinned_mode": pinned_mode, "reuse_unchanged": localize}
        kwargs.update(counterfactual_kwargs)
        if seeds is not None:
            kwargs["run_seed"] = seeds[s]
        if executor is not None:
            result = runner.counterfactual(
                source_run_id, replace_executors={t: executor for t in targets}, **kwargs
            )
        elif resample_seeds is not None:
            result = runner.counterfactual(
                source_run_id, resample_seeds={t: resample_seeds[s] for t in targets}, **kwargs
            )
        else:
            result = runner.counterfactual(source_run_id, resample=tuple(targets), **kwargs)
        value = extract(result.terminal_output)
        flipped = canonical_dumps(value) != baseline
        outcomes.append(ResampleOutcome(result.run_id, value, flipped, result.calls.total_fresh))
        results.append(result)
    return outcomes, results, source, ids


def node_flip_rate(
    runner: Runner,
    source_run_id: str,
    node_id: Any,
    S: int,
    *,
    executor: Executor | None = None,
    outcome: Callable[[Any], Any] | None = None,
    pinned_mode: str = "replay",
    seeds: Sequence[Any] | None = None,
    localize: bool = True,
    resample_seeds: Sequence[Any] | None = None,
    **counterfactual_kwargs: Any,
) -> FlipRate:
    """Resample ``node_id`` of ``source_run_id`` ``S`` times and return its exact flip rate.

    Each resample is ``runner.counterfactual(source_run_id, resample=(node_id,))`` -- or,
    with ``executor``, ``replace_executors={node_id: executor}`` (e.g. a planted answer
    cycle) -- so ``node_id`` re-executes with fresh activities while every other node
    replays its pins (``pinned_mode`` as in :meth:`~jepadag.runner.Runner.counterfactual`).
    With ``localize`` (default) a descendant re-executes fresh only when its inputs differ
    from the source run's (``reuse_unchanged=True``); with ``localize=False`` every
    descendant re-executes fresh (see the module docstring for what each measures).  The
    terminal outcome of each run is ``outcome(terminal_output)`` (default
    :func:`terminal_outcome`) and a resample *flips* iff its outcome's canonical bytes
    differ from the source run's.

    ``node_id`` may also be a :class:`~jepadag.runner.Target` (address, key or kind) or a
    sequence of ids/targets: all of them are resampled jointly in each counterfactual
    (e.g. the samples of one best-of-N sampler), and the rate is that of the joint
    resample.

    ``seeds`` (length ``S``), when given, sets the run seed of each resample, so a node
    drawing from :meth:`~jepadag.activities.Context.rng` gets a fresh keyed stream per
    resample; by default every resample reuses the source seed, under which a keyed-RNG
    node reproduces exactly.  Descendants reused under ``localize`` always keep their
    source seed and pins.  ``seeds`` changes the seed of *every* node that re-executes
    fresh, the descendants that see a changed input included.

    ``resample_seeds`` (length ``S``) instead gives only the resampled node(s) a new seed
    per resample (``Runner.counterfactual(resample_seeds={node: seed})``): every other
    fresh node keeps the run seed (the source seed unless ``seeds`` is also given), so a
    descendant that draws from its keyed stream draws what it drew in the source run
    whenever it issues the same request.  It cannot be combined with ``executor``.

    Any further keyword argument (``allow_effects``, ``effect_handlers``,
    ``on_unapplied``, ``strict_targets``) is forwarded to
    :meth:`~jepadag.runner.Runner.counterfactual`; without such an opt-in a resample that
    would re-execute an activity with a non-re-executable declared effect is refused by
    the runner (:class:`~jepadag.runner.CounterfactualViolation`).

    Raises ``ValueError`` for ``S < 1``, a ``seeds``/``resample_seeds`` length mismatch,
    or an unknown node, and ``TypeError`` for a non-bool ``localize``; the source run must verify
    (:class:`~jepadag.runner.ReplayMismatch`); counterfactual errors (e.g.
    :class:`~jepadag.runner.CounterfactualViolation` from a pinned or reused node with
    hidden state) propagate.
    """
    outcomes, _, _, _ = _resample(
        runner, source_run_id, node_id, S, executor=executor, outcome=outcome, pinned_mode=pinned_mode,
        seeds=seeds, localize=localize, resample_seeds=resample_seeds,
        counterfactual_kwargs=counterfactual_kwargs,
    )
    flips = sum(int(o.flipped) for o in outcomes)
    return FlipRate(Fraction(flips, S), sum(o.fresh_calls for o in outcomes), tuple(outcomes))


def _tail(log_comb: Sequence[float], lo: int, hi: int, p: float) -> float:
    """``P(lo <= X <= hi)`` for ``X ~ Binomial(n, p)``, ``0 < p < 1``; ``log_comb[i]`` is
    ``log(C(n, i))``."""
    n = len(log_comb) - 1
    log_p, log_q = math.log(p), math.log1p(-p)
    return math.fsum(math.exp(log_comb[i] + i * log_p + (n - i) * log_q) for i in range(lo, hi + 1))


def _bisect(f: Callable[[float], float], target: float, increasing: bool) -> float:
    """The ``p`` in (0, 1) with ``f(p) == target`` for a monotone ``f``, to binary64."""
    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = (lo + hi) / 2.0
        if mid in (lo, hi):
            break
        if (f(mid) < target) == increasing:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def flip_rate_interval(flips: int, S: int, confidence: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson ("exact") two-sided confidence interval ``(lo, hi)`` for a binomial
    proportion observed as ``flips`` successes in ``S`` independent trials.

    ``lo`` is 0 when ``flips == 0``, else the ``p`` with ``P(X >= flips | p) = alpha/2``;
    ``hi`` is 1 when ``flips == S``, else the ``p`` with ``P(X <= flips | p) = alpha/2``
    (``alpha = 1 - confidence``); both are found by bisection on the binomial tail in
    binary64 (the tail is summed in floating point; agreement with reference values to
    1e-9 is tested for small ``S``).
    The interval covers the true rate with probability at least ``confidence`` *if the
    resamples are independent draws with one flip probability*: true for resamples under
    distinct seeds of a keyed stream or of an i.i.d. sampler, not for a node with
    history-dependent hidden state (whose outcomes are a deterministic sequence).
    Raises ``ValueError`` for ``S < 1``, ``flips`` outside ``[0, S]`` or ``confidence``
    outside ``(0, 1)``.
    """
    if type(S) is not int or S < 1:
        raise ValueError("S must be an int >= 1")
    if type(flips) is not int or not 0 <= flips <= S:
        raise ValueError(f"flips must be an int in [0, {S}]")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    half = (1.0 - float(confidence)) / 2.0
    log_comb = [math.log(math.comb(S, i)) for i in range(S + 1)]
    lo = 0.0 if flips == 0 else _bisect(lambda p: _tail(log_comb, flips, S, p), half, increasing=True)
    hi = 1.0 if flips == S else _bisect(lambda p: _tail(log_comb, 0, flips, p), half, increasing=False)
    return lo, hi


@dataclass(frozen=True)
class VarianceReport:
    """Result of :func:`node_variance`.

    ``rate`` -- exact fraction of resamples whose terminal outcome differs from the source;
    ``interval`` -- :func:`flip_rate_interval` of that count at ``confidence`` (see there
    for when it is a valid confidence interval); ``own_changed`` -- number of resamples in
    which a resampled node's own settlement (state, output bytes, added nodes) differs
    from the source run's; ``flips_without_own_change`` -- number of resamples that
    flipped although no resampled node's own settlement changed (0 under
    ``mode="localized"`` if descendants replay their pins as the runner guarantees; it is
    counted from the runs, not assumed); ``fresh_calls`` -- total fresh activity calls;
    ``reexecuted`` -- ids of the nodes that were executed fresh (not reproduced from pins)
    in at least one resample, in natural order; ``mode`` -- ``"localized"``
    (``localize=True``) or ``"cone"``; ``nodes`` -- the resampled source node ids;
    ``outcomes`` -- one :class:`ResampleOutcome` per resample.
    """

    rate: Fraction
    interval: tuple[float, float]
    confidence: float
    own_changed: int
    flips_without_own_change: int
    fresh_calls: int
    reexecuted: tuple[str, ...]
    mode: str
    nodes: tuple[str, ...]
    outcomes: tuple[ResampleOutcome, ...]


def node_variance(
    runner: Runner,
    source_run_id: str,
    node_id: Any,
    S: int,
    *,
    confidence: float = 0.95,
    executor: Executor | None = None,
    outcome: Callable[[Any], Any] | None = None,
    pinned_mode: str = "replay",
    seeds: Sequence[Any] | None = None,
    localize: bool = True,
    resample_seeds: Sequence[Any] | None = None,
    **counterfactual_kwargs: Any,
) -> VarianceReport:
    """:func:`node_flip_rate` with the evidence needed to read the rate
    (:class:`VarianceReport`): an interval, how often the resampled node's own output
    changed, whether any flip happened without such a change, and which nodes executed
    fresh.  Arguments are those of :func:`node_flip_rate` plus ``confidence``.

    The rate measures what :func:`node_flip_rate` measures (see the module docstring):
    under ``mode="localized"`` the node's variance as propagated through its cone, under
    ``mode="cone"`` the node together with every descendant's own redraws.  It is not a
    variance decomposition; no interaction or first-order index is computed.
    """
    flip_rate_interval(0, 1, confidence)  # validate before running anything
    outcomes, results, source, ids = _resample(
        runner, source_run_id, node_id, S, executor=executor, outcome=outcome, pinned_mode=pinned_mode,
        seeds=seeds, localize=localize, resample_seeds=resample_seeds,
        counterfactual_kwargs=counterfactual_kwargs,
    )
    flips = sum(int(o.flipped) for o in outcomes)
    changed = [_own_changed(source, result, ids) for result in results]
    fresh_nodes: set[str] = set()
    for result in results:
        fresh_nodes |= {n for n, r in result.graph.nodes.items() if r.origin == "executed"}
    return VarianceReport(
        rate=Fraction(flips, S),
        interval=flip_rate_interval(flips, S, confidence),
        confidence=float(confidence),
        own_changed=sum(changed),
        flips_without_own_change=sum(1 for o, c in zip(outcomes, changed) if o.flipped and not c),
        fresh_calls=sum(o.fresh_calls for o in outcomes),
        reexecuted=tuple(sorted(fresh_nodes, key=source.natural_key)),
        mode="localized" if localize else "cone",
        nodes=tuple(ids),
        outcomes=tuple(outcomes),
    )

"""Per-node variance localization by exact counterfactual resampling (Thesis B).

:func:`node_flip_rate` measures how often re-executing *one* node changes a run's terminal
outcome, with everything outside that node's counterfactual cone pinned
(:meth:`jepadag.runner.Runner.counterfactual`).  Because the pins replay every
non-descendant activity, the only fresh model calls are the resampled node's own (and
those of its descendants), so the flip rate is attributable to that node alone:

* a pure node (a phi merge) has flip rate exactly 0 and costs zero fresh calls;
* a deterministic verifier (a fixed checkpoint, a keyed RNG) has flip rate exactly 0;
* a node with hidden, history-dependent state (a persistent generator) shows a positive
  flip rate -- the variance leak the regime analysis (J8) warns about;
* a stochastic proposer shows the variance it actually carries, positionally resolved
  (in a tie regime a node's flip rate depends on its place in the declared order).

Every resample is a stored, verified, self-contained counterfactual run in the runner's
log.  Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, NamedTuple, Sequence

from .canonical import canonical_dumps, decode
from .runner import Executor, Runner, load_run, verify_run

__all__ = ["ResampleOutcome", "FlipRate", "terminal_outcome", "node_flip_rate"]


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


def node_flip_rate(
    runner: Runner,
    source_run_id: str,
    node_id: str,
    S: int,
    *,
    executor: Executor | None = None,
    outcome: Callable[[Any], Any] | None = None,
    pinned_mode: str = "replay",
    seeds: Sequence[Any] | None = None,
) -> FlipRate:
    """Resample ``node_id`` of ``source_run_id`` ``S`` times and return its exact flip rate.

    Each resample is ``runner.counterfactual(source_run_id, resample=(node_id,))`` -- or,
    with ``executor``, ``replace_executors={node_id: executor}`` (e.g. a planted answer
    cycle) -- so ``node_id`` and its descendants re-execute with fresh activities while
    every other node replays its pins (``pinned_mode`` as in
    :meth:`~jepadag.runner.Runner.counterfactual`).  The terminal outcome of each run is
    ``outcome(terminal_output)`` (default :func:`terminal_outcome`) and a resample
    *flips* iff its outcome's canonical bytes differ from the source run's.

    ``seeds`` (length ``S``), when given, sets the run seed of each resample, so a node
    drawing from :meth:`~jepadag.activities.Context.rng` gets a fresh keyed stream per
    resample; by default every resample reuses the source seed, under which a keyed-RNG
    node reproduces exactly.

    Raises ``ValueError`` for ``S < 1``, a ``seeds`` length mismatch, or an unknown node;
    the source run must verify (:class:`~jepadag.runner.ReplayMismatch`); counterfactual
    errors (e.g. :class:`~jepadag.runner.CounterfactualViolation` from a non-descendant
    with hidden state) propagate.
    """
    if type(S) is not int or S < 1:
        raise ValueError("S must be an int >= 1")
    if seeds is not None:
        seeds = list(seeds)
        if len(seeds) != S:
            raise ValueError(f"seeds has {len(seeds)} entries, expected S={S}")
    if executor is not None and not callable(executor):
        raise TypeError("executor must be callable")
    extract = terminal_outcome if outcome is None else outcome
    if not callable(extract):
        raise TypeError("outcome must be callable")
    source = load_run(runner.log, source_run_id)
    verify_run(runner.log, source_run_id, strict=True)
    if node_id not in source.nodes:
        raise ValueError(f"{node_id!r} is not a node of run {source_run_id!r}")
    tid = source.terminal_id
    source_output = None
    if tid is not None and tid in source.nodes and source.nodes[tid].output is not None:
        source_output = decode(source.nodes[tid].output)
    baseline = canonical_dumps(extract(source_output))

    outcomes: list[ResampleOutcome] = []
    flips = 0
    fresh_total = 0
    for s in range(S):
        kwargs: dict[str, Any] = {"pinned_mode": pinned_mode}
        if seeds is not None:
            kwargs["run_seed"] = seeds[s]
        if executor is None:
            result = runner.counterfactual(source_run_id, resample=(node_id,), **kwargs)
        else:
            result = runner.counterfactual(source_run_id, replace_executors={node_id: executor}, **kwargs)
        value = extract(result.terminal_output)
        flipped = canonical_dumps(value) != baseline
        fresh = result.calls.total_fresh
        flips += int(flipped)
        fresh_total += fresh
        outcomes.append(ResampleOutcome(result.run_id, value, flipped, fresh))
    return FlipRate(Fraction(flips, S), fresh_total, tuple(outcomes))

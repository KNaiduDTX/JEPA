"""Counterfactual (re-execution) games over a stored run.

:class:`CounterfactualGame` is an :class:`jepadag.attribution.Game` whose coalition values
come from :meth:`jepadag.runner.Runner.counterfactual`: ``v(S)`` is the value of the source
run re-executed with the *absence interventions* (:class:`Absent`) of every player that is
not in ``S``.  It measures the total effect of a player through everything downstream of
it, where :class:`jepadag.hybrid.PhiGame` measures the direct effect at one pure merge
with recorded upstream outputs held fixed.

What is and is not guaranteed
  * Every coalition value is computed from a run that is stored in the runner's log and
    passed the runner's strict replay verification (J0, J5).  The grand coalition without
    seeds is the verified source run itself; no run is made for it.
  * Given the coalition values, :meth:`CounterfactualGame.shapley` is the exact Shapley
    vector (Fractions, full enumeration).  Whether those values are *the* values of the
    system depends on the regime, which :meth:`CounterfactualGame.report` states:

    - ``"exact"``: no coalition run made a fresh activity call, or every fresh call
      declared effect ``"pure"`` or ``"deterministic"``.  The declaration is the
      executor's (see :mod:`jepadag.activities`); it is not checked here, and the label
      presumes executors (replacement executors included) that are functions of their
      inputs, params, activity results and keyed streams only.
    - ``"single_draw"``: some fresh call was undeclared or declared otherwise, and no
      seeds were given.  Each coalition value is one realization of whatever those calls
      returned, so the vector is exact for this realization only and is not an
      expectation.
    - ``"expected"``: ``seeds`` were given.  ``v(S)`` is the exact mean over the seed
      list of the per-seed values, every coalition using the same seed list for the
      ``resample`` targets (common random numbers).  It is the expectation over *that
      list*; as an estimate of the expectation over all seeds it carries the standard
      error :meth:`CounterfactualGame.report` gives.  Fresh calls that do not draw from
      the resampled nodes' seeded streams remain single draws and are listed.
  * A player's absence is whatever its interventions say (removal, a baseline output, a
    fallback executor, other params).  The game does not choose a baseline.
  * Replacement executors and the ``value`` callable have no logged identity beyond a
    name (and a ``describe()`` descriptor for executors that have one): the manifest
    records which runs were made, not that a later process would rebuild the same game.

Standard library only; builds on :mod:`jepadag.runner` without modifying it.  This module
is not imported by ``jepadag/__init__.py``: use ``from jepadag.games import ...``.
"""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import combinations
from statistics import stdev
from typing import Any, Callable, Hashable, Iterable, Mapping, Sequence

from .attribution import MAX_PLAYERS, Game
from .attribution import shapley as _shapley
from .canonical import as_tree, decode, dumps_tree, to_canonical, tree_sha256
from .graph import Graph, GraphError
from .log import ChainError, EventLog, verify_events
from .runner import CallCounts, ExecutionResult, ReplayMismatch, Runner, RunResult, Target, load_run, verify_run

__all__ = [
    "MANIFEST_EVENT",
    "MANIFEST_KIND",
    "Absent",
    "CoalitionFailed",
    "GameBudgetExceeded",
    "ManifestError",
    "CounterfactualGame",
    "stored_result",
    "verify_manifest",
]

#: Event type of a stored attribution manifest (an ``ext:`` extension event).
MANIFEST_EVENT = "ext:attribution_manifest"
#: ``kind`` field of a manifest payload.
MANIFEST_KIND = "jepadag.attribution_manifest/1"

_ABSENT_OPS = ("remove", "replace_outputs", "replace_executors", "replace_params")
_EXACT_EFFECTS = frozenset({"pure", "deterministic"})
_RESERVED_KWARGS = frozenset({
    "remove", "replace_outputs", "replace_executors", "replace_params", "resample",
    "resample_seeds", "run_id", "run_seed", "pinned_mode", "reuse_unchanged",
})


class CoalitionFailed(RuntimeError):
    """Coalition runs did not produce a terminal value and the game's policy is
    ``on_failure="refuse"``.  ``failures`` lists them: dicts with ``coalition`` (sorted
    player names), ``seed``, ``run_id`` and ``reason``."""

    def __init__(self, failures: Sequence[Mapping[str, Any]]) -> None:
        self.failures = tuple(dict(f) for f in failures)
        shown = "; ".join(
            f"{f['coalition']}" + ("" if f.get("seed") is None else f" seed={f['seed']!r}") + f": {f['reason']}"
            for f in self.failures[:8]
        )
        more = "" if len(self.failures) <= 8 else f" (+{len(self.failures) - 8} more)"
        super().__init__(
            f"{len(self.failures)} coalition run(s) have no value: {shown}{more}. "
            "Declare on_failure=<exact number> to impute one, or change the interventions"
        )


class GameBudgetExceeded(RuntimeError):
    """The game's cumulative fresh activity calls exceed ``max_fresh_calls``.  ``spent`` and
    ``budget`` are the two counts.  The run that crossed the budget has been made and is in
    the manifest; no further coalition run is started."""

    def __init__(self, spent: int, budget: int) -> None:
        super().__init__(
            f"counterfactual game made {spent} fresh activity calls, budget is {budget}; "
            "no further coalition run is started"
        )
        self.spent = spent
        self.budget = budget


class ManifestError(ValueError):
    """An attribution manifest does not verify; ``problems`` lists why."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("attribution manifest does not verify: " + "; ".join(self.problems))


def _as_target(value: Any, what: str) -> Target:
    return Runner._as_target(value, what)


def _callable_name(fn: Any) -> str:
    name = getattr(fn, "__qualname__", None) or type(fn).__qualname__
    module = getattr(fn, "__module__", None) or type(fn).__module__
    return f"{module}.{name}"


class Absent:
    """One absence intervention: what the counterfactual does to a target when the player
    owning it is not in the coalition.  Build with :meth:`remove`, :meth:`replace_output`,
    :meth:`replace_executor` or :meth:`replace_params`; ``target`` is a node id of the
    source run or a :class:`jepadag.runner.Target` (address, key or kind), with the
    binding rules of :meth:`jepadag.runner.Runner.counterfactual`.
    """

    __slots__ = ("op", "target", "value")

    def __init__(self, op: str, target: Any, value: Any = None) -> None:
        if op not in _ABSENT_OPS:
            raise ValueError(f"op must be one of {_ABSENT_OPS}, got {op!r}")
        self.op = op
        self.target = _as_target(target, f"Absent.{op}")
        self.value = value

    @classmethod
    def remove(cls, target: Any) -> "Absent":
        """The target never settles; its ``allow_failed_inputs`` consumers see a
        failed-input record with reason ``"removed"``, other consumers are blocked."""
        return cls("remove", target)

    @classmethod
    def replace_output(cls, target: Any, output: Any) -> "Absent":
        """do(X = output): the target completes with ``output`` (a dict, or an
        :class:`~jepadag.runner.ExecutionResult` to state the nodes it adds)."""
        if not isinstance(output, (dict, ExecutionResult)):
            raise TypeError("output must be a dict or an ExecutionResult")
        return cls("replace_outputs", target, output)

    @classmethod
    def replace_executor(cls, target: Any, executor: Callable[..., Any]) -> "Absent":
        """The target is executed by ``executor`` (a baseline or fallback policy)."""
        if not callable(executor):
            raise TypeError("executor must be callable")
        return cls("replace_executors", target, executor)

    @classmethod
    def replace_params(cls, target: Any, params: Mapping[str, Any]) -> "Absent":
        """do(params): the target is created with ``params`` and run by its registered
        executor."""
        if not isinstance(params, Mapping):
            raise TypeError("params must be a mapping")
        return cls("replace_params", target, dict(params))

    def describe(self) -> dict:
        """Canonical record of the intervention (an executor is named, not serialized)."""
        out: dict[str, Any] = {"op": self.op, "target": self.target.to_dict()}
        if self.op == "replace_outputs":
            value = self.value
            if isinstance(value, ExecutionResult):
                out["output"] = to_canonical(value.output)
                out["added"] = [spec.to_dict() for spec in value.add_nodes]
            else:
                out["output"] = to_canonical(value)
        elif self.op == "replace_params":
            out["params"] = to_canonical(self.value)
        elif self.op == "replace_executors":
            out["executor"] = _callable_name(self.value)
            describe = getattr(self.value, "describe", None)
            if callable(describe) and not isinstance(self.value, type):
                identity = describe()
                if identity is not None:
                    out["identity"] = to_canonical(dict(identity))
        return out

    def __repr__(self) -> str:
        return f"Absent.{self.op}({self.target})"


def stored_result(log: EventLog, run_id: str) -> RunResult:
    """Return the :class:`~jepadag.runner.RunResult` of a stored, completed run, rebuilt
    from the log alone after ``verify_run(strict=True)`` (no executor is called).

    Raises ``ValueError`` for an unknown or unfinished run, :class:`~jepadag.log.ChainError`
    for a broken chain and :class:`~jepadag.runner.ReplayMismatch` when the run does not
    verify.  The link to a counterfactual's source is not checked here.
    """
    if not log.has_run(run_id):
        raise ValueError(f"unknown run {run_id!r}")
    graph = load_run(log, run_id)
    if graph.completion is None:
        raise ValueError(f"run {run_id!r} did not complete")
    report = verify_run(log, run_id, strict=True)
    spec = (graph.run_info or {}).get("counterfactual") or {}
    return RunResult(
        run_id=run_id,
        graph=graph,
        outputs=graph.outputs(),
        digest=report.digest,
        terminal_id=graph.terminal_id,
        calls=CallCounts.from_graph(graph),
        status=graph.status,
        replay=report,
        source_run_id=spec.get("source_run_id"),
        cone=frozenset(spec.get("cone", ())),
        interventions=tuple(graph.completion.get("interventions", ()) or ()),
    )


def _resolve(source: Graph, target: Target) -> frozenset[str]:
    """Source node ids a target matches (as :meth:`Runner.counterfactual` resolves it)."""
    return frozenset(
        n for n, r in source.nodes.items() if target.matches(n, r.key, r.kind, r.address)
    )


def _number(value: Any, what: str) -> tuple[Fraction, bool]:
    """Exact Fraction of an int/Fraction/finite float; the flag says a float was converted."""
    if isinstance(value, bool):
        return Fraction(int(value)), False
    if isinstance(value, (int, Fraction)):
        return Fraction(value), False
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{what} must be finite, got {value!r}")
        return Fraction(value), True
    raise TypeError(f"{what} must be an int, Fraction or float, got {type(value).__name__}: {value!r}")


def _failure_reason(result: RunResult) -> str | None:
    """``None`` when the terminal node of ``result`` completed, else why it has no output."""
    if result.terminal_output is not None:
        return None
    graph = result.graph
    tid = result.terminal_id
    if tid is None or tid not in graph.nodes:
        return f"no terminal node (run status {result.status})"
    state = graph.state_of(tid)
    error = graph.nodes[tid].error
    reason = error.get("reason") if isinstance(error, dict) else None
    return f"terminal {tid} is {state}" + (f" ({reason})" if reason else "")


class CounterfactualGame(Game):
    """The re-execution game of a stored run.

    ``players`` maps a player name (``str``) to one :class:`Absent` or a sequence of them:
    a player may be a single node, an agent (several nodes, e.g. ``Target.key``), a model
    family or a whole executor kind (``Target.kind``).  For a coalition ``S``

        ``v(S) = value(runner.counterfactual(source_run_id, <interventions of the players
        not in S>, reuse_unchanged=..., pinned_mode=...))``

    where ``value(result)`` maps the :class:`~jepadag.runner.RunResult` to an ``int``,
    ``Fraction`` or finite ``float`` (a float is converted exactly with
    ``Fraction(float)``; :meth:`report` says whether that happened).  ``v(N)`` without
    seeds is ``value`` of the verified source run and makes no new run.  Values are
    memoized by coalition, so each coalition is run at most once (once per seed).

    Options:

    ``resample`` / ``seeds``
        Expected-value mode.  ``seeds`` is a non-empty list of distinct canonical values
        and ``resample`` a non-empty list of targets (the stochastic nodes).  Every
        coalition, the grand one included, is then evaluated once per seed ``s`` as a
        counterfactual that also passes ``resample_seeds={t: s}`` for every resample
        target ``t`` whose source nodes are not intervened on by an absent player (a
        target partly intervened on is narrowed to its remaining source node ids), with
        the run seed left at the source seed.  ``v(S)`` is the exact mean of the per-seed
        values.  When no resample target remains for a coalition, its run does not depend
        on the seed and one run serves every seed.  Common random numbers hold to the
        extent the resampled executors draw only from their seeded
        :meth:`~jepadag.activities.Context.rng` streams.
    ``reuse_unchanged`` (default True), ``pinned_mode``
        As in :meth:`~jepadag.runner.Runner.counterfactual`: descendants whose inputs come
        out byte-identical replay their pins instead of drawing again.
    ``on_failure``
        A coalition run *fails* when its terminal node did not complete (the run has no
        terminal output), or when ``value`` returns a non-finite float.  A run whose
        status is ``"partial"`` because nodes were removed or blocked is not a failure as
        long as the terminal completed.  ``"refuse"`` (default) raises
        :class:`CoalitionFailed`: from :meth:`shapley`/:meth:`report`/
        :meth:`evaluate_all` after every coalition was run, listing all failing ones; from
        a single ``game(S)`` call listing that coalition.  An exact number (``int``,
        ``Fraction``, or a float converted exactly) is the declared value of every failed
        coalition; such coalitions are counted and listed in ``report()["imputed"]``.
        Exceptions raised by the counterfactual itself (a violated pin, an unapplied
        target, a refused effect) are not failures of this kind and propagate.
    ``empty_value``
        If given, the declared value of the empty coalition; no run is made for it.
    ``max_fresh_calls``
        Budget on the cumulative fresh (billed) activity calls of the game's runs.  The
        cost of a run is known only after it ran: :class:`GameBudgetExceeded` is raised
        right after the run that takes the total above the budget (its calls were made;
        the run is in the manifest).  From then on the game starts no run and returns no
        value: every ``game(S)`` call raises again, also for coalitions valued before the
        budget was exceeded (their entries stay in :meth:`manifest`).
    ``max_players``
        Cap for exact enumeration (``2^n`` coalition runs, times the number of seeds).
        With more players :meth:`shapley` and :meth:`report` refuse; pass the game to
        :func:`jepadag.attribution.shapley_estimate`, which samples permutations and
        evaluates coalitions through this game (each still run at most once).
    ``counterfactual_kwargs``
        Extra keyword arguments for every counterfactual (``on_unapplied``,
        ``strict_targets``, ``allow_effects``, ``effect_handlers``).

    Construction verifies the source run (strict), resolves every target against it
    (``ValueError`` for a target without a source node) and refuses players whose
    interventions of different kinds hit the same source node (some coalition would be
    refused by the runner).  It makes no run.
    """

    def __init__(
        self,
        runner: Runner,
        source_run_id: str,
        players: Mapping[str, Any],
        *,
        value: Callable[[RunResult], Any],
        resample: Sequence[Any] = (),
        seeds: Sequence[Any] | None = None,
        reuse_unchanged: bool = True,
        pinned_mode: str = "replay",
        on_failure: Any = "refuse",
        max_fresh_calls: int | None = None,
        empty_value: Any = None,
        max_players: int = MAX_PLAYERS,
        counterfactual_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(runner, Runner):
            raise TypeError("runner must be a jepadag.runner.Runner")
        if not callable(value):
            raise TypeError("value must be callable")
        if not isinstance(players, Mapping) or not players:
            raise ValueError("players must be a non-empty mapping {name: Absent | [Absent, ...]}")
        if type(reuse_unchanged) is not bool:
            raise TypeError("reuse_unchanged must be a bool")
        if pinned_mode not in ("replay", "copy"):
            raise ValueError("pinned_mode must be 'replay' or 'copy'")
        if type(max_players) is not int or max_players < 1:
            raise ValueError("max_players must be an int >= 1")
        if max_fresh_calls is not None and (type(max_fresh_calls) is not int or max_fresh_calls < 0):
            raise ValueError("max_fresh_calls must be None or an int >= 0")
        if isinstance(on_failure, str):
            if on_failure != "refuse":
                raise ValueError("on_failure must be 'refuse' or an exact number")
            failure_value: Fraction | None = None
        else:
            failure_value, _ = _number(on_failure, "on_failure")
        declared_empty: Fraction | None = None
        if empty_value is not None:
            declared_empty, _ = _number(empty_value, "empty_value")
        extra = dict(counterfactual_kwargs or {})
        reserved = sorted(_RESERVED_KWARGS & set(extra))
        if reserved:
            raise ValueError(f"counterfactual_kwargs may not set {reserved}: the game controls them")

        self.source = stored_result(runner.log, source_run_id)
        source = self.source.graph

        table: dict[str, tuple[Absent, ...]] = {}
        for name, spec in players.items():
            if not isinstance(name, str) or not name:
                raise TypeError("player names must be non-empty str")
            items = (spec,) if isinstance(spec, Absent) else tuple(spec)
            if not items or not all(isinstance(item, Absent) for item in items):
                raise TypeError(f"player {name!r} must map to an Absent or a non-empty sequence of Absent")
            table[name] = items
        hits: dict[str, tuple[str, str]] = {}
        seen: dict[tuple[str, Target], str] = {}
        self._hit: dict[str, frozenset[str]] = {}
        for name, items in table.items():
            mine: set[str] = set()
            for item in items:
                ids = _resolve(source, item.target)
                if not ids:
                    raise ValueError(
                        f"player {name!r}: target {item.target} is not a node of {source_run_id!r}"
                    )
                if item.op != "remove" and (item.op, item.target) in seen:
                    raise ValueError(
                        f"{item.op} target {item.target} is given twice (players "
                        f"{seen[(item.op, item.target)]!r} and {name!r})"
                    )
                seen[(item.op, item.target)] = name
                for nid in ids:
                    other = hits.get(nid)
                    if other is not None and other[0] != item.op:
                        raise ValueError(
                            f"source node {nid} is hit by {other[0]} (player {other[1]!r}) and "
                            f"{item.op} (player {name!r}); a node takes one kind of intervention"
                        )
                    hits[nid] = (item.op, name)
                mine |= ids
            self._hit[name] = frozenset(mine)

        self._resample: list[tuple[Target, frozenset[str]]] = []
        for raw in ([] if isinstance(resample, (str, Target)) else list(resample)):
            target = _as_target(raw, "resample")
            ids = _resolve(source, target)
            if not ids:
                raise ValueError(f"resample target {target} is not a node of {source_run_id!r}")
            self._resample.append((target, ids))
        if isinstance(resample, (str, Target)):
            raise TypeError("resample must be a sequence of targets")
        self.seeds: tuple | None = None
        if seeds is not None:
            trees = [as_tree(s) for s in seeds]
            if not trees:
                raise ValueError("seeds must be non-empty")
            if len({dumps_tree(t) for t in trees}) != len(trees):
                raise ValueError("seeds must be distinct")
            if not self._resample:
                raise ValueError("seeds need resample targets (the nodes that draw from them)")
            self.seeds = tuple(trees)
        elif self._resample:
            raise ValueError("resample targets need seeds (expected-value mode)")

        self.runner = runner
        self.source_run_id = source_run_id
        self.absent = table
        self.value_fn = value
        self.reuse_unchanged = reuse_unchanged
        self.pinned_mode = pinned_mode
        self.on_failure = failure_value
        self.empty_value = declared_empty
        self.max_fresh_calls = max_fresh_calls
        self.max_players = max_players
        self.counterfactual_kwargs = extra
        self._entries: dict[tuple[frozenset, int | None], dict] = {}
        self._shared_runs: dict[frozenset, dict] = {}
        self._made: dict[tuple[frozenset, int | None], RunResult] = {}
        self._spent = 0
        self._billed = 0.0
        self._runs = 0
        self._float_values = False
        self._fresh_effects: dict[str, set[str | None]] = {}
        names = tuple(table)
        super().__init__(names, self._coalition_value, max_players=max(max_players, len(names)))

    # ------------------------------------------------------------------ evaluation
    def __call__(self, coalition: Iterable[Hashable]) -> Fraction:
        if self.max_fresh_calls is not None and self._spent > self.max_fresh_calls:
            raise GameBudgetExceeded(self._spent, self.max_fresh_calls)
        return super().__call__(coalition)

    @property
    def fresh_calls(self) -> int:
        """Fresh (billed) activity calls made by the game's runs so far."""
        return self._spent

    @property
    def billed_cost(self) -> float:
        """Billed activity cost of the game's runs so far."""
        return self._billed

    @property
    def runs(self) -> int:
        """Number of counterfactual runs the game has made so far."""
        return self._runs

    def _sorted(self, coalition: Iterable[Hashable]) -> list[str]:
        members = set(coalition)
        return [p for p in self.players if p in members]

    def _convert(self, raw: Any) -> tuple[Fraction | None, str | None]:
        if isinstance(raw, float) and not math.isfinite(raw):
            return None, f"value is not finite ({raw!r})"
        number, was_float = _number(raw, "coalition value")
        self._float_values = self._float_values or was_float
        return number, None

    def _entry(self, coalition: frozenset, index: int | None) -> dict:
        """The manifest entry of one (coalition, seed) evaluation, running it if needed."""
        if self.max_fresh_calls is not None and self._spent > self.max_fresh_calls:
            raise GameBudgetExceeded(self._spent, self.max_fresh_calls)
        key = (coalition, index)
        if key in self._entries:
            return self._entries[key]
        seed = None if index is None else self.seeds[index]  # type: ignore[index]
        names = self._sorted(coalition)
        absent = [p for p in self.players if p not in coalition]
        seed_independent = False
        if not absent and index is None:
            result, shared, is_source = self.source, None, True
        else:
            result, shared, is_source = None, None, False
            kwargs: dict[str, Any] = {
                "remove": [], "replace_outputs": {}, "replace_executors": {}, "replace_params": {},
            }
            intervened: set[str] = set()
            for player in absent:
                intervened |= self._hit[player]
                for item in self.absent[player]:
                    if item.op == "remove":
                        kwargs["remove"].append(item.target)
                    else:
                        kwargs[item.op][item.target] = item.value
            seeded: dict[Target, Any] = {}
            if index is not None:
                for target, ids in self._resample:
                    if not ids & intervened:
                        seeded[target] = seed
                    else:
                        for nid in sorted(ids - intervened, key=self.source.graph.natural_key):
                            seeded[Target.id(nid)] = seed
            seed_independent = index is not None and not seeded
            if seed_independent:
                shared = self._shared_runs.get(coalition)
            if shared is None and key in self._made:
                result = self._made[key]  # made earlier; its valuation raised
            elif shared is None:
                result = self.runner.counterfactual(
                    self.source_run_id,
                    resample_seeds=seeded or None,
                    reuse_unchanged=self.reuse_unchanged,
                    pinned_mode=self.pinned_mode,
                    **kwargs,
                    **self.counterfactual_kwargs,
                )
                self._made[key] = result
                self._runs += 1
                self._spent += result.calls.total_fresh
                self._billed += result.graph.billed_cost()
                for acts in result.graph.activities.values():
                    for act in acts.values():
                        if act.origin == "recorded":
                            self._fresh_effects.setdefault(act.kind, set()).add(act.effect)
        if shared is not None:
            entry = dict(shared)
            entry["seed"] = seed
            entry["shared_run"] = True
        else:
            assert result is not None
            reason = _failure_reason(result)
            number: Fraction | None = None
            if reason is None:
                number, reason = self._convert(self.value_fn(result))
            entry = {
                "coalition": names,
                "seed": seed,
                "run_id": result.run_id,
                "digest": result.digest,
                "status": result.status,
                "fresh_calls": 0 if is_source else result.calls.total_fresh,
                "billed_cost": 0.0 if is_source else result.graph.billed_cost(),
                "value": None if number is None else to_canonical(number),
            }
            if is_source:
                entry["source"] = True
            if reason is not None:
                entry["failure"] = reason
                if self.on_failure is not None:
                    entry["value"] = to_canonical(self.on_failure)
                    entry["imputed"] = True
            if seed_independent:
                self._shared_runs[coalition] = dict(entry)
        self._entries[key] = entry
        self._made.pop(key, None)
        if (
            shared is None and not is_source and self.max_fresh_calls is not None
            and self._spent > self.max_fresh_calls
        ):
            raise GameBudgetExceeded(self._spent, self.max_fresh_calls)
        return entry

    def _failure(self, entry: Mapping[str, Any]) -> dict:
        return {
            "coalition": list(entry["coalition"]),
            "seed": entry["seed"],
            "run_id": entry["run_id"],
            "reason": entry["failure"],
        }

    def _indices(self) -> list[int | None]:
        return [None] if self.seeds is None else list(range(len(self.seeds)))

    def _seed_value(self, coalition: frozenset, index: int | None) -> Fraction:
        """Value of one (coalition, seed) evaluation under the failure policy."""
        if not coalition and self.empty_value is not None:
            return self.empty_value
        entry = self._entry(coalition, index)
        if entry["value"] is None:
            raise CoalitionFailed([self._failure(entry)])
        return decode(entry["value"])

    def _coalition_value(self, coalition: frozenset) -> Fraction:
        coalition = frozenset(coalition)
        indices = self._indices()
        if not coalition and self.empty_value is not None:
            return self.empty_value
        entries = [self._entry(coalition, i) for i in indices]
        failed = [self._failure(e) for e in entries if e["value"] is None]
        if failed:
            raise CoalitionFailed(failed)
        return sum((decode(e["value"]) for e in entries), Fraction(0)) / len(entries)

    def _all_coalitions(self) -> Iterable[frozenset]:
        for size in range(len(self.players) + 1):
            for combo in combinations(self.players, size):
                yield frozenset(combo)

    def _check_enumerable(self) -> None:
        if len(self.players) > self.max_players:
            raise ValueError(
                f"{len(self.players)} players exceed max_players={self.max_players}: exact "
                "enumeration needs 2^n coalition runs.  Use "
                "jepadag.attribution.shapley_estimate(game, n_permutations, seed=...)"
            )

    def evaluate_all(self) -> None:
        """Run every coalition (for every seed).  Under ``on_failure="refuse"`` raises
        :class:`CoalitionFailed` afterwards, listing all failing coalitions."""
        self._check_enumerable()
        failures: list[dict] = []
        for coalition in self._all_coalitions():
            if not coalition and self.empty_value is not None:
                continue
            for index in self._indices():
                entry = self._entry(coalition, index)
                if entry["value"] is None:
                    failures.append(self._failure(entry))
        if failures:
            raise CoalitionFailed(failures)

    # ------------------------------------------------------------------ attribution
    def shapley(self) -> dict[Hashable, Fraction]:
        """Exact Shapley values of the game (of the seed-mean game in expected-value
        mode), after running every coalition.  See the module docstring for what
        "exact" covers in each regime."""
        self.evaluate_all()
        return super().shapley()

    def shapley_per_seed(self) -> list[dict[Hashable, Fraction]]:
        """One exact Shapley vector per seed, in seed order (expected-value mode only).
        Their mean is :meth:`shapley` (Shapley values are linear in the game)."""
        if self.seeds is None:
            raise ValueError("shapley_per_seed needs seeds (expected-value mode)")
        self.evaluate_all()
        return [
            _shapley(self.players, lambda s, i=index: self._seed_value(frozenset(s), i),
                     max_players=max(self.max_players, len(self.players)))
            for index in range(len(self.seeds))
        ]

    @property
    def regime(self) -> str:
        """``"expected"``, ``"exact"`` or ``"single_draw"`` for the runs made so far (see
        the module docstring)."""
        if self.seeds is not None:
            return "expected"
        effects = set().union(*self._fresh_effects.values()) if self._fresh_effects else set()
        return "exact" if effects <= _EXACT_EFFECTS else "single_draw"

    def report(self) -> dict[str, Any]:
        """Run the whole game and return its report.

        Keys: ``"source_run_id"``, ``"source_digest"``, ``"players"`` (name -> intervention
        records), ``"regime"``, ``"shapley"`` (exact; the mean vector with seeds),
        ``"v_full"``, ``"v_empty"``, ``"efficiency"`` (``sum(shapley) == v_full -
        v_empty``), ``"runs"``, ``"fresh_calls"``, ``"billed_cost"``, ``"imputed"`` (the
        failed coalitions given the declared ``on_failure`` value: coalition, seed, run id,
        reason) and ``"n_imputed"``, ``"fresh_effects"`` (activity kind -> sorted effects
        its fresh calls declared, ``"undeclared"`` for none), ``"undeclared_fresh_kinds"``,
        ``"float_values"`` (a float value was converted exactly), ``"settings"`` and
        ``"manifest_digest"``.  With seeds also ``"seeds"``, ``"mean"`` (= ``"shapley"``),
        ``"per_seed"`` (the exact per-seed vectors), ``"stderr"`` (per player: sample
        standard deviation of the per-seed values / sqrt(R), a float; ``None`` for one
        seed) and ``"sign_stability"`` (per player: the fraction of seeds whose value has
        the sign of the mean).
        """
        phi = self.shapley()
        grand = self(self.grand)
        empty = self(frozenset())
        imputed = [
            {**self._failure(e), "value": decode(e["value"])}
            for e in self._ordered_entries() if e.get("imputed")
        ]
        effects = {
            kind: sorted("undeclared" if e is None else e for e in values)
            for kind, values in sorted(self._fresh_effects.items())
        }
        out: dict[str, Any] = {
            "source_run_id": self.source_run_id,
            "source_digest": self.source.digest,
            "players": {name: [item.describe() for item in items] for name, items in self.absent.items()},
            "regime": self.regime,
            "shapley": phi,
            "v_full": grand,
            "v_empty": empty,
            "efficiency": sum(phi.values(), Fraction(0)) == grand - empty,
            "runs": self._runs,
            "fresh_calls": self._spent,
            "billed_cost": self._billed,
            "imputed": imputed,
            "n_imputed": len(imputed),
            "fresh_effects": effects,
            "undeclared_fresh_kinds": sorted(k for k, v in self._fresh_effects.items() if None in v),
            "float_values": self._float_values,
            "settings": self._settings(),
            "manifest_digest": self.manifest()["manifest_digest"],
        }
        if self.seeds is not None:
            per_seed = self.shapley_per_seed()
            count = len(per_seed)
            stderr: dict[Hashable, float | None] = {}
            stability: dict[Hashable, Fraction] = {}
            for player in self.players:
                values = [vector[player] for vector in per_seed]
                stderr[player] = None if count < 2 else stdev(values) / math.sqrt(count)
                sign = (phi[player] > 0) - (phi[player] < 0)
                stability[player] = Fraction(sum(1 for v in values if (v > 0) - (v < 0) == sign), count)
            out.update({
                "seeds": list(self.seeds),
                "mean": dict(phi),
                "per_seed": per_seed,
                "stderr": stderr,
                "sign_stability": stability,
            })
        return out

    # ------------------------------------------------------------------ manifest (J0)
    def _settings(self) -> dict:
        return {
            "reuse_unchanged": self.reuse_unchanged,
            "pinned_mode": self.pinned_mode,
            "on_failure": "refuse" if self.on_failure is None else to_canonical(self.on_failure),
            "empty_value": None if self.empty_value is None else to_canonical(self.empty_value),
            "max_fresh_calls": self.max_fresh_calls,
            "value": _callable_name(self.value_fn),
            "counterfactual_kwargs": sorted(self.counterfactual_kwargs),
        }

    def _ordered_entries(self) -> list[dict]:
        rank = {p: i for i, p in enumerate(self.players)}

        def order(item: tuple[tuple[frozenset, int | None], dict]) -> tuple:
            (coalition, index), _ = item
            return (len(coalition), sorted(rank[p] for p in coalition), -1 if index is None else index)

        return [entry for _, entry in sorted(self._entries.items(), key=order)]

    def manifest(self) -> dict:
        """The manifest of the evaluations made so far (a canonical JSON tree).

        ``entries`` holds one record per evaluated (coalition, seed): ``coalition`` (player
        names in player order), ``seed`` (``None`` without seeds), ``run_id``, ``digest``
        (the run's chain digest), ``status``, ``fresh_calls``, ``billed_cost`` and
        ``value`` (the exact value as a ``fraction`` codec envelope; ``None`` for a failed
        coalition under ``"refuse"``).  A failed coalition also has ``failure`` (the
        reason) and, when its value is the declared ``on_failure`` number, ``imputed``.
        The grand coalition without seeds refers to the source run (``source: True``, cost
        fields 0: the game did not pay for it); ``shared_run`` marks a seed entry served by
        a seed-independent run.  A declared ``empty_value`` has no entry.
        ``manifest_digest`` is ``tree_sha256(entries)``.  The other fields (source run and
        digest, player interventions, seeds, resample targets, settings) describe the game
        and are covered by the hash chain once the manifest is written, not by
        ``manifest_digest``.
        """
        entries = [as_tree(e) for e in self._ordered_entries()]
        return {
            "kind": MANIFEST_KIND,
            "source_run_id": self.source_run_id,
            "source_digest": self.source.digest,
            "players": {name: [item.describe() for item in items] for name, items in self.absent.items()},
            "resample": [target.to_dict() for target, _ in self._resample],
            "seeds": None if self.seeds is None else list(self.seeds),
            "settings": self._settings(),
            "entries": entries,
            "manifest_digest": tree_sha256(entries),
        }

    def write_manifest(self, log: EventLog | None = None) -> str:
        """Append the current manifest to ``log`` (default: the runner's log) as the single
        ``ext:attribution_manifest`` event of the run ``manifest-<first 16 hex digits of
        manifest_digest>`` and return that run id.  The event is hash-chained like any
        other; writing the same manifest again is a no-op, and a different payload under
        the same id raises :class:`ManifestError`."""
        log = self.runner.log if log is None else log
        if not isinstance(log, EventLog):
            raise TypeError("log must be an EventLog")
        manifest = self.manifest()
        manifest_id = "manifest-" + manifest["manifest_digest"][:16]
        if log.has_run(manifest_id):
            events = log.read(manifest_id)
            verify_events(events, manifest_id)
            if (
                len(events) != 1 or events[0].type != MANIFEST_EVENT
                or dumps_tree(events[0].payload) != dumps_tree(manifest)
            ):
                raise ManifestError([f"run {manifest_id!r} already holds a different manifest"])
            return manifest_id
        log.append(manifest_id, MANIFEST_EVENT, None, manifest)
        return manifest_id


def _target_record(entry: Mapping[str, Any], seed: Any = None, *, seeded: bool = False) -> str:
    """Canonical text of what one intervention does (op, target and content), from an
    ``Absent.describe()`` record or from a target logged by a counterfactual."""
    op = entry.get("op")
    out: dict[str, Any] = {"op": op, "target": entry.get("target")}
    if op == "replace_outputs":
        out["output"] = entry.get("output")
        out["added"] = entry.get("added") or []
    elif op == "replace_params":
        out["params"] = entry.get("params")
    elif op == "replace_executors":
        out["executor"] = entry.get("executor")
        if entry.get("identity") is not None:
            out["identity"] = entry.get("identity")
    elif op == "resample":
        if seeded or "seed" in entry:
            out["seed"] = [seed if seeded else entry.get("seed")]
    return dumps_tree(as_tree(out))


def _binding_problems(
    manifest: Mapping[str, Any], entry: Mapping[str, Any], spec: Mapping[str, Any], source: Graph | None
) -> list[str]:
    """Compare the interventions the manifest implies for ``entry`` (the absence
    interventions of the players outside its coalition, and the seeded resample targets)
    with the explicit targets its counterfactual run logged."""
    players = manifest.get("players")
    coalition = entry.get("coalition")
    if not isinstance(players, Mapping) or not isinstance(coalition, list):
        return ["the manifest has no players table or the entry no coalition list"]
    if len(set(map(str, coalition))) != len(coalition) or any(p not in players for p in coalition):
        return ["the coalition is not a set of the manifest's players"]
    seeds = manifest.get("seeds")
    seed = entry.get("seed")
    if (seeds is None and seed is not None) or (
        seeds is not None and dumps_tree(as_tree(seed)) not in {dumps_tree(as_tree(x)) for x in seeds}
    ):
        return ["the entry's seed is not one of the manifest's seeds"]
    absent = [name for name in players if name not in coalition]
    expected: set[str] = set()
    intervened: set[str] = set()
    try:
        for name in absent:
            for item in players[name]:
                expected.add(_target_record(item))
                if source is not None:
                    intervened |= _resolve(source, Target.from_dict(item["target"]))
        if seeds is not None:
            if source is None:
                return []  # reported already: the source run is missing or does not verify
            for raw in manifest.get("resample") or []:
                target = Target.from_dict(raw)
                ids = _resolve(source, target)
                if not ids & intervened:
                    expected.add(_target_record({"op": "resample", "target": raw}, seed, seeded=True))
                else:
                    for nid in ids - intervened:
                        expected.add(_target_record(
                            {"op": "resample", "target": Target.id(nid).to_dict()}, seed, seeded=True))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        return [f"the manifest's player or resample records are malformed ({type(exc).__name__})"]
    targets = spec.get("targets")
    if not isinstance(targets, list):
        return ["its run logged no targets, so the coalition cannot be checked against it"]
    observed = {_target_record(t) for t in targets if isinstance(t, dict) and not t.get("inherited")}
    if observed != expected:
        return [
            "the run's logged interventions are not the absence interventions of the players "
            "outside this coalition (and its seed)"
        ]
    return []


def verify_manifest(
    log: EventLog,
    manifest: Mapping[str, Any] | str,
    *,
    value: Callable[[RunResult], Any] | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Re-verify an attribution manifest offline, from the log alone.

    ``manifest`` is a manifest dict (:meth:`CounterfactualGame.manifest`) or the id of a
    manifest run written by :meth:`CounterfactualGame.write_manifest` (whose chain, single
    ``ext:attribution_manifest`` event and id are then checked too).  Checks:
    ``manifest_digest == tree_sha256(entries)``; every entry's run is in ``log``, passes
    ``verify_run(strict=True, sources=True)`` (so the source run it was derived from must
    be in the log, verify, and have the digest the counterfactual logged) and has the
    recorded chain digest, status and -- except for the source entry -- fresh-call count
    and billed cost; every counterfactual entry names the manifest's source run; the
    source run has the recorded ``source_digest``; the source entry's coalition is the full
    player list; and the explicit targets every counterfactual entry's run logged (op,
    target, replaced output/added nodes/params, executor name and descriptor, resample
    seed) are exactly the absence interventions ``manifest["players"]`` gives the players
    outside the entry's coalition plus the manifest's resample targets under the entry's
    seed -- so relabelling coalitions or seeds between runs is detected.  (An executor is
    bound by its logged name and descriptor only.)

    Values are re-derived only when ``value`` is given (the game's value callable has no
    logged identity): each non-failed entry's recorded value must then equal
    ``value(stored_result(log, run_id))`` exactly.  Without ``value`` the recorded values
    are covered by ``manifest_digest`` and the chain, not recomputed.

    Returns ``{"ok", "problems", "runs", "manifest_digest"}``; with ``strict`` (default) a
    failed verification raises :class:`ManifestError`.
    """
    problems: list[str] = []
    if isinstance(manifest, str):
        manifest_id = manifest
        events = log.read(manifest_id)
        if not events:
            raise ManifestError([f"unknown manifest run {manifest_id!r}"])
        try:
            verify_events(events, manifest_id)
        except ChainError as exc:
            problems.append(f"manifest chain: {exc}")
        if len(events) != 1 or events[0].type != MANIFEST_EVENT:
            problems.append(f"run {manifest_id!r} is not a single {MANIFEST_EVENT} event")
        manifest = events[0].payload
        if not isinstance(manifest, dict):
            raise ManifestError(problems + ["manifest payload is not an object"])
        if manifest_id != "manifest-" + str(manifest.get("manifest_digest"))[:16]:
            problems.append("manifest run id does not match its manifest_digest")
    if not isinstance(manifest, Mapping) or manifest.get("kind") != MANIFEST_KIND:
        raise ManifestError(problems + [f"not a {MANIFEST_KIND} manifest"])
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise ManifestError(problems + ["manifest has no entries list"])
    entries = [as_tree(e) for e in entries]
    digest = tree_sha256(entries)
    if digest != manifest.get("manifest_digest"):
        problems.append("manifest_digest does not match the entries")
    source_id = manifest.get("source_run_id")
    source_graph: Graph | None = None
    if isinstance(source_id, str) and log.has_run(source_id):
        try:
            source_graph = load_run(log, source_id)
        except (ValueError, GraphError):
            source_graph = None  # reported per entry by verify_run(sources=True)
    checked: dict[str, tuple[Any, Graph | None]] = {}
    for entry in entries:
        run_id = entry.get("run_id")
        label = f"{entry.get('coalition')}" + ("" if entry.get("seed") is None else f" seed={entry.get('seed')!r}")
        if not isinstance(run_id, str) or not log.has_run(run_id):
            problems.append(f"{label}: run {run_id!r} is not in the log")
            continue
        if run_id not in checked:
            graph: Graph | None = None
            try:
                report = verify_run(log, run_id, strict=True, sources=True)
                graph = load_run(log, run_id)
            except (ReplayMismatch, ValueError) as exc:
                problems.append(f"{label}: run {run_id!r} does not verify: {exc}")
                report = None
            checked[run_id] = (report, graph)
        report, graph = checked[run_id]
        if report is None or graph is None:
            continue
        if report.digest != entry.get("digest"):
            problems.append(f"{label}: run {run_id!r} has a different digest than recorded")
        if graph.status != entry.get("status"):
            problems.append(f"{label}: run {run_id!r} has status {graph.status!r}, recorded {entry.get('status')!r}")
        spec = (graph.run_info or {}).get("counterfactual")
        if entry.get("source"):
            if run_id != source_id:
                problems.append(f"{label}: the source entry names {run_id!r}, the manifest {source_id!r}")
            if report.digest != manifest.get("source_digest"):
                problems.append("the source run has a different digest than the manifest's source_digest")
            players = manifest.get("players")
            if (
                not isinstance(players, Mapping) or not isinstance(entry.get("coalition"), list)
                or sorted(map(str, entry["coalition"])) != sorted(map(str, players))
                or entry.get("seed") is not None
            ):
                problems.append(f"{label}: the source entry is not the unseeded grand coalition")
        else:
            if not isinstance(spec, dict) or spec.get("source_run_id") != source_id:
                problems.append(f"{label}: run {run_id!r} is not a counterfactual of {source_id!r}")
            elif spec.get("source_digest") != manifest.get("source_digest"):
                problems.append(f"{label}: run {run_id!r} was derived from another source digest")
            else:
                problems.extend(
                    f"{label}: run {run_id!r}: {p}" for p in _binding_problems(manifest, entry, spec, source_graph)
                )
            counts = CallCounts.from_graph(graph)
            if counts.total_fresh != entry.get("fresh_calls") or graph.billed_cost() != entry.get("billed_cost"):
                problems.append(f"{label}: run {run_id!r} has different fresh calls or billed cost than recorded")
        if value is not None and not entry.get("failure"):
            raw = value(stored_result(log, run_id))
            if isinstance(raw, float) and not math.isfinite(raw):
                problems.append(f"{label}: recomputed value is not finite")
            elif dumps_tree(to_canonical(_number(raw, "value")[0])) != dumps_tree(entry.get("value")):
                problems.append(f"{label}: recomputed value differs from the recorded one")
    out = {
        "ok": not problems,
        "problems": problems,
        "runs": len(checked),
        "manifest_digest": digest,
    }
    if strict and problems:
        raise ManifestError(problems)
    return out

"""The runner: fail-closed dispatch, strict replay verification and exact counterfactuals
(invariants J3, J4, J5).

Execution (:meth:`Runner.run`)
  Every state change is logged first and folded second, so the live graph is always
  ``Graph.replay(log.read(run_id))``.  The runner repeatedly dispatches the first ready
  node in ``(generation, natural_key)`` order (a deterministic topological order); when no
  node is ready it materializes pending joins; when nothing is left it closes the run.
  An executor is a callable ``executor(ctx) -> dict | ExecutionResult``:

  * the result must be a ``dict`` (or :class:`ExecutionResult`) whose output passes strict
    canonical serialization (J1), contains no failed-input marker, and passes the optional
    per-kind validator; anything else is a failed attempt;
  * a failed attempt is retried at most ``max_retries`` times; :class:`TerminalError` is
    never retried; activities recorded on a failed attempt are replayed (cost 0) on the
    retry;
  * nodes whose inputs failed are never run unless they declared
    ``allow_failed_inputs=True`` (see :mod:`jepadag.graph`).

Strict replay verification (J5)
  After ``RUN_COMPLETED`` (which declares the structural, output and activity hashes of the
  live graph) the runner re-reads the run from the log, verifies the hash chain, re-folds
  it and compares chain digest, structural hash, **output hash**, activity hash, terminal
  node and status.  Any mismatch raises :class:`ReplayMismatch` (``strict_replay=True``,
  the default) or is reported in :attr:`RunResult.replay`.  :func:`verify_run` performs the
  same check later, offline, from the log alone.

Counterfactuals (:meth:`Runner.counterfactual`)
  Given a completed source run and an intervention -- ``remove`` (node excluded; consumers
  see a failed-input record with reason ``"removed"``), ``replace_outputs`` (do(X = x)),
  ``replace_executors`` or ``resample`` -- let ``affected`` be the intervened nodes and
  ``cone = affected ∪ descendants(affected)`` in the source graph.  The counterfactual run:

  * logs ``ACTIVITY_PINNED`` for every activity of every node outside the cone, so the new
    log is self-contained (replayable and itself a valid counterfactual source);
  * re-executes only the cone with fresh activities;
  * reproduces every node outside the cone without a single fresh activity call, either by
    re-running its executor against a *sealed* store of its pins (``pinned_mode="replay"``,
    the default: a request that is not pinned, a raised exception, or an output that is not
    byte-identical to the source raises :class:`CounterfactualViolation`) or by copying its
    logged settlement without calling the executor (``pinned_mode="copy"``).  Settlements
    that no registered executor produced (failures, replaced outputs, nodes run by a
    replacement executor, earlier copies) are always copied.  A replayed node sees the seed
    it originally ran with and the attempt number it settled on (``ctx.attempt``; a node
    that succeeded on a retry replays its successful attempt), so its
    :meth:`~jepadag.activities.Context.rng` streams and attempt-keyed requests match;
  * with ``reuse_unchanged=True``, also reproduces from its pins (in the same way) every
    descendant -- not an intervention target -- whose creation record and inputs come out
    byte-identical to the source run's; only descendants that actually see a changed
    input re-execute fresh (:func:`jepadag.variance.node_flip_rate` uses this to localize
    variance to the resampled node);
  * checks every non-descendant's creation record (key, kind, generation, inputs, params,
    creator) against the source, and at the end that every node outside the cone exists
    with the identical state and byte-identical output; then closes with the same strict
    replay verification as a run.

  When the source is itself a counterfactual, its removals and replaced outputs that fall
  inside the new cone are inherited (the new intervention applies on top of the source)
  unless the node is retargeted.  Replacement executors are not loggable (only their names
  are recorded) and are therefore not inherited.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence, Union

from ._version import LOG_FORMAT, __version__
from .activities import FAILED_INPUT_KEY, ActivityStore, Context, UnpinnedActivityError
from .canonical import CODEC_KEY, as_tree, canonical_loads, decode, dumps_tree, to_canonical, tree_sha256
from .graph import (
    Graph,
    GraphError,
    JoinRecord,
    JoinSpec,
    NodeSpec,
    NodeState,
    is_node_id,
    spec_from_dict,
)
from .log import GENESIS_HASH, ChainError, Event, EventLog, EventType, compute_event_hash, verify_events

__all__ = [
    "Executor",
    "RunnerError",
    "ConfigurationError",
    "TerminalError",
    "OutputContractError",
    "ReplayMismatch",
    "CounterfactualViolation",
    "ExecutionResult",
    "CallCounts",
    "ReplayReport",
    "RunResult",
    "Runner",
    "verify_run",
    "load_run",
]


class RunnerError(RuntimeError):
    """Base class for run-level failures (as opposed to node-level failures)."""


class ConfigurationError(RunnerError):
    """The runner cannot execute what it was asked to (e.g. no executor for a kind)."""


class TerminalError(Exception):
    """Raised by an executor to fail its node permanently; never retried.

    ``reason`` is an optional short code (e.g. ``"timed_out"``) copied into the node's
    error record and into the failed-input record its ``allow_failed_inputs`` consumers
    receive.
    """

    def __init__(self, message: str = "", *, reason: str | None = None) -> None:
        super().__init__(message)
        self.reason = reason


class OutputContractError(ValueError):
    """An executor result is not a dict/ExecutionResult, uses the reserved failed-input
    marker, or was rejected by the kind's validator."""


class ReplayMismatch(RunnerError):
    """Strict replay verification failed; ``report`` (:class:`ReplayReport`) says how."""

    def __init__(self, report: "ReplayReport") -> None:
        super().__init__("replay verification failed: " + "; ".join(report.problems))
        self.report = report


class CounterfactualViolation(RunnerError):
    """A node reproduced from its pins (outside the counterfactual cone, or a reused
    unchanged descendant) did not reproduce its source settlement exactly (hidden state,
    unpinned activity, changed fingerprint, or changed wiring)."""


Executor = Callable[[Context], Union[dict, "ExecutionResult"]]


@dataclass(frozen=True)
class ExecutionResult:
    """An executor result that also adds nodes (refinement lineages, joins).

    ``add_nodes`` are created right after this node completes, with this node as their
    creator (lineage parent): their generation climbs above it and they belong to its
    counterfactual cone.
    """

    output: dict
    add_nodes: tuple[NodeSpec | JoinSpec, ...] = ()

    def __post_init__(self) -> None:
        nodes = tuple(self.add_nodes)
        for spec in nodes:
            if not isinstance(spec, (NodeSpec, JoinSpec)):
                raise TypeError("add_nodes entries must be NodeSpec or JoinSpec")
        object.__setattr__(self, "add_nodes", nodes)


def _ordered(graph: Graph, counts: Mapping[str, int]) -> dict[str, int]:
    return {n: counts[n] for n in sorted(counts, key=graph.natural_key) if counts[n]}


@dataclass(frozen=True)
class CallCounts:
    """Per-node call counters derived from the log.

    ``executor`` -- executor invocations (``NODE_STARTED``); ``pinned_executions`` -- the
    subset that re-ran a non-descendant against sealed pins; ``fresh`` -- activities
    actually called (``ACTIVITY_RECORDED``, billed); ``replayed`` -- activities answered
    from the log (``ACTIVITY_REPLAYED``, cost 0); ``pinned`` -- ``ACTIVITY_PINNED`` imports.
    Only non-zero entries are kept.
    """

    executor: Mapping[str, int]
    pinned_executions: Mapping[str, int]
    fresh: Mapping[str, int]
    replayed: Mapping[str, int]
    pinned: Mapping[str, int]

    @classmethod
    def from_graph(cls, graph: Graph) -> "CallCounts":
        """Collect the counters of every node of ``graph``."""
        nodes = graph.nodes
        return cls(
            executor=_ordered(graph, {n: r.attempts for n, r in nodes.items()}),
            pinned_executions=_ordered(graph, {n: r.pinned_executions for n, r in nodes.items()}),
            fresh=_ordered(graph, {n: r.fresh_calls for n, r in nodes.items()}),
            replayed=_ordered(graph, {n: r.replayed_calls for n, r in nodes.items()}),
            pinned=_ordered(graph, {n: r.pinned_activities for n, r in nodes.items()}),
        )

    @property
    def total_executor(self) -> int:
        """Total executor invocations."""
        return sum(self.executor.values())

    @property
    def total_fresh_executions(self) -> int:
        """Executor invocations that were not pinned replays."""
        return self.total_executor - sum(self.pinned_executions.values())

    @property
    def total_fresh(self) -> int:
        """Total fresh (billed) activity calls."""
        return sum(self.fresh.values())

    @property
    def total_replayed(self) -> int:
        """Total replayed (free) activity calls."""
        return sum(self.replayed.values())

    @property
    def total_pinned(self) -> int:
        """Total pinned activity imports."""
        return sum(self.pinned.values())


@dataclass(frozen=True)
class ReplayReport:
    """Outcome of a replay verification.  ``ok`` is the conjunction of the flags."""

    ok: bool
    chain_ok: bool
    digest_ok: bool
    structural_ok: bool
    output_ok: bool
    activity_ok: bool
    terminal_ok: bool
    digest: str
    expected: Mapping[str, Any]
    observed: Mapping[str, Any]
    problems: tuple[str, ...]


@dataclass(frozen=True)
class RunResult:
    """Result of :meth:`Runner.run` / :meth:`Runner.counterfactual`.

    ``graph`` is the graph re-folded from the log when strict replay verification passed;
    when it failed (only possible with ``strict_replay=False``) it is the runner's *live*
    graph -- what the executors actually produced -- never the unverified re-fold, and
    ``replay.ok`` is False.  ``outputs`` maps completed node ids of ``graph`` to their
    canonical output trees; ``digest`` is the run's chain digest; ``calls`` are the
    :class:`CallCounts` of ``graph``; ``status`` is ``"completed"`` (every node completed)
    or ``"partial"``; ``replay`` is the verification report.  Counterfactual results also
    carry ``source_run_id``, the source-graph ``cone`` and ``reused`` (the cone nodes
    reproduced from their pins under ``reuse_unchanged``).
    """

    run_id: str
    graph: Graph
    outputs: Mapping[str, dict]
    digest: str
    terminal_id: str | None
    calls: CallCounts
    status: str
    replay: ReplayReport
    source_run_id: str | None = None
    cone: frozenset[str] = field(default_factory=frozenset)
    reused: frozenset[str] = field(default_factory=frozenset)

    @property
    def terminal_output(self) -> dict | None:
        """The decoded output of the terminal node, or ``None`` if it did not complete."""
        if self.terminal_id is None or self.terminal_id not in self.outputs:
            return None
        return decode(self.outputs[self.terminal_id])

    def output(self, node_id: str, *, decoded: bool = True) -> dict:
        """Return one completed node's output (codec envelopes decoded by default)."""
        tree = self.outputs[node_id]
        return decode(tree) if decoded else as_tree(tree)


def _error_info(exc: BaseException) -> dict:
    if isinstance(exc, TerminalError) and exc.reason:
        reason = exc.reason
    elif isinstance(exc, TimeoutError):
        reason = "timed_out"
    else:
        reason = "failed"
    return {"type": type(exc).__name__, "message": str(exc)[:2000], "reason": reason}


def _callable_name(fn: Any) -> str:
    name = getattr(fn, "__qualname__", None) or type(fn).__qualname__
    module = getattr(fn, "__module__", None) or type(fn).__module__
    return f"{module}.{name}"


def _resolve_terminal(graph: Graph, terminal: str | None) -> str | None:
    if terminal is None:
        sinks = graph.sinks()
        return sinks[-1] if sinks else None
    if is_node_id(terminal):
        return terminal if terminal in graph.nodes else None
    return graph.latest(terminal)


def _status(graph: Graph) -> str:
    done = all(r.state == NodeState.COMPLETED for r in graph.nodes.values())
    return "completed" if done else "partial"


def _report(
    *,
    chain_ok: bool,
    digest_ok: bool,
    digest: str,
    expected: Mapping[str, Any],
    observed: Mapping[str, Any],
    problems: list[str],
) -> ReplayReport:
    flags = {}
    for name in ("structural", "output", "activity"):
        same = expected.get(name) is not None and expected.get(name) == observed.get(name)
        flags[name] = same
        if not same:
            problems.append(f"{name} hash mismatch")
    terminal_ok = (
        expected.get("terminal_id") == observed.get("terminal_id")
        and expected.get("status") == observed.get("status")
    )
    if not terminal_ok:
        problems.append("terminal node or status mismatch")
    ok = chain_ok and digest_ok and all(flags.values()) and terminal_ok and not problems
    return ReplayReport(
        ok=ok,
        chain_ok=chain_ok,
        digest_ok=digest_ok,
        structural_ok=flags["structural"],
        output_ok=flags["output"],
        activity_ok=flags["activity"],
        terminal_ok=terminal_ok,
        digest=digest,
        expected=dict(expected),
        observed=dict(observed),
        problems=tuple(problems),
    )


def verify_run(log: EventLog, run_id: str, *, strict: bool = False) -> ReplayReport:
    """Verify a stored run offline, from the log alone (no executor is ever called).

    Checks the hash chain, re-folds the events, recomputes the structural/output/activity
    hashes, terminal node and status, and compares them with the values declared in the
    run's ``RUN_COMPLETED`` event.  Returns a :class:`ReplayReport`; with ``strict=True`` a
    failed report raises :class:`ReplayMismatch`.
    """
    problems: list[str] = []
    events = log.read(run_id)
    if not events:
        problems.append(f"unknown run {run_id!r}")
    chain_ok = True
    try:
        digest = verify_events(events, run_id)
    except ChainError as exc:
        chain_ok = False
        problems.append(f"chain: {exc}")
        digest = events[-1].hash if events else GENESIS_HASH
    expected: dict[str, Any] = {}
    observed: dict[str, Any] = {}
    try:
        graph = Graph.replay(events)
    except GraphError as exc:
        problems.append(f"fold: {exc}")
        graph = None
    if graph is not None:
        if graph.completion is None:
            problems.append("run has no RUN_COMPLETED event")
        else:
            expected = dict(graph.completion.get("hashes", {}))
            expected["terminal_id"] = graph.completion.get("terminal_id")
            expected["status"] = graph.completion.get("status")
        observed = graph.hashes()
        terminal_request = (graph.run_info or {}).get("terminal")
        observed["terminal_id"] = _resolve_terminal(graph, terminal_request)
        observed["status"] = _status(graph)
    report = _report(
        chain_ok=chain_ok,
        digest_ok=chain_ok,
        digest=digest,
        expected=expected,
        observed=observed,
        problems=problems,
    )
    if strict and not report.ok:
        raise ReplayMismatch(report)
    return report


def load_run(
    log: EventLog,
    run_id: str,
    *,
    verify: bool = True,
    expected_digest: str | None = None,
    require_closed: bool = True,
) -> Graph:
    """Return the graph of a stored run by pure folding (zero executor calls).

    With ``verify`` the hash chain is checked first and, unless ``require_closed`` is
    False, the run must end with its closing event (``RUN_COMPLETED`` or
    ``RUN_ABORTED``), so a run whose tail was deleted is refused; ``expected_digest``
    (checked whenever given) pins the exact final hash.  Failures raise
    :class:`~jepadag.log.ChainError`.  Raises ``KeyError`` for an unknown run.
    """
    events = log.read(run_id)
    if not events:
        raise KeyError(f"unknown run {run_id!r}")
    if verify or expected_digest is not None:
        verify_events(events, run_id, expected_digest=expected_digest)
    if verify and require_closed and events[-1].type not in (EventType.RUN_COMPLETED, EventType.RUN_ABORTED):
        raise ChainError(
            f"run {run_id!r} has no closing RUN_COMPLETED/RUN_ABORTED event (truncated tail, "
            "or still running); pass require_closed=False to fold an open run"
        )
    return Graph.replay(events)


@dataclass
class _CounterfactualPlan:
    source: Graph
    source_run_id: str
    source_digest: str
    source_seed: Any
    remove: frozenset[str]
    replace_outputs: dict[str, tuple[dict, tuple[NodeSpec | JoinSpec, ...]]]
    replace_executors: dict[str, Executor]
    resample: frozenset[str]
    affected: frozenset[str]
    cone: frozenset[str]
    pinned_mode: str
    source_replaced_executors: frozenset[str]
    reuse_unchanged: bool = False

    def replayable(self, nid: str) -> bool:
        """True iff the source settled ``nid`` by running its *registered* executor, so the
        executor can be re-run against the pins.  Replaced outputs, nodes run by a
        replacement executor in the source, and copies are reproduced by copying."""
        rec = self.source.nodes[nid]
        return (
            rec.state == NodeState.COMPLETED
            and rec.origin in ("executed", "pinned_replay")
            and nid not in self.source_replaced_executors
        )


def _was_replaced(rec: Any) -> bool:
    """True iff a node's settlement is (a copy of) a do(X = x) replacement."""
    return rec.state == NodeState.COMPLETED and (
        rec.origin == "replaced" or (rec.origin == "pinned_copy" and rec.source_origin == "replaced")
    )


def _source_origin(rec: Any) -> str | None:
    return rec.source_origin if rec.origin == "pinned_copy" else rec.origin


class _Session:
    """Per-run state: the live graph and the runner-side view of the chain."""

    def __init__(self, log: EventLog, run_id: str, run_seed: Any, plan: _CounterfactualPlan | None) -> None:
        self.log = log
        self.run_id = run_id
        self.run_seed = run_seed
        self.plan = plan
        self.graph = Graph()
        self.seq = 0
        self.last_hash = GENESIS_HASH
        self.fresh: set[str] = set()

    def emit(self, type: str, node_id: str | None, payload: dict) -> Event:
        """Log one event, check the log's answer against an independent hash computation,
        and fold the runner-side copy into the live graph."""
        text = dumps_tree(payload)
        stored = self.log.append(self.run_id, type, node_id, payload)
        tree = canonical_loads(text)
        expected = compute_event_hash(self.seq, self.run_id, type, node_id, tree, self.last_hash)
        if (
            stored.seq != self.seq
            or stored.run_id != self.run_id
            or stored.type != type
            or stored.node_id != node_id
            or stored.prev_hash != self.last_hash
            or stored.hash != expected
        ):
            raise ChainError(
                f"log returned an event inconsistent with append #{self.seq} ({type} {node_id})"
            )
        live = Event(self.seq, self.run_id, type, node_id, tree, self.last_hash, expected)
        self.graph.apply(live)
        self.seq += 1
        self.last_hash = expected
        return live


class Runner:
    """Executes node graphs over an :class:`~jepadag.log.EventLog`.

    ``registry`` maps node kind -> executor.  ``max_retries`` (>= 0) bounds re-attempts of
    a failed node (``TerminalError`` is never retried).  ``strict_replay`` makes every run
    raise :class:`ReplayMismatch` when end-of-run verification fails.  ``run_seed`` (any
    canonical value) keys every :meth:`Context.rng` stream.  ``validators`` maps node kind ->
    ``validator(output)`` that raises (or returns ``False``) to reject an output.
    """

    def __init__(
        self,
        log: EventLog,
        registry: Mapping[str, Executor],
        *,
        max_retries: int = 1,
        strict_replay: bool = True,
        run_seed: Any = 0,
        validators: Mapping[str, Callable[[dict], Any]] | None = None,
    ) -> None:
        if not isinstance(log, EventLog):
            raise TypeError("log must be an EventLog")
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be an int >= 0")
        for kind, fn in registry.items():
            if not isinstance(kind, str) or not callable(fn):
                raise TypeError("registry must map str kinds to callables")
        self.log = log
        self.registry: dict[str, Executor] = dict(registry)
        self.max_retries = max_retries
        self.strict_replay = bool(strict_replay)
        self.run_seed = as_tree(run_seed)
        self.validators: dict[str, Callable[[dict], Any]] = dict(validators or {})

    # ================================================================== public API
    def run(
        self,
        nodes: Sequence[NodeSpec | JoinSpec],
        run_id: str | None = None,
        *,
        terminal: str | None = None,
    ) -> RunResult:
        """Execute ``nodes`` (plus any nodes they add) to quiescence and verify the replay.

        ``run_id`` defaults to a deterministic id derived from the seeds and seed value
        (suffixed if taken); an existing run id raises ``ValueError``.  ``terminal`` names
        the terminal node by id or key (latest generation); by default it is the deepest
        sink.  Seeds are validated before anything is logged (``GraphError``/
        ``CycleError``/``ConfigurationError``/``SerializationError``).  Node failures do not
        raise: they are recorded and reflected in ``status``.  Raises
        :class:`ReplayMismatch` on a failed strict verification.
        """
        specs = self._check_specs(nodes)
        self._check_terminal(terminal)
        Graph().plan_batch(specs)
        self._check_kinds(spec.kind for spec in specs)
        seeds = [spec.to_dict() for spec in specs]
        basis = {"mode": "run", "seeds": seeds, "run_seed": self.run_seed, "terminal": terminal}
        rid = self._new_run_id(run_id, basis)
        start = {
            "format": LOG_FORMAT,
            "version": __version__,
            "mode": "run",
            "run_seed": self.run_seed,
            "max_retries": self.max_retries,
            "seeds": seeds,
            "terminal": terminal,
        }
        session = _Session(self.log, rid, self.run_seed, None)
        return self._execute(session, start, specs, terminal)

    def counterfactual(
        self,
        source_run_id: str,
        *,
        remove: Iterable[str] = (),
        replace_outputs: Mapping[str, dict | ExecutionResult] | None = None,
        replace_executors: Mapping[str, Executor] | None = None,
        resample: Iterable[str] = (),
        run_id: str | None = None,
        run_seed: Any = None,
        pinned_mode: str = "replay",
        reuse_unchanged: bool = False,
    ) -> RunResult:
        """Re-run ``source_run_id`` under an intervention, re-executing only the cone.

        Intervention targets are node ids of the source run; the four groups must be
        disjoint.  ``remove`` -- the node never settles normally: it is marked removed and
        its ``allow_failed_inputs`` consumers receive a failed-input record with reason
        ``"removed"``; ``replace_outputs`` -- do(X = x): the node completes with the given
        output (dict or :class:`ExecutionResult`) as soon as it is created;
        ``replace_executors`` -- the node is re-executed by the given executor;
        ``resample`` -- the node is re-executed by its registered executor with fresh
        activities.  ``run_seed`` defaults to the source seed (cone nodes use it; pinned
        nodes always replay under the source seed).  ``pinned_mode`` is ``"replay"`` (re-run
        non-descendants against sealed pins and assert byte-identical outputs) or
        ``"copy"`` (copy their settlement; their executors are never called).
        ``reuse_unchanged`` additionally reproduces, in the same ``pinned_mode``, every cone
        node that is not an intervention target, was settled by its registered executor in
        the source, and is created with byte-identical creation record and inputs; such a
        node keeps its source seed and pins (logged as ``ACTIVITY_PINNED``) and is listed in
        :attr:`RunResult.reused`.

        Raises ``ValueError`` (unknown/overlapping targets, unknown or unfinished source),
        :class:`~jepadag.log.ChainError` (tampered source), :class:`ReplayMismatch`
        (source does not verify), :class:`ConfigurationError` (missing executors) and
        :class:`CounterfactualViolation` (a non-descendant did not reproduce).
        """
        if pinned_mode not in ("replay", "copy"):
            raise ValueError("pinned_mode must be 'replay' or 'copy'")
        if type(reuse_unchanged) is not bool:
            raise TypeError("reuse_unchanged must be a bool")
        events = self.log.read(source_run_id)
        if not events:
            raise ValueError(f"unknown source run {source_run_id!r}")
        source_digest = verify_events(events, source_run_id)
        source = Graph.replay(events)
        if source.completion is None:
            raise ValueError(f"source run {source_run_id!r} did not complete")
        verify_run(self.log, source_run_id, strict=True)

        remove_ids = self._id_set(remove, "remove")
        resample_ids = self._id_set(resample, "resample")
        replace_out = dict(replace_outputs or {})
        replace_exec = dict(replace_executors or {})
        groups = {
            "remove": remove_ids,
            "replace_outputs": frozenset(replace_out),
            "replace_executors": frozenset(replace_exec),
            "resample": resample_ids,
        }
        names = list(groups)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                both = groups[a] & groups[b]
                if both:
                    raise ValueError(f"nodes {sorted(both)} appear in both {a} and {b}")
        affected = frozenset().union(*groups.values())
        for nid in affected:
            if nid not in source.nodes:
                raise ValueError(f"intervention target {nid!r} is not a node of {source_run_id!r}")
        for nid, fn in replace_exec.items():
            if not callable(fn):
                raise TypeError(f"replace_executors[{nid!r}] is not callable")
        normalized: dict[str, tuple[dict, tuple[NodeSpec | JoinSpec, ...]]] = {}
        for nid, value in replace_out.items():
            normalized[nid] = self._normalize(source.nodes[nid].kind, value)
        cone = frozenset(source.cone(affected))
        run_info = source.run_info or {}
        source_cf = run_info.get("counterfactual") or {}
        # Interventions of a counterfactual source that fall inside the new cone are
        # inherited (the new intervention applies on top of the source), unless retargeted.
        inherited_remove = frozenset(
            n for n in cone if n not in affected and source.nodes[n].state == NodeState.REMOVED
        )
        inherited_replace = {
            n: (source.nodes[n].output, tuple(spec_from_dict(d) for d in source.nodes[n].added_specs))
            for n in cone
            if n not in affected and _was_replaced(source.nodes[n])
        }
        plan = _CounterfactualPlan(
            source=source,
            source_run_id=source_run_id,
            source_digest=source_digest,
            source_seed=run_info.get("run_seed"),
            remove=remove_ids | inherited_remove,
            replace_outputs={**normalized, **inherited_replace},
            replace_executors=replace_exec,
            resample=resample_ids,
            affected=affected,
            cone=cone,
            pinned_mode=pinned_mode,
            source_replaced_executors=frozenset(source_cf.get("replace_executors", {})),
            reuse_unchanged=reuse_unchanged,
        )
        for nid, rec in source.nodes.items():
            if nid in cone:
                needs_executor = (
                    nid not in plan.remove and nid not in plan.replace_outputs and nid not in replace_exec
                )
            else:
                needs_executor = pinned_mode == "replay" and plan.replayable(nid)
            if needs_executor and rec.kind not in self.registry:
                raise ConfigurationError(
                    f"no executor for kind {rec.kind!r} (node {nid}); register it or use "
                    "pinned_mode='copy' for nodes outside the cone"
                )

        seed_records = run_info.get("seeds", [])
        specs = [spec_from_dict(d) for d in seed_records]
        terminal = run_info.get("terminal")
        seed = plan.source_seed if run_seed is None else as_tree(run_seed)
        order = lambda ids: sorted(ids, key=source.natural_key)  # noqa: E731
        spec = {
            "source_run_id": source_run_id,
            "source_digest": source_digest,
            "remove": order(remove_ids),
            "replace_outputs": {
                nid: {"output": tree, "added": [s.to_dict() for s in added]}
                for nid, (tree, added) in sorted(normalized.items(), key=lambda kv: source.natural_key(kv[0]))
            },
            "replace_executors": {nid: _callable_name(replace_exec[nid]) for nid in order(replace_exec)},
            "resample": order(resample_ids),
            "inherited": {"remove": order(inherited_remove), "replace_outputs": order(inherited_replace)},
            "pinned_mode": pinned_mode,
            "reuse_unchanged": reuse_unchanged,
            "affected": order(affected),
            "cone": order(cone),
        }
        basis = {
            "mode": "counterfactual",
            "seeds": seed_records,
            "run_seed": seed,
            "terminal": terminal,
            "counterfactual": spec,
        }
        rid = self._new_run_id(run_id, basis)
        start = {
            "format": LOG_FORMAT,
            "version": __version__,
            "mode": "counterfactual",
            "run_seed": seed,
            "max_retries": self.max_retries,
            "seeds": seed_records,
            "terminal": terminal,
            "counterfactual": spec,
        }
        session = _Session(self.log, rid, seed, plan)
        return self._execute(session, start, specs, terminal)

    def verify(self, run_id: str, *, strict: bool = False) -> ReplayReport:
        """Shorthand for :func:`verify_run` on this runner's log."""
        return verify_run(self.log, run_id, strict=strict)

    def load(self, run_id: str) -> Graph:
        """Shorthand for :func:`load_run` on this runner's log (chain verified)."""
        return load_run(self.log, run_id)

    # ================================================================== validation
    @staticmethod
    def _check_specs(nodes: Sequence[NodeSpec | JoinSpec]) -> list[NodeSpec | JoinSpec]:
        specs = list(nodes)
        if not specs:
            raise GraphError("a run needs at least one node")
        for spec in specs:
            if not isinstance(spec, (NodeSpec, JoinSpec)):
                raise TypeError("nodes must be NodeSpec or JoinSpec objects")
        return specs

    @staticmethod
    def _check_terminal(terminal: str | None) -> None:
        if terminal is None:
            return
        if not isinstance(terminal, str):
            raise TypeError("terminal must be a node id, a key, or None")
        if not is_node_id(terminal):
            NodeSpec(terminal, "terminal")  # validates the key syntax

    def _check_kinds(self, kinds: Iterable[str]) -> None:
        missing = sorted({k for k in kinds if k not in self.registry})
        if missing:
            raise ConfigurationError(f"no executor registered for kinds {missing}")

    @staticmethod
    def _id_set(values: Iterable[str], what: str) -> frozenset[str]:
        if isinstance(values, str):
            raise TypeError(f"{what} must be a collection of node ids, not a str")
        out = frozenset(values)
        for v in out:
            if not is_node_id(v):
                raise ValueError(f"{what}: {v!r} is not a node id (key.g<gen>)")
        return out

    def _new_run_id(self, run_id: str | None, basis: dict) -> str:
        if run_id is not None:
            if not isinstance(run_id, str) or not run_id:
                raise ValueError("run_id must be a non-empty str")
            if self.log.has_run(run_id):
                raise ValueError(f"run {run_id!r} already exists; runs are immutable")
            return run_id
        base = "run-" + tree_sha256(basis)[:16]
        candidate, i = base, 1
        while self.log.has_run(candidate):
            candidate = f"{base}-{i}"
            i += 1
        return candidate

    def _normalize(self, kind: str, raw: Any) -> tuple[dict, tuple[NodeSpec | JoinSpec, ...]]:
        if isinstance(raw, ExecutionResult):
            output, specs = raw.output, raw.add_nodes
        elif type(raw) is dict:
            output, specs = raw, ()
        else:
            raise OutputContractError(
                f"executor returned {type(raw).__name__}; expected dict or ExecutionResult"
            )
        if type(output) is not dict:
            raise OutputContractError(f"output must be a dict, got {type(output).__name__}")
        if CODEC_KEY in output:
            raise OutputContractError(
                f"output must be a plain object, not a codec envelope ({CODEC_KEY!r} at top level)"
            )
        if FAILED_INPUT_KEY in output:
            raise OutputContractError(f"output may not contain the reserved key {FAILED_INPUT_KEY!r}")
        tree = to_canonical(output)
        validator = self.validators.get(kind)
        if validator is not None and validator(decode(tree)) is False:
            raise OutputContractError(f"validator for kind {kind!r} rejected the output")
        return tree, tuple(specs)

    # ================================================================== execution
    def _execute(
        self,
        s: _Session,
        start: dict,
        specs: Sequence[NodeSpec | JoinSpec],
        terminal: str | None,
    ) -> RunResult:
        s.emit(EventType.RUN_STARTED, None, start)
        try:
            self._create(s, specs, None)
            self._drive(s)
            if s.plan is not None:
                self._final_counterfactual_checks(s)
            terminal_id = _resolve_terminal(s.graph, terminal)
            s.emit(
                EventType.RUN_COMPLETED,
                None,
                {"status": _status(s.graph), "terminal_id": terminal_id, "hashes": s.graph.hashes()},
            )
        except ChainError:
            raise
        except Exception as exc:
            self._abort(s, exc)
            raise
        report, graph = self._verify_session(s)
        if not report.ok and self.strict_replay:
            raise ReplayMismatch(report)
        # Only a verified re-fold is the result; otherwise report what was really produced.
        result_graph = graph if graph is not None and report.ok else s.graph
        plan = s.plan
        reused: frozenset[str] = frozenset()
        if plan is not None:
            reused = frozenset(
                n for n in plan.cone
                if n in result_graph.nodes and result_graph.nodes[n].origin in ("pinned_replay", "pinned_copy")
            )
        return RunResult(
            run_id=s.run_id,
            graph=result_graph,
            outputs=result_graph.outputs(),
            digest=report.digest,
            terminal_id=result_graph.terminal_id,
            calls=CallCounts.from_graph(result_graph),
            status=result_graph.status,
            replay=report,
            source_run_id=None if plan is None else plan.source_run_id,
            cone=frozenset() if plan is None else plan.cone,
            reused=reused,
        )

    def _abort(self, s: _Session, exc: BaseException) -> None:
        try:
            s.emit(EventType.RUN_ABORTED, None, {"error": _error_info(exc)})
        except Exception:  # the original error is the one worth raising
            pass

    def _create(self, s: _Session, specs: Sequence[NodeSpec | JoinSpec], creator: str | None) -> None:
        if not specs:
            return
        created: list[str] = []
        for typ, nid, payload in s.graph.plan_batch(specs, creator):
            s.emit(typ, nid, payload)
            if typ == EventType.NODE_CREATED:
                created.append(nid)
        if s.plan is not None:
            for nid in created:
                self._on_counterfactual_created(s, nid)

    def _drive(self, s: _Session) -> None:
        while True:
            nid = s.graph.next_ready()
            if nid is not None:
                self._dispatch(s, nid)
                continue
            joins = s.graph.materializable_joins()
            if not joins:
                return
            for join in joins:
                self._materialize(s, join)

    def _materialize(self, s: _Session, join: JoinRecord) -> None:
        typ, nid, payload = s.graph.plan_join(join)
        s.emit(typ, nid, payload)
        if s.plan is not None:
            self._on_counterfactual_created(s, nid)
        rec = s.graph.nodes[nid]
        missing = payload["join"]["missing"]
        if missing and not rec.allow_failed_inputs and rec.state == NodeState.CREATED:
            s.emit(
                EventType.NODE_FAILED,
                nid,
                {
                    "attempt": 0,
                    "error": {
                        "type": "JoinError",
                        "message": f"join keys without any node: {missing}",
                        "reason": "missing_inputs",
                    },
                    "terminal": True,
                    "retry": False,
                    "origin": "runner",
                },
            )

    def _dispatch(self, s: _Session, nid: str) -> None:
        rec = s.graph.nodes[nid]
        plan = s.plan
        if plan is not None and nid not in s.fresh:
            self._dispatch_pinned(s, nid)
            return
        if plan is not None and plan.reuse_unchanged and self._unchanged(s, nid):
            self._dispatch_pinned(s, nid)
            return
        if plan is not None and nid in plan.replace_executors:
            executor = plan.replace_executors[nid]
        else:
            executor = self.registry.get(rec.kind)
        if executor is None:
            s.emit(
                EventType.NODE_FAILED,
                nid,
                {
                    "attempt": rec.attempts,
                    "error": {
                        "type": "ConfigurationError",
                        "message": f"no executor registered for kind {rec.kind!r}",
                        "reason": "no_executor",
                    },
                    "terminal": True,
                    "retry": False,
                    "origin": "runner",
                },
            )
            return
        store = ActivityStore(s.graph.activities.get(nid, {}).values())
        self._run_executor(s, nid, executor, origin="executed", store=store, run_seed=s.run_seed)

    def _run_executor(
        self,
        s: _Session,
        nid: str,
        executor: Executor,
        *,
        origin: str,
        store: ActivityStore,
        run_seed: Any,
        attempt: int | None = None,
    ) -> None:
        rec = s.graph.nodes[nid]
        if attempt is None:
            attempt = rec.attempts + 1
        s.emit(EventType.NODE_STARTED, nid, {"attempt": attempt, "origin": origin, "seed": run_seed})
        ctx: Context | None = None
        error: Exception | None = None
        output: dict | None = None
        specs: tuple[NodeSpec | JoinSpec, ...] = ()
        added: list[dict] = []
        try:
            ctx = Context(
                run_id=s.run_id,
                node_id=nid,
                key=rec.key,
                kind=rec.kind,
                generation=rec.generation,
                params=decode(rec.params),
                inputs=s.graph.inputs_of(nid),
                run_seed=run_seed,
                attempt=attempt,
                store=store,
            )
            raw = executor(ctx)
            output, specs = self._normalize(rec.kind, raw)
            s.graph.plan_batch(specs, nid)  # an invalid add_nodes is a failed attempt
            added = [spec.to_dict() for spec in specs]
        except Exception as exc:
            error = exc
            added = []
        for typ, payload in (ctx.events if ctx is not None else ()):
            s.emit(typ, nid, payload)
        if origin == "pinned_replay":
            self._check_pinned_replay(s, nid, error, output, added)
        if error is not None:
            terminal = isinstance(error, TerminalError) or attempt > self.max_retries
            s.emit(
                EventType.NODE_FAILED,
                nid,
                {
                    "attempt": attempt,
                    "error": _error_info(error),
                    "terminal": isinstance(error, TerminalError),
                    "retry": not terminal,
                    "origin": origin,
                },
            )
            return
        s.emit(EventType.NODE_COMPLETED, nid, {"output": output, "added": added, "origin": origin})
        self._create(s, specs, nid)

    # ================================================================== counterfactual
    def _violation(self, s: _Session, nid: str, message: str, cause: BaseException | None = None) -> None:
        rec = s.graph.nodes[nid]
        if rec.state == NodeState.RUNNING:
            s.emit(
                EventType.NODE_FAILED,
                nid,
                {
                    "attempt": rec.attempts,
                    "error": {"type": "CounterfactualViolation", "message": message[:2000],
                              "reason": "counterfactual_violation"},
                    "terminal": True,
                    "retry": False,
                    "origin": "pinned_replay",
                },
            )
        raise CounterfactualViolation(message) from cause

    def _check_pinned_replay(
        self, s: _Session, nid: str, error: Exception | None, output: dict | None, added: list
    ) -> None:
        plan = s.plan
        assert plan is not None
        src = plan.source.nodes[nid]
        what = "reused unchanged descendant" if nid in plan.cone else "non-descendant"
        if isinstance(error, UnpinnedActivityError):
            self._violation(s, nid, f"{what} {nid}: {error}", error)
        if error is not None:
            self._violation(
                s, nid, f"{what} {nid} raised {type(error).__name__} under its pins: {error}", error
            )
        if dumps_tree(output) != dumps_tree(src.output):
            self._violation(
                s, nid, f"{what} {nid} produced an output that is not byte-identical to the "
                "source run (hidden state outside ctx.record / ctx.rng?)"
            )
        if dumps_tree(added) != dumps_tree(src.added_specs):
            self._violation(s, nid, f"{what} {nid} added different nodes than in the source run")

    def _unchanged(self, s: _Session, nid: str) -> bool:
        """True iff cone node ``nid`` may be reproduced from its pins under
        ``reuse_unchanged``: it is not an intervention target, its source settlement came
        from its registered executor, and its creation record and inputs (canonical trees,
        failed-input records included) are byte-identical to the source run's."""
        plan = s.plan
        assert plan is not None
        if nid in plan.affected or nid not in plan.source.nodes or not plan.replayable(nid):
            return False
        src = plan.source.nodes[nid]
        rec = s.graph.nodes[nid]
        if dumps_tree(rec.creation_tree()) != dumps_tree(src.creation_tree()):
            return False
        live = s.graph.inputs_of(nid, decoded=False)
        before = plan.source.inputs_of(nid, decoded=False)
        return dumps_tree(live) == dumps_tree(before)

    def _dispatch_pinned(self, s: _Session, nid: str) -> None:
        plan = s.plan
        assert plan is not None
        src = plan.source.nodes[nid]
        for act in plan.source.activities.get(nid, {}).values():
            s.emit(
                EventType.ACTIVITY_PINNED,
                nid,
                {
                    "key": act.key,
                    "kind": act.kind,
                    "request": act.request,
                    "result": act.result,
                    "fingerprint": act.fingerprint,
                    "source_run_id": plan.source_run_id,
                    "origin_run_id": act.source_run_id or plan.source_run_id,
                    "source_cost": act.cost,
                    "cost": 0.0,
                },
            )
        if src.state == NodeState.COMPLETED:
            if plan.pinned_mode == "replay" and plan.replayable(nid):
                store = ActivityStore(s.graph.activities.get(nid, {}).values(), sealed=True)
                seed = src.seed if src.seed is not None else plan.source_seed
                # Show the executor the attempt the source settled on, so a node that
                # succeeded on a retry (e.g. ctx.attempt in its request) replays that attempt.
                settled = src.last_attempt if src.last_attempt is not None else max(src.attempts, 1)
                self._run_executor(
                    s, nid, self.registry[src.kind], origin="pinned_replay", store=store,
                    run_seed=seed, attempt=settled,
                )
                return
            s.emit(
                EventType.NODE_COMPLETED,
                nid,
                {
                    "output": src.output,
                    "added": src.added_specs,
                    "origin": "pinned_copy",
                    "source_origin": _source_origin(src),
                },
            )
            self._create(s, [spec_from_dict(d) for d in src.added_specs], nid)
            return
        if src.state == NodeState.FAILED:
            s.emit(
                EventType.NODE_FAILED,
                nid,
                {
                    "attempt": 0,
                    "error": src.error,
                    "terminal": True,
                    "retry": False,
                    "origin": "pinned_copy",
                    "source_origin": _source_origin(src),
                },
            )
            return
        self._violation(s, nid, f"non-descendant {nid} became ready but was {src.state} in the source run")

    def _on_counterfactual_created(self, s: _Session, nid: str) -> None:
        plan = s.plan
        assert plan is not None
        rec = s.graph.nodes[nid]
        parents = s.graph.parents(nid)
        in_source = nid in plan.source.nodes
        if nid in plan.cone or not in_source:
            s.fresh.add(nid)
        elif any(p in s.fresh for p in parents):
            self._violation(s, nid, f"non-descendant {nid} now depends on re-executed nodes (wiring changed)")
        else:
            src = plan.source.nodes[nid]
            if dumps_tree(rec.creation_tree()) != dumps_tree(src.creation_tree()):
                self._violation(s, nid, f"non-descendant {nid} was created differently than in the source run")
            if src.state == NodeState.REMOVED:
                s.emit(EventType.NODE_REMOVED, nid, {"origin": "pinned_copy", "reason": "removed in source run"})
            return
        if nid in plan.remove:
            reason = "removed" if nid in plan.affected else "removed (inherited from the source run)"
            s.emit(EventType.NODE_REMOVED, nid, {"origin": "counterfactual", "reason": reason})
        elif nid in plan.replace_outputs:
            tree, specs = plan.replace_outputs[nid]
            s.emit(
                EventType.NODE_COMPLETED,
                nid,
                {"output": tree, "added": [spec.to_dict() for spec in specs], "origin": "replaced"},
            )
            self._create(s, specs, nid)

    def _final_counterfactual_checks(self, s: _Session) -> None:
        plan = s.plan
        assert plan is not None
        for nid, src in plan.source.nodes.items():
            if nid in plan.cone:
                continue
            rec = s.graph.nodes.get(nid)
            if rec is None:
                raise CounterfactualViolation(f"non-descendant {nid} was not reproduced")
            if s.graph.state_of(nid) != plan.source.state_of(nid):
                raise CounterfactualViolation(
                    f"non-descendant {nid} settled as {s.graph.state_of(nid)}, "
                    f"source: {plan.source.state_of(nid)}"
                )
            if rec.state == NodeState.COMPLETED and dumps_tree(rec.output) != dumps_tree(src.output):
                raise CounterfactualViolation(f"non-descendant {nid} output is not byte-identical")

    # ================================================================== verification
    def _verify_session(self, s: _Session) -> tuple[ReplayReport, Graph | None]:
        problems: list[str] = []
        events = self.log.read(s.run_id)
        chain_ok = True
        try:
            digest = verify_events(events, s.run_id)
        except ChainError as exc:
            chain_ok = False
            problems.append(f"chain: {exc}")
            digest = events[-1].hash if events else GENESIS_HASH
        digest_ok = chain_ok and digest == s.last_hash and len(events) == s.seq
        if chain_ok and not digest_ok:
            problems.append("stored digest differs from the runner's chain")
        expected = s.graph.hashes()
        expected["terminal_id"] = s.graph.terminal_id
        expected["status"] = s.graph.status
        observed: dict[str, Any] = {}
        graph: Graph | None = None
        try:
            graph = Graph.replay(events)
        except GraphError as exc:
            problems.append(f"fold: {exc}")
        if graph is not None:
            observed = graph.hashes()
            observed["terminal_id"] = graph.terminal_id
            observed["status"] = graph.status
            declared = dict((graph.completion or {}).get("hashes", {}))
            for name in ("structural", "output", "activity"):
                if declared.get(name) != expected[name]:
                    problems.append(f"declared {name} hash differs from the live graph")
        report = _report(
            chain_ok=chain_ok,
            digest_ok=digest_ok,
            digest=digest,
            expected=expected,
            observed=observed,
            problems=problems,
        )
        return report, graph


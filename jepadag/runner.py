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
  ``replace_params`` (do(params)), ``replace_executors`` or ``resample`` (optionally with
  a per-target seed, ``resample_seeds``) -- let ``affected`` be the intervened nodes and
  ``cone = affected ∪ descendants(affected)`` in the source graph.  The counterfactual run:

  * logs ``ACTIVITY_PINNED`` for every activity of every node outside the cone, so the new
    log is self-contained (replayable and itself a valid counterfactual source); a pin
    declares as ``source_cost`` what the activity cost in the run that executed it (a pin
    of a pin forwards the cost its own pin declared) and forwards the activity's declared
    effect and numerics;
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
  and optional declared descriptors are recorded) and are therefore not inherited.

Intervention targets (:class:`Target`)
  Wherever a node id is accepted, a :class:`Target` may be given instead: ``Target.id``,
  ``Target.address`` (the node's declared logical address), ``Target.key`` (every
  generation of a lineage key) or ``Target.kind`` (every node of an executor kind).  A
  plain id ``str`` is ``Target.id``.  A target is resolved twice: against the source run
  (its matches define ``affected`` and the cone; no match is a ``ValueError``), and against
  every *fresh* node (a cone node, or a node the source did not have) at the moment that
  node is created in the counterfactual.  The match is logged as ``INTERVENTION_BOUND``
  ``{op, target: index}`` (index into the spec's ``targets`` list) and only bound nodes are
  intervened on.  ``RUN_COMPLETED`` carries one application record per target
  (``interventions``: op, target, source_ids, bound_ids, status) which
  :func:`verify_run` recomputes from the folded binding events.  See
  :meth:`Runner.counterfactual` for the statuses and the fail-closed policy.

Effects
  Activities may declare an effect (per call, or through ``Runner(effects=...)``).  Inside
  a counterfactual a fresh call of an activity whose declared effect is in
  :data:`~jepadag.activities.NON_REEXECUTABLE_EFFECTS` is refused before its function
  runs, unless the caller opted in (``allow_effects``) or supplied an ``effect_handlers``
  entry for the activity kind.  This protects only activities that declare an effect; an
  undeclared activity is re-executed as before.

Versioned state
  ``Runner(..., state=<registry>)`` (see :mod:`jepadag.state`; the runner only uses the
  registry's ``heads()``, ``version_of()`` and ``session()``) binds every registered store
  to one version when a run starts and logs the binding in ``RUN_STARTED`` (``"state"``,
  present only when a store is bound).  ``ctx.read_state`` / ``ctx.write_state`` are
  recorded as activities that name the exact version.  A counterfactual inherits the
  source run's binding, never the stores' live heads; ``replace_state`` changes it
  (do(state)) and re-executes the nodes that accessed the store at the binding.

Write-through
  Activity events are appended to the log from inside :meth:`Context.record`, before the
  result is returned to the executor, so an interrupt inside an executor keeps the
  activities it already performed.  ``KeyboardInterrupt``/``SystemExit`` close the run
  with ``RUN_ABORTED`` (error reason ``"interrupted"``) and are re-raised.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence, Union

from ._version import LOG_FORMAT, __version__
from .activities import (
    EFFECTS,
    FAILED_INPUT_KEY,
    NON_REEXECUTABLE_EFFECTS,
    ActivityStore,
    Context,
    EffectRefused,
    UnpinnedActivityError,
)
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
    split_id,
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
    "UnappliedIntervention",
    "InterventionAddressMismatch",
    "ExpansionDropped",
    "Target",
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


class UnappliedIntervention(CounterfactualViolation):
    """An intervention target was not applied as the caller's policy requires.

    Raised at the end of a counterfactual (the run is closed with ``RUN_ABORTED``) when a
    target has status ``"missed"`` under ``on_unapplied="raise"``, or, with
    ``strict_targets=True``, when an explicit target is ``"missed"``/``"not_created"`` or
    lists ``unbound_ids``.  ``records`` holds every application record of the run.
    """

    def __init__(self, message: str, records: Sequence[Mapping[str, Any]] = ()) -> None:
        super().__init__(message)
        self.records = tuple(dict(r) for r in records)


class InterventionAddressMismatch(CounterfactualViolation):
    """An id target matched a node whose declared address differs from the address the
    source node with that id declared: the id now denotes a different logical node."""


class ExpansionDropped(ValueError):
    """``replace_outputs`` was given a plain dict for a source node whose settlement added
    nodes.  Pass ``ExecutionResult(output, add_nodes=...)`` to state the expansion, or
    ``ExecutionResult(output, ())`` to drop it deliberately."""


_TARGET_RANK = {"id": 0, "address": 1, "key": 2, "kind": 3}


@dataclass(frozen=True)
class Target:
    """What an intervention applies to.  Build with :meth:`id`, :meth:`address`,
    :meth:`key` or :meth:`kind`; instances are hashable and compare by value.

    ``by`` is one of ``"id"``, ``"address"``, ``"key"``, ``"kind"``; ``value`` is the node
    id, key or kind, or (for an address) the canonical JSON text of the address.
    """

    by: str
    value: str

    def __post_init__(self) -> None:
        if self.by not in _TARGET_RANK:
            raise ValueError(f"Target.by must be one of {sorted(_TARGET_RANK)}, got {self.by!r}")
        if not isinstance(self.value, str) or not self.value:
            raise ValueError("Target.value must be a non-empty str")
        if self.by == "id" and not is_node_id(self.value):
            raise ValueError(f"{self.value!r} is not a node id (key.g<gen>)")
        if self.by == "address":
            canonical_loads(self.value)

    @classmethod
    def id(cls, node_id: str) -> "Target":
        """The node with exactly this SSA id."""
        if not isinstance(node_id, str):
            raise TypeError("node id must be a str")
        return cls("id", node_id)

    @classmethod
    def address(cls, address: Any) -> "Target":
        """The node that declares this logical address (any canonical value but None)."""
        if address is None:
            raise ValueError("an address target needs an address other than None")
        return cls("address", dumps_tree(to_canonical(address)))

    @classmethod
    def key(cls, key: str) -> "Target":
        """Every generation of the lineage ``key``."""
        NodeSpec(key, "target")  # validates the key syntax
        return cls("key", key)

    @classmethod
    def kind(cls, kind: str) -> "Target":
        """Every node of executor kind ``kind``."""
        NodeSpec("target", kind)  # validates the kind
        return cls("kind", kind)

    def to_dict(self) -> dict:
        """Return the canonical record ``{"by": ..., "value": ...}`` (an address is given
        as its tree)."""
        value: Any = canonical_loads(self.value) if self.by == "address" else self.value
        return {"by": self.by, "value": value}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Target":
        """Inverse of :meth:`to_dict`."""
        by = data.get("by")
        if by == "address":
            return cls.address(data.get("value"))
        return cls(by, data.get("value"))  # type: ignore[arg-type]

    def matches(self, node_id: str, key: str, kind: str, address: Any = None) -> bool:
        """True iff a node with this id, key, kind and declared address (tree or ``None``)
        is matched by the target."""
        if self.by == "id":
            return node_id == self.value
        if self.by == "key":
            return key == self.value
        if self.by == "kind":
            return kind == self.value
        return address is not None and dumps_tree(address) == self.value

    def __str__(self) -> str:
        return f"{self.by}:{self.value}"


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
    :class:`CallCounts` of ``graph``; ``status`` is ``"completed"`` (every node completed),
    ``"no_terminal"`` (every node completed but the terminal named by ``terminal=`` was
    never created) or ``"partial"``; ``replay`` is the verification report.
    Counterfactual results also carry ``source_run_id``, the source-graph ``cone``,
    ``reused`` (the cone nodes reproduced from their pins under ``reuse_unchanged``) and
    ``interventions`` (the application records written to ``RUN_COMPLETED``).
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
    interventions: tuple[dict, ...] = ()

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


_LEGACY_STATUS_FORMATS = (None, "jepadag.log/1")


def _status(graph: Graph, terminal: str | None = None, terminal_id: str | None = None) -> str:
    """``"partial"`` unless every node completed; then ``"no_terminal"`` when a terminal
    was named but resolves to no node (logs of format 2 and later only), else
    ``"completed"``."""
    done = all(r.state == NodeState.COMPLETED for r in graph.nodes.values())
    if not done:
        return "partial"
    if terminal is not None and terminal_id is None and graph.log_format not in _LEGACY_STATUS_FORMATS:
        return "no_terminal"
    return "completed"


def _descriptor(fn: Any, what: str) -> Any:
    """Return the canonical tree of ``fn.describe()`` or ``None`` when ``fn`` declares no
    descriptor (no callable ``describe`` attribute, or it returns ``None``)."""
    describe = getattr(fn, "describe", None)
    if describe is None or not callable(describe) or isinstance(fn, type):
        return None
    try:
        out = describe()
        if out is None:
            return None
        if not isinstance(out, Mapping):
            raise TypeError(f"describe() returned {type(out).__name__}, expected a dict")
        return to_canonical(dict(out))
    except Exception as exc:
        raise ConfigurationError(f"{what}: describe() must return a canonical dict: {exc}") from exc


def _same_tree(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return dumps_tree(a) == dumps_tree(b)


_INTERVENTION_STATUSES = ("applied", "missed", "not_created", "overridden", "pinned", "not_inheritable")


def _intervention_problems(graph: Graph) -> list[str]:
    """Check the application records declared in ``RUN_COMPLETED`` of a counterfactual
    against its spec and against the ``INTERVENTION_BOUND`` events folded into ``graph``."""
    info = graph.run_info if isinstance(graph.run_info, dict) else {}
    spec = info.get("counterfactual")
    bound: dict[int, list[str]] = {}
    ops: dict[int, set[str]] = {}
    for nid, records in graph.interventions().items():
        for record in records:
            bound.setdefault(record["target"], []).append(nid)
            ops.setdefault(record["target"], set()).add(record["op"])
    if not isinstance(spec, dict) or "targets" not in spec:
        return ["INTERVENTION_BOUND events in a run without logged targets"] if bound else []
    targets = spec["targets"]
    problems: list[str] = []
    if not isinstance(targets, list):
        return ["intervention records mismatch: spec targets is not a list"]
    for index in sorted(bound):
        if index >= len(targets):
            problems.append(f"intervention records mismatch: binding to unknown target #{index}")
        elif ops[index] != {targets[index].get("op")}:
            problems.append(f"intervention records mismatch: binding op differs for target #{index}")
        else:
            problems.extend(_content_problems(graph, index, targets[index], bound[index]))
    problems.extend(_seed_problems(graph, spec, targets, bound))
    if graph.completion is None:
        return problems
    declared = graph.completion.get("interventions")
    if not isinstance(declared, list) or len(declared) != len(targets):
        problems.append("intervention records mismatch: RUN_COMPLETED does not declare one record per target")
        return problems
    for index, (entry, record) in enumerate(zip(targets, declared)):
        if not isinstance(record, dict):
            problems.append(f"intervention records mismatch: record #{index} is not an object")
            continue
        ids = sorted(bound.get(index, []), key=graph.natural_key)
        same = (
            record.get("op") == entry.get("op")
            and _same_tree(record.get("target"), entry.get("target"))
            and _same_tree(record.get("source_ids"), entry.get("source_ids"))
            and record.get("bound_ids") == ids
            and record.get("status") in _INTERVENTION_STATUSES
            and (record.get("status") == "applied") == bool(ids)
        )
        if not same:
            problems.append(
                f"intervention records mismatch: record #{index} ({entry.get('op')}) differs from "
                "its target or from the folded INTERVENTION_BOUND events"
            )
    return problems


def _content_problems(graph: Graph, index: int, entry: Mapping[str, Any], ids: Sequence[str]) -> list[str]:
    """Compare what target ``#index`` declares with what the nodes bound to it received."""
    problems: list[str] = []
    op = entry.get("op")
    for nid in ids:
        rec = graph.nodes[nid]
        if op == "replace_outputs":
            # A bound node that is not settled yet (aborted run) has nothing to compare.
            if rec.state == NodeState.COMPLETED and not (
                rec.origin == "replaced"
                and _same_tree([rec.output], [entry.get("output")])
                and _same_tree(rec.added_specs, entry.get("added", []))
            ):
                problems.append(
                    f"intervention content mismatch: {nid} did not complete with the output and "
                    f"added nodes target #{index} (replace_outputs) declares"
                )
        elif op == "replace_params":
            if not _same_tree([rec.params], [entry.get("params")]):
                problems.append(
                    f"intervention content mismatch: {nid} was not created with the params "
                    f"target #{index} (replace_params) declares"
                )
        elif op == "remove":
            if rec.state != NodeState.REMOVED:
                problems.append(f"intervention content mismatch: {nid} is bound to remove target #{index} but is {rec.state}")
        elif op == "resample" and "seed" in entry:
            if rec.has_seed and rec.origin != "pinned_replay" and not _same_tree([rec.seed], [entry.get("seed")]):
                problems.append(
                    f"intervention content mismatch: {nid} ran under a seed other than the one "
                    f"target #{index} (resample) declares"
                )
    return problems


def _seed_problems(
    graph: Graph, spec: Mapping[str, Any], targets: Sequence[Any], bound: Mapping[int, Sequence[str]]
) -> list[str]:
    """Check the declared ``run_seed`` and ``pinned_mode`` of a counterfactual against the
    node records: a node executed fresh (not replayed from pins) and not bound to a seeded
    resample ran under the declared run seed; ``pinned_mode="copy"`` replays nothing."""
    info = graph.run_info if isinstance(graph.run_info, dict) else {}
    seeded = {
        nid
        for index, ids in bound.items()
        if index < len(targets) and isinstance(targets[index], dict)
        and targets[index].get("op") == "resample" and "seed" in targets[index]
        for nid in ids
    }
    problems: list[str] = []
    for nid, rec in graph.nodes.items():
        replayed = rec.pinned_executions > 0
        if spec.get("pinned_mode") == "copy" and replayed:
            problems.append(f"declared pinned_mode 'copy', but {nid} was replayed from pins")
        if rec.has_seed and not replayed and nid not in seeded and not _same_tree([rec.seed], [info.get("run_seed")]):
            problems.append(f"{nid} ran under a seed other than the declared run_seed")
    return problems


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


def verify_run(
    log: EventLog,
    run_id: str,
    *,
    strict: bool = False,
    sources: bool = False,
    _seen: frozenset[str] = frozenset(),
) -> ReplayReport:
    """Verify a stored run offline, from the log alone (no executor is ever called).

    Checks the hash chain, re-folds the events, recomputes the structural/output/activity
    hashes, terminal node and status, and compares them with the values declared in the
    run's ``RUN_COMPLETED`` event.  For a counterfactual that logged ``targets`` it also
    recomputes each application record's ``bound_ids`` from the folded
    ``INTERVENTION_BOUND`` events and compares the declared records with them and with the
    spec, and compares the content each target declares with what its bound nodes show: a
    replaced output and its added nodes, replaced params, a removal, a resample seed;
    the declared ``run_seed`` with the seed logged by each freshly executed node (other
    than seeded resamples), and ``pinned_mode="copy"`` with the absence of pinned replays.
    The ``run_seed`` of a run that is not a counterfactual (or logged no targets) is not
    compared with its nodes' seeds.  Not verified from the log
    alone: that a replacement executor or effect handler is the callable its logged name
    says, that ``pinned_mode="replay"`` replayed every node it could have, and (without
    ``sources``) anything about the source run.  With ``sources=True`` the source run of a counterfactual must exist in ``log``,
    verify (recursively, with ``sources=True``) and have a chain digest equal to the
    ``source_digest`` the counterfactual logged; otherwise the report lists a
    ``source digest mismatch`` (or the source's own problem).  Without ``sources`` the link
    to the source is not checked.  Returns a :class:`ReplayReport`; with ``strict=True`` a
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
        observed["status"] = _status(graph, terminal_request, observed["terminal_id"])
        problems.extend(_intervention_problems(graph))
        if sources:
            problems.extend(_source_problems(log, graph, _seen | {run_id}))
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


def _source_problems(log: EventLog, graph: Graph, seen: frozenset[str]) -> list[str]:
    spec = (graph.run_info or {}).get("counterfactual")
    if not isinstance(spec, dict):
        return []
    source_id = spec.get("source_run_id")
    if not isinstance(source_id, str) or not log.has_run(source_id):
        return [f"source run {source_id!r} is not in the log"]
    if source_id in seen:
        return [f"source chain of {source_id!r} is cyclic"]
    report = verify_run(log, source_id, sources=True, _seen=seen)
    problems = [f"source {source_id!r}: {p}" for p in report.problems]
    if not report.ok and not problems:
        problems.append(f"source {source_id!r} does not verify")
    if report.digest != spec.get("source_digest"):
        problems.append(
            f"source digest mismatch: run {source_id!r} now has digest {report.digest[:16]}..., "
            f"the counterfactual logged {str(spec.get('source_digest'))[:16]}..."
        )
    return problems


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
    ``RUN_ABORTED``), so a run whose tail was deleted is refused (a ``jepadag.log/1`` run
    may carry ``ext:`` events after its closing event: it counts as closed, and deleting
    such trailing annotations is not detected without ``expected_digest``); ``expected_digest``
    (checked whenever given) pins the exact final hash.  Failures raise
    :class:`~jepadag.log.ChainError`.  Raises ``KeyError`` for an unknown run.
    """
    events = log.read(run_id)
    if not events:
        raise KeyError(f"unknown run {run_id!r}")
    if verify or expected_digest is not None:
        verify_events(events, run_id, expected_digest=expected_digest)
    graph: Graph | None = None
    if verify and require_closed and events[-1].type not in (EventType.RUN_COMPLETED, EventType.RUN_ABORTED):
        # Only a ``jepadag.log/1`` run can fold as closed with trailing (ext:) events.
        if events[-1].type.startswith(EventType.EXT_PREFIX):
            graph = Graph.replay(events)
        if graph is None or (graph.completion is None and graph.aborted is None):
            raise ChainError(
                f"run {run_id!r} has no closing RUN_COMPLETED/RUN_ABORTED event (truncated tail, "
                "or still running); pass require_closed=False to fold an open run"
            )
    return graph if graph is not None else Graph.replay(events)


_OPS = ("remove", "replace_outputs", "replace_params", "replace_executors", "resample")
_OP_RANK = {op: i for i, op in enumerate(_OPS)}
_INHERITABLE = ("remove", "replace_outputs", "replace_params")
#: Ops that say how a node is executed; an inherited do(params) composes with them.
_EXECUTION_OPS = ("replace_executors", "resample")
#: Explicit ops that supersede an executor / a per-node seed carried by the source world.
_SUPERSEDES = {
    "replace_executors": ("remove", "replace_outputs", "replace_executors", "resample"),
    "resample": ("remove", "replace_outputs", "resample"),
}


#: Activity kinds of versioned-state accesses (written by :mod:`jepadag.state`).
_STATE_KINDS = ("state.read", "state.write")


@dataclass
class _Intervention:
    """One intervention of a counterfactual plan (``index`` is its position in the spec's
    ``targets`` list and the ``target`` of its ``INTERVENTION_BOUND`` events)."""

    op: str
    target: Target
    source_ids: list[str]
    inherited: bool = False
    output: Any = None
    added: tuple[NodeSpec | JoinSpec, ...] = ()
    params: Any = None
    executor: Any = None
    executor_name: str | None = None
    identity: Any = None
    has_seed: bool = False
    seed: Any = None
    index: int = -1
    bound: list[str] = field(default_factory=list)
    #: An inherited replacement executor / seed: recorded, never bound (see ``choose``).
    world_only: bool = False

    def entry(self) -> dict:
        """The record logged in the spec's ``targets`` list."""
        out: dict[str, Any] = {
            "op": self.op,
            "target": self.target.to_dict(),
            "source_ids": list(self.source_ids),
        }
        if self.op == "replace_outputs":
            out["output"] = self.output
            out["added"] = [spec.to_dict() for spec in self.added]
        elif self.op == "replace_params":
            out["params"] = self.params
        elif self.op == "replace_executors":
            out["executor"] = self.executor_name
            if self.identity is not None:
                out["identity"] = self.identity
        elif self.op == "resample" and self.has_seed:
            out["seed"] = self.seed
        if self.inherited:
            out["inherited"] = True
        return out

    def eligible(self, source: Graph, node_id: str) -> bool:
        """An inherited intervention re-applies to a node the source did not have, or to a
        node on which the source run shows it (removed / replaced output / those params);
        an explicit one applies to every node it matches."""
        if not self.inherited or node_id not in source.nodes:
            return True
        rec = source.nodes[node_id]
        if self.op == "remove":
            return rec.state == NodeState.REMOVED
        if self.op == "replace_outputs":
            return _was_replaced(rec)
        return _same_tree(rec.params, self.params)


class _OpConflict(Exception):
    def __init__(self, node_id: str, ops: Sequence[str]) -> None:
        super().__init__(f"node {node_id} is matched by interventions of different kinds: {list(ops)}")
        self.node_id = node_id
        self.ops = list(ops)


@dataclass
class _CounterfactualPlan:
    source: Graph
    source_run_id: str
    source_digest: str
    source_seed: Any
    interventions: list[_Intervention]
    affected: frozenset[str]
    cone: frozenset[str]
    pinned_mode: str
    source_replaced_executors: frozenset[str]
    reuse_unchanged: bool = False
    on_unapplied: str = "raise"
    strict_targets: bool = False
    allow_effects: frozenset[str] = frozenset()
    effect_handlers: Mapping[str, Callable[[Any], Any]] = field(default_factory=dict)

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

    def choose(self, node_id: str, key: str, kind: str, address: Any) -> _Intervention | None:
        """Return the intervention that binds a fresh node, or ``None``.

        Explicit interventions win over inherited ones.  Among explicit matches of one op
        the most specific target wins (id, address, key, kind; then the lower index);
        explicit matches of different ops raise :class:`_OpConflict`.  Among inherited
        matches the op precedence is remove, replace_outputs, replace_params.
        """
        explicit = [
            iv for iv in self.interventions
            if not iv.inherited and iv.target.matches(node_id, key, kind, address)
        ]
        if explicit:
            ops = sorted({iv.op for iv in explicit}, key=_OP_RANK.__getitem__)
            if len(ops) > 1:
                raise _OpConflict(node_id, ops)
            return min(explicit, key=lambda iv: (_TARGET_RANK[iv.target.by], iv.index))
        inherited = [
            iv for iv in self.interventions
            if iv.inherited
            and not iv.world_only
            and iv.target.matches(node_id, key, kind, address)
            and iv.eligible(self.source, node_id)
        ]
        if not inherited:
            return None
        return min(inherited, key=lambda iv: (_OP_RANK[iv.op], _TARGET_RANK[iv.target.by], iv.index))

    def choose_source(self, node_id: str) -> _Intervention | None:
        """:meth:`choose` for the source node ``node_id`` (what would bind it if it is
        re-created unchanged)."""
        rec = self.source.nodes[node_id]
        return self.choose(node_id, rec.key, rec.kind, rec.address)


class _HandlerContext(Context):
    """A context whose activities of the kinds in ``handlers`` are answered, on a miss, by
    ``handlers[kind](request)`` instead of the executor's own activity function."""

    handlers: Mapping[str, Callable[[Any], Any]] = {}

    def record(self, kind: str, request: Any, fn: Callable[[], Any], **kwargs: Any) -> Any:
        handler = self.handlers.get(kind) if isinstance(kind, str) else None
        if handler is not None and callable(fn):
            tree = to_canonical(request)
            fn = lambda: handler(decode(tree))  # noqa: E731
        return super().record(kind, request, fn, **kwargs)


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
        self.bindings: dict[str, _Intervention] = {}
        # Inherited do(params) composed with an explicit execution-level binding.
        self.param_bindings: dict[str, _Intervention] = {}
        # Per node completed by a replaced output: the replace_outputs interventions on its
        # chain of creators that were all completed the same way (expansion-loop guard).
        self.replace_chain: dict[str, frozenset[int]] = {}
        self._lock = threading.RLock()

    @classmethod
    def attach(
        cls, log: EventLog, run_id: str, run_seed: Any, graph: Graph, seq: int, last_hash: str
    ) -> "_Session":
        """Build a session over an existing run: ``graph`` is the fold of its first ``seq``
        events and ``last_hash`` the hash of the last of them.  The session has no
        counterfactual plan; nothing is read from or written to the log here."""
        session = cls(log, run_id, run_seed, None)
        session.graph = graph
        session.seq = seq
        session.last_hash = last_hash
        return session

    def emit(self, type: str, node_id: str | None, payload: dict) -> Event:
        """Log one event, check the log's answer against an independent hash computation,
        and fold the runner-side copy into the live graph.  Serialized by a per-session
        lock (append, check and fold are one step), so activity events written through
        from several threads of an executor cannot interleave."""
        with self._lock:
            return self._emit(type, node_id, payload)

    def _emit(self, type: str, node_id: str | None, payload: dict) -> Event:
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

    ``effects`` maps activity kind -> declared effect (one of
    :data:`~jepadag.activities.EFFECTS`); it is the default effect of every
    ``ctx.record(kind, ...)`` call that declares none, and is logged in ``RUN_STARTED``
    (``"effects"``) when non-empty.  The table is a declaration; nothing checks it is true.

    Executor identity is opt-in: an executor with a ``describe()`` method returning a
    canonical dict has that descriptor logged in ``RUN_STARTED`` (``"executors"``:
    ``{kind: descriptor}``, omitted when no executor declares one) and folded into the
    default run id.  The identity of an executor without ``describe()`` is not recorded.

    ``state`` is a registry of versioned stores (:class:`jepadag.state.StateRegistry`, or
    any object with ``heads() -> {store_id: version}``, ``version_of(store_id, value) ->
    version`` and ``session(advance=bool)``).  When given and non-empty, each run
    logs ``"state": {store_id: version}`` in ``RUN_STARTED`` (and folds it into the default
    run id) and executors may call ``ctx.read_state`` / ``ctx.write_state``.  Without it
    nothing about a run or its log changes.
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
        effects: Mapping[str, str] | None = None,
        state: Any = None,
    ) -> None:
        if not isinstance(log, EventLog):
            raise TypeError("log must be an EventLog")
        if state is not None and not all(
            callable(getattr(state, name, None)) for name in ("heads", "version_of", "session")
        ):
            raise TypeError("state must provide heads(), version_of() and session() (a StateRegistry)")
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be an int >= 0")
        for kind, fn in registry.items():
            if not isinstance(kind, str) or not callable(fn):
                raise TypeError("registry must map str kinds to callables")
        table: dict[str, str] = {}
        for act_kind, effect in dict(effects or {}).items():
            if not isinstance(act_kind, str) or not act_kind:
                raise ValueError("effects keys must be non-empty activity kinds")
            if not isinstance(effect, str) or effect not in EFFECTS:
                raise ValueError(f"effects[{act_kind!r}] must be one of {EFFECTS}, got {effect!r}")
            table[act_kind] = effect
        self.log = log
        self.registry: dict[str, Executor] = dict(registry)
        self.max_retries = max_retries
        self.strict_replay = bool(strict_replay)
        self.run_seed = as_tree(run_seed)
        self.validators: dict[str, Callable[[dict], Any]] = dict(validators or {})
        self.effects: dict[str, str] = {k: table[k] for k in sorted(table)}
        self.state = state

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
        (and from the effect table and the declared executor descriptors, when there are
        any; suffixed if taken); an existing run id raises ``ValueError``.  ``terminal``
        names the terminal node by id or key (latest generation); by default it is the
        deepest sink.  A named terminal that is never created gives status
        ``"no_terminal"``.  Seeds are validated before anything is logged (``GraphError``/
        ``CycleError``/``ConfigurationError``/``SerializationError``).  Node failures do not
        raise: they are recorded and reflected in ``status``.  Raises
        :class:`ReplayMismatch` on a failed strict verification.  ``KeyboardInterrupt`` and
        ``SystemExit`` close the run with ``RUN_ABORTED`` (reason ``"interrupted"``) and
        propagate.
        """
        specs = self._check_specs(nodes)
        self._check_terminal(terminal)
        Graph().plan_batch(specs)
        self._check_kinds(spec.kind for spec in specs)
        seeds = [spec.to_dict() for spec in specs]
        basis = {"mode": "run", "seeds": seeds, "run_seed": self.run_seed, "terminal": terminal}
        start = {
            "format": LOG_FORMAT,
            "version": __version__,
            "mode": "run",
            "run_seed": self.run_seed,
            "max_retries": self.max_retries,
            "seeds": seeds,
            "terminal": terminal,
        }
        self._declare(basis, start)
        if self.state is not None:
            self._declare_state(basis, start, self.state.heads())
        rid = self._new_run_id(run_id, basis)
        session = _Session(self.log, rid, self.run_seed, None)
        return self._execute(session, start, specs, terminal)

    def counterfactual(
        self,
        source_run_id: str,
        *,
        remove: Iterable[str | Target] = (),
        replace_outputs: Mapping[str | Target, dict | ExecutionResult] | None = None,
        replace_executors: Mapping[str | Target, Executor] | None = None,
        resample: Iterable[str | Target] = (),
        run_id: str | None = None,
        run_seed: Any = None,
        pinned_mode: str = "replay",
        reuse_unchanged: bool = False,
        replace_params: Mapping[str | Target, Mapping[str, Any]] | None = None,
        resample_seeds: Mapping[str | Target, Any] | None = None,
        on_unapplied: str = "raise",
        strict_targets: bool = False,
        allow_effects: Iterable[str] = (),
        effect_handlers: Mapping[str, Callable[[Any], Any]] | None = None,
        replace_state: Mapping[str, Any] | None = None,
    ) -> RunResult:
        """Re-run ``source_run_id`` under an intervention, re-executing only the cone.

        Targets are node ids of the source run (``str``) or :class:`Target` objects.  Each
        target must match at least one source node (``ValueError`` otherwise); a source
        node may not be matched by targets of two different groups (``ValueError``).
        Within one group the most specific matching target applies to a node (id, then
        address, key, kind).

        ``remove`` -- the node never settles normally: it is marked removed and its
        ``allow_failed_inputs`` consumers receive a failed-input record with reason
        ``"removed"``; ``replace_outputs`` -- do(X = x): the node completes with the given
        output (dict or :class:`ExecutionResult`) as soon as it is created.  A plain dict
        for a source node whose settlement added nodes raises :class:`ExpansionDropped`;
        ``replace_params`` -- do(params): the node is created with the given params
        (they replace the params in its ``NODE_CREATED`` record) and is executed by its
        registered executor; ``replace_executors`` -- the node is re-executed by the given
        executor (its name, and its ``describe()`` descriptor if it has one, are logged);
        ``resample`` -- the node is re-executed by its registered executor with fresh
        activities; ``resample_seeds`` -- like ``resample``, but the bound node runs under
        the given seed (logged in its ``NODE_STARTED``) while every other fresh node uses
        ``run_seed`` (a seed of ``None`` is a seed like any other and is logged).  A
        ``replace_outputs`` target by address, key or kind whose replacement adds a node
        that the same target matches is refused (``ValueError``): it would expand without
        end.  The same loop through several targets is stopped at run time with
        :class:`CounterfactualViolation`.

        ``run_seed`` defaults to the source seed (cone nodes use it; pinned nodes always
        replay under the source seed).  ``pinned_mode`` is ``"replay"`` (re-run
        non-descendants against sealed pins and assert byte-identical outputs) or
        ``"copy"`` (copy their settlement; their executors are never called).
        ``reuse_unchanged`` additionally reproduces, in the same ``pinned_mode``, every cone
        node that no intervention bound, was settled by its registered executor in
        the source, and is created with byte-identical creation record and inputs; such a
        node keeps its source seed and pins (logged as ``ACTIVITY_PINNED``) and is listed in
        :attr:`RunResult.reused`.

        Binding.  Each *fresh* node (a cone node or a node the source did not have) is
        matched against the targets when it is created; a match is logged as
        ``INTERVENTION_BOUND`` and only bound nodes are intervened on.  Nodes outside the
        cone are never matched.  A fresh node matched by explicit targets of two different
        groups raises :class:`CounterfactualViolation`.  An id target that binds a node
        whose declared address differs from the source node's raises
        :class:`InterventionAddressMismatch`.

        Application records.  ``RUN_COMPLETED`` lists, per target, ``op``, ``target``,
        ``source_ids``, ``bound_ids`` and ``status``: ``"applied"`` (at least one node
        bound); ``"missed"`` (an id target that bound nothing while a fresh node of the
        same lineage key, absent from the source, was created and bound by no
        intervention: the node was probably re-created under another id); ``"not_created"``
        (nothing bound and no such node); for an inherited target also ``"overridden"``
        (an explicit target bound the node instead) and ``"pinned"`` (nothing bound in this
        run; the nodes carrying it lie outside the cone and are reproduced from the source).  An id target additionally lists such
        same-lineage unbound new nodes as ``unbound_ids``.  ``on_unapplied="raise"`` (the
        default) raises :class:`UnappliedIntervention` for a ``"missed"`` target (the run is
        closed with ``RUN_ABORTED``); ``"record"`` only logs it.  ``strict_targets=True``
        also raises for an explicit target that is ``"missed"``, ``"not_created"`` or has
        ``unbound_ids``.  The ``"missed"`` rule is a heuristic on lineage keys: a target
        whose node legitimately does not exist while an unrelated new node shares its key
        is reported as missed; address, key and kind targets are never ``"missed"``.

        Effects.  Unless ``reuse_unchanged`` is set, the call raises
        :class:`CounterfactualViolation` before anything is logged when a cone node that
        would be re-executed by its registered executor recorded, in the source, an
        activity whose declared effect is in
        :data:`~jepadag.activities.NON_REEXECUTABLE_EFFECTS` (cone nodes that are removed,
        given a replaced output or a replacement executor, blocked behind a removed input,
        or not re-created because their creator is removed are not counted).  During the run, a fresh
        call of such an activity by any fresh node is refused before its function runs:
        the node fails terminally and :class:`CounterfactualViolation` is raised, also when
        the executor caught the refusal.  ``allow_effects`` (a subset of those effects)
        lifts the refusal for the named effects: the caller asserts that re-executing them
        is acceptable (e.g. a ``"stateful"`` activity that is in fact a pure function of
        its request).  ``effect_handlers`` maps an activity kind to
        ``handler(request) -> result``, called instead of the executor's activity function
        for every fresh call of that kind by a fresh node (e.g. a simulator fork or a
        snapshot resolver); the recorded activity keeps its declared effect.  Both opt-ins
        are logged in the spec (handlers by name and optional ``describe()`` descriptor).
        Only activities that declare an effect (per call or through the runner's
        ``effects`` table) are protected.

        Versioned state.  The counterfactual runs under the state binding the source
        logged (``RUN_STARTED["state"]``), not under the stores' live heads, and logs its
        own binding the same way.  ``replace_state`` maps a store id to a version (a
        digest or a ``{"store", "version"}`` reference) that the runner's state registry
        holds: do(state).  Every source node that recorded a ``state.read`` /
        ``state.write`` activity on that store *at the run binding* is re-executed (it is
        logged as a ``resample`` target by id, unless another intervention already targets
        it) and reads the new version; reads at an explicit reference are untouched unless
        the reference itself changes upstream.  A version equal to the source binding is
        a no-op.  The spec records ``replace_state`` and ``state_affected``.  Writes of a
        counterfactual are stored as versions but never move a store's head.  The call
        raises :class:`ConfigurationError` when ``replace_state`` is given without a state
        registry, or when (without ``reuse_unchanged``) a node that will be re-executed
        accessed a store the registry does not hold or a bound version it has lost; under
        ``reuse_unchanged`` such a node fails at run time instead.

        Chained counterfactuals.  The ``remove``/``replace_outputs``/``replace_params``
        targets a counterfactual source logged are inherited as targets: they bind a fresh
        node the source did not have, or one on which the source shows the intervention.
        Removals and replaced outputs visible only in the source's node states are
        inherited by id, as before.  An explicit target that binds a node overrides the
        inherited ones on it, with one exception: an inherited do(params) composes with an
        explicit ``resample``/``resample_seeds``/``replace_executors`` on the same node
        (the node is created with the inherited params and both targets are recorded as
        applied); only an explicit ``replace_params``, ``remove`` or ``replace_outputs``
        overrides it.  Replacement executors and per-node seeds are not inherited (the
        callable is not in the log).  They are carried as records only: when a node the
        source ran with a replacement executor (or under a ``resample_seeds`` seed) is
        re-executed here without it, the record's status is ``"not_inheritable"`` and,
        under ``on_unapplied="raise"``, :class:`UnappliedIntervention` is raised when the
        run closes (``RUN_ABORTED``; the nodes have run by then).  Supply the executor or
        seed again, or pass ``on_unapplied="record"`` to accept the registered executor
        and the run seed.  The record is ``"overridden"`` when an explicit target
        supersedes it (``remove``, ``replace_outputs``, ``resample``, and for an executor
        also ``replace_executors``), ``"pinned"`` when its nodes lie outside the cone (or
        a seeded node was reused unchanged under that seed).

        Raises ``ValueError`` (unknown/overlapping targets, unknown or unfinished source),
        :class:`~jepadag.log.ChainError` (tampered source), :class:`ReplayMismatch`
        (source does not verify), :class:`ConfigurationError` (missing executors, or
        ``pinned_mode="replay"`` with a registered executor whose declared descriptor
        differs from the one the source logged for that kind) and
        :class:`CounterfactualViolation` (a non-descendant did not reproduce, a refused
        effect, an unapplied target).
        """
        if pinned_mode not in ("replay", "copy"):
            raise ValueError("pinned_mode must be 'replay' or 'copy'")
        if type(reuse_unchanged) is not bool:
            raise TypeError("reuse_unchanged must be a bool")
        if on_unapplied not in ("raise", "record"):
            raise ValueError("on_unapplied must be 'raise' or 'record'")
        if type(strict_targets) is not bool:
            raise TypeError("strict_targets must be a bool")
        if isinstance(allow_effects, str):
            raise TypeError("allow_effects must be a collection of effect names, not a str")
        allowed = frozenset(allow_effects)
        for effect in allowed:
            if effect not in NON_REEXECUTABLE_EFFECTS:
                raise ValueError(
                    f"allow_effects: {effect!r} is not one of {sorted(NON_REEXECUTABLE_EFFECTS)}"
                )
        handlers = dict(effect_handlers or {})
        for act_kind, handler in handlers.items():
            if not isinstance(act_kind, str) or not act_kind or not callable(handler):
                raise TypeError("effect_handlers must map activity kinds to callables")
        events = self.log.read(source_run_id)
        if not events:
            raise ValueError(f"unknown source run {source_run_id!r}")
        source_digest = verify_events(events, source_run_id)
        source = Graph.replay(events)
        if source.completion is None:
            raise ValueError(f"source run {source_run_id!r} did not complete")
        verify_run(self.log, source_run_id, strict=True)
        order = lambda ids: sorted(ids, key=source.natural_key)  # noqa: E731

        # ---- do(state) ------------------------------------------------------------------
        source_info = source.run_info if isinstance(source.run_info, dict) else {}
        source_binding = dict(source_info.get("state") or {})
        state_map: dict[str, str] = {}
        if replace_state is not None and not isinstance(replace_state, Mapping):
            raise TypeError("replace_state must map store ids to versions")
        for store_id in sorted(dict(replace_state or {}), key=str):
            if self.state is None:
                raise ConfigurationError("replace_state needs a runner built with state=<registry>")
            version = self.state.version_of(store_id, replace_state[store_id])  # type: ignore[index]
            if source_binding.get(store_id) != version:
                state_map[store_id] = version
        binding = {**source_binding, **state_map}
        state_ids = [
            n for n in source.nodes
            if any(
                act.kind in _STATE_KINDS
                and isinstance(act.request, dict)
                and act.request.get("at") == "run"
                and act.request.get("store") in state_map
                for act in source.activities.get(n, {}).values()
            )
        ]

        # ---- explicit interventions -------------------------------------------------
        def resolve(target: Target) -> list[str]:
            if target.by == "id":
                ids = [target.value] if target.value in source.nodes else []
            elif target.by == "key":
                ids = list(source.generations(target.value))
            else:
                ids = [
                    n for n, r in source.nodes.items()
                    if target.matches(n, r.key, r.kind, r.address)
                ]
            if not ids:
                what = repr(target.value) if target.by == "id" else f"{target}"
                raise ValueError(f"intervention target {what} is not a node of {source_run_id!r}")
            return order(ids)

        remove_targets = self._target_set(remove, "remove")
        resample_targets = self._target_set(resample, "resample")
        out_map = self._target_map(replace_outputs, "replace_outputs")
        param_map = self._target_map(replace_params, "replace_params")
        exec_map = self._target_map(replace_executors, "replace_executors")
        seed_map = self._target_map(resample_seeds, "resample_seeds")
        groups: dict[str, list[Target]] = {
            "remove": list(remove_targets),
            "replace_outputs": list(out_map),
            "replace_params": list(param_map),
            "replace_executors": list(exec_map),
            "resample": list(dict.fromkeys(list(resample_targets) + list(seed_map))),
        }
        if state_ids:
            # Nodes that accessed a replaced store at the run binding are re-executed: they
            # join the resample group unless another group already intervenes on them.
            taken = {n for op, ts in groups.items() if op != "resample" for t in ts for n in resolve(t)}
            extra = [Target.id(n) for n in order(state_ids) if n not in taken]
            groups["resample"] = list(dict.fromkeys(groups["resample"] + extra))
        resolved = {t: resolve(t) for ts in groups.values() for t in ts}
        hit = {op: frozenset(n for t in ts for n in resolved[t]) for op, ts in groups.items()}
        names = list(groups)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                both = hit[a] & hit[b]
                if both:
                    raise ValueError(f"nodes {sorted(both)} appear in both {a} and {b}")
        affected = frozenset().union(*hit.values())
        for target, fn in exec_map.items():
            if not callable(fn):
                raise TypeError(f"replace_executors[{target.value!r}] is not callable")

        def ranked(targets: Iterable[Target]) -> list[Target]:
            return sorted(
                targets,
                key=lambda t: (_TARGET_RANK[t.by], source.natural_key(resolved[t][0]), t.value),
            )

        interventions: list[_Intervention] = []
        for target in ranked(groups["remove"]):
            interventions.append(_Intervention("remove", target, resolved[target]))
        for target in ranked(groups["replace_outputs"]):
            value = out_map[target]
            ids = resolved[target]
            if type(value) is dict:
                expanding = [n for n in ids if source.nodes[n].added_specs]
                if expanding:
                    raise ExpansionDropped(
                        f"replace_outputs[{target}]: source node(s) {expanding} added nodes when they "
                        "settled; pass ExecutionResult(output, add_nodes=...) to state the expansion "
                        "or ExecutionResult(output, ()) to drop it"
                    )
            tree, added = None, ()
            for kind in dict.fromkeys(source.nodes[n].kind for n in ids):
                tree, added = self._normalize(kind, value)
            if target.by != "id":
                for added_spec in added:
                    if target.matches("", added_spec.key, added_spec.kind, added_spec.to_dict().get("address")):
                        raise ValueError(
                            f"replace_outputs[{target}]: the replacement adds node {added_spec.key!r}, "
                            "which the same target matches; every generation would be replaced and "
                            "expand again without bound (target the node by id, or add a node the "
                            "target does not match)"
                        )
            interventions.append(_Intervention("replace_outputs", target, ids, output=tree, added=added))
        for target in ranked(groups["replace_params"]):
            value = param_map[target]
            if not isinstance(value, Mapping):
                raise TypeError(f"replace_params[{target}] must be a mapping")
            interventions.append(
                _Intervention("replace_params", target, resolved[target], params=as_tree(dict(value)))
            )
        for target in ranked(groups["replace_executors"]):
            fn = exec_map[target]
            interventions.append(
                _Intervention(
                    "replace_executors", target, resolved[target], executor=fn,
                    executor_name=_callable_name(fn),
                    identity=_descriptor(fn, f"replace_executors[{target}]"),
                )
            )
        for target in ranked(groups["resample"]):
            iv = _Intervention("resample", target, resolved[target])
            if target in seed_map:
                iv.has_seed, iv.seed = True, as_tree(seed_map[target])
            interventions.append(iv)

        cone = frozenset(source.cone(affected))
        run_info = source.run_info or {}
        source_cf = run_info.get("counterfactual") or {}

        # ---- inherited interventions -------------------------------------------------
        # Targets a counterfactual source logged are carried as targets.  Removals and
        # replaced outputs that only the source's node states show (sources without logged
        # targets, or states a source itself reproduced from pins) are inherited by id.
        carried: list[_Intervention] = []
        for entry in source_cf.get("targets", []) or []:
            op = entry.get("op")
            if op not in _INHERITABLE:
                continue  # replacement executors and seeds: see ``world_only`` below
            iv = _Intervention(op, Target.from_dict(entry["target"]), [], inherited=True)
            if op == "replace_outputs":
                iv.output = entry["output"]
                iv.added = tuple(spec_from_dict(d) for d in entry.get("added", []))
            elif op == "replace_params":
                iv.params = entry["params"]
            iv.source_ids = order(
                n for n, r in source.nodes.items()
                if iv.target.matches(n, r.key, r.kind, r.address) and iv.eligible(source, n)
            )
            if iv.target.by == "id" and iv.target.value in source.nodes and not iv.source_ids:
                continue  # the source shows this id without the intervention: it can never bind
            if any(c.op == iv.op and c.target == iv.target for c in carried):
                continue
            carried.append(iv)
        inherited_remove = frozenset(
            n for n in cone if n not in affected and source.nodes[n].state == NodeState.REMOVED
        )
        inherited_replace = frozenset(
            n for n in cone if n not in affected and _was_replaced(source.nodes[n])
        )
        for op, ids in (("remove", inherited_remove), ("replace_outputs", inherited_replace)):
            for n in order(ids):
                if any(c.op == op and n in c.source_ids for c in carried):
                    continue
                iv = _Intervention(op, Target.id(n), [n], inherited=True)
                if op == "replace_outputs":
                    iv.output = source.nodes[n].output
                    iv.added = tuple(spec_from_dict(d) for d in source.nodes[n].added_specs)
                carried.append(iv)
        # Replacement executors and per-node seeds of the source world cannot be
        # re-applied (the callable is not in the log; a seed is only re-applied on
        # request).  They are carried as records only: a node that carries one and is
        # re-executed here without it is reported as "not_inheritable".
        source_bound: dict[int, list[str]] = {}
        for n, bound_records in source.interventions().items():
            for bound_record in bound_records:
                source_bound.setdefault(bound_record["target"], []).append(n)
        source_records = (source.completion or {}).get("interventions")
        for index, entry in enumerate(source_cf.get("targets", []) or []):
            op = entry.get("op")
            seeded = op == "resample" and "seed" in entry
            if op != "replace_executors" and not seeded:
                continue
            if entry.get("inherited"):
                # Still carried only by nodes the source reproduced from its own source.
                declared = source_records[index] if isinstance(source_records, list) and index < len(source_records) else {}
                ids = [
                    n for n in declared.get("source_ids", []) or []
                    if n in source.nodes and source.nodes[n].origin in ("pinned_copy", "pinned_replay")
                ]
            else:
                ids = source_bound.get(index, [])
            if not ids:
                continue
            iv = _Intervention(op, Target.from_dict(entry["target"]), order(ids), inherited=True, world_only=True)
            if op == "replace_executors":
                iv.executor_name = entry.get("executor")
                iv.identity = entry.get("identity")
            else:
                iv.has_seed, iv.seed = True, entry.get("seed")
            carried.append(iv)
        interventions.extend(carried)
        for index, iv in enumerate(interventions):
            iv.index = index

        replaced_in_source = set(source_cf.get("replace_executors", {}))
        for nid, records in source.interventions().items():
            if any(r.get("op") == "replace_executors" for r in records):
                replaced_in_source.add(nid)
        plan = _CounterfactualPlan(
            source=source,
            source_run_id=source_run_id,
            source_digest=source_digest,
            source_seed=run_info.get("run_seed"),
            interventions=interventions,
            affected=affected,
            cone=cone,
            pinned_mode=pinned_mode,
            source_replaced_executors=frozenset(replaced_in_source),
            reuse_unchanged=reuse_unchanged,
            on_unapplied=on_unapplied,
            strict_targets=strict_targets,
            allow_effects=allowed,
            effect_handlers=handlers,
        )

        # ---- what the plan needs from the registry -----------------------------------
        identities = self._executor_identities()
        logged_identities = run_info.get("executors") or {}
        planned: dict[str, _Intervention | None] = {}
        for nid, rec in source.nodes.items():
            replays = False
            if nid in cone:
                try:
                    planned[nid] = plan.choose_source(nid)
                except _OpConflict as exc:  # unreachable: overlaps were rejected above
                    raise ValueError(str(exc)) from exc
                iv = planned[nid]
                needs_executor = iv is None or iv.op in ("replace_params", "resample")
                replays = reuse_unchanged and iv is None and pinned_mode == "replay" and plan.replayable(nid)
            else:
                needs_executor = replays = pinned_mode == "replay" and plan.replayable(nid)
            if needs_executor and rec.kind not in self.registry:
                raise ConfigurationError(
                    f"no executor for kind {rec.kind!r} (node {nid}); register it or use "
                    "pinned_mode='copy' for nodes outside the cone"
                )
            logged = logged_identities.get(rec.kind)
            if replays and logged is not None and not _same_tree(logged, identities.get(rec.kind)):
                raise ConfigurationError(
                    f"pinned_mode='replay': the registered executor of kind {rec.kind!r} (node {nid}) "
                    "does not declare the descriptor the source run logged for it; a different "
                    "executor cannot be trusted to replay the pins (use pinned_mode='copy' or "
                    "register the original executor)"
                )
        if not reuse_unchanged:
            # Cone nodes that provably do not execute (removed, completed by a replaced
            # output, blocked behind a removed input, or never created because their
            # creator is) are skipped; the run-time guard covers everything else.
            unsettled: set[str] = set()
            for nid, rec in source.nodes.items():  # creation order: parents first
                if nid not in cone:
                    continue
                iv = planned[nid]
                creator = rec.creator if rec.join is None else None
                creator_iv = planned.get(creator) if creator is not None else None
                if creator is not None and (
                    creator in unsettled
                    or (
                        creator_iv is not None
                        and creator_iv.op == "replace_outputs"
                        and rec.key not in {spec.key for spec in creator_iv.added}
                    )
                ):
                    unsettled.add(nid)
                    continue
                if iv is not None and iv.op == "remove":
                    unsettled.add(nid)
                    continue
                if iv is not None and iv.op == "replace_outputs":
                    continue
                if not rec.allow_failed_inputs and any(inp in unsettled for inp in rec.inputs):
                    unsettled.add(nid)
                    continue
                if iv is not None and iv.op == "replace_executors":
                    continue
                for act in source.activities.get(nid, {}).values():
                    if act.kind in _STATE_KINDS and isinstance(act.request, dict):
                        self._check_state_access(nid, act.request, binding)
                    effect = act.effect if act.effect is not None else self.effects.get(act.kind)
                    if effect in NON_REEXECUTABLE_EFFECTS and effect not in allowed and act.kind not in handlers:
                        raise CounterfactualViolation(
                            f"the counterfactual would re-execute node {nid} (kind "
                            f"{source.nodes[nid].kind!r}), whose activity kind {act.kind!r} declared effect "
                            f"{effect!r} in the source run; such an activity is not re-executed. "
                            "Use reuse_unchanged=True, effect_handlers={kind: handler} or "
                            "allow_effects=(effect,)"
                        )

        # ---- the logged specification ---------------------------------------------------
        def ids_of(op: str) -> list[_Intervention]:
            return [iv for iv in interventions if iv.op == op and not iv.inherited and iv.target.by == "id"]

        seed_records = run_info.get("seeds", [])
        specs = [spec_from_dict(d) for d in seed_records]
        terminal = run_info.get("terminal")
        seed = plan.source_seed if run_seed is None else as_tree(run_seed)
        spec: dict[str, Any] = {
            "source_run_id": source_run_id,
            "source_digest": source_digest,
            "remove": [iv.target.value for iv in ids_of("remove")],
            "replace_outputs": {
                iv.target.value: {"output": iv.output, "added": [s.to_dict() for s in iv.added]}
                for iv in ids_of("replace_outputs")
            },
            "replace_executors": {iv.target.value: iv.executor_name for iv in ids_of("replace_executors")},
            "resample": [iv.target.value for iv in ids_of("resample")],
            "inherited": {"remove": order(inherited_remove), "replace_outputs": order(inherited_replace)},
            "pinned_mode": pinned_mode,
            "reuse_unchanged": reuse_unchanged,
            "affected": order(affected),
            "cone": order(cone),
            "targets": [iv.entry() for iv in interventions],
            "on_unapplied": on_unapplied,
            "strict_targets": strict_targets,
        }
        optional = {
            "replace_params": {iv.target.value: iv.params for iv in ids_of("replace_params")},
            "resample_seeds": {iv.target.value: iv.seed for iv in ids_of("resample") if iv.has_seed},
            "executor_identities": {
                iv.target.value: iv.identity for iv in ids_of("replace_executors") if iv.identity is not None
            },
            "allow_effects": sorted(allowed),
            "effect_handlers": {},
            "replace_state": {k: state_map[k] for k in sorted(state_map)},
            "state_affected": order(state_ids),
        }
        for act_kind in sorted(handlers):
            record: dict[str, Any] = {"name": _callable_name(handlers[act_kind])}
            identity = _descriptor(handlers[act_kind], f"effect_handlers[{act_kind!r}]")
            if identity is not None:
                record["identity"] = identity
            optional["effect_handlers"][act_kind] = record
        spec.update({name: value for name, value in optional.items() if value})
        basis = {
            "mode": "counterfactual",
            "seeds": seed_records,
            "run_seed": seed,
            "terminal": terminal,
            "counterfactual": spec,
        }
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
        self._declare(basis, start)
        self._declare_state(basis, start, binding)
        rid = self._new_run_id(run_id, basis)
        session = _Session(self.log, rid, seed, plan)
        return self._execute(session, start, specs, terminal)

    def verify(self, run_id: str, *, strict: bool = False, sources: bool = False) -> ReplayReport:
        """Shorthand for :func:`verify_run` on this runner's log."""
        return verify_run(self.log, run_id, strict=strict, sources=sources)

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
    def _as_target(value: Any, what: str) -> Target:
        if isinstance(value, Target):
            return value
        if not isinstance(value, str):
            raise TypeError(f"{what}: targets must be node ids (str) or Target objects, got {type(value).__name__}")
        if not is_node_id(value):
            raise ValueError(f"{what}: {value!r} is not a node id (key.g<gen>)")
        return Target.id(value)

    @classmethod
    def _target_set(cls, values: Iterable[Any], what: str) -> list[Target]:
        if isinstance(values, (str, Target)):
            raise TypeError(f"{what} must be a collection of node ids, not a {type(values).__name__}")
        return list(dict.fromkeys(cls._as_target(v, what) for v in values))

    @classmethod
    def _target_map(cls, mapping: Mapping[Any, Any] | None, what: str) -> dict[Target, Any]:
        out: dict[Target, Any] = {}
        if mapping is None:
            return out
        if not isinstance(mapping, Mapping):
            raise TypeError(f"{what} must be a mapping from targets to values")
        for raw, value in mapping.items():
            target = cls._as_target(raw, what)
            if target in out:
                raise ValueError(f"{what}: target {target} is given twice")
            out[target] = value
        return out

    def _executor_identities(self) -> dict[str, Any]:
        """``{kind: descriptor}`` for the registered executors that declare one."""
        out: dict[str, Any] = {}
        for kind in sorted(self.registry):
            identity = _descriptor(self.registry[kind], f"executor of kind {kind!r}")
            if identity is not None:
                out[kind] = identity
        return out

    def _declare(self, basis: dict, start: dict) -> None:
        """Add the effect table and the declared executor descriptors (each only when
        non-empty) to the run-id basis and to the ``RUN_STARTED`` payload."""
        identities = self._executor_identities()
        if identities:
            basis["executors"] = identities
            start["executors"] = identities
        if self.effects:
            basis["effects"] = dict(self.effects)
            start["effects"] = dict(self.effects)

    @staticmethod
    def _declare_state(basis: dict, start: dict, binding: Mapping[str, Any]) -> None:
        """Add the state binding ``{store_id: version}`` (only when non-empty) to the
        run-id basis and to the ``RUN_STARTED`` payload."""
        if not binding:
            return
        for store_id, version in binding.items():
            if not isinstance(store_id, str) or not store_id or not isinstance(version, str) or not version:
                raise ConfigurationError("a state binding maps store ids to version digests (str)")
        ordered = {store_id: binding[store_id] for store_id in sorted(binding)}
        basis["state"] = dict(ordered)
        start["state"] = dict(ordered)

    def _check_state_access(self, nid: str, request: Mapping[str, Any], binding: Mapping[str, Any]) -> None:
        """Before a counterfactual starts: a node that will be re-executed accessed a
        versioned store in the source, so the registry must hold the store and, for an
        access at the run binding, the bound version."""
        store_id = request.get("store")
        problem = None
        if self.state is None:
            problem = "the runner has no state registry"
        else:
            try:
                if request.get("at") == "run":
                    self.state.version_of(store_id, binding.get(store_id))
                elif store_id not in self.state:
                    problem = "the runner's state registry does not hold that store"
            except TypeError:
                pass  # a registry without membership test: the run-time access decides
            except Exception as exc:  # unknown store or lost version
                problem = f"{type(exc).__name__}: {exc}"
        if problem is not None:
            raise ConfigurationError(
                f"the counterfactual would re-execute node {nid}, which accessed versioned state "
                f"store {store_id!r} in the source run, but {problem}"
            )

    def _state_session(self, s: _Session) -> Any:
        """The ``ctx.state`` of one node attempt (``None`` without a registry).  Only a
        plain run may move a store's head."""
        if self.state is None:
            return None
        return self.state.session(advance=s.plan is None)

    @staticmethod
    def _state_binding(s: _Session) -> dict:
        """The binding this run logged in ``RUN_STARTED`` (so a resumed run and a
        counterfactual read what was bound, never the live heads)."""
        info = s.graph.run_info if isinstance(s.graph.run_info, dict) else {}
        binding = info.get("state")
        return dict(binding) if isinstance(binding, dict) else {}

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
    @contextmanager
    def _aborting(self, s: _Session) -> Iterator[None]:
        """Close the run with ``RUN_ABORTED`` when the body raises: an ``Exception`` is
        recorded as it is, ``KeyboardInterrupt``/``SystemExit`` (any other
        ``BaseException``) with error reason ``"interrupted"``.  The exception always
        propagates; a :class:`~jepadag.log.ChainError` is not recorded (the log itself is
        in doubt)."""
        try:
            yield
        except ChainError:
            raise
        except Exception as exc:
            self._abort(s, exc)
            raise
        except BaseException as exc:
            self._abort(s, exc, reason="interrupted")
            raise

    def _execute(
        self,
        s: _Session,
        start: dict,
        specs: Sequence[NodeSpec | JoinSpec],
        terminal: str | None,
    ) -> RunResult:
        s.emit(EventType.RUN_STARTED, None, start)
        with self._aborting(s):
            self._create(s, specs, None)
            self._drive(s)
        return self._complete(s, terminal)

    def _complete(self, s: _Session, terminal: str | None) -> RunResult:
        """Close a quiescent session: final counterfactual checks and application records,
        ``RUN_COMPLETED``, strict replay verification, and the :class:`RunResult`."""
        records: list[dict] = []
        with self._aborting(s):
            completion: dict[str, Any] = {}
            if s.plan is not None:
                self._final_counterfactual_checks(s)
                records = self._application_records(s)
                self._enforce_application(s, records)
            terminal_id = _resolve_terminal(s.graph, terminal)
            completion = {
                "status": _status(s.graph, terminal, terminal_id),
                "terminal_id": terminal_id,
                "hashes": s.graph.hashes(),
            }
            if s.plan is not None:
                completion["interventions"] = records
            s.emit(EventType.RUN_COMPLETED, None, completion)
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
            interventions=tuple(records),
        )

    def _abort(self, s: _Session, exc: BaseException, *, reason: str | None = None) -> None:
        error = _error_info(exc)
        if reason is not None:
            error["reason"] = reason
        payload: dict[str, Any] = {"error": error}
        if isinstance(exc, UnappliedIntervention):
            payload["interventions"] = [dict(r) for r in exc.records]
        try:
            s.emit(EventType.RUN_ABORTED, None, payload)
        except BaseException:  # the original error is the one worth raising
            pass

    def _create(self, s: _Session, specs: Sequence[NodeSpec | JoinSpec], creator: str | None) -> None:
        if not specs:
            return
        created: list[tuple[str, _Intervention | None]] = []
        for typ, nid, payload in s.graph.plan_batch(specs, creator):
            if typ == EventType.NODE_CREATED:
                binding = None
                if s.plan is not None:
                    binding, payload = self._bind(s, nid, payload)
                created.append((nid, binding))
            s.emit(typ, nid, payload)
        if s.plan is not None:
            for nid, binding in created:
                self._on_counterfactual_created(s, nid, binding)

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
        binding = None
        if s.plan is not None:
            binding, payload = self._bind(s, nid, payload)
        s.emit(typ, nid, payload)
        if s.plan is not None:
            self._on_counterfactual_created(s, nid, binding)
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
        binding = s.bindings.get(nid)
        if binding is not None and binding.op == "replace_executors":
            executor = binding.executor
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
        seed = s.run_seed
        if binding is not None and binding.op == "resample" and binding.has_seed:
            seed = binding.seed
        store = ActivityStore(s.graph.activities.get(nid, {}).values())
        self._run_executor(s, nid, executor, origin="executed", store=store, run_seed=seed)

    def _effect_guard(self, plan: _CounterfactualPlan) -> Callable[[str, str | None, str], None]:
        def guard(activity_kind: str, effect: str | None, node_id: str) -> None:
            if activity_kind in plan.effect_handlers:
                return
            if effect in NON_REEXECUTABLE_EFFECTS and effect not in plan.allow_effects:
                raise EffectRefused(
                    node_id, activity_kind, effect,
                    f"node {node_id!r}: a counterfactual does not re-execute activity kind "
                    f"{activity_kind!r} with declared effect {effect!r} (no effect handler, effect not allowed)",
                )

        return guard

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
        guarded = s.plan is not None and origin == "executed"
        try:
            context_type: type[Context] = Context
            if guarded and s.plan is not None and s.plan.effect_handlers:
                context_type = _HandlerContext
            ctx = context_type(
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
                default_effects=self.effects,
                guard=self._effect_guard(s.plan) if guarded and s.plan is not None else None,
                # Write-through: the activity is in the log before the executor sees its result.
                sink=lambda typ, payload: s.emit(typ, nid, payload),
                address=rec.address,
                state=self._state_session(s),
                state_binding=self._state_binding(s),
            )
            if isinstance(ctx, _HandlerContext) and s.plan is not None:
                ctx.handlers = s.plan.effect_handlers
            raw = executor(ctx)
            output, specs = self._normalize(rec.kind, raw)
            s.graph.plan_batch(specs, nid)  # an invalid add_nodes is a failed attempt
            added = [spec.to_dict() for spec in specs]
        except Exception as exc:
            error = exc
            added = []
        finally:
            # A context kept beyond the executor (closure, callback, worker thread) can no
            # longer write: a late ctx.record raises ContextClosed before anything is logged.
            if ctx is not None:
                ctx.close()
        if ctx is not None and ctx.sink_error is not None:
            raise ctx.sink_error  # the log refused an activity event: not a node failure
        if ctx is not None and ctx.refused is not None:
            # Fail closed even when the executor swallowed the refusal; never retried.
            self._violation(s, nid, str(ctx.refused), ctx.refused, origin=origin, reason="effect_refused")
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
    def _violation(
        self,
        s: _Session,
        nid: str,
        message: str,
        cause: BaseException | None = None,
        *,
        origin: str = "pinned_replay",
        reason: str = "counterfactual_violation",
    ) -> None:
        rec = s.graph.nodes[nid]
        if rec.state == NodeState.RUNNING:
            s.emit(
                EventType.NODE_FAILED,
                nid,
                {
                    "attempt": rec.attempts,
                    "error": {"type": "CounterfactualViolation", "message": message[:2000],
                              "reason": reason},
                    "terminal": True,
                    "retry": False,
                    "origin": origin,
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
        ``reuse_unchanged``: no intervention is bound to it, its source settlement came
        from its registered executor, and its creation record and inputs (canonical trees,
        failed-input records included) are byte-identical to the source run's."""
        plan = s.plan
        assert plan is not None
        if nid in s.bindings or nid in plan.affected:
            return False
        if nid not in plan.source.nodes or not plan.replayable(nid):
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
            # ``source_cost`` is what the activity cost where it was executed: a pin of a pin
            # forwards the cost its own pin declared, so the origin cost survives chains.
            source_cost = act.cost if act.origin == "recorded" else (act.source_cost or 0.0)
            payload = {
                "key": act.key,
                "kind": act.kind,
                "request": act.request,
                "result": act.result,
                "fingerprint": act.fingerprint,
                "source_run_id": plan.source_run_id,
                "origin_run_id": act.source_run_id or plan.source_run_id,
                "source_cost": source_cost,
                "cost": 0.0,
            }
            if act.effect is not None:
                payload["effect"] = act.effect
            if act.numerics is not None:
                payload["numerics"] = act.numerics
            s.emit(EventType.ACTIVITY_PINNED, nid, payload)
        if src.state == NodeState.COMPLETED:
            if plan.pinned_mode == "replay" and plan.replayable(nid):
                store = ActivityStore(s.graph.activities.get(nid, {}).values(), sealed=True)
                # The seed the source logged for the node (a logged ``None`` included);
                # logs without a NODE_STARTED seed field fall back to the source run seed.
                seed = src.seed if (src.has_seed or src.seed is not None) else plan.source_seed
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

    def _bind(self, s: _Session, nid: str, payload: dict) -> tuple[_Intervention | None, dict]:
        """Match a node that is about to be created against the plan's targets.

        Returns the binding (``None`` for a node outside the cone that the source also
        had, or when nothing matches) and the creation payload to log: ``replace_params``
        substitutes the params before ``NODE_CREATED`` is written.
        """
        plan = s.plan
        assert plan is not None
        address = payload.get("address")
        if nid not in plan.cone and nid in plan.source.nodes:
            # A pinned non-descendant is never bound.  If the source created it under an
            # inherited do(params), it is re-created with those params so that it
            # reproduces the source's creation record.
            for iv in plan.interventions:
                if (
                    iv.inherited
                    and iv.op == "replace_params"
                    and iv.target.matches(nid, payload["key"], payload["kind"], address)
                    and iv.eligible(plan.source, nid)
                ):
                    payload = dict(payload)
                    payload["params"] = as_tree(iv.params)
                    break
            return None, payload
        try:
            binding = plan.choose(nid, payload["key"], payload["kind"], address)
        except _OpConflict as exc:
            raise CounterfactualViolation(str(exc)) from exc
        if binding is None:
            return None, payload
        if binding.target.by == "id" and nid in plan.source.nodes:
            declared = plan.source.nodes[nid].address
            if not _same_tree(declared, address):
                raise InterventionAddressMismatch(
                    f"{binding.op} target {nid} was created with address "
                    f"{None if address is None else dumps_tree(address)}, but the source node {nid} "
                    f"declared {None if declared is None else dumps_tree(declared)}: the id now "
                    "denotes a different logical node (target it by address)"
                )
        if binding.op == "replace_params":
            payload = dict(payload)
            payload["params"] = as_tree(binding.params)
        elif not binding.inherited and binding.op in _EXECUTION_OPS:
            # do(params) of the source world is orthogonal to how the node is executed: an
            # explicit resample / replacement executor keeps the inherited params.
            carried = [
                iv for iv in plan.interventions
                if iv.inherited
                and iv.op == "replace_params"
                and iv.target.matches(nid, payload["key"], payload["kind"], address)
                and iv.eligible(plan.source, nid)
            ]
            if carried:
                composed = min(carried, key=lambda iv: (_TARGET_RANK[iv.target.by], iv.index))
                payload = dict(payload)
                payload["params"] = as_tree(composed.params)
                s.param_bindings[nid] = composed
        return binding, payload

    def _on_counterfactual_created(self, s: _Session, nid: str, binding: _Intervention | None = None) -> None:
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
        if binding is None:
            return
        s.bindings[nid] = binding
        binding.bound.append(nid)
        s.emit(EventType.INTERVENTION_BOUND, nid, {"op": binding.op, "target": binding.index})
        composed = s.param_bindings.get(nid)
        if composed is not None:
            composed.bound.append(nid)
            s.emit(EventType.INTERVENTION_BOUND, nid, {"op": composed.op, "target": composed.index})
        if binding.op == "remove":
            reason = "removed (inherited from the source run)" if binding.inherited else "removed"
            s.emit(EventType.NODE_REMOVED, nid, {"origin": "counterfactual", "reason": reason})
        elif binding.op == "replace_outputs":
            chain = s.replace_chain.get(rec.creator, frozenset()) if rec.creator is not None else frozenset()
            if binding.index in chain:
                raise CounterfactualViolation(
                    f"replace_outputs target {binding.target} bound node {nid}, which was added by a "
                    "chain of replaced outputs that starts at a node the same target bound: the "
                    "expansion would never end (target the nodes by id, or change the added nodes)"
                )
            s.replace_chain[nid] = chain | {binding.index}
            s.emit(
                EventType.NODE_COMPLETED,
                nid,
                {
                    "output": as_tree(binding.output),
                    "added": [spec.to_dict() for spec in binding.added],
                    "origin": "replaced",
                },
            )
            self._create(s, binding.added, nid)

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

    def _application_records(self, s: _Session) -> list[dict]:
        """One record per target of the plan, in ``targets`` order (see
        :meth:`counterfactual` for the fields and statuses)."""
        plan = s.plan
        assert plan is not None
        graph = s.graph
        order = lambda ids: sorted(ids, key=graph.natural_key)  # noqa: E731
        new_unbound = [
            n for n in graph.nodes
            if n in s.fresh and n not in plan.source.nodes and n not in s.bindings
        ]
        records: list[dict] = []
        for iv in plan.interventions:
            bound = order(iv.bound)
            unbound: list[str] = []
            if iv.target.by == "id":
                key = split_id(iv.target.value)[0]
                unbound = order(n for n in new_unbound if graph.nodes[n].key == key)
            overridden = iv.inherited and any(
                not other.inherited
                and iv.target.matches(n, graph.nodes[n].key, graph.nodes[n].kind, graph.nodes[n].address)
                for n, other in s.bindings.items()
            )
            if iv.world_only:
                status = self._world_only_status(s, iv)
            elif bound:
                status = "applied"
            elif overridden:
                status = "overridden"
            elif unbound:
                status = "missed"
            elif iv.inherited and any(n not in plan.cone for n in iv.source_ids):
                status = "pinned"
            else:
                status = "not_created"
            record: dict[str, Any] = {
                "op": iv.op,
                "target": iv.target.to_dict(),
                "source_ids": list(iv.source_ids),
                "bound_ids": bound,
                "status": status,
            }
            if unbound:
                record["unbound_ids"] = unbound
            if iv.inherited:
                record["inherited"] = True
            records.append(record)
        return records

    @staticmethod
    def _world_only_status(s: _Session, iv: _Intervention) -> str:
        """Status of an inherited replacement executor / per-node seed (never bound):
        ``"not_inheritable"`` when a node that carried it in the source was executed here
        without it and no explicit intervention superseded it."""
        plan = s.plan
        assert plan is not None
        in_cone = [n for n in iv.source_ids if n in plan.cone]
        superseded = kept = False
        for n in in_cone:
            explicit = s.bindings.get(n)
            if explicit is not None and not explicit.inherited and explicit.op in _SUPERSEDES[iv.op]:
                superseded = True
                continue
            rec = s.graph.nodes.get(n)
            if rec is None or rec.attempts == 0:
                continue  # never executed here: nothing was dropped
            if iv.op == "resample" and rec.has_seed and _same_tree([rec.seed], [iv.seed]):
                kept = True  # reproduced under the seed the source gave it
                continue
            return "not_inheritable"
        if superseded:
            return "overridden"
        if kept or len(in_cone) < len(iv.source_ids):
            return "pinned"
        return "not_created"

    def _enforce_application(self, s: _Session, records: Sequence[dict]) -> None:
        plan = s.plan
        assert plan is not None

        def describe(rs: Iterable[dict]) -> str:
            return "; ".join(
                f"{r['op']} {r['target']['by']}:{r['target']['value']} is {r['status']}"
                + (f" (unbound same-lineage nodes {r['unbound_ids']})" if r.get("unbound_ids") else "")
                for r in rs
            )

        missed = [r for r in records if r["status"] == "missed"]
        if missed and plan.on_unapplied == "raise":
            raise UnappliedIntervention(
                "intervention target(s) were not applied: " + describe(missed)
                + ". The node was re-created under another id: target it with Target.address/"
                "Target.key/Target.kind, or pass on_unapplied='record'",
                records,
            )
        dropped = [r for r in records if r["status"] == "not_inheritable"]
        if dropped and plan.on_unapplied == "raise":
            raise UnappliedIntervention(
                "the source world's intervention(s) cannot be inherited: " + describe(dropped)
                + ". The source ran these nodes with a replacement executor or a per-node seed "
                "and this counterfactual re-executed them without it: supply it again "
                "(replace_executors=/resample_seeds=), or pass on_unapplied='record' to "
                "accept the registered executor and the run seed",
                records,
            )
        if plan.strict_targets:
            loose = [
                r for r in records
                if not r.get("inherited")
                and (r["status"] in ("missed", "not_created") or r.get("unbound_ids"))
            ]
            if loose:
                raise UnappliedIntervention(
                    "strict_targets: intervention target(s) not fully applied: " + describe(loose), records
                )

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
            problems.extend(_intervention_problems(graph))
        report = _report(
            chain_ok=chain_ok,
            digest_ok=digest_ok,
            digest=digest,
            expected=expected,
            observed=observed,
            problems=problems,
        )
        return report, graph

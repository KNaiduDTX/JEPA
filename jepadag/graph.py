"""SSA node specs and the graph as a pure fold over a run's events (invariants J0, J2, J3).

Identity and ordering (J2)
  * A node id is ``f"{key}.g{generation}"``.  Keys match ``[A-Za-z0-9_][A-Za-z0-9_:-]*``
    (no dots), so an input string containing ``".g"`` is always an id and anything else
    is a key.
  * ``generation = max(generation of parents) + 1`` (``0`` without parents), where the
    parents are the node's inputs *and* its creator (the node whose
    :class:`~jepadag.runner.ExecutionResult` added it).  Every edge climbs, so the graph is
    acyclic by construction; the fold re-checks it and raises :class:`CycleError` (an edge
    that does not climb) or :class:`WriteOnceError` (an id created or settled twice).
  * Ordering is natural: :func:`natural_sort_key` compares digit runs numerically, so
    ``solver_2`` precedes ``solver_10`` (DYNDAG sorts id strings, which inverts this).
    :meth:`Graph.natural_key` is ``(natural parts of key, generation, id)`` and the
    deterministic dispatch order is ``(generation, natural_key)``.

Dataflow and lineage
  An edge means *dataflow* (input -> consumer) or *lineage* (creator -> created node).
  :meth:`Graph.descendants` / :meth:`Graph.ancestors` follow both, so a node that exists
  only because an affected node created it is part of that node's counterfactual cone.

Inputs
  :class:`NodeSpec` inputs are node ids, or keys resolved to the latest generation when the
  node is created.  Within one batch (the seed list of a run, or one ``add_nodes`` tuple) a
  key naming a sibling spec refers to that sibling; refer to an older generation of a
  sibling's key by its explicit (existing) id.  An id that does not exist yet may name a
  sibling only if it equals the id the sibling is created with.  Sibling references that
  form a cycle raise :class:`CycleError`.  :class:`JoinSpec` declares a fan-in over lineage
  *keys* resolved at quiescence (when no other node can run), so refinement lineages of
  any depth are joined at their final generation and no contribution is orphaned
  (the DYNDAG late-contribution gap).

Fail-closed readiness (J3)
  A node is *ready* when every input completed.  If an input failed, was removed, or is
  blocked, a default node is *blocked* forever; a node declared with
  ``allow_failed_inputs=True`` instead becomes ready once every input is settled and
  receives a failed-input record (:func:`~jepadag.activities.failed_input_record`) for each
  unsettled input -- the hook a phi uses to apply a validity filter over contributors that
  failed, timed out, or were removed.  A blocked input's record has state ``"blocked"``
  and the *root cause's* reason (the failed or removed node found by following first
  culprits upstream, e.g. ``"removed"`` or ``"timed_out"``), so a per-lineage verifier
  between a removed proposer and the phi does not mask why the lineage is missing.
"""

from __future__ import annotations

import copy
import heapq
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .activities import (
    FAILED_INPUT_KEY,
    ActivityRecord,
    activity_key_tree,
    failed_input_record,
    is_failed_input,
)
from .canonical import SerializationError, as_tree, decode, tree_sha256
from .log import Event, EventType

__all__ = [
    "GraphError",
    "CycleError",
    "WriteOnceError",
    "NodeState",
    "KEY_PATTERN",
    "make_id",
    "split_id",
    "is_node_id",
    "natural_sort_key",
    "NodeSpec",
    "JoinSpec",
    "spec_from_dict",
    "NodeRecord",
    "JoinRecord",
    "Graph",
    "FAILED_INPUT_KEY",
    "failed_input_record",
    "is_failed_input",
]

KEY_PATTERN = r"[A-Za-z0-9_][A-Za-z0-9_:\-]*"
_KEY_RE = re.compile(rf"^{KEY_PATTERN}$")
_ID_RE = re.compile(rf"^(?P<key>{KEY_PATTERN})\.g(?P<gen>0|[1-9][0-9]*)$")
_DIGITS = re.compile(r"([0-9]+)")


class GraphError(ValueError):
    """A graph operation or event violates the SSA/dataflow contract."""


class CycleError(GraphError):
    """An edge would not climb in generation (it could close a cycle), or sibling specs
    reference each other cyclically."""


class WriteOnceError(GraphError):
    """A node id was created twice, or a node was settled (completed/failed/removed) twice,
    or an activity key was recorded twice for one node."""


class NodeState:
    """Stored node states (``READY``, ``BLOCKED`` and ``WAITING`` are derived, never logged)."""

    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    REMOVED = "removed"
    READY = "ready"
    BLOCKED = "blocked"
    WAITING = "waiting"

    SETTLED_FAILURES = frozenset({FAILED, REMOVED})


def make_id(key: str, generation: int) -> str:
    """Return the SSA id ``f"{key}.g{generation}"`` after validating both parts."""
    if not isinstance(key, str) or not _KEY_RE.match(key):
        raise GraphError(f"invalid node key {key!r} (allowed: {KEY_PATTERN})")
    if type(generation) is not int or generation < 0:
        raise GraphError(f"invalid generation {generation!r}")
    return f"{key}.g{generation}"


def split_id(node_id: str) -> tuple[str, int]:
    """Return ``(key, generation)`` of an SSA id, or raise :class:`GraphError`."""
    m = _ID_RE.match(node_id) if isinstance(node_id, str) else None
    if m is None:
        raise GraphError(f"not a node id: {node_id!r}")
    return m.group("key"), int(m.group("gen"))


def is_node_id(text: str) -> bool:
    """Return True iff ``text`` is syntactically an SSA id (``key.g<gen>``)."""
    return isinstance(text, str) and _ID_RE.match(text) is not None


def natural_sort_key(text: str) -> tuple:
    """Return a key ordering embedded ASCII digit runs numerically.

    Text chunks sit at even positions and integers at odd positions, so equal positions
    always compare equal types.  ``"solver_2" < "solver_10"``; ``"x02"`` and ``"x2"`` tie
    (callers append the raw string to break such ties).
    """
    if not isinstance(text, str):
        raise TypeError("natural_sort_key expects a str")
    chunks = _DIGITS.split(text)
    return tuple(int(c) if i % 2 else c for i, c in enumerate(chunks))


def _check_key(key: Any, what: str) -> str:
    if not isinstance(key, str) or not _KEY_RE.match(key):
        raise GraphError(f"invalid {what} {key!r} (allowed: {KEY_PATTERN})")
    return key


def _check_kind(kind: Any) -> str:
    if not isinstance(kind, str) or not kind:
        raise GraphError(f"node kind must be a non-empty str, got {kind!r}")
    return kind


def _tuple_of_str(values: Any, what: str) -> tuple[str, ...]:
    if isinstance(values, str):
        raise GraphError(f"{what} must be a sequence of str, not a str")
    try:
        out = tuple(values)
    except TypeError as exc:
        raise GraphError(f"{what} must be a sequence of str") from exc
    for v in out:
        if not isinstance(v, str):
            raise GraphError(f"{what} entries must be str, got {v!r}")
    if len(set(out)) != len(out):
        raise GraphError(f"duplicate entries in {what}: {out}")
    return out


@dataclass(frozen=True)
class NodeSpec:
    """Declaration of one node to create.

    ``key`` -- lineage label (id becomes ``key.g<gen>``); ``kind`` -- executor registry key;
    ``inputs`` -- node ids or keys (see module docstring); ``params`` -- canonical dict handed
    to the executor as ``ctx.params``; ``allow_failed_inputs`` -- when True the node runs once
    every input is settled and receives failed-input records for failed/removed/blocked
    inputs (default False: fail-closed).
    """

    key: str
    kind: str
    inputs: tuple[str, ...] = ()
    params: Mapping[str, Any] = field(default_factory=dict)
    allow_failed_inputs: bool = False

    def __post_init__(self) -> None:
        _check_key(self.key, "node key")
        _check_kind(self.kind)
        object.__setattr__(self, "inputs", _tuple_of_str(self.inputs, "inputs"))
        if not isinstance(self.params, Mapping):
            raise GraphError("params must be a mapping")
        if type(self.allow_failed_inputs) is not bool:
            raise GraphError("allow_failed_inputs must be a bool")

    def to_dict(self) -> dict:
        """Return the canonical spec record logged in ``RUN_STARTED``/``NODE_COMPLETED``."""
        return {
            "type": "node",
            "key": self.key,
            "kind": self.kind,
            "inputs": list(self.inputs),
            "params": as_tree(dict(self.params)),
            "allow_failed_inputs": self.allow_failed_inputs,
        }


@dataclass(frozen=True)
class JoinSpec:
    """Declaration of a fan-in node materialized at quiescence.

    When no node is ready, every pending join whose ``join_keys`` are not themselves
    pending joins is materialized as node ``key.g<gen>`` with inputs = the latest node of
    each join key (keys with no node are listed as ``missing``).  A join with missing keys
    and ``allow_failed_inputs=False`` fails immediately (fail-closed).  Because the
    materialization waits for quiescence, every lineage contributes its *final*
    generation.
    """

    key: str
    kind: str
    join_keys: tuple[str, ...]
    params: Mapping[str, Any] = field(default_factory=dict)
    allow_failed_inputs: bool = False

    def __post_init__(self) -> None:
        _check_key(self.key, "join key")
        _check_kind(self.kind)
        keys = _tuple_of_str(self.join_keys, "join_keys")
        if not keys:
            raise GraphError("a join needs at least one join key")
        for k in keys:
            _check_key(k, "join_keys entry")
        if self.key in keys:
            raise GraphError(f"join {self.key!r} cannot join its own key")
        object.__setattr__(self, "join_keys", keys)
        if not isinstance(self.params, Mapping):
            raise GraphError("params must be a mapping")
        if type(self.allow_failed_inputs) is not bool:
            raise GraphError("allow_failed_inputs must be a bool")

    def to_dict(self) -> dict:
        """Return the canonical spec record logged in ``RUN_STARTED``/``NODE_COMPLETED``."""
        return {
            "type": "join",
            "key": self.key,
            "kind": self.kind,
            "join_keys": list(self.join_keys),
            "params": as_tree(dict(self.params)),
            "allow_failed_inputs": self.allow_failed_inputs,
        }


def spec_from_dict(data: Mapping[str, Any]) -> NodeSpec | JoinSpec:
    """Rebuild a :class:`NodeSpec`/:class:`JoinSpec` from its :meth:`to_dict` record.

    ``params`` are kept as the logged tree (no codec decoding), so re-logging is verbatim.
    """
    kind = data.get("type")
    if kind == "node":
        return NodeSpec(
            key=data["key"],
            kind=data["kind"],
            inputs=tuple(data.get("inputs", ())),
            params=data.get("params", {}),
            allow_failed_inputs=bool(data.get("allow_failed_inputs", False)),
        )
    if kind == "join":
        return JoinSpec(
            key=data["key"],
            kind=data["kind"],
            join_keys=tuple(data["join_keys"]),
            params=data.get("params", {}),
            allow_failed_inputs=bool(data.get("allow_failed_inputs", False)),
        )
    raise GraphError(f"unknown spec record type {kind!r}")


@dataclass
class NodeRecord:
    """The folded state of one node.  Mutated only by :meth:`Graph.apply`.

    ``output``/``params`` are canonical trees; ``added`` lists the ids this node created;
    ``added_specs`` are the spec records it returned; ``origin`` says how the node settled
    (``"executed"``, ``"pinned_replay"``, ``"pinned_copy"``, ``"replaced"``,
    ``"counterfactual"``, ``"runner"``); ``source_origin`` is, for a pinned copy, the origin
    of the settlement it copies (followed through chains of counterfactuals);
    ``attempts`` counts ``NODE_STARTED`` events (executor invocations); ``last_attempt``
    is the attempt number the last invocation was shown as ``ctx.attempt`` (for a settled
    node: the attempt it settled on; a counterfactual's pinned replay shows the source's
    settled attempt, so it can exceed ``attempts``); ``seed`` is the run seed the last
    attempt's :meth:`~jepadag.activities.Context.rng` streams were keyed by; ``cost`` is
    the billed cost (fresh activities only).
    """

    id: str
    key: str
    kind: str
    generation: int
    inputs: tuple[str, ...]
    params: dict
    allow_failed_inputs: bool
    creator: str | None
    join: dict | None
    state: str = NodeState.CREATED
    output: dict | None = None
    error: dict | None = None
    origin: str | None = None
    added: list[str] = field(default_factory=list)
    added_specs: list[dict] = field(default_factory=list)
    attempts: int = 0
    last_attempt: int | None = None
    pinned_executions: int = 0
    failures: int = 0
    fresh_calls: int = 0
    replayed_calls: int = 0
    pinned_activities: int = 0
    cost: float = 0.0
    seed: Any = None
    source_origin: str | None = None

    def creation_tree(self) -> dict:
        """Return the canonical record of how this node was created (compared by
        counterfactual pinning)."""
        return {
            "key": self.key,
            "kind": self.kind,
            "generation": self.generation,
            "inputs": list(self.inputs),
            "params": self.params,
            "allow_failed_inputs": self.allow_failed_inputs,
            "creator": self.creator,
            "join": self.join,
        }


@dataclass
class JoinRecord:
    """A declared join and, once materialized, the id of its node."""

    key: str
    kind: str
    join_keys: tuple[str, ...]
    params: dict
    allow_failed_inputs: bool
    creator: str | None
    node_id: str | None = None

    def tree(self) -> list:
        """Return a canonical list representation (used by the structural hash)."""
        return [
            self.key,
            self.kind,
            list(self.join_keys),
            self.params,
            self.allow_failed_inputs,
            self.creator,
            self.node_id,
        ]


class Graph:
    """A run's graph, rebuilt purely by folding its events (:meth:`replay`).

    Public state (read-only by convention): ``run_id``, ``run_info`` (``RUN_STARTED``
    payload), ``completion`` (``RUN_COMPLETED`` payload or ``None``), ``aborted``
    (``RUN_ABORTED`` payload or ``None``), ``nodes`` (id -> :class:`NodeRecord`, creation
    order), ``joins`` (key -> :class:`JoinRecord`), ``activities``
    (node id -> {activity key -> :class:`~jepadag.activities.ActivityRecord`}).
    """

    def __init__(self) -> None:
        self.run_id: str | None = None
        self.run_info: dict | None = None
        self.completion: dict | None = None
        self.aborted: dict | None = None
        self.nodes: dict[str, NodeRecord] = {}
        self.joins: dict[str, JoinRecord] = {}
        self.activities: dict[str, dict[str, ActivityRecord]] = {}
        self._by_key: dict[str, list[str]] = {}
        self._consumers: dict[str, list[str]] = {}
        self._events_applied = 0
        # dispatch-order key per node, and the ids currently in state "created"
        self._order_keys: dict[str, tuple] = {}
        self._open: set[str] = set()
        # Incremental derived state.  Invariant: every node whose blocked/ready status may
        # differ from the stored sets is in ``_dirty``; ``_refresh`` re-evaluates dirty nodes
        # in generation order (inputs before consumers).  ``_ready_heap`` holds
        # (order key, id) for ready nodes and is cleaned lazily.
        self._dirty: set[str] = set()
        self._blocked_set: set[str] = set()
        self._ready_set: set[str] = set()
        self._ready_heap: list[tuple[tuple, str]] = []

    # ------------------------------------------------------------------ folding
    @classmethod
    def replay(cls, events: Iterable[Event]) -> "Graph":
        """Fold ``events`` (one run, seq order) into a fresh graph.  Calls no executor."""
        g = cls()
        for e in events:
            g.apply(e)
        return g

    @property
    def events_applied(self) -> int:
        """Number of events folded so far."""
        return self._events_applied

    def apply(self, e: Event) -> None:
        """Fold one event.  This is the only way a graph changes.

        Raises :class:`GraphError` (or a subclass) when the event contradicts the
        contract: events before ``RUN_STARTED`` or after the run closed, unknown types,
        SSA/acyclicity violations, starting a node that is not ready, settling a node
        twice, or an activity whose key is not its content address.
        """
        if self.run_id is None:
            self.run_id = e.run_id
        elif e.run_id != self.run_id:
            raise GraphError(f"event of run {e.run_id!r} folded into run {self.run_id!r}")
        t = e.type
        if t.startswith(EventType.EXT_PREFIX):
            self._events_applied += 1
            return
        if t not in EventType.ALL:
            raise GraphError(f"unknown event type {t!r}")
        if t == EventType.RUN_STARTED:
            if self.run_info is not None or self._events_applied:
                raise GraphError("RUN_STARTED must be the first and only start event")
            self.run_info = e.payload
        else:
            if self.run_info is None:
                raise GraphError(f"{t} before RUN_STARTED")
            if self.completion is not None or self.aborted is not None:
                raise GraphError(f"{t} after the run closed")
            handler = getattr(self, "_on_" + t.lower())
            handler(e)
        self._events_applied += 1

    def _node(self, node_id: str | None) -> NodeRecord:
        if node_id is None or node_id not in self.nodes:
            raise GraphError(f"event references unknown node {node_id!r}")
        return self.nodes[node_id]

    def _touch(self, node_id: str, *, deep: bool) -> None:
        """Mark a node whose state changed, and the consumers whose readiness may change
        (all dataflow descendants when blocked-ness can propagate), for re-evaluation."""
        self._dirty.add(node_id)
        stack = list(self._consumers.get(node_id, ()))
        seen: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            self._dirty.add(cur)
            if deep:
                stack.extend(self._consumers[cur])

    def _expected_generation(self, parents: Sequence[str]) -> int:
        return max((self.nodes[p].generation for p in parents), default=-1) + 1

    def _on_node_created(self, e: Event) -> None:
        p = e.payload
        key = _check_key(p.get("key"), "node key")
        kind = _check_kind(p.get("kind"))
        gen = p.get("generation")
        node_id = make_id(key, gen)
        if e.node_id != node_id:
            raise GraphError(f"NODE_CREATED node_id {e.node_id!r} != {node_id!r}")
        if node_id in self.nodes:
            raise WriteOnceError(f"node {node_id} created twice")
        inputs = _tuple_of_str(p.get("inputs", ()), "inputs")
        creator = p.get("creator")
        for parent in inputs + ((creator,) if creator is not None else ()):
            if parent not in self.nodes:
                raise GraphError(f"{node_id}: unknown parent {parent!r}")
        parents = inputs + ((creator,) if creator is not None else ())
        expected = self._expected_generation(parents)
        if parents and gen < expected:
            raise CycleError(
                f"{node_id}: generation {gen} does not climb above its parents "
                f"(needs {expected}); the edge could close a cycle"
            )
        if gen != expected:
            raise GraphError(f"{node_id}: generation {gen} violates the SSA rule (expected {expected})")
        join = p.get("join")
        if join is not None:
            jrec = self.joins.get(key)
            if jrec is None or jrec.node_id is not None:
                raise GraphError(f"{node_id}: materializes an undeclared or already materialized join")
            jrec.node_id = node_id
        elif key in self.joins:
            raise GraphError(f"key {key!r} is reserved by a declared join")
        params = p.get("params", {})
        if not isinstance(params, dict):
            raise GraphError(f"{node_id}: params must be an object")
        afi = p.get("allow_failed_inputs", False)
        if type(afi) is not bool:
            raise GraphError(f"{node_id}: allow_failed_inputs must be a bool")
        rec = NodeRecord(
            id=node_id,
            key=key,
            kind=kind,
            generation=gen,
            inputs=inputs,
            params=params,
            allow_failed_inputs=afi,
            creator=creator,
            join=join,
        )
        self.nodes[node_id] = rec
        self._order_keys[node_id] = (gen, self.natural_key(node_id))
        self._open.add(node_id)
        self._dirty.add(node_id)
        ids = self._by_key.setdefault(key, [])
        ids.append(node_id)
        ids.sort(key=lambda i: self.nodes[i].generation)
        self._consumers[node_id] = []
        for parent in inputs:
            self._consumers[parent].append(node_id)
        if creator is not None:
            self.nodes[creator].added.append(node_id)

    def _on_join_declared(self, e: Event) -> None:
        p = e.payload
        key = _check_key(p.get("key"), "join key")
        if key in self.joins:
            raise WriteOnceError(f"join {key!r} declared twice")
        if key in self._by_key:
            raise GraphError(f"join key {key!r} is already used by a node")
        creator = p.get("creator")
        if creator is not None and creator not in self.nodes:
            raise GraphError(f"join {key!r}: unknown creator {creator!r}")
        join_keys = _tuple_of_str(p.get("join_keys", ()), "join_keys")
        if not join_keys or key in join_keys:
            raise GraphError(f"join {key!r}: invalid join_keys {join_keys}")
        self.joins[key] = JoinRecord(
            key=key,
            kind=_check_kind(p.get("kind")),
            join_keys=join_keys,
            params=p.get("params", {}),
            allow_failed_inputs=bool(p.get("allow_failed_inputs", False)),
            creator=creator,
        )

    def _on_node_started(self, e: Event) -> None:
        rec = self._node(e.node_id)
        if rec.state != NodeState.CREATED:
            raise GraphError(f"{rec.id}: started in state {rec.state}")
        if not self.is_ready(rec.id):
            raise GraphError(f"{rec.id}: started before it was ready (fail-closed dispatch)")
        rec.state = NodeState.RUNNING
        self._open.discard(rec.id)
        self._touch(rec.id, deep=False)
        rec.attempts += 1
        attempt = e.payload.get("attempt")
        rec.last_attempt = attempt if type(attempt) is int and attempt >= 1 else None
        rec.seed = e.payload.get("seed")
        if e.payload.get("origin") == "pinned_replay":
            rec.pinned_executions += 1

    def _settle_check(self, rec: NodeRecord, origin: Any) -> None:
        if rec.state in (NodeState.COMPLETED, NodeState.FAILED, NodeState.REMOVED):
            raise WriteOnceError(f"{rec.id} settled twice (already {rec.state})")
        if origin in ("executed", "pinned_replay"):
            if rec.state != NodeState.RUNNING:
                raise GraphError(f"{rec.id}: {origin} settlement without NODE_STARTED")
        elif origin == "pinned_copy":
            if rec.state != NodeState.CREATED or not self.is_ready(rec.id):
                raise GraphError(f"{rec.id}: pinned copy settled before it was ready")
        elif origin in ("replaced", "counterfactual", "runner"):
            if rec.state != NodeState.CREATED:
                raise GraphError(f"{rec.id}: {origin} settlement while {rec.state}")
        else:
            raise GraphError(f"{rec.id}: unknown settlement origin {origin!r}")

    def _on_node_completed(self, e: Event) -> None:
        rec = self._node(e.node_id)
        p = e.payload
        origin = p.get("origin")
        self._settle_check(rec, origin)
        output = p.get("output")
        if not isinstance(output, dict):
            raise GraphError(f"{rec.id}: output must be an object")
        added = p.get("added", [])
        if not isinstance(added, list):
            raise GraphError(f"{rec.id}: added must be a list")
        was_blocked = rec.id in self._blocked_now()
        rec.state = NodeState.COMPLETED
        self._open.discard(rec.id)
        self._touch(rec.id, deep=was_blocked)
        rec.output = output
        rec.added_specs = added
        rec.origin = origin
        rec.source_origin = p.get("source_origin")

    def _on_node_failed(self, e: Event) -> None:
        rec = self._node(e.node_id)
        p = e.payload
        origin = p.get("origin")
        retry = p.get("retry", False) is True
        if rec.state in (NodeState.COMPLETED, NodeState.FAILED, NodeState.REMOVED):
            raise WriteOnceError(f"{rec.id} settled twice (already {rec.state})")
        if retry:
            if origin != "executed" or rec.state != NodeState.RUNNING:
                raise GraphError(f"{rec.id}: retry outside an executed attempt")
            rec.state = NodeState.CREATED
            self._open.add(rec.id)
            self._touch(rec.id, deep=False)
        else:
            self._settle_check(rec, origin)
            rec.state = NodeState.FAILED
            self._open.discard(rec.id)
            self._touch(rec.id, deep=True)
            rec.origin = origin
            rec.source_origin = p.get("source_origin")
        rec.error = p.get("error")
        rec.failures += 1

    def _on_node_removed(self, e: Event) -> None:
        rec = self._node(e.node_id)
        origin = e.payload.get("origin")
        if origin not in ("counterfactual", "pinned_copy"):
            raise GraphError(f"{rec.id}: unknown removal origin {origin!r}")
        if rec.state != NodeState.CREATED:
            raise WriteOnceError(f"{rec.id}: removed while {rec.state}")
        rec.state = NodeState.REMOVED
        self._open.discard(rec.id)
        self._touch(rec.id, deep=True)
        rec.origin = origin
        rec.error = {"type": None, "message": e.payload.get("reason", "removed"), "reason": "removed"}

    def _activity_from_payload(self, rec: NodeRecord, p: Mapping[str, Any], origin: str) -> ActivityRecord:
        kind = p.get("kind")
        if not isinstance(kind, str) or not kind:
            raise GraphError(f"{rec.id}: activity without kind")
        request, fp = p.get("request"), p.get("fingerprint")
        try:
            key = activity_key_tree(kind, request, fp)
        except SerializationError as exc:
            raise GraphError(f"{rec.id}: activity request is not canonical: {exc}") from exc
        if key != p.get("key"):
            raise GraphError(f"{rec.id}: activity key is not the content address of its request")
        cost = p.get("cost", 0.0)
        if type(cost) not in (int, float) or cost < 0:
            raise GraphError(f"{rec.id}: invalid activity cost {cost!r}")
        return ActivityRecord(
            key=key,
            kind=kind,
            request=request,
            result=p.get("result"),
            fingerprint=fp,
            cost=float(cost),
            origin=origin,
            source_run_id=p.get("origin_run_id") if origin == "pinned" else None,
            attempt=p.get("attempt"),
        )

    def _on_activity_recorded(self, e: Event) -> None:
        rec = self._node(e.node_id)
        if rec.state != NodeState.RUNNING:
            raise GraphError(f"{rec.id}: activity recorded outside an execution")
        act = self._activity_from_payload(rec, e.payload, "recorded")
        store = self.activities.setdefault(rec.id, {})
        if act.key in store:
            raise WriteOnceError(f"{rec.id}: activity {act.key[:16]} recorded twice")
        store[act.key] = act
        rec.fresh_calls += 1
        rec.cost += act.cost

    def _on_activity_replayed(self, e: Event) -> None:
        rec = self._node(e.node_id)
        if rec.state != NodeState.RUNNING:
            raise GraphError(f"{rec.id}: activity replayed outside an execution")
        key = e.payload.get("key")
        if key not in self.activities.get(rec.id, {}):
            raise GraphError(f"{rec.id}: replay of an unknown activity {key!r}")
        if e.payload.get("cost", 0.0) != 0.0:
            raise GraphError(f"{rec.id}: a replayed activity must cost 0")
        rec.replayed_calls += 1

    def _on_activity_pinned(self, e: Event) -> None:
        rec = self._node(e.node_id)
        if rec.state != NodeState.CREATED:
            raise GraphError(f"{rec.id}: pins must precede the node's execution")
        if e.payload.get("cost", 0.0) != 0.0:
            raise GraphError(f"{rec.id}: a pinned activity must cost 0")
        payload = dict(e.payload)
        payload["cost"] = 0.0
        act = self._activity_from_payload(rec, payload, "pinned")
        store = self.activities.setdefault(rec.id, {})
        if act.key in store:
            raise WriteOnceError(f"{rec.id}: activity {act.key[:16]} pinned twice")
        store[act.key] = act
        rec.pinned_activities += 1

    def _on_run_completed(self, e: Event) -> None:
        self.completion = e.payload

    def _on_run_aborted(self, e: Event) -> None:
        self.aborted = e.payload

    # ------------------------------------------------------------------ ordering
    def natural_key(self, node_id: str) -> tuple:
        """Return ``(natural_sort_key(key), generation, node_id)`` for any SSA id."""
        key, gen = split_id(node_id)
        return (natural_sort_key(key), gen, node_id)

    def _order_key(self, node_id: str) -> tuple:
        key = self._order_keys.get(node_id)
        if key is None:
            key = (split_id(node_id)[1], self.natural_key(node_id))
        return key

    def _order(self, ids: Iterable[str]) -> list[str]:
        return sorted(ids, key=self._order_key)

    def latest(self, key: str) -> str | None:
        """Return the id of the highest generation of ``key``, or ``None``."""
        ids = self._by_key.get(key)
        return ids[-1] if ids else None

    def generations(self, key: str) -> list[str]:
        """Return every id of ``key`` in increasing generation."""
        return list(self._by_key.get(key, ()))

    # ------------------------------------------------------------------ lineage
    def consumers(self, node_id: str) -> list[str]:
        """Return the direct dataflow consumers of ``node_id`` (creation order)."""
        self._node(node_id)
        return list(self._consumers[node_id])

    def parents(self, node_id: str) -> tuple[str, ...]:
        """Return the node's inputs followed by its creator (if any)."""
        rec = self._node(node_id)
        return rec.inputs + ((rec.creator,) if rec.creator is not None else ())

    def ancestors(self, node_id: str) -> set[str]:
        """Return every node reachable backwards over input and creator edges."""
        seen: set[str] = set()
        stack = list(self.parents(node_id))
        while stack:
            cur = stack.pop()
            if cur not in seen:
                seen.add(cur)
                stack.extend(self.parents(cur))
        return seen

    def descendants(self, node_id: str) -> set[str]:
        """Return every node reachable forwards over dataflow and creation edges."""
        self._node(node_id)
        seen: set[str] = set()
        stack = list(self._consumers[node_id]) + list(self.nodes[node_id].added)
        while stack:
            cur = stack.pop()
            if cur not in seen:
                seen.add(cur)
                stack.extend(self._consumers[cur])
                stack.extend(self.nodes[cur].added)
        return seen

    def cone(self, node_ids: Iterable[str]) -> set[str]:
        """Return ``set(node_ids)`` united with all their descendants."""
        out: set[str] = set()
        for nid in node_ids:
            self._node(nid)
            out.add(nid)
            out |= self.descendants(nid)
        return out

    def sinks(self) -> list[str]:
        """Return nodes with no dataflow consumers and no created nodes, in dispatch order."""
        return self._order(
            n for n, r in self.nodes.items() if not self._consumers[n] and not r.added
        )

    # ------------------------------------------------------------------ readiness
    def _refresh(self) -> None:
        """Re-evaluate blocked and ready status of every dirty node (generation order)."""
        if not self._dirty:
            return
        dirty = sorted(self._dirty, key=self._order_key)
        self._dirty.clear()
        nodes = self.nodes
        for nid in dirty:
            rec = nodes[nid]
            blocked = rec.state == NodeState.CREATED and not rec.allow_failed_inputs and any(
                nodes[i].state in NodeState.SETTLED_FAILURES or i in self._blocked_set for i in rec.inputs
            )
            if blocked:
                self._blocked_set.add(nid)
            else:
                self._blocked_set.discard(nid)
        for nid in dirty:
            if nodes[nid].state == NodeState.CREATED and self.is_ready(nid):
                if nid not in self._ready_set:
                    self._ready_set.add(nid)
                    heapq.heappush(self._ready_heap, (self._order_key(nid), nid))
            else:
                self._ready_set.discard(nid)

    def _blocked_now(self) -> set[str]:
        self._refresh()
        return self._blocked_set

    def is_blocked(self, node_id: str) -> bool:
        """True iff the node can never run: it is fail-closed and an input failed, was
        removed, or is itself blocked."""
        self._node(node_id)
        return node_id in self._blocked_now()

    def is_settled(self, node_id: str) -> bool:
        """True iff the node completed, failed, was removed, or is blocked."""
        rec = self._node(node_id)
        return rec.state in (NodeState.COMPLETED, NodeState.FAILED, NodeState.REMOVED) or (
            node_id in self._blocked_now()
        )

    def is_ready(self, node_id: str) -> bool:
        """True iff the node is ``created`` and may be dispatched now (see module doc)."""
        rec = self._node(node_id)
        if rec.state != NodeState.CREATED or node_id in self._blocked_now():
            return False
        states = [self.nodes[i].state for i in rec.inputs]
        if all(s == NodeState.COMPLETED for s in states):
            return True
        if not rec.allow_failed_inputs:
            return False
        return all(self.is_settled(i) for i in rec.inputs)

    def state_of(self, node_id: str) -> str:
        """Return the stored state, or ``ready``/``blocked``/``waiting`` for created nodes."""
        rec = self._node(node_id)
        if rec.state != NodeState.CREATED:
            return rec.state
        if node_id in self._blocked_now():
            return NodeState.BLOCKED
        return NodeState.READY if self.is_ready(node_id) else NodeState.WAITING

    def ready(self) -> list[str]:
        """Return the dispatchable nodes ordered by ``(generation, natural_key)``."""
        self._refresh()
        return self._order(self._ready_set)

    def next_ready(self) -> str | None:
        """Return the first node of :meth:`ready`, or ``None`` if nothing is ready.

        Readiness is maintained incrementally: only nodes whose own state or an input's state
        changed are re-evaluated, so dispatch does not rescan the whole graph.
        """
        self._refresh()
        heap = self._ready_heap
        while heap:
            nid = heap[0][1]
            if nid in self._ready_set:
                return nid
            heapq.heappop(heap)
        return None

    def blocked(self) -> list[str]:
        """Return the blocked nodes in dispatch order."""
        return self._order(self._blocked_now())

    def pending_joins(self) -> list[JoinRecord]:
        """Return declared, unmaterialized joins ordered by natural key."""
        pending = [j for j in self.joins.values() if j.node_id is None]
        return sorted(pending, key=lambda j: (natural_sort_key(j.key), j.key))

    # ------------------------------------------------------------------ inputs
    def _failure_record(self, inp: str) -> dict:
        r = self.nodes[inp]
        if r.state == NodeState.FAILED:
            err = r.error or {}
            return failed_input_record(
                inp, "failed", str(err.get("reason") or "failed"), str(err.get("message", "")),
                err.get("type"),
            )
        if r.state == NodeState.REMOVED:
            return failed_input_record(inp, "removed", "removed", "removed by counterfactual")
        if inp in self._blocked_now():
            culprits = self._culprits(inp)
            chain = [inp]
            cur = culprits[0]
            while True:  # follow first culprits down to a failed/removed root (generations fall)
                chain.append(cur)
                if self.nodes[cur].state in NodeState.SETTLED_FAILURES:
                    break
                cur = self._culprits(cur)[0]
            root = self.nodes[cur]
            err = root.error or {}
            default = "removed" if root.state == NodeState.REMOVED else "failed"
            reason = str(err.get("reason") or default)
            detail = (
                f"blocked by {culprits}; root cause {root.id} {root.state} ({reason}) "
                f"via {' <- '.join(chain)}"
            )
            return failed_input_record(inp, "blocked", reason, detail, err.get("type"))
        raise GraphError(f"input {inp} is not settled")

    def _culprits(self, node_id: str) -> list[str]:
        """The inputs of a blocked node that failed, were removed or are blocked (declared
        order; never empty for a blocked node)."""
        blocked = self._blocked_now()
        return [
            i for i in self.nodes[node_id].inputs
            if self.nodes[i].state in NodeState.SETTLED_FAILURES or i in blocked
        ]

    def inputs_of(
        self,
        node_id: str,
        *,
        include: Iterable[str] | None = None,
        excluded: str = "omit",
        decoded: bool = True,
    ) -> dict[str, Any]:
        """Return ``{input_id: output}`` for ``node_id`` in declared input order.

        Completed inputs map to a fresh copy of their output (codec envelopes decoded when
        ``decoded``); failed/removed/blocked inputs map to failed-input records.  With
        ``include``, inputs outside it are omitted (``excluded="omit"``) or given a
        failed-input record with reason ``"removed"`` (``excluded="sentinel"``).  Raises
        :class:`GraphError` if a requested input is not settled.
        """
        if excluded not in ("omit", "sentinel"):
            raise ValueError("excluded must be 'omit' or 'sentinel'")
        rec = self._node(node_id)
        keep = None if include is None else set(include)
        out: dict[str, Any] = {}
        for inp in rec.inputs:
            if keep is not None and inp not in keep:
                if excluded == "sentinel":
                    out[inp] = failed_input_record(inp, "removed", "removed", "excluded from coalition")
                continue
            r = self.nodes[inp]
            if r.state == NodeState.COMPLETED:
                out[inp] = decode(r.output) if decoded else copy.deepcopy(r.output)
            else:
                out[inp] = self._failure_record(inp)
        return out

    # ------------------------------------------------------------------ batch planning
    def plan_batch(
        self, specs: Sequence[NodeSpec | JoinSpec], creator: str | None = None
    ) -> list[tuple[str, str | None, dict]]:
        """Resolve a batch of specs against the current graph without mutating it.

        Returns ``[(event_type, node_id, payload), ...]`` -- ``NODE_CREATED`` events in a
        valid dependency order followed by ``JOIN_DECLARED`` events -- ready to be logged.
        Raises :class:`GraphError` for unknown inputs, duplicate keys, keys reserved by
        joins, id collisions (:class:`WriteOnceError`) and cyclic sibling references
        (:class:`CycleError`).
        """
        if creator is not None:
            self._node(creator)
        nodes = [s for s in specs if isinstance(s, NodeSpec)]
        joins = [s for s in specs if isinstance(s, JoinSpec)]
        if len(nodes) + len(joins) != len(specs):
            raise GraphError("a batch may only contain NodeSpec and JoinSpec objects")
        keys = [s.key for s in specs]
        if len(set(keys)) != len(keys):
            raise GraphError(f"duplicate keys in one batch: {sorted(keys)}")
        sibling = {s.key for s in nodes}
        pending_join_keys = {j.key for j in self.joins.values() if j.node_id is None}
        for s in nodes:
            if s.key in self.joins:
                raise GraphError(f"key {s.key!r} is reserved by a declared join")
        for j in joins:
            if j.key in self.joins or j.key in self._by_key or j.key in sibling:
                raise GraphError(f"join key {j.key!r} is already in use")
        placed: dict[str, tuple[str, int]] = {}
        planned_gen: dict[str, int] = {}
        actions: list[tuple[str, str | None, dict]] = []
        todo = list(nodes)
        while todo:
            progressed = False
            for spec in list(todo):
                parents: list[str] = []
                ready = True
                for inp in spec.inputs:
                    if is_node_id(inp):
                        if inp in self.nodes:
                            parents.append(inp)
                            continue
                        ref_key = split_id(inp)[0]
                        if ref_key not in sibling:
                            raise GraphError(f"{spec.key}: unknown input id {inp!r}")
                        if ref_key not in placed:
                            ready = False
                            break
                        if placed[ref_key][0] != inp:
                            raise GraphError(
                                f"{spec.key}: input {inp!r} names sibling {ref_key!r}, which "
                                f"is created as {placed[ref_key][0]!r}"
                            )
                        parents.append(inp)
                    elif inp in sibling:
                        if inp not in placed:
                            ready = False
                            break
                        parents.append(placed[inp][0])
                    else:
                        _check_key(inp, "input key")
                        if inp in pending_join_keys:
                            raise GraphError(
                                f"{spec.key}: input {inp!r} is a pending join; consume it "
                                "through a JoinSpec"
                            )
                        latest = self.latest(inp)
                        if latest is None:
                            raise GraphError(f"{spec.key}: unknown input key {inp!r}")
                        parents.append(latest)
                if not ready:
                    continue
                if len(set(parents)) != len(parents):
                    raise GraphError(f"{spec.key}: inputs resolve to duplicate ids {parents}")
                gens = [self.nodes[p].generation if p in self.nodes else planned_gen[p] for p in parents]
                if creator is not None:
                    gens.append(self.nodes[creator].generation)
                gen = max(gens, default=-1) + 1
                node_id = make_id(spec.key, gen)
                if node_id in self.nodes:
                    raise WriteOnceError(f"node {node_id} already exists")
                placed[spec.key] = (node_id, gen)
                planned_gen[node_id] = gen
                actions.append(
                    (
                        EventType.NODE_CREATED,
                        node_id,
                        {
                            "key": spec.key,
                            "kind": spec.kind,
                            "generation": gen,
                            "inputs": parents,
                            "params": as_tree(dict(spec.params)),
                            "allow_failed_inputs": spec.allow_failed_inputs,
                            "creator": creator,
                            "join": None,
                        },
                    )
                )
                todo.remove(spec)
                progressed = True
            if not progressed:
                raise CycleError(
                    "cyclic sibling references among specs "
                    f"{[s.key for s in todo]} (use explicit ids for older generations)"
                )
        for j in joins:
            actions.append(
                (
                    EventType.JOIN_DECLARED,
                    creator,
                    {
                        "key": j.key,
                        "kind": j.kind,
                        "join_keys": list(j.join_keys),
                        "params": as_tree(dict(j.params)),
                        "allow_failed_inputs": j.allow_failed_inputs,
                        "creator": creator,
                    },
                )
            )
        return actions

    def materializable_joins(self) -> list[JoinRecord]:
        """Return pending joins none of whose join keys is itself a pending join.

        Raises :class:`CycleError` if joins are pending but every one waits on another.
        """
        pending = self.pending_joins()
        keys = {j.key for j in pending}
        out = [j for j in pending if not keys.intersection(j.join_keys)]
        if pending and not out:
            raise CycleError(f"pending joins wait on each other: {sorted(keys)}")
        return out

    def plan_join(self, join: JoinRecord) -> tuple[str, str, dict]:
        """Return the ``NODE_CREATED`` action materializing ``join`` now.

        Inputs are the latest node of each join key, in join-key order; keys without any
        node are listed under ``join.missing``.
        """
        inputs = [self.latest(k) for k in join.join_keys]
        present = [i for i in inputs if i is not None]
        missing = [k for k, i in zip(join.join_keys, inputs, strict=True) if i is None]
        parents = present + ([join.creator] if join.creator is not None else [])
        gen = self._expected_generation(parents)
        node_id = make_id(join.key, gen)
        if node_id in self.nodes:
            raise WriteOnceError(f"node {node_id} already exists")
        return (
            EventType.NODE_CREATED,
            node_id,
            {
                "key": join.key,
                "kind": join.kind,
                "generation": gen,
                "inputs": present,
                "params": join.params,
                "allow_failed_inputs": join.allow_failed_inputs,
                "creator": join.creator,
                "join": {"keys": list(join.join_keys), "missing": missing},
            },
        )

    # ------------------------------------------------------------------ results
    @property
    def terminal_id(self) -> str | None:
        """The terminal node recorded in ``RUN_COMPLETED`` (``None`` before completion)."""
        return None if self.completion is None else self.completion.get("terminal_id")

    @property
    def status(self) -> str:
        """``"running"``, ``"aborted"``, or the status recorded in ``RUN_COMPLETED``."""
        if self.aborted is not None:
            return "aborted"
        if self.completion is None:
            return "running"
        return str(self.completion.get("status"))

    def outputs(self) -> dict[str, dict]:
        """Return ``{node_id: output_tree}`` for every completed node (dispatch order)."""
        return {
            n: copy.deepcopy(self.nodes[n].output)
            for n in self._order(self.nodes)
            if self.nodes[n].state == NodeState.COMPLETED
        }

    def billed_cost(self, node_id: str | None = None) -> float:
        """Return the billed cost of one node or of the run: the sum of ``cost`` over
        ``ACTIVITY_RECORDED`` events only (replays and pins are never billed)."""
        if node_id is not None:
            return self._node(node_id).cost
        return sum(self.nodes[n].cost for n in self._order(self.nodes))

    # ------------------------------------------------------------------ hashes (J5)
    def structural_hash(self) -> str:
        """SHA-256 over every node's identity, wiring, params, state, attempt counts and
        execution seed, and every join declaration (run-level status/terminal excluded)."""
        nodes = [
            [
                n,
                r.kind,
                r.generation,
                list(r.inputs),
                r.creator,
                r.params,
                r.allow_failed_inputs,
                r.join,
                r.state,
                r.attempts,
                r.failures,
                list(r.added),
                r.seed,
            ]
            for n, r in ((i, self.nodes[i]) for i in self._order(self.nodes))
        ]
        joins = [j.tree() for j in sorted(self.joins.values(), key=lambda j: (natural_sort_key(j.key), j.key))]
        return tree_sha256({"nodes": nodes, "joins": joins})

    def output_hash(self) -> str:
        """SHA-256 over every node's canonical output, error, settlement origin (and copied
        origin) and the spec records it added."""
        rows = [
            [n, r.state, r.origin, r.source_origin, r.output, r.error, r.added_specs]
            for n, r in ((i, self.nodes[i]) for i in self._order(self.nodes))
        ]
        return tree_sha256(rows)

    def activity_hash(self) -> str:
        """SHA-256 over every node's activity records (key, kind, request, result,
        fingerprint, cost, origin) and its fresh/replayed/pinned counters."""
        rows = []
        for n in self._order(self.nodes):
            r = self.nodes[n]
            acts = self.activities.get(n, {})
            rows.append(
                [
                    n,
                    [
                        [a.key, a.kind, a.request, a.result, a.fingerprint, a.cost, a.origin, a.source_run_id]
                        for a in (acts[k] for k in sorted(acts))
                    ],
                    r.fresh_calls,
                    r.replayed_calls,
                    r.pinned_activities,
                    r.pinned_executions,
                ]
            )
        return tree_sha256(rows)

    def hashes(self) -> dict[str, str]:
        """Return ``{"structural": ..., "output": ..., "activity": ...}``."""
        return {
            "structural": self.structural_hash(),
            "output": self.output_hash(),
            "activity": self.activity_hash(),
        }

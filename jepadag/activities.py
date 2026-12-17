"""Content-addressed activities and the executor :class:`Context` (invariants J4, J8).

An *activity* is one nondeterministic or costly sub-step of an executor: a model call, a
retrieval, a world-model rollout.  Executors never perform such steps directly; they call

    ctx.record(kind, request, fn, *, fingerprint=None, cost=0.0, effect=None, numerics=None)

and receive the step's result.  The contract:

* **Content address.**  ``key = sha256(canonical({"kind", "request", "fingerprint"}))``
  (:func:`activity_key`).  The executor does not choose keys, so a changed request can never
  replay a stale result (DYNDAG's executor-chosen keys such as ``"draft_rev1"`` can).
* **Scope.**  Activities are addressed by ``(node_id, key)``.  Two lineages that issue
  byte-identical stochastic requests do not silently share one sample.  Within one node,
  identical content *is* the same activity: put a sample index (or ``ctx.attempt``, to
  get a fresh sample on retry) in the request when distinct draws are wanted.
* **Replay is free.**  If the key is already known to the node (recorded on an earlier
  attempt, earlier in the same execution, or pinned by a counterfactual) ``fn`` is *not*
  called; an ``ACTIVITY_REPLAYED`` event with ``cost`` 0 is logged and never billed.
  Otherwise ``fn()`` is called exactly once and an ``ACTIVITY_RECORDED`` event carries
  request, result, fingerprint and ``cost``.
* **Replay-exact values.**  ``record`` returns the canonical round trip of the result (the
  value a replay will see), never the raw object.
* **Sealed stores.**  A counterfactual re-executes non-descendant nodes against a *sealed*
  store: any request that is not pinned raises :class:`UnpinnedActivityError` instead of
  calling out.
* **Effect declaration.**  ``effect`` is one of :data:`EFFECTS` -- ``"pure"``,
  ``"deterministic"``, ``"stochastic"``, ``"stateful"`` (reads or writes state outside the
  request), ``"actuating"`` (acts on the world), ``"irreproducible"`` (a human, a robot, a
  hosted model that may have changed) -- or ``None`` (undeclared).  It is a *declaration*
  by the executor or by the context's ``default_effects`` table (per activity kind); this
  module does not check that it is true.  It is logged on the activity and covered by the
  activity hash, and it is **not** part of the content address.
  :data:`NON_REEXECUTABLE_EFFECTS` names the effects whose re-execution is not a fresh
  draw of the same thing.
* **Guard.**  A context built with ``guard=`` calls ``guard(activity_kind, effect,
  node_id)`` on every *miss*, before ``fn`` runs and never on a replay.  The guard may
  raise :class:`EffectRefused`; the context then also stores the exception on
  ``ctx.refused``, so whoever built the context can fail closed even if the executor
  catches the exception.  This module provides the hook only; which effects are refused
  when is the guard's policy.
* **Numerics profile.**  ``numerics`` is a canonical value describing how the result was
  computed (threads, device, kernel, batch composition).  It is logged on the activity and
  covered by the activity hash, and it is **not** part of the content address, so a pin
  is found by identity (kind, request, fingerprint) whatever numerics produced it.
  Nothing in this module compares numerics profiles.
* **Versioned state.**  :meth:`Context.read_state` and :meth:`Context.write_state` read
  and write a versioned store (:mod:`jepadag.state`).  Each is an ordinary activity whose
  request names the store and the exact version -- the one in ``state_binding`` (what the
  run bound at its start) or the one passed as ``at=``.  A pinned access replays without
  any store.  A miss is answered by the ``state=`` session (the runner passes the one of
  its state registry); without a session it raises :class:`StateUnavailable`.  This
  module knows nothing else about stores.
* **Write-through.**  A context built with ``sink=`` hands each ``ACTIVITY_RECORDED`` /
  ``ACTIVITY_REPLAYED`` event to ``sink(type, payload)`` before :meth:`Context.record`
  returns the result to the executor, instead of buffering it in ``ctx.events``.  An
  activity whose result the executor has seen has therefore already been handed to the
  sink, whatever interrupts the executor afterwards.  Durability is the sink's business
  (this module does not fsync).  If ``fn`` itself has completed a side effect and the
  process dies before the sink call returns, nothing is recorded: the hook narrows that
  window to one activity, it does not close it.  Without ``sink`` events are buffered in
  ``ctx.events`` exactly as before; the event order is the same either way.

:class:`Context` also exposes the node's ``inputs`` (``{input_node_id: output_dict}``, in
declared order), ``params``, ``attempt``, ``run_seed`` and :meth:`Context.rng`.  Nodes that
declare ``allow_failed_inputs=True`` receive a *failed-input record* (see
:func:`failed_input_record`) in place of each input that failed, was removed by a
counterfactual, or was blocked; :func:`is_failed_input` recognises it.
"""

from __future__ import annotations

import math
import random
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Mapping

from .canonical import as_tree, decode, dumps_tree, to_canonical, tree_sha256
from .determinism import rng_for, rng_for_address
from .log import EventType

__all__ = [
    "FAILED_INPUT_KEY",
    "failed_input_record",
    "is_failed_input",
    "activity_key",
    "activity_key_tree",
    "ActivityRecord",
    "ActivityStore",
    "ActivityError",
    "ActivityConflict",
    "ContextClosed",
    "UnpinnedActivityError",
    "EFFECTS",
    "NON_REEXECUTABLE_EFFECTS",
    "EffectRefused",
    "Context",
]
# ``StateUnavailable`` is public but exported by ``jepadag.state`` (``jepadag.__init__``
# re-exports exactly this module's ``__all__``, and the state layer is imported explicitly).

#: Marker key of a failed-input record.  Executor outputs may not contain it at top level.
FAILED_INPUT_KEY = "__jepadag_failed_input__"


#: Activity kinds of versioned-state accesses (:meth:`Context.read_state` /
#: :meth:`Context.write_state`).
STATE_READ_KIND = "state.read"
STATE_WRITE_KIND = "state.write"

#: Every effect an activity may declare (``None`` means undeclared).
EFFECTS = ("pure", "deterministic", "stochastic", "stateful", "actuating", "irreproducible")

#: Effects whose re-execution is not a fresh draw of the same activity: it reads or
#: mutates outside state, acts on the world, or cannot be reproduced at all.
NON_REEXECUTABLE_EFFECTS = frozenset({"stateful", "actuating", "irreproducible"})


def _check_effect(effect: Any, what: str = "effect") -> str | None:
    if effect is None:
        return None
    if not isinstance(effect, str) or effect not in EFFECTS:
        raise ValueError(f"{what} must be None or one of {EFFECTS}, got {effect!r}")
    return effect


def failed_input_record(
    node_id: str,
    state: str,
    reason: str,
    detail: str = "",
    error_type: str | None = None,
) -> dict:
    """Return the record an ``allow_failed_inputs`` node receives for an unsettled input.

    Fields: ``FAILED_INPUT_KEY: True``, ``node_id``, ``state`` (``"failed"``,
    ``"removed"`` or ``"blocked"``), ``reason`` (a short code such as ``"failed"``,
    ``"timed_out"``, ``"removed"`` or an executor's ``TerminalError`` reason -- suitable
    for a validity filter), ``detail`` (human-readable) and ``error_type`` (exception
    class name or ``None``).  For a *blocked* input the graph reports the root cause: the
    reason and error type of the failed or removed node reached by following first
    culprits upstream, with the full chain in ``detail``.
    """
    return {
        FAILED_INPUT_KEY: True,
        "node_id": node_id,
        "state": state,
        "reason": reason,
        "detail": detail,
        "error_type": error_type,
    }


def is_failed_input(value: Any) -> bool:
    """Return True iff ``value`` is a failed-input record."""
    return isinstance(value, dict) and value.get(FAILED_INPUT_KEY) is True


def activity_key_tree(kind: str, request_tree: Any, fingerprint_tree: Any) -> str:
    """Return the content address of an activity whose request/fingerprint are trees."""
    return tree_sha256({"kind": kind, "request": request_tree, "fingerprint": fingerprint_tree})


def activity_key(kind: str, request: Any, fingerprint: Any = None) -> str:
    """Return ``sha256(canonical({"kind": kind, "request": request,
    "fingerprint": fingerprint}))`` as hex.

    Raises :class:`~jepadag.canonical.SerializationError` for non-canonical values.
    """
    if not isinstance(kind, str) or not kind:
        raise ValueError("activity kind must be a non-empty str")
    fp = None if fingerprint is None else to_canonical(fingerprint)
    return activity_key_tree(kind, to_canonical(request), fp)


class ActivityError(RuntimeError):
    """Base class for activity-store failures."""


class ContextClosed(ActivityError):
    """:meth:`Context.record` was called after the context was closed (its executor had
    returned): nothing was recorded."""


class ActivityConflict(ActivityError):
    """Two records with the same content address disagree on their result."""


class UnpinnedActivityError(ActivityError):
    """A sealed store (counterfactual replay of a non-descendant) received a request that
    no pin answers.  The node is not a pure function of its inputs and pins."""

    def __init__(self, node_id: str, kind: str, key: str) -> None:
        super().__init__(
            f"node {node_id!r} requested activity kind={kind!r} key={key[:16]}... that is not "
            "pinned; a non-descendant must replay exactly its recorded activities"
        )
        self.node_id = node_id
        self.kind = kind
        self.key = key


class EffectRefused(ActivityError):
    """A guard refused to execute an activity because of its declared effect.

    Raised by the ``guard`` of a :class:`Context` on a miss, before the activity function
    runs.  ``node_id``, ``kind`` (the activity kind) and ``effect`` say what was refused.
    """

    def __init__(self, node_id: str, kind: str, effect: str | None, message: str | None = None) -> None:
        super().__init__(
            message
            or f"node {node_id!r}: activity kind={kind!r} with effect {effect!r} may not be executed here"
        )
        self.node_id = node_id
        self.kind = kind
        self.effect = effect


class StateUnavailable(ActivityError):
    """A versioned-state read or write was requested where no versioned store answers it:
    the context has no state session, or the store id is not registered or not bound.
    Nothing was read, written or recorded."""


@dataclass(frozen=True)
class ActivityRecord:
    """One recorded (or pinned) activity.  ``request``/``result``/``fingerprint`` are trees.

    ``cost`` is the cost billed when the activity was freshly executed; ``origin`` is
    ``"recorded"`` (executed in this run) or ``"pinned"`` (imported from ``source_run_id``).
    ``effect`` is the declared effect (one of :data:`EFFECTS`) or ``None``; ``numerics`` is
    the declared numerics profile (a tree) or ``None``; neither is part of ``key``.
    ``source_cost`` is, for a pinned record, the ``source_cost`` its pin event declares
    (what the activity cost where it was executed, as written by whoever pinned it), else
    ``None``.
    """

    key: str
    kind: str
    request: Any
    result: Any
    fingerprint: Any
    cost: float
    origin: str
    source_run_id: str | None = None
    attempt: int | None = None
    effect: str | None = None
    numerics: Any = None
    source_cost: float | None = None

    def recorded_payload(self) -> dict:
        """Return the ``ACTIVITY_RECORDED`` event payload for this record.

        ``effect`` and ``numerics`` appear only when set, so a record without them has
        the same payload bytes as one written before those fields existed.
        """
        payload = {
            "key": self.key,
            "kind": self.kind,
            "request": as_tree(self.request),
            "result": as_tree(self.result),
            "fingerprint": as_tree(self.fingerprint),
            "cost": self.cost,
            "attempt": self.attempt,
        }
        if self.effect is not None:
            payload["effect"] = self.effect
        if self.numerics is not None:
            payload["numerics"] = as_tree(self.numerics)
        return payload

    def same_content(self, other: "ActivityRecord") -> bool:
        """Return True iff key, kind, request, result and fingerprint are byte-identical."""
        return (
            self.key == other.key
            and self.kind == other.kind
            and dumps_tree([self.request, self.result, self.fingerprint])
            == dumps_tree([other.request, other.result, other.fingerprint])
        )


class ActivityStore:
    """Content-addressed, write-once store of :class:`ActivityRecord` for one node.

    ``sealed=True`` marks a store that may only replay: :meth:`Context.record` raises
    :class:`UnpinnedActivityError` for unknown keys instead of calling out.
    """

    def __init__(self, records: Iterable[ActivityRecord] = (), *, sealed: bool = False) -> None:
        self._records: dict[str, ActivityRecord] = {}
        self.sealed = bool(sealed)
        for record in records:
            self.put(record)

    def get(self, key: str) -> ActivityRecord | None:
        """Return the record for ``key`` or ``None``."""
        return self._records.get(key)

    def put(self, record: ActivityRecord) -> None:
        """Insert ``record``.  Re-inserting identical content is a no-op; a different result
        under an existing key raises :class:`ActivityConflict`."""
        existing = self._records.get(record.key)
        if existing is None:
            self._records[record.key] = record
            return
        if not existing.same_content(record):
            raise ActivityConflict(f"activity {record.key[:16]}... recorded with two results")

    def records(self) -> list[ActivityRecord]:
        """Return all records in insertion order."""
        return list(self._records.values())

    def __contains__(self, key: object) -> bool:
        return key in self._records

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[str]:
        return iter(self._records)


def _check_cost(cost: Any) -> float:
    if type(cost) not in (int, float):
        raise TypeError("activity cost must be an int or float")
    value = float(cost)
    if not math.isfinite(value) or value < 0:
        raise ValueError("activity cost must be finite and >= 0")
    return value


class Context:
    """Everything an executor may see or do.  Built by the runner for one node attempt.

    Attributes (read-only by convention):
      ``run_id``, ``node_id``, ``key``, ``kind``, ``generation``, ``attempt`` (1-based),
      ``run_seed``, ``params`` (decoded copy of the node params), ``inputs``
      (``{input_node_id: output_dict}`` in declared order; decoded copies; failed-input
      records for unsettled inputs of ``allow_failed_inputs`` nodes), ``address`` (the
      node's declared logical address, or ``None``).

    Keyword-only construction options (all default to "off", which is the behaviour of a
    context built without them): ``default_effects`` -- ``{activity_kind: effect}`` applied
    when :meth:`record` is called without ``effect``; ``guard`` -- ``guard(activity_kind,
    effect, node_id)``, called on each miss before the activity function; ``sink`` --
    ``sink(event_type, payload)``, receives each activity event before :meth:`record`
    returns (write-through) instead of ``events``; ``address`` -- the node's address;
    ``state_binding`` -- ``{store_id: version digest}``, the versions this run reads by
    default; ``state`` -- the session that answers a state access that is not pinned (any
    object with ``read(store_id, version, query) -> value`` and ``write(store_id, parent,
    ops) -> {"version", "content"}``; kept as ``ctx.state``).
    After a guard raised :class:`EffectRefused`, ``refused`` holds that exception; after
    the sink raised, ``sink_error`` holds what it raised.  Both are ``None`` otherwise.

    Executors must be functions of ``inputs``, ``params``, activity results and
    :meth:`rng` streams only.  Hidden state (globals, wall clock, mutable executor fields)
    is detected by counterfactual replay as :class:`jepadag.runner.CounterfactualViolation`.
    """

    def __init__(
        self,
        *,
        run_id: str,
        node_id: str,
        key: str,
        kind: str,
        generation: int,
        params: Mapping[str, Any],
        inputs: Mapping[str, Any],
        run_seed: Any,
        attempt: int,
        store: ActivityStore | None = None,
        default_effects: Mapping[str, str] | None = None,
        guard: Callable[[str, str | None, str], None] | None = None,
        sink: Callable[[str, dict], None] | None = None,
        address: Any = None,
        state: Any = None,
        state_binding: Mapping[str, str] | None = None,
    ) -> None:
        if guard is not None and not callable(guard):
            raise TypeError("guard must be callable")
        if sink is not None and not callable(sink):
            raise TypeError("sink must be callable")
        effects: dict[str, str] = {}
        for act_kind, effect in dict(default_effects or {}).items():
            if not isinstance(act_kind, str) or not act_kind:
                raise ValueError("default_effects keys must be non-empty activity kinds")
            if effect is None:
                raise ValueError(f"default_effects[{act_kind!r}] must be one of {EFFECTS}")
            effects[act_kind] = _check_effect(effect, f"default_effects[{act_kind!r}]")  # type: ignore[assignment]
        self.default_effects = effects
        self.guard = guard
        self.sink = sink
        self.state = state
        self.state_binding = dict(state_binding or {})
        self.address = None if address is None else to_canonical(address)
        self.refused: EffectRefused | None = None
        self.sink_error: BaseException | None = None
        self.run_id = run_id
        self.node_id = node_id
        self.key = key
        self.kind = kind
        self.generation = generation
        self.params = dict(params)
        self.inputs = dict(inputs)
        self.run_seed = run_seed
        self.attempt = attempt
        self.store = store if store is not None else ActivityStore()
        self.events: list[tuple[str, dict]] = []
        self.fresh_calls = 0
        self.replayed_calls = 0
        self.closed = False
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ activities
    def record(
        self,
        kind: str,
        request: Any,
        fn: Callable[[], Any],
        *,
        fingerprint: Any = None,
        cost: float = 0.0,
        effect: str | None = None,
        numerics: Any = None,
    ) -> Any:
        """Run (or replay) one activity and return its replay-exact result.

        ``kind`` is a non-empty label (``"llm"``, ``"wm_rollout"``); ``request`` and
        ``fingerprint`` must be canonical (they form the content address); ``fn`` is a
        zero-argument callable invoked at most once and only on a miss; ``cost`` (finite,
        >= 0) is billed only for a fresh call.  Exceptions from ``fn`` propagate and
        nothing is recorded (a retry calls ``fn`` again).  A non-canonical result raises
        :class:`~jepadag.canonical.SerializationError`.  On a sealed store a miss raises
        :class:`UnpinnedActivityError`.

        ``effect`` (one of :data:`EFFECTS`, or ``None`` to use ``default_effects[kind]``
        if the context has one) and ``numerics`` (a canonical value) are recorded on a
        fresh activity; neither enters the content address, so the same request replays
        the same record whatever is declared on the replaying call (a replay logs the
        stored record, not the new declaration).  Order on a miss: sealed-store check,
        then the context's ``guard`` (which may raise :class:`EffectRefused`), then
        ``fn``.  With a ``sink`` the event is delivered before this method returns.

        Threads.  ``record`` may be called from several threads of one executor (e.g. a
        thread pool fanning out model calls): the store lookup and the store update plus
        event delivery are serialized by a per-context lock, while ``fn`` runs outside
        it.  The order of the logged activity events then follows completion order, which
        is not deterministic (the recorded *results* are replay-exact; the run's activity
        hash covers the order that was logged).  Two threads that miss on the same content
        address may both call ``fn``; the first result is recorded, an identical second
        one is logged as a replay and a different one raises :class:`ActivityConflict`.
        After :meth:`close` (the runner closes the context when the executor returns),
        ``record`` raises :class:`ContextClosed` before anything is logged; a call whose
        ``fn`` was still running at that point records nothing.
        """
        if not isinstance(kind, str) or not kind:
            raise ValueError("activity kind must be a non-empty str")
        if not callable(fn):
            raise TypeError("activity fn must be callable")
        billed = _check_cost(cost)
        declared = _check_effect(effect)
        if declared is None:
            declared = self.default_effects.get(kind)
        request_tree = to_canonical(request)
        fingerprint_tree = None if fingerprint is None else to_canonical(fingerprint)
        numerics_tree = None if numerics is None else to_canonical(numerics)
        key = activity_key_tree(kind, request_tree, fingerprint_tree)
        with self._lock:
            self._check_open()
            known = self.store.get(key)
            if known is not None:
                return self._replay(key, kind, known)
            if self.store.sealed:
                raise UnpinnedActivityError(self.node_id, kind, key)
            if self.guard is not None:
                try:
                    self.guard(kind, declared, self.node_id)
                except EffectRefused as exc:
                    self.refused = exc
                    raise
        # ``fn`` runs outside the lock, so activities of one node may run in parallel.
        result_tree = to_canonical(fn())
        record = ActivityRecord(
            key=key,
            kind=kind,
            request=request_tree,
            result=result_tree,
            fingerprint=fingerprint_tree,
            cost=billed,
            origin="recorded",
            source_run_id=None,
            attempt=self.attempt,
            effect=declared,
            numerics=numerics_tree,
        )
        with self._lock:
            self._check_open()
            known = self.store.get(key)
            if known is not None:
                # Another thread recorded the same content address while ``fn`` ran.
                if not known.same_content(record):
                    raise ActivityConflict(f"activity {key[:16]}... recorded with two results")
                return self._replay(key, kind, known)
            self.store.put(record)
            self._emit(EventType.ACTIVITY_RECORDED, record.recorded_payload())
            self.fresh_calls += 1
        return decode(result_tree)

    def _replay(self, key: str, kind: str, known: ActivityRecord) -> Any:
        self._emit(
            EventType.ACTIVITY_REPLAYED,
            {
                "key": key,
                "kind": kind,
                "origin": known.origin,
                "cost": 0.0,
                "attempt": self.attempt,
            },
        )
        self.replayed_calls += 1
        return decode(known.result)

    def _check_open(self) -> None:
        if self.closed:
            raise ContextClosed(
                f"node {self.node_id!r}: context used after its executor returned "
                "(ctx.record must be called before the executor returns)"
            )

    def close(self) -> None:
        """Mark the context as finished: every later :meth:`record` raises
        :class:`ContextClosed` and records nothing.  The runner calls this when the
        executor returns or raises; it waits for a :meth:`record` bookkeeping step in
        progress on another thread (not for a running activity function)."""
        with self._lock:
            self.closed = True

    def _emit(self, type: str, payload: dict) -> None:
        """Hand one activity event to the sink (write-through) or buffer it in ``events``."""
        if self.sink is None:
            self.events.append((type, payload))
            return
        try:
            self.sink(type, payload)
        except BaseException as exc:
            self.sink_error = exc
            raise

    # ------------------------------------------------------------------ versioned state
    def read_state(self, store_id: str, query: Any, *, at: Any = None) -> Any:
        """Read a versioned store and return the recorded value.

        The read is an activity of kind ``"state.read"`` with request ``{"store",
        "version", "query", "at"}`` and declared effect ``"deterministic"``, so it replays
        from the log (from a pin, without any store) and a counterfactual reads the
        version the source run read.  ``at=None`` reads the version the run bound for the
        store when it started (``"at": "run"``); ``at=<reference>`` -- ``{"store",
        "version"}`` as returned by :meth:`write_state`, or a version digest -- reads that
        version (``"at": "ref"``).  The live head is never consulted.  ``query`` is an
        entry key (short for ``{"op": "get", "key": key}``) or a query mapping (see
        :class:`jepadag.state.VersionedStore`); it must be canonical.

        Raises :class:`StateUnavailable` when the run bound no version of the store and
        ``at`` is not given, or when the read is not pinned and the context has no state
        session (a store that is not versioned cannot be read this way); ``ValueError``
        for a malformed ``at``; and whatever the session raises for an unknown store or
        version or a malformed query.  Nothing is recorded in any of these cases.
        """
        version, via = self._state_version(store_id, at)
        if isinstance(query, str):
            query = {"op": "get", "key": query}
        tree = to_canonical(query)
        request = {"store": store_id, "version": version, "query": tree, "at": via}
        result = self.record(
            STATE_READ_KIND,
            request,
            lambda: {"value": self._state_session(store_id).read(store_id, version, tree)},
            effect="deterministic",
        )
        return result["value"]

    def write_state(self, store_id: str, ops: Any, *, at: Any = None) -> dict:
        """Write a versioned store and return a reference ``{"store", "version"}`` to the
        version produced.

        The write is an activity of kind ``"state.write"`` with request ``{"store",
        "parent", "ops", "at"}``; its result names the new version and its content
        digest.  A replay does not touch the store, and a re-execution commits the same
        operations on the same parent to the same digest (nothing is applied twice).
        ``ops`` is one operation or a list of ``{"op": "put", "key", "value"}`` /
        ``{"op": "delete", "key"}``.  ``at=None`` writes on top of the version the run
        bound; ``at=<reference>`` on top of that version.  Later reads of this run do
        **not** see the write unless they pass the returned reference as ``at=``: put it
        in the node output so the dependency is an edge of the graph.

        Raises as :meth:`read_state`.
        """
        parent, via = self._state_version(store_id, at)
        if isinstance(ops, Mapping):
            ops = [ops]
        tree = to_canonical(ops)
        request = {"store": store_id, "parent": parent, "ops": tree, "at": via}
        result = self.record(
            STATE_WRITE_KIND,
            request,
            lambda: self._state_session(store_id).write(store_id, parent, tree),
            effect="deterministic",
        )
        return {"store": store_id, "version": result["version"]}

    def _state_version(self, store_id: Any, at: Any) -> tuple[str, str]:
        """Return ``(version, "run" | "ref")`` for an access of ``store_id``."""
        if not isinstance(store_id, str) or not store_id:
            raise ValueError("store_id must be a non-empty str")
        if at is None:
            version = self.state_binding.get(store_id)
            if version is None:
                raise StateUnavailable(
                    f"node {self.node_id!r}: this run bound no version of state store {store_id!r} "
                    "(the store is not registered as a versioned store, or was registered after "
                    "the run started); a store that is not versioned cannot be read through the context"
                )
            return version, "run"
        if isinstance(at, Mapping):
            if set(at) != {"store", "version"} or at["store"] != store_id:
                raise ValueError(f"at= must be a reference to store {store_id!r}, got {dict(at)!r}")
            at = at["version"]
        elif hasattr(at, "store_id") and hasattr(at, "version"):  # a jepadag.state.StateRef
            if at.store_id != store_id:
                raise ValueError(f"at= must be a reference to store {store_id!r}")
            at = at.version
        if not isinstance(at, str) or not at:
            raise ValueError("at= must be a version digest or a {'store', 'version'} reference")
        return at, "ref"

    def _state_session(self, store_id: Any) -> Any:
        if self.state is None:
            raise StateUnavailable(
                f"node {self.node_id!r}: state store {store_id!r} cannot be accessed here: the "
                "access is not pinned and no versioned state store is available (build the "
                "runner with state=...)"
            )
        return self.state

    # ------------------------------------------------------------------ randomness
    def rng(self, material: Any = None, *, address: Any = None) -> random.Random:
        """Return a fresh ``random.Random`` for this node.

        Default (``address=None``): keyed by ``sha256(run_seed, node_id, material)``.  Use
        distinct ``material`` for independent streams; the same material always gives the
        same stream (also across retries, replays and counterfactual pins).

        ``address=<canonical value>`` keys the stream by that logical address instead of
        the node id (:func:`~jepadag.determinism.rng_for_address`); ``address=True`` uses
        the node's own declared address (``ctx.address``) and raises ``ValueError`` when
        the node has none.  An address-keyed stream depends only on ``(run_seed, address,
        material)``: the same triple gives the same stream wherever and at whatever
        generation the node is created.  It never equals a node-id-keyed stream.  (The
        literal value ``True`` cannot be used as an explicit address.)
        """
        if address is None:
            return rng_for(self.run_seed, self.node_id, material)
        if address is True:
            if self.address is None:
                raise ValueError(f"node {self.node_id!r} has no declared address")
            address = self.address
        return rng_for_address(self.run_seed, address, material)

    # ------------------------------------------------------------------ inputs
    def completed_inputs(self) -> dict[str, Any]:
        """Return the inputs that completed (failed-input records filtered out)."""
        return {k: v for k, v in self.inputs.items() if not is_failed_input(v)}

    def failed_inputs(self) -> dict[str, dict]:
        """Return the failed-input records (only non-empty for ``allow_failed_inputs``)."""
        return {k: v for k, v in self.inputs.items() if is_failed_input(v)}

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_graph(
        cls,
        graph: Any,
        node_id: str,
        *,
        include: Iterable[str] | None = None,
        excluded: str = "omit",
        sealed: bool = True,
        attempt: int | None = None,
        run_seed: Any = None,
    ) -> "Context":
        """Build a context for re-evaluating ``node_id`` from a folded graph, offline.

        ``include`` restricts the inputs to a coalition; ``excluded`` decides how the
        other inputs appear (``"omit"`` or ``"sentinel"`` -- a failed-input record with
        reason ``"removed"``).  The activity store holds the node's logged activities and is
        ``sealed`` by default, so re-evaluation can replay but never call out.  ``run_seed``
        defaults to the seed in the run's ``RUN_STARTED`` event; ``attempt`` defaults to the
        attempt the node last ran as (its settled attempt, so executors that key requests by
        ``ctx.attempt`` replay what they logged), or 1 if it never ran.  Requires
        ``graph.inputs_of`` (see :class:`jepadag.graph.Graph`).  ``ctx.address`` is the
        node's logged address, if any.
        """
        rec = graph.nodes[node_id]
        seed = run_seed
        if seed is None and graph.run_info is not None:
            seed = graph.run_info.get("run_seed")
        store = ActivityStore(graph.activities.get(node_id, {}).values(), sealed=sealed)
        if attempt is None:
            last = getattr(rec, "last_attempt", None)
            attempt = last if last is not None else rec.attempts + 1
        return cls(
            run_id=graph.run_id or "",
            node_id=node_id,
            key=rec.key,
            kind=rec.kind,
            generation=rec.generation,
            params=decode(rec.params),
            inputs=graph.inputs_of(node_id, include=include, excluded=excluded),
            run_seed=seed,
            attempt=attempt,
            store=store,
            address=getattr(rec, "address", None),
        )

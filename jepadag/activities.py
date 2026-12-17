"""Content-addressed activities and the executor :class:`Context` (invariants J4, J8).

An *activity* is one nondeterministic or costly sub-step of an executor: a model call, a
retrieval, a world-model rollout.  Executors never perform such steps directly; they call

    ctx.record(kind, request, fn, *, fingerprint=None, cost=0.0)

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

:class:`Context` also exposes the node's ``inputs`` (``{input_node_id: output_dict}``, in
declared order), ``params``, ``attempt``, ``run_seed`` and :meth:`Context.rng`.  Nodes that
declare ``allow_failed_inputs=True`` receive a *failed-input record* (see
:func:`failed_input_record`) in place of each input that failed, was removed by a
counterfactual, or was blocked; :func:`is_failed_input` recognises it.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Mapping

from .canonical import as_tree, decode, dumps_tree, to_canonical, tree_sha256
from .determinism import rng_for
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
    "UnpinnedActivityError",
    "Context",
]

#: Marker key of a failed-input record.  Executor outputs may not contain it at top level.
FAILED_INPUT_KEY = "__jepadag_failed_input__"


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


@dataclass(frozen=True)
class ActivityRecord:
    """One recorded (or pinned) activity.  ``request``/``result``/``fingerprint`` are trees.

    ``cost`` is the cost billed when the activity was freshly executed; ``origin`` is
    ``"recorded"`` (executed in this run) or ``"pinned"`` (imported from ``source_run_id``).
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

    def recorded_payload(self) -> dict:
        """Return the ``ACTIVITY_RECORDED`` event payload for this record."""
        return {
            "key": self.key,
            "kind": self.kind,
            "request": as_tree(self.request),
            "result": as_tree(self.result),
            "fingerprint": as_tree(self.fingerprint),
            "cost": self.cost,
            "attempt": self.attempt,
        }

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
      records for unsettled inputs of ``allow_failed_inputs`` nodes).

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
    ) -> None:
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

    # ------------------------------------------------------------------ activities
    def record(
        self,
        kind: str,
        request: Any,
        fn: Callable[[], Any],
        *,
        fingerprint: Any = None,
        cost: float = 0.0,
    ) -> Any:
        """Run (or replay) one activity and return its replay-exact result.

        ``kind`` is a non-empty label (``"llm"``, ``"wm_rollout"``); ``request`` and
        ``fingerprint`` must be canonical (they form the content address); ``fn`` is a
        zero-argument callable invoked at most once and only on a miss; ``cost`` (finite,
        >= 0) is billed only for a fresh call.  Exceptions from ``fn`` propagate and
        nothing is recorded (a retry calls ``fn`` again).  A non-canonical result raises
        :class:`~jepadag.canonical.SerializationError`.  On a sealed store a miss raises
        :class:`UnpinnedActivityError`.
        """
        if not isinstance(kind, str) or not kind:
            raise ValueError("activity kind must be a non-empty str")
        if not callable(fn):
            raise TypeError("activity fn must be callable")
        billed = _check_cost(cost)
        request_tree = to_canonical(request)
        fingerprint_tree = None if fingerprint is None else to_canonical(fingerprint)
        key = activity_key_tree(kind, request_tree, fingerprint_tree)
        known = self.store.get(key)
        if known is not None:
            self.events.append(
                (
                    EventType.ACTIVITY_REPLAYED,
                    {
                        "key": key,
                        "kind": kind,
                        "origin": known.origin,
                        "cost": 0.0,
                        "attempt": self.attempt,
                    },
                )
            )
            self.replayed_calls += 1
            return decode(known.result)
        if self.store.sealed:
            raise UnpinnedActivityError(self.node_id, kind, key)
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
        )
        self.store.put(record)
        self.events.append((EventType.ACTIVITY_RECORDED, record.recorded_payload()))
        self.fresh_calls += 1
        return decode(result_tree)

    # ------------------------------------------------------------------ randomness
    def rng(self, material: Any = None) -> random.Random:
        """Return a fresh ``random.Random`` keyed by ``sha256(run_seed, node_id, material)``.

        Use distinct ``material`` for independent streams; the same material always gives
        the same stream (also across retries, replays and counterfactual pins).
        """
        return rng_for(self.run_seed, self.node_id, material)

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
        ``graph.inputs_of`` (see :class:`jepadag.graph.Graph`).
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
        )

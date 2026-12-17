"""Hash-chained, append-only event logs (invariant J0).

The log is the single source of truth: every state change of a run is an
:class:`Event`, and the graph is a pure fold over a run's events
(:meth:`jepadag.graph.Graph.replay`).  Each run is an independent chain:

* ``seq`` is assigned by the log, starts at ``0`` and is gap-free *per run*;
* ``prev_hash`` is the previous event's ``hash`` (``GENESIS_HASH`` for ``seq == 0``);
* ``hash = sha256(canonical({"seq", "run_id", "type", "node_id", "payload",
  "prev_hash"}))`` (see :func:`compute_event_hash`);
* the run *digest* is the last event's hash (``GENESIS_HASH`` for an empty run).

Any edit, insertion, reordering, or deletion of a stored event that is followed by
other events, made *without recomputing the later hashes*, breaks the chain and is
reported by :meth:`EventLog.verify_chain` / :func:`verify_events` as :class:`ChainError`
(DYNDAG events are not chained, so such edits are undetectable there).

What the chain does **not** detect:

* The chain is *unkeyed* (plain SHA-256, no signature or MAC).  Anyone who can write the
  store can rewrite an event and recompute every downstream hash; the result is a
  consistent chain that verifies.  Such a rewrite is detected only against a digest held
  outside the store (``expected_digest=``).  The chain therefore gives evidence of
  accidental corruption and of partial edits, not of a deliberate, consistent rewrite.
* Deleting events from the *tail* leaves a valid shorter chain; it is detected only
  against a known digest (``expected_digest=``) or, for runs written by
  :class:`jepadag.runner.Runner`, by the missing closing event (``RUN_COMPLETED`` /
  ``RUN_ABORTED``), which :func:`jepadag.runner.load_run` and
  :func:`jepadag.runner.verify_run` require.

Payloads are canonical JSON trees (:mod:`jepadag.canonical`).  Logs store the canonical
text and parse it afresh on every :meth:`EventLog.read`, so mutating a returned event's
payload can never alter the stored history.  No wall-clock time is recorded: identical
runs produce identical digests.
"""

from __future__ import annotations

import sqlite3
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence

from .canonical import SerializationError, as_tree, canonical_loads, dumps_tree, tree_sha256

__all__ = [
    "GENESIS_HASH",
    "ChainError",
    "EventType",
    "Event",
    "compute_event_hash",
    "verify_events",
    "EventLog",
    "MemoryLog",
    "SQLiteLog",
]

#: ``prev_hash`` of the first event of every run, and the digest of an empty run.
GENESIS_HASH = "0" * 64


class ChainError(ValueError):
    """A run's hash chain is broken: an event was edited, removed, inserted or reordered,
    or a log implementation returned an event whose hash does not match its content."""


class EventType:
    """String constants for event types.

    :attr:`ALL` holds the twelve types of log format ``jepadag.log/1``.
    :attr:`FORMAT_2` holds the types added by ``jepadag.log/2``: ``INTERVENTION_BOUND``
    (an intervention was bound to a node) and ``RUN_RESUMED`` (an open or interrupted run
    is being continued).  :attr:`KNOWN` is their union: every type
    :class:`jepadag.graph.Graph` folds; the fold defines each type's contract.

    Types beginning with :attr:`EXT_PREFIX` are reserved for extensions: they are part of
    the hash chain but carry no graph state.  The fold accepts them while the run is open
    and refuses them once the run is closed (except in a run declaring
    ``jepadag.log/1``, where they stay ignored as in 0.1.0).
    """

    RUN_STARTED = "RUN_STARTED"
    RUN_COMPLETED = "RUN_COMPLETED"
    RUN_ABORTED = "RUN_ABORTED"
    NODE_CREATED = "NODE_CREATED"
    JOIN_DECLARED = "JOIN_DECLARED"
    NODE_STARTED = "NODE_STARTED"
    NODE_COMPLETED = "NODE_COMPLETED"
    NODE_FAILED = "NODE_FAILED"
    NODE_REMOVED = "NODE_REMOVED"
    ACTIVITY_RECORDED = "ACTIVITY_RECORDED"
    ACTIVITY_REPLAYED = "ACTIVITY_REPLAYED"
    ACTIVITY_PINNED = "ACTIVITY_PINNED"
    INTERVENTION_BOUND = "INTERVENTION_BOUND"
    RUN_RESUMED = "RUN_RESUMED"

    EXT_PREFIX = "ext:"

    ALL = frozenset(
        {
            RUN_STARTED,
            RUN_COMPLETED,
            RUN_ABORTED,
            NODE_CREATED,
            JOIN_DECLARED,
            NODE_STARTED,
            NODE_COMPLETED,
            NODE_FAILED,
            NODE_REMOVED,
            ACTIVITY_RECORDED,
            ACTIVITY_REPLAYED,
            ACTIVITY_PINNED,
        }
    )

    #: Audit/lifecycle types added by log format ``jepadag.log/2``.
    FORMAT_2 = frozenset({INTERVENTION_BOUND, RUN_RESUMED})

    #: Every type the graph fold accepts (``ALL`` plus ``FORMAT_2``).
    KNOWN = ALL | FORMAT_2


@dataclass(frozen=True)
class Event:
    """One immutable, hash-chained fact of a run.

    ``payload`` is a plain canonical JSON tree.  Treat it as read-only; logs hand out
    fresh copies, so mutating it never affects stored history.
    """

    seq: int
    run_id: str
    type: str
    node_id: str | None
    payload: dict
    prev_hash: str
    hash: str


def compute_event_hash(
    seq: int, run_id: str, type: str, node_id: str | None, payload: Any, prev_hash: str
) -> str:
    """Return ``sha256(canonical({seq, run_id, type, node_id, payload, prev_hash}))``.

    ``payload`` must be a plain canonical JSON tree (codec envelopes are ordinary dicts at
    this layer), so hashing never depends on which codecs are registered.
    """
    return tree_sha256(
        {
            "seq": seq,
            "run_id": run_id,
            "type": type,
            "node_id": node_id,
            "payload": payload,
            "prev_hash": prev_hash,
        }
    )


def verify_events(
    events: Sequence[Event], run_id: str | None = None, *, expected_digest: str | None = None
) -> str:
    """Verify one run's chain and return its digest, or raise :class:`ChainError`.

    Checks, for event ``i``: ``seq == i``; a single ``run_id`` (equal to ``run_id`` when
    given); ``prev_hash`` equals the previous hash (``GENESIS_HASH`` for ``i == 0``); and the
    stored ``hash`` equals :func:`compute_event_hash` of the event's content.  With
    ``expected_digest`` the final hash must also equal it, which additionally detects
    deletion (or appending) of events at the tail.  Returns the last hash
    (``GENESIS_HASH`` for an empty sequence).
    """
    prev = GENESIS_HASH
    expected_run = run_id
    for i, e in enumerate(events):
        if expected_run is None:
            expected_run = e.run_id
        if e.run_id != expected_run:
            raise ChainError(f"event {i}: run_id {e.run_id!r} != {expected_run!r}")
        if e.seq != i:
            raise ChainError(f"event {i}: seq {e.seq} (expected {i}; gap, insertion or reorder)")
        if e.prev_hash != prev:
            raise ChainError(f"event {i}: prev_hash does not link to the previous event")
        if not isinstance(e.payload, dict):
            raise ChainError(f"event {i}: payload is not a JSON object")
        try:
            recomputed = compute_event_hash(e.seq, e.run_id, e.type, e.node_id, e.payload, e.prev_hash)
        except SerializationError as exc:
            raise ChainError(f"event {i}: payload is not canonical JSON ({exc})") from exc
        if recomputed != e.hash:
            raise ChainError(f"event {i} ({e.type} {e.node_id}): hash mismatch (content altered)")
        prev = e.hash
    if expected_digest is not None and prev != expected_digest:
        raise ChainError(
            f"run digest {prev[:16]}... != expected {str(expected_digest)[:16]}... "
            f"({len(events)} events: truncated, extended or replaced)"
        )
    return prev


def _prepare(run_id: str, type: str, node_id: str | None, payload: Any) -> tuple[dict, str]:
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty str")
    if not isinstance(type, str) or not type:
        raise ValueError("event type must be a non-empty str")
    if node_id is not None and not isinstance(node_id, str):
        raise ValueError("node_id must be a str or None")
    tree = as_tree(payload)
    if not isinstance(tree, dict):
        raise SerializationError("event payload must be a JSON object (dict)")
    return tree, dumps_tree(tree)


class EventLog(ABC):
    """Abstract append-only, hash-chained event log.

    Implementations must be safe to call from multiple threads, must assign ``seq`` and
    chain hashes exactly as documented in the module docstring, and must canonicalize
    payloads *before* writing anything (a :class:`~jepadag.canonical.SerializationError`
    leaves the log unchanged).
    """

    @abstractmethod
    def append(self, run_id: str, type: str, node_id: str | None, payload: dict) -> Event:
        """Append one event to ``run_id``'s chain and return it (with seq and hashes)."""

    @abstractmethod
    def read(self, run_id: str) -> list[Event]:
        """Return ``run_id``'s events in ``seq`` order (empty list for an unknown run)."""

    @abstractmethod
    def runs(self) -> list[str]:
        """Return every run id in order of first appearance."""

    def digest(self, run_id: str) -> str:
        """Return the hash of ``run_id``'s last event (``GENESIS_HASH`` if empty)."""
        events = self.read(run_id)
        return events[-1].hash if events else GENESIS_HASH

    def has_run(self, run_id: str) -> bool:
        """Return True iff at least one event exists for ``run_id``."""
        return run_id in self.runs()

    def verify_chain(self, run_id: str, *, expected_digest: str | None = None) -> str:
        """Verify ``run_id``'s chain; return its digest or raise :class:`ChainError`.

        Tail truncation is detected only with ``expected_digest`` (see
        :func:`verify_events`)."""
        return verify_events(self.read(run_id), run_id, expected_digest=expected_digest)


class MemoryLog(EventLog):
    """In-process event log.  Stores canonical payload text; reads parse it afresh."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # run_id -> list of (seq, type, node_id, payload_text, prev_hash, hash)
        self._rows: dict[str, list[tuple[int, str, str | None, str, str, str]]] = {}

    def append(self, run_id: str, type: str, node_id: str | None, payload: dict) -> Event:
        tree, text = _prepare(run_id, type, node_id, payload)
        with self._lock:
            rows = self._rows.setdefault(run_id, [])
            seq = len(rows)
            prev = rows[-1][5] if rows else GENESIS_HASH
            h = compute_event_hash(seq, run_id, type, node_id, tree, prev)
            rows.append((seq, type, node_id, text, prev, h))
        return Event(seq, run_id, type, node_id, canonical_loads(text), prev, h)

    def read(self, run_id: str) -> list[Event]:
        with self._lock:
            rows = list(self._rows.get(run_id, ()))
        return [
            Event(seq, run_id, typ, nid, canonical_loads(text), prev, h)
            for seq, typ, nid, text, prev, h in rows
        ]

    def runs(self) -> list[str]:
        with self._lock:
            return list(self._rows)


class SQLiteLog(EventLog):
    """SQLite-backed event log (``path`` may be ``":memory:"``).

    Schema (table ``jepadag_events``, distinct from DYNDAG's ``events`` so both can share a
    file): ``gseq`` (global autoincrement), ``run_id``, ``seq``, ``type``, ``node_id``,
    ``payload`` (canonical JSON text), ``prev_hash``, ``hash``, with ``UNIQUE(run_id, seq)``.
    Appends run inside ``BEGIN IMMEDIATE`` transactions, so several ``SQLiteLog`` objects
    (or processes) may append to one file without forking a chain.
    """

    def __init__(self, path: str = ":memory:") -> None:
        self.path = path
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS jepadag_events (
                gseq      INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id    TEXT    NOT NULL,
                seq       INTEGER NOT NULL,
                type      TEXT    NOT NULL,
                node_id   TEXT,
                payload   TEXT    NOT NULL,
                prev_hash TEXT    NOT NULL,
                hash      TEXT    NOT NULL,
                UNIQUE (run_id, seq)
            )
            """
        )

    def append(self, run_id: str, type: str, node_id: str | None, payload: dict) -> Event:
        tree, text = _prepare(run_id, type, node_id, payload)
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                row = self._db.execute(
                    "SELECT seq, hash FROM jepadag_events WHERE run_id = ? "
                    "ORDER BY seq DESC LIMIT 1",
                    (run_id,),
                ).fetchone()
                seq = 0 if row is None else int(row[0]) + 1
                prev = GENESIS_HASH if row is None else str(row[1])
                h = compute_event_hash(seq, run_id, type, node_id, tree, prev)
                self._db.execute(
                    "INSERT INTO jepadag_events "
                    "(run_id, seq, type, node_id, payload, prev_hash, hash) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (run_id, seq, type, node_id, text, prev, h),
                )
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
        return Event(seq, run_id, type, node_id, canonical_loads(text), prev, h)

    def read(self, run_id: str) -> list[Event]:
        with self._lock:
            rows = self._db.execute(
                "SELECT seq, type, node_id, payload, prev_hash, hash FROM jepadag_events "
                "WHERE run_id = ? ORDER BY seq ASC",
                (run_id,),
            ).fetchall()
        return [
            Event(int(seq), run_id, typ, nid, canonical_loads(text), prev, h)
            for seq, typ, nid, text, prev, h in rows
        ]

    def runs(self) -> list[str]:
        with self._lock:
            rows = self._db.execute(
                "SELECT run_id FROM jepadag_events GROUP BY run_id ORDER BY MIN(gseq)"
            ).fetchall()
        return [r[0] for r in rows]

    def has_run(self, run_id: str) -> bool:
        with self._lock:
            row = self._db.execute(
                "SELECT 1 FROM jepadag_events WHERE run_id = ? LIMIT 1", (run_id,)
            ).fetchone()
        return row is not None

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._db.close()

    def __enter__(self) -> "SQLiteLog":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


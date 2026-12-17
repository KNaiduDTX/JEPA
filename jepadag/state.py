"""Versioned state stores: replayable reads of mutable memory (backlog P-04 / CR-04).

The problem.  A step that reads mutable memory (a retrieval index, an agent memory, a
tool-backed key/value store) is not a function of its inputs: the same request answers
differently after the memory changed.  jepadag's only honest answer so far was the effect
declaration ``"stateful"``, which makes a counterfactual *refuse* to re-execute the step.

What this module adds.  A store protocol in which the memory is never mutated in place:

* **Versions.**  Every write creates a new immutable *version*.  A version is the record
  ``{"store", "parent", "ops", "content"}`` -- the store id, the digest of the version it
  was written on top of (``None`` for the empty genesis version), the list of write
  operations, and the sha256 of the resulting entries -- and its *version digest* is the
  sha256 of that record's canonical JSON.  Versions therefore form a hash chain per store
  (a tree, when two writes share a parent), and a digest names one exact content.
* **Entries.**  The content of a version is a map ``{entry key (str): canonical value}``.
  Write operations are ``{"op": "put", "key", "value"}`` and ``{"op": "delete", "key"}``.
* **Idempotent writes.**  Committing the same operations on the same parent gives the same
  digest and stores nothing new.  Operations that leave the content unchanged create no
  version at all (the parent is returned).  Re-running a run therefore never applies a
  write twice: a ``put`` of a value that is already there is a no-op.
* **Head.**  Each store has one movable pointer, the *head* (what a new run binds to).
  A commit moves it only by fast-forward (the commit's parent is the head) and only when
  asked to; counterfactuals never move it.
* **Reads are activities.**  An executor reads with ``ctx.read_state(store_id, query)``.
  The read is logged as an activity of kind :data:`STATE_READ` whose request names
  ``(store id, version digest, query)`` and whose result is the value read.  Its declared
  effect is ``"deterministic"``: a version is immutable, so the read is a function of its
  request, and a counterfactual may replay or re-execute it.
* **A run reads one snapshot.**  ``Runner(..., state=StateRegistry([...]))`` binds every
  registered store to its head when a run starts and logs the binding in ``RUN_STARTED``
  (``"state": {store_id: version digest}``).  Every ``ctx.read_state`` without ``at=``
  reads that bound version for the whole run, whatever is written meanwhile.  Versions
  written during the run reach other nodes only as *values*: ``ctx.write_state`` returns a
  reference ``{"store", "version"}`` that the writer puts in its output and a consumer
  passes as ``at=``.  The dependency is then an edge of the graph, so a counterfactual's
  cone contains it.
* **Counterfactual and replay.**  A counterfactual inherits the source run's binding (not
  the live head).  A node outside the cone replays its recorded reads from its pins and
  never touches the store.  A re-executed node reads the version the source read; if the
  store no longer has it the read raises :class:`UnknownVersion` (the node fails; nothing
  is approximated).
* **do(state).**  ``Runner.counterfactual(..., replace_state={store_id: version})`` re-runs
  the source "with the memory at version X": every source node that read or wrote the
  store at the run's bound version is re-executed against X, with its cone.
  :func:`state_counterfactual` builds X from the source binding "with entry E removed"
  (or changed) and runs it.
* **Verification.**  :func:`verify_state` checks a run's recorded reads and writes against
  the stores: the version exists, the store's chain verifies, the recorded value is
  byte-identical to what the store answers at that version, and bound reads used the
  logged binding.

What is *not* guaranteed.

* A store that is not registered is not versioned: ``ctx.read_state`` raises
  :class:`~jepadag.activities.StateUnavailable` (the run bound no version of it).  Memory read any other way must still be
  declared ``"stateful"`` and is still refused by counterfactuals, as before.
* Custom queries (``queries={name: fn}``) are *declared* pure functions of the entries and
  the query arguments.  Their code is not identified in the log: changing ``fn`` between
  the source run and a re-execution changes results without any error.
  :func:`verify_state` detects it (the recorded value no longer matches).
* The head pointer and the set of stored versions live in the store, not in the event log.
  A version that was deleted from the store, or a store that was lost, makes re-execution
  and :func:`verify_state` fail by name; pinned replay and ``verify_run`` still work from
  the log alone.
* Memory entries are not attribution players here (backlog P-44); do(state) is one
  intervention, exact for the version it names.
* The chain is unkeyed (anyone who can write the store can write a consistent chain).

This module uses only the standard library.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from .activities import STATE_READ_KIND, STATE_WRITE_KIND, ActivityError, StateUnavailable
from .canonical import SerializationError, canonical_loads, decode, dumps_tree, to_canonical, tree_sha256
from .graph import Graph
from .log import EventLog, verify_events

__all__ = [
    "STATE_READ",
    "STATE_WRITE",
    "STATE_ACTIVITY_KINDS",
    "StateError",
    "UnknownVersion",
    "UnknownStore",
    "StateConflict",
    "StateUnavailable",
    "StateRef",
    "VersionRecord",
    "VersionedStore",
    "MemoryStateStore",
    "SQLiteStateStore",
    "StateRegistry",
    "StateReport",
    "state_accesses",
    "verify_state",
    "state_counterfactual",
]

#: Activity kind of a recorded store read.
STATE_READ = STATE_READ_KIND
#: Activity kind of a recorded store write.
STATE_WRITE = STATE_WRITE_KIND
STATE_ACTIVITY_KINDS = (STATE_READ, STATE_WRITE)

_QUERY_OPS = ("get", "has", "keys", "items", "all", "call")


class StateError(ActivityError):
    """Base class for versioned-state failures."""


class UnknownStore(StateError, StateUnavailable):
    """A store id that the registry does not hold.  ``store_id`` names it."""

    def __init__(self, store_id: Any) -> None:
        super().__init__(f"state store {store_id!r} is not registered (not a versioned store)")
        self.store_id = store_id


class UnknownVersion(StateError):
    """A version digest that the store does not hold (never written there, or deleted).
    ``store_id`` and ``version`` name it."""

    def __init__(self, store_id: str, version: Any) -> None:
        super().__init__(f"state store {store_id!r} has no version {version!r}")
        self.store_id = store_id
        self.version = version


class StateConflict(StateError):
    """The store's data contradicts itself: a version digest stored with two different
    records, or a head move that is not a fast-forward."""


def _is_digest(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


@dataclass(frozen=True)
class StateRef:
    """An immutable reference to one version of one store.

    ``to_dict()`` is the canonical form ``{"store": store_id, "version": digest}``; that
    plain dict is what ``ctx.write_state`` returns and what ``at=`` accepts, so a
    reference can be placed in a node output without a codec.
    """

    store_id: str
    version: str

    def __post_init__(self) -> None:
        if not isinstance(self.store_id, str) or not self.store_id:
            raise ValueError("StateRef.store_id must be a non-empty str")
        if not _is_digest(self.version):
            raise ValueError("StateRef.version must be a sha256 hex digest")

    def to_dict(self) -> dict:
        """Return ``{"store": store_id, "version": version}``."""
        return {"store": self.store_id, "version": self.version}

    @classmethod
    def coerce(cls, value: Any) -> "StateRef":
        """Build a reference from a :class:`StateRef` or its dict form (``ValueError``
        for anything else, including a dict with extra or missing keys)."""
        if isinstance(value, StateRef):
            return value
        if isinstance(value, Mapping) and set(value) == {"store", "version"}:
            return cls(value["store"], value["version"])
        raise ValueError(f"not a state reference: {value!r}")


@dataclass(frozen=True)
class VersionRecord:
    """One stored version: its digest, its parent's digest (``None`` for genesis), the
    write operations (canonical trees) and the sha256 of the resulting entries."""

    store_id: str
    version: str
    parent: str | None
    ops: tuple
    content: str

    def tree(self) -> dict:
        """The record whose canonical sha256 is :attr:`version`."""
        return _record_tree(self.store_id, self.parent, list(self.ops), self.content)


def _record_tree(store_id: str, parent: str | None, ops: list, content: str) -> dict:
    return {"store": store_id, "parent": parent, "ops": ops, "content": content}


def _content_digest(entries: Mapping[str, Any]) -> str:
    return tree_sha256(dict(entries))


def _check_ops(ops: Any) -> list:
    """Validate and canonicalize a list of write operations."""
    if isinstance(ops, Mapping):
        ops = [ops]
    if isinstance(ops, (str, bytes)) or not isinstance(ops, Iterable):
        raise ValueError("ops must be a write operation or a list of them")
    out: list = []
    for op in ops:
        if not isinstance(op, Mapping):
            raise ValueError(f"write operation must be a mapping, got {type(op).__name__}")
        name = op.get("op")
        key = op.get("key")
        if not isinstance(key, str) or not key:
            raise ValueError("write operation needs a non-empty str 'key'")
        if name == "put":
            if set(op) != {"op", "key", "value"}:
                raise ValueError("a put operation has exactly the fields op, key, value")
            out.append({"op": "put", "key": key, "value": to_canonical(op["value"])})
        elif name == "delete":
            if set(op) != {"op", "key"}:
                raise ValueError("a delete operation has exactly the fields op, key")
            out.append({"op": "delete", "key": key})
        else:
            raise ValueError(f"unknown write operation {name!r} (use 'put' or 'delete')")
    return out


def _apply_ops(entries: dict, ops: Sequence[Mapping[str, Any]]) -> dict:
    out = dict(entries)
    for op in ops:
        if op["op"] == "put":
            out[op["key"]] = op["value"]
        else:
            out.pop(op["key"], None)
    return out


def _check_query(query: Any) -> dict:
    """Validate and canonicalize a query.  A bare ``str`` means ``{"op": "get", "key": s}``."""
    if isinstance(query, str):
        query = {"op": "get", "key": query}
    if not isinstance(query, Mapping):
        raise ValueError("a state query is an entry key (str) or a mapping with an 'op'")
    tree = to_canonical(dict(query))
    op = tree.get("op")
    if op not in _QUERY_OPS:
        raise ValueError(f"unknown state query op {op!r}; use one of {_QUERY_OPS}")
    allowed = {
        "get": {"op", "key"}, "has": {"op", "key"}, "keys": {"op", "prefix"},
        "items": {"op", "prefix"}, "all": {"op"}, "call": {"op", "name", "args"},
    }[op]
    extra = set(tree) - allowed
    if extra:
        raise ValueError(f"state query op {op!r} does not take {sorted(extra)}")
    if op in ("get", "has") and not isinstance(tree.get("key"), str):
        raise ValueError(f"state query op {op!r} needs a str 'key'")
    if op in ("keys", "items") and not isinstance(tree.get("prefix", ""), str):
        raise ValueError("'prefix' must be a str")
    if op == "call" and (not isinstance(tree.get("name"), str) or not tree["name"]):
        raise ValueError("state query op 'call' needs a non-empty str 'name'")
    return tree


class VersionedStore:
    """A versioned key/value store (see the module docstring for the model).

    Subclasses provide persistence through five private hooks (``_load``, ``_save``,
    ``_load_head``, ``_save_head``, ``_all_versions``); everything else, including digest
    computation and checking, lives here.  All public methods are serialized by one lock.

    ``store_id`` names the store in requests and references.  ``queries`` maps a name to
    ``fn(entries, args) -> canonical value``, callable through the query ``{"op": "call",
    "name": name, "args": ...}``; ``entries`` is a decoded copy of the version's entries.
    Such a function is *declared* pure; nothing checks that, and its code is not logged.

    Built-in queries: ``{"op": "get", "key"}`` -> ``{"found": bool, "value": value or
    None}``; ``{"op": "has", "key"}`` -> bool; ``{"op": "keys", "prefix"?}`` -> sorted key
    list; ``{"op": "items", "prefix"?}`` -> ``{key: value}``; ``{"op": "all"}`` ->
    ``{key: value}``.
    """

    def __init__(self, store_id: str, *, queries: Mapping[str, Callable[[dict, Any], Any]] | None = None) -> None:
        if not isinstance(store_id, str) or not store_id:
            raise ValueError("store_id must be a non-empty str")
        self.store_id = store_id
        self.queries: dict[str, Callable[[dict, Any], Any]] = {}
        for name, fn in dict(queries or {}).items():
            if not isinstance(name, str) or not name or not callable(fn):
                raise TypeError("queries must map non-empty names to callables")
            self.queries[name] = fn
        self._lock = threading.RLock()
        self._entries_cache: dict[str, dict] = {}

    # ------------------------------------------------------------------ persistence hooks
    def _load(self, version: str) -> VersionRecord | None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _save(self, record: VersionRecord) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _load_head(self) -> str | None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _save_head(self, version: str) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _all_versions(self) -> list[str]:  # pragma: no cover - abstract
        raise NotImplementedError

    def _init_genesis(self) -> None:
        """Create the empty genesis version and point the head at it, unless the backend
        already holds a head (a reopened store keeps its head)."""
        with self._lock:
            content = _content_digest({})
            genesis = tree_sha256(_record_tree(self.store_id, None, [], content))
            if self._load(genesis) is None:
                self._save(VersionRecord(self.store_id, genesis, None, (), content))
            if self._load_head() is None:
                self._save_head(genesis)
            self._genesis = genesis

    # ------------------------------------------------------------------ versions
    @property
    def genesis(self) -> str:
        """Digest of the empty first version (a function of the store id only)."""
        return self._genesis

    @property
    def head(self) -> str:
        """Digest of the version new runs bind to."""
        with self._lock:
            head = self._load_head()
            assert head is not None
            return head

    def ref(self, version: str | None = None) -> StateRef:
        """Return a :class:`StateRef` to ``version`` (default: the head).  Raises
        :class:`UnknownVersion` for a digest the store does not hold."""
        with self._lock:
            return StateRef(self.store_id, self._resolve(version))

    def has(self, version: Any) -> bool:
        """Return True iff the store holds ``version``."""
        with self._lock:
            return _is_digest(version) and self._load(version) is not None

    def record(self, version: str | None = None) -> VersionRecord:
        """Return the stored :class:`VersionRecord` (default: of the head)."""
        with self._lock:
            return self._record(self._resolve(version))

    def versions(self) -> list[str]:
        """Return every stored version digest, in the order they were stored."""
        with self._lock:
            return list(self._all_versions())

    def history(self, version: str | None = None) -> list[str]:
        """Return the chain of digests from genesis to ``version`` (default: the head)."""
        with self._lock:
            chain = []
            cur: str | None = self._resolve(version)
            seen: set[str] = set()
            while cur is not None:
                if cur in seen:
                    raise StateConflict(f"state store {self.store_id!r}: parent cycle at {cur}")
                seen.add(cur)
                chain.append(cur)
                cur = self._record(cur).parent
            chain.reverse()
            return chain

    def set_head(self, version: Any) -> StateRef:
        """Point the head at any stored version (an explicit rollback or branch switch).
        Raises :class:`UnknownVersion` if the store does not hold it."""
        with self._lock:
            digest = self._resolve(self._as_version(version))
            self._save_head(digest)
            return StateRef(self.store_id, digest)

    # ------------------------------------------------------------------ reads
    def entries(self, version: str | None = None) -> dict:
        """Return a decoded copy of the entries of ``version`` (default: the head)."""
        with self._lock:
            return decode(self._entries(self._resolve(version)))

    def read(self, version: Any, query: Any) -> Any:
        """Answer ``query`` at ``version`` and return the canonical tree of the answer.

        A function of ``(version, query)`` only (given pure custom queries): it never
        looks at the head.  Raises :class:`UnknownVersion`, ``ValueError`` (malformed
        query, unknown custom query name) or
        :class:`~jepadag.canonical.SerializationError` (a custom query returned a
        non-canonical value)."""
        tree = _check_query(query)
        with self._lock:
            entries = self._entries(self._resolve(self._as_version(version)))
            op = tree["op"]
            if op == "get":
                key = tree["key"]
                return {"found": key in entries, "value": entries.get(key)}
            if op == "has":
                return tree["key"] in entries
            if op == "keys":
                prefix = tree.get("prefix", "")
                return sorted(k for k in entries if k.startswith(prefix))
            if op == "items":
                prefix = tree.get("prefix", "")
                return {k: entries[k] for k in sorted(entries) if k.startswith(prefix)}
            if op == "all":
                return {k: entries[k] for k in sorted(entries)}
            fn = self.queries.get(tree["name"])
            if fn is None:
                raise ValueError(f"state store {self.store_id!r} has no query named {tree['name']!r}")
            return to_canonical(fn(decode(entries), decode(tree.get("args"))))

    # ------------------------------------------------------------------ writes
    def commit(self, ops: Any, *, parent: Any = None, advance: bool = True) -> StateRef:
        """Apply write operations on top of ``parent`` (default: the head) and return a
        reference to the resulting version.

        * Operations that leave the entries unchanged create nothing: the parent's
          reference is returned.
        * The same operations on the same parent give the same digest; a second commit
          stores nothing new.
        * ``advance=True`` moves the head to the new version only when ``parent`` is the
          head (fast-forward).  Otherwise, and always with ``advance=False``, the version
          is stored as a branch and the head stays where it is.

        Raises :class:`UnknownVersion` (unknown parent) and ``ValueError`` /
        :class:`~jepadag.canonical.SerializationError` (malformed operations)."""
        op_trees = _check_ops(ops)
        with self._lock:
            parent_digest = self._resolve(self._as_version(parent) if parent is not None else None)
            before = self._entries(parent_digest)
            after = _apply_ops(before, op_trees)
            if dumps_tree(after) == dumps_tree(before):
                return StateRef(self.store_id, parent_digest)
            content = _content_digest(after)
            digest = tree_sha256(_record_tree(self.store_id, parent_digest, op_trees, content))
            record = VersionRecord(self.store_id, digest, parent_digest, tuple(op_trees), content)
            existing = self._load(digest)
            if existing is None:
                self._save(record)
            elif dumps_tree(existing.tree()) != dumps_tree(record.tree()):
                raise StateConflict(
                    f"state store {self.store_id!r}: version {digest} is stored with a different record"
                )
            self._entries_cache[digest] = after
            if advance and self._load_head() == parent_digest:
                self._save_head(digest)
            return StateRef(self.store_id, digest)

    def put(self, key: str, value: Any) -> StateRef:
        """Commit one ``put`` on the head and advance it."""
        return self.commit([{"op": "put", "key": key, "value": value}])

    def delete(self, key: str) -> StateRef:
        """Commit one ``delete`` on the head and advance it."""
        return self.commit([{"op": "delete", "key": key}])

    def derive(
        self,
        version: Any = None,
        *,
        remove: Iterable[str] = (),
        put: Mapping[str, Any] | None = None,
    ) -> StateRef:
        """Return a version equal to ``version`` (default: the head) with the entries in
        ``remove`` deleted and those in ``put`` set, stored as a branch.  The head never
        moves.  This is how a do(state) world is built ("the memory without entry E")."""
        if isinstance(remove, str):
            raise TypeError("remove must be a collection of entry keys, not a str")
        ops: list = [{"op": "delete", "key": key} for key in remove]
        ops += [{"op": "put", "key": key, "value": value} for key, value in dict(put or {}).items()]
        if not ops:
            return self.ref(self._as_version(version) if version is not None else None)
        return self.commit(ops, parent=version, advance=False)

    # ------------------------------------------------------------------ verification
    def verify(self) -> list[str]:
        """Recompute every stored version from its parent and operations and return the
        problems found (an empty list means the chain is consistent): a digest that is not
        the sha256 of its record, a missing parent, a content digest that the operations
        do not produce, or a head that names no stored version."""
        problems: list[str] = []
        with self._lock:
            self._entries_cache.clear()
            for digest in self._all_versions():
                record = self._load(digest)
                if record is None:
                    problems.append(f"{self.store_id}: version {digest} is listed but not stored")
                    continue
                if record.store_id != self.store_id:
                    problems.append(f"{self.store_id}: version {digest} belongs to store {record.store_id!r}")
                if tree_sha256(record.tree()) != digest:
                    problems.append(f"{self.store_id}: version {digest} is not the digest of its record")
                if record.parent is not None and self._load(record.parent) is None:
                    problems.append(f"{self.store_id}: version {digest} has a missing parent {record.parent}")
                    continue
                try:
                    entries = self._fold(digest)
                except StateError as exc:
                    problems.append(f"{self.store_id}: version {digest}: {exc}")
                    continue
                if _content_digest(entries) != record.content:
                    problems.append(
                        f"{self.store_id}: version {digest} declares a content digest its operations do not produce"
                    )
            head = self._load_head()
            if head is None or self._load(head) is None:
                problems.append(f"{self.store_id}: head {head!r} is not a stored version")
            self._entries_cache.clear()
        return problems

    # ------------------------------------------------------------------ internals
    def _as_version(self, value: Any) -> str:
        """Accept a digest or a reference to *this* store."""
        if isinstance(value, str):
            return value
        ref = StateRef.coerce(value)
        if ref.store_id != self.store_id:
            raise ValueError(
                f"reference to store {ref.store_id!r} used with store {self.store_id!r}"
            )
        return ref.version

    def _resolve(self, version: str | None) -> str:
        if version is None:
            head = self._load_head()
            assert head is not None
            return head
        if not _is_digest(version) or self._load(version) is None:
            raise UnknownVersion(self.store_id, version)
        return version

    def _record(self, version: str) -> VersionRecord:
        record = self._load(version)
        if record is None:
            raise UnknownVersion(self.store_id, version)
        return record

    def _entries(self, version: str) -> dict:
        """The entry trees of a version (shared; callers must not mutate)."""
        cached = self._entries_cache.get(version)
        if cached is not None:
            return cached
        entries = self._fold(version)
        if _content_digest(entries) != self._record(version).content:
            raise StateConflict(
                f"state store {self.store_id!r}: version {version} does not reproduce its content digest"
            )
        return entries

    def _fold(self, version: str) -> dict:
        """Rebuild the entries of ``version`` by applying operations from the nearest
        cached ancestor (or genesis)."""
        pending: list[VersionRecord] = []
        cur: str | None = version
        base: dict = {}
        seen: set[str] = set()
        while cur is not None:
            cached = self._entries_cache.get(cur)
            if cached is not None:
                base = cached
                break
            if cur in seen:
                raise StateConflict(f"state store {self.store_id!r}: parent cycle at {cur}")
            seen.add(cur)
            record = self._record(cur)
            pending.append(record)
            cur = record.parent
        entries = base
        for record in reversed(pending):
            entries = _apply_ops(entries, record.ops)
            self._entries_cache[record.version] = entries
        return entries


class MemoryStateStore(VersionedStore):
    """A :class:`VersionedStore` held in process memory (lost when the process ends)."""

    def __init__(self, store_id: str, *, queries: Mapping[str, Callable[[dict, Any], Any]] | None = None) -> None:
        super().__init__(store_id, queries=queries)
        self._records: dict[str, VersionRecord] = {}
        self._head: str | None = None
        self._init_genesis()

    def _load(self, version: str) -> VersionRecord | None:
        return self._records.get(version)

    def _save(self, record: VersionRecord) -> None:
        self._records[record.version] = record

    def _load_head(self) -> str | None:
        return self._head

    def _save_head(self, version: str) -> None:
        self._head = version

    def _all_versions(self) -> list[str]:
        return list(self._records)


class SQLiteStateStore(VersionedStore):
    """A :class:`VersionedStore` in a SQLite file (``":memory:"`` for a private database).

    Several stores may share one file (rows are keyed by store id).  Each commit is one
    transaction.  Reopening the file keeps the head.  Durability is SQLite's default
    (``synchronous=FULL`` unless the database was configured otherwise).  The file is not
    protected against edits: :meth:`VersionedStore.verify` detects an inconsistent chain,
    not a consistently rewritten one.
    """

    def __init__(
        self,
        path: str,
        store_id: str,
        *,
        queries: Mapping[str, Callable[[dict, Any], Any]] | None = None,
    ) -> None:
        super().__init__(store_id, queries=queries)
        self.path = str(path)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS state_versions ("
            " n INTEGER PRIMARY KEY AUTOINCREMENT, store_id TEXT NOT NULL, version TEXT NOT NULL,"
            " parent TEXT, ops TEXT NOT NULL, content TEXT NOT NULL, UNIQUE (store_id, version))"
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS state_heads (store_id TEXT PRIMARY KEY, version TEXT NOT NULL)"
        )
        self._init_genesis()

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._conn.close()

    def _load(self, version: str) -> VersionRecord | None:
        row = self._conn.execute(
            "SELECT parent, ops, content FROM state_versions WHERE store_id = ? AND version = ?",
            (self.store_id, version),
        ).fetchone()
        if row is None:
            return None
        try:
            ops = canonical_loads(row[1])
        except SerializationError as exc:
            raise StateConflict(
                f"state store {self.store_id!r}: version {version} has unreadable operations: {exc}"
            ) from exc
        if not isinstance(ops, list):
            raise StateConflict(f"state store {self.store_id!r}: version {version} has malformed operations")
        return VersionRecord(self.store_id, version, row[0], tuple(ops), row[2])

    def _save(self, record: VersionRecord) -> None:
        self._conn.execute(
            "INSERT INTO state_versions (store_id, version, parent, ops, content) VALUES (?, ?, ?, ?, ?)",
            (self.store_id, record.version, record.parent, dumps_tree(list(record.ops)), record.content),
        )

    def _load_head(self) -> str | None:
        row = self._conn.execute(
            "SELECT version FROM state_heads WHERE store_id = ?", (self.store_id,)
        ).fetchone()
        return None if row is None else row[0]

    def _save_head(self, version: str) -> None:
        self._conn.execute(
            "INSERT INTO state_heads (store_id, version) VALUES (?, ?) "
            "ON CONFLICT (store_id) DO UPDATE SET version = excluded.version",
            (self.store_id, version),
        )

    def _all_versions(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT version FROM state_versions WHERE store_id = ? ORDER BY n", (self.store_id,)
        ).fetchall()
        return [row[0] for row in rows]


# =========================================================================== runner side


class _StateSession:
    """What ``ctx.state`` is during one node attempt: it answers the state accesses that
    are not pinned.  Built by :meth:`StateRegistry.session`.  The version to read is
    chosen by the context (the run binding or ``at=``), never here."""

    def __init__(self, registry: "StateRegistry", advance: bool) -> None:
        self.registry = registry
        self.advance = bool(advance)

    def read(self, store_id: Any, version: Any, query: Any) -> Any:
        """Answer ``query`` at ``version`` (see :meth:`VersionedStore.read`)."""
        return self.registry.store(store_id).read(version, query)

    def write(self, store_id: Any, parent: Any, ops: Any) -> dict:
        """Commit ``ops`` on ``parent`` and return ``{"version", "content"}``.  The head
        moves only by fast-forward and only when the session allows it."""
        store = self.registry.store(store_id)
        ref = store.commit(ops, parent=parent, advance=self.advance)
        return {"version": ref.version, "content": store.record(ref.version).content}


class StateRegistry:
    """The versioned stores a :class:`~jepadag.runner.Runner` may use, by store id.

    ``Runner(log, registry, state=StateRegistry([store, ...]))``.  The runner calls
    :meth:`heads` when a run starts (the binding logged in ``RUN_STARTED``) and
    :meth:`session` for every node attempt.  A registry may be shared by several runners.
    """

    def __init__(self, stores: Iterable[VersionedStore] = ()) -> None:
        self._stores: dict[str, VersionedStore] = {}
        for store in stores:
            self.add(store)

    def add(self, store: VersionedStore) -> VersionedStore:
        """Register ``store`` (``ValueError`` if its id is taken by another store)."""
        if not isinstance(store, VersionedStore):
            raise TypeError("a state registry holds VersionedStore objects")
        existing = self._stores.get(store.store_id)
        if existing is not None and existing is not store:
            raise ValueError(f"state store id {store.store_id!r} is already registered")
        self._stores[store.store_id] = store
        return store

    def store(self, store_id: Any) -> VersionedStore:
        """Return the store, or raise :class:`UnknownStore`."""
        store = self._stores.get(store_id) if isinstance(store_id, str) else None
        if store is None:
            raise UnknownStore(store_id)
        return store

    def __contains__(self, store_id: object) -> bool:
        return store_id in self._stores

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._stores))

    def __len__(self) -> int:
        return len(self._stores)

    # ---- the protocol the runner uses (duck-typed; the runner never imports this module)
    def heads(self) -> dict[str, str]:
        """``{store_id: head digest}`` for every registered store, sorted by id."""
        return {store_id: self._stores[store_id].head for store_id in sorted(self._stores)}

    def version_of(self, store_id: Any, value: Any) -> str:
        """Normalize a digest or reference for ``store_id`` and check that the store
        holds it.  Raises :class:`UnknownStore`, :class:`UnknownVersion` or
        ``ValueError`` (a reference to another store)."""
        store = self.store(store_id)
        version = store._as_version(value)
        if not store.has(version):
            raise UnknownVersion(store.store_id, version)
        return version

    def session(self, *, advance: bool) -> _StateSession:
        """Return the object the runner installs as ``ctx.state``.  ``advance`` says
        whether a write may fast-forward the head (true for a run, false for a
        counterfactual)."""
        return _StateSession(self, advance)


# =========================================================================== verification


@dataclass(frozen=True)
class StateReport:
    """Result of :func:`verify_state`.  ``ok`` is true iff ``problems`` is empty.
    ``reads`` / ``writes`` count the recorded state activities that were checked
    (pins included); ``stores`` lists the store ids the run mentions; each problem is
    ``{"code", "node_id", "store", "version", "detail"}`` with ``code`` one of
    ``unknown_store``, ``missing_version``, ``read_mismatch``, ``write_mismatch``,
    ``binding_mismatch``, ``malformed``, ``chain``."""

    run_id: str
    ok: bool
    reads: int
    writes: int
    stores: tuple
    binding: dict
    problems: tuple


def state_accesses(graph: Graph) -> list[dict]:
    """List the state activities folded into ``graph`` (recorded and pinned), in node
    order: ``{"node_id", "kind", "store", "version", "at", "query" | "ops", "origin",
    "result"}``.  For a write, ``version`` is the parent it was written on and ``result``
    names the version produced.  Malformed requests are listed with what could be read."""
    out: list[dict] = []
    for node_id in graph.nodes:
        for act in graph.activities.get(node_id, {}).values():
            if act.kind not in STATE_ACTIVITY_KINDS:
                continue
            request = act.request if isinstance(act.request, dict) else {}
            entry = {
                "node_id": node_id,
                "kind": act.kind,
                "store": request.get("store"),
                "version": request.get("version" if act.kind == STATE_READ else "parent"),
                "at": request.get("at"),
                "origin": act.origin,
                "result": act.result,
            }
            if act.kind == STATE_READ:
                entry["query"] = request.get("query")
            else:
                entry["ops"] = request.get("ops")
            out.append(entry)
    return out


def _load_graph(source: Any, run_id: str | None) -> Graph:
    if isinstance(source, Graph):
        return source
    if isinstance(source, EventLog):
        if run_id is None:
            raise ValueError("run_id is required with an EventLog")
        events = source.read(run_id)
        if not events:
            raise ValueError(f"unknown run {run_id!r}")
        verify_events(events, run_id)
        return Graph.replay(events)
    raise TypeError("expected an EventLog (with run_id) or a folded Graph")


def verify_state(source: Any, run_id: str | None = None, *, state: StateRegistry) -> StateReport:
    """Check a run's recorded state reads and writes against the stores.

    ``source`` is an :class:`~jepadag.log.EventLog` (the run's hash chain is verified
    first; :class:`~jepadag.log.ChainError` propagates) or an already folded
    :class:`~jepadag.graph.Graph`.  For every state activity of the run, pins included:

    * the store is registered (``unknown_store``) and holds the version read, the write's
      parent and the version written (``missing_version``);
    * a read's recorded value is byte-identical to ``store.read(version, query)``
      (``read_mismatch``);
    * a write's recorded version is what the operations produce on the recorded parent,
      with the recorded content digest (``write_mismatch``); the check uses
      ``advance=False`` and stores nothing that was not there;
    * a read or write made ``at="run"`` used the version ``RUN_STARTED`` bound
      (``binding_mismatch``) -- except pinned activities, which keep the binding of the
      run that executed them;
    * every store the run mentions has a consistent chain (``chain``).

    Never raises for a failed check: problems are returned.  This verifies the stores
    *as they are now*; a store consistently rewritten together with the log is not
    detected (the chain is unkeyed).
    """
    if not isinstance(state, StateRegistry):
        raise TypeError("state must be a StateRegistry")
    graph = _load_graph(source, run_id)
    info = graph.run_info if isinstance(graph.run_info, dict) else {}
    binding = info.get("state") if isinstance(info.get("state"), dict) else {}
    problems: list[dict] = []

    def problem(code: str, access: Mapping[str, Any], detail: str) -> None:
        problems.append({
            "code": code, "node_id": access.get("node_id"), "store": access.get("store"),
            "version": access.get("version"), "detail": detail,
        })

    reads = writes = 0
    mentioned: list[str] = [s for s in binding if isinstance(s, str)]
    for access in state_accesses(graph):
        store_id, version = access["store"], access["version"]
        if access["kind"] == STATE_READ:
            reads += 1
        else:
            writes += 1
        if not isinstance(store_id, str) or not _is_digest(version) or access["at"] not in ("run", "ref") \
                or not isinstance(access["result"], dict):
            problem("malformed", access, "the activity request or result is not a state access")
            continue
        if store_id not in mentioned:
            mentioned.append(store_id)
        if store_id not in state:
            problem("unknown_store", access, f"store {store_id!r} is not registered")
            continue
        store = state.store(store_id)
        if access["at"] == "run" and access["origin"] == "recorded" and binding.get(store_id) != version:
            problem("binding_mismatch", access,
                    f"accessed at the run binding but RUN_STARTED bound {binding.get(store_id)!r}")
        if not store.has(version):
            problem("missing_version", access, f"store {store_id!r} has no version {version}")
            continue
        try:
            if access["kind"] == STATE_READ:
                value = store.read(version, access["query"])
                if dumps_tree({"value": value}) != dumps_tree(access["result"]):
                    problem("read_mismatch", access,
                            "the recorded value is not what the store answers at that version")
            else:
                written = access["result"].get("version")
                if not store.has(written):
                    problem("missing_version", {**access, "version": written},
                            f"store {store_id!r} has no version {written} (written by the run)")
                    continue
                ops = _check_ops(access["ops"])
                after = _apply_ops(store._entries(version), ops)
                if dumps_tree(after) == dumps_tree(store._entries(version)):
                    expected, content = version, store.record(version).content
                else:
                    content = _content_digest(after)
                    expected = tree_sha256(_record_tree(store_id, version, ops, content))
                if expected != written or access["result"].get("content") != content:
                    problem("write_mismatch", access,
                            "the recorded version is not what the operations produce on the recorded parent")
        except (StateError, ValueError, TypeError) as exc:
            code = "read_mismatch" if access["kind"] == STATE_READ else "write_mismatch"
            problem(code, access, f"{type(exc).__name__}: {exc}")
    for store_id in mentioned:
        if store_id in state:
            for text in state.store(store_id).verify():
                problem("chain", {"store": store_id}, text)
        elif store_id in binding:
            problem("unknown_store", {"store": store_id, "version": binding[store_id]},
                    f"RUN_STARTED bound store {store_id!r}, which is not registered")
    return StateReport(
        run_id=graph.run_id or (run_id or ""),
        ok=not problems,
        reads=reads,
        writes=writes,
        stores=tuple(mentioned),
        binding=dict(binding),
        problems=tuple(problems),
    )


# =========================================================================== do(state)


def state_counterfactual(
    runner: Any,
    source_run_id: str,
    store_id: str,
    *,
    version: Any = None,
    remove_entries: Iterable[str] = (),
    put_entries: Mapping[str, Any] | None = None,
    **counterfactual_kwargs: Any,
) -> Any:
    """Re-run ``source_run_id`` with one store at another version: do(state).

    The base version is ``version`` (a digest or reference) or, by default, the version
    the *source run* bound for ``store_id`` -- never the live head.  ``remove_entries`` /
    ``put_entries`` derive a branch from that base (``store.derive``; the head does not
    move); with neither, the counterfactual runs at the base itself ("with the memory at
    version X").  The result is ``runner.counterfactual(source_run_id,
    replace_state={store_id: derived version}, **counterfactual_kwargs)``: every source
    node that accessed the store at the run binding is re-executed with its cone.

    Raises ``ValueError`` (unknown run, a source that bound no version for the store and
    no ``version`` given, the runner has no state registry), :class:`UnknownStore`,
    :class:`UnknownVersion`, and whatever :meth:`~jepadag.runner.Runner.counterfactual`
    raises.
    """
    registry = getattr(runner, "state", None)
    if not isinstance(registry, StateRegistry):
        raise ValueError("the runner has no StateRegistry (Runner(..., state=...))")
    store = registry.store(store_id)
    if version is None:
        graph = runner.load(source_run_id)
        info = graph.run_info if isinstance(graph.run_info, dict) else {}
        bound = (info.get("state") or {}).get(store_id)
        if bound is None:
            raise ValueError(
                f"run {source_run_id!r} bound no version of store {store_id!r}; pass version="
            )
        version = bound
    base = registry.version_of(store_id, version)
    target = store.derive(base, remove=remove_entries, put=put_entries)
    if "replace_state" in counterfactual_kwargs:
        raise ValueError("pass the store through this function, not through replace_state")
    return runner.counterfactual(
        source_run_id, replace_state={store_id: target.version}, **counterfactual_kwargs
    )

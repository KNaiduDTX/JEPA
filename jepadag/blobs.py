"""Content-addressed blob store and blob references (backlog P-09 / IN-05, G5-07, G2-08,
G3-04).

The problem.  jepadag logs values inline: an observation tensor that 385 candidates share
is base64-copied into every activity request, every pin and every node that echoes it.

What this module adds.

* :class:`BlobStore` -- bytes held by their sha256.  ``put(data)`` returns the digest and
  stores the bytes at most once; ``get(digest)`` returns the bytes after re-hashing them
  (so a corrupted blob is reported, never returned).  Backends: :class:`MemoryBlobStore`,
  :class:`DirectoryBlobStore` (one file per blob), :class:`SQLiteBlobStore`.
* :class:`BlobRef` -- a small value naming one blob: ``sha256``, ``size`` (bytes),
  ``media`` (what the bytes are: ``"bytes"``, ``"json"``, ``"tensor"``, or a caller's
  label) and ``meta`` (a small canonical dict, e.g. a tensor's dtype and shape).
  Canonical JSON carries it as the codec envelope ``{"__codec__": "blob", "sha256",
  "size", "media", "meta"}``; :func:`jepadag.canonical.decode` gives the
  :class:`BlobRef` back (never the bytes).  The codec is registered when this module is
  imported: a process that *decodes* values containing references must import
  ``jepadag.blobs``.  Hashing, folding and verifying a log (the tree layer) need neither
  this module nor the store.
* Helpers -- :func:`put_bytes` / :func:`get_bytes`, :func:`put_json` / :func:`get_json`
  (canonical JSON bytes of any canonical value), :func:`put_tensor_bytes` /
  :func:`get_tensor_bytes` (raw little-endian tensor bytes with dtype and shape in the
  reference; the torch side lives in ``jepadag.adapters.intact``), and
  :func:`resolve_refs`.
* :func:`verify_blobs` -- every reference a run mentions resolves in a store and matches
  its digest and size.  A missing or corrupted blob is a named entry of the report, not
  an exception.

Opt-in.  Nothing in the core produces a reference by itself.  A value is stored out of
line only where an executor (or its caller) puts a :class:`BlobRef` into a request,
result, output or param.  Logs written without references are byte-for-byte what they
were, and so are their activity keys.

What an event hash covers when references are used.

* The event hash, the run digest, the output / activity / structural hashes and an
  activity's content key cover the *reference* -- sha256, size, media and meta -- not the
  bytes.  Because the sha256 is in the hashed payload, the chain still commits to the
  exact bytes: a different blob has a different digest and breaks every hash above.
* The same bytes with the same media and meta give the same reference, hence the same
  activity key; an inline value and a reference to it give *different* keys (a run with
  blobs on does not replay the pins of a run with blobs off, and the reverse).
* ``verify_run`` and pinned replay work from the log alone, without the blob store, as
  long as no executor has to *read* a referenced value (``pinned_mode="copy"`` never
  does; ``"replay"`` re-runs executors, which may resolve references).
* The log is no longer self-contained: re-execution and :func:`verify_blobs` need the
  store.  A lost blob cannot be rebuilt from the log.  ``get`` raises
  :class:`MissingBlob`; :func:`verify_blobs` reports it.
* The store itself is unauthenticated and append-only by convention; nothing here
  garbage-collects, encrypts or redacts (backlog P-11).

This module uses only the standard library.
"""

from __future__ import annotations

import hashlib
import math
import os
import sqlite3
import tempfile
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Mapping

from .canonical import (
    CODEC_KEY,
    SerializationError,
    canonical_loads,
    decode,
    dumps_tree,
    register_codec,
    to_canonical,
)
from .log import EventLog, verify_events

__all__ = [
    "BLOB_CODEC",
    "BlobError",
    "MissingBlob",
    "CorruptBlob",
    "BlobRef",
    "BlobStore",
    "MemoryBlobStore",
    "DirectoryBlobStore",
    "SQLiteBlobStore",
    "sha256_bytes",
    "put_bytes",
    "get_bytes",
    "put_json",
    "get_json",
    "TENSOR_ITEMSIZE",
    "put_tensor_bytes",
    "get_tensor_bytes",
    "resolve_refs",
    "iter_blob_refs",
    "run_blob_refs",
    "BlobReport",
    "verify_blobs",
]

#: The ``"__codec__"`` value of a blob-reference envelope.
BLOB_CODEC = "blob"

_HEX = frozenset("0123456789abcdef")

#: Bytes per element of every dtype name a ``"tensor"`` reference may carry.
TENSOR_ITEMSIZE = {
    "bool": 1, "uint8": 1, "int8": 1, "int16": 2, "int32": 4, "int64": 8,
    "uint16": 2, "uint32": 4, "uint64": 8, "float16": 2, "bfloat16": 2,
    "float32": 4, "float64": 8, "complex64": 8, "complex128": 16,
}


class BlobError(RuntimeError):
    """Base class for blob-store failures."""


class MissingBlob(BlobError):
    """The store does not hold the blob.  ``sha256`` names it."""

    def __init__(self, sha256: Any) -> None:
        super().__init__(f"blob {sha256!r} is not in the store")
        self.sha256 = sha256


class CorruptBlob(BlobError):
    """The stored bytes do not match the digest (or the size) they are filed under.
    ``sha256`` names the blob."""

    def __init__(self, sha256: Any, detail: str) -> None:
        super().__init__(f"blob {sha256!r} is corrupt: {detail}")
        self.sha256 = sha256


def _is_digest(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX


def sha256_bytes(data: bytes) -> str:
    """Return the hex sha256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def _as_bytes(data: Any) -> bytes:
    if type(data) in (bytearray, memoryview):
        data = bytes(data)
    if type(data) is not bytes:
        raise TypeError(f"a blob is bytes, got {type(data).__name__}")
    return data


class BlobRef:
    """An immutable reference to one blob: ``sha256`` (hex), ``size`` (bytes), ``media``
    (a non-empty label saying what the bytes are) and ``meta`` (a canonical dict; a copy
    is returned by :attr:`meta`).

    Two references are equal iff all four fields are (meta compared as canonical JSON).
    A reference says nothing about *where* the blob is stored.
    """

    __slots__ = ("_sha256", "_size", "_media", "_meta_text")

    def __init__(self, sha256: str, size: int, media: str = "bytes", meta: Mapping[str, Any] | None = None) -> None:
        if not _is_digest(sha256):
            raise ValueError("BlobRef.sha256 must be a lowercase sha256 hex digest")
        if type(size) is not int or size < 0:
            raise ValueError("BlobRef.size must be an int >= 0")
        if not isinstance(media, str) or not media:
            raise ValueError("BlobRef.media must be a non-empty str")
        if meta is not None and not isinstance(meta, Mapping):
            raise ValueError("BlobRef.meta must be a mapping or None")
        tree = to_canonical(dict(meta or {}))
        if CODEC_KEY in tree:
            raise ValueError("BlobRef.meta must be a plain object, not a codec envelope")
        object.__setattr__(self, "_sha256", sha256)
        object.__setattr__(self, "_size", size)
        object.__setattr__(self, "_media", media)
        object.__setattr__(self, "_meta_text", dumps_tree(tree))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("BlobRef is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("BlobRef is immutable")

    @property
    def sha256(self) -> str:
        return self._sha256

    @property
    def size(self) -> int:
        return self._size

    @property
    def media(self) -> str:
        return self._media

    @property
    def meta(self) -> dict:
        return canonical_loads(self._meta_text)

    def fields(self) -> dict:
        """The codec fields ``{"sha256", "size", "media", "meta"}`` (canonical trees)."""
        return {"sha256": self._sha256, "size": self._size, "media": self._media, "meta": self.meta}

    def envelope(self) -> dict:
        """The canonical tree of this reference (what a log stores)."""
        return {CODEC_KEY: BLOB_CODEC, **self.fields()}

    @classmethod
    def from_fields(cls, fields: Mapping[str, Any]) -> "BlobRef":
        """Build a reference from codec fields or from a full envelope.  Raises
        :class:`~jepadag.canonical.SerializationError` when a field is missing, extra or
        malformed."""
        data = dict(fields)
        if data.get(CODEC_KEY, BLOB_CODEC) != BLOB_CODEC:
            raise SerializationError(f"not a {BLOB_CODEC!r} envelope")
        data.pop(CODEC_KEY, None)
        if set(data) != {"sha256", "size", "media", "meta"}:
            raise SerializationError(f"{BLOB_CODEC} envelope needs exactly sha256, size, media and meta")
        if type(data["meta"]) is not dict:
            raise SerializationError(f"{BLOB_CODEC} meta must be an object")
        try:
            return cls(data["sha256"], data["size"], data["media"], data["meta"])
        except ValueError as exc:
            raise SerializationError(f"malformed {BLOB_CODEC} envelope: {exc}") from exc

    def _key(self) -> tuple:
        return (self._sha256, self._size, self._media, self._meta_text)

    def __reduce__(self) -> tuple:
        return (BlobRef, (self._sha256, self._size, self._media, self.meta))

    def __copy__(self) -> "BlobRef":
        return self

    def __deepcopy__(self, memo: Any) -> "BlobRef":
        return self

    def __eq__(self, other: object) -> bool:
        return isinstance(other, BlobRef) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        return f"BlobRef({self._sha256[:12]}..., size={self._size}, media={self._media!r})"


register_codec(BLOB_CODEC, BlobRef, BlobRef.fields, BlobRef.from_fields)


# =========================================================================== stores


class BlobStore:
    """Bytes by sha256.  Subclasses implement ``_read``, ``_write``, ``_has`` and
    ``digests``; this class does the hashing and checking.

    Guarantees: :meth:`put` is idempotent (the same bytes are stored once and give the
    same digest); :meth:`get` re-hashes what it read and raises :class:`CorruptBlob`
    instead of returning bytes that do not match; a blob is never overwritten.
    ``puts`` counts calls of :meth:`put`, ``stored`` those that added a blob (the
    difference is what de-duplication saved), ``bytes_in`` the bytes offered.  The counters
    are per object and are not persisted.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.puts = 0
        self.stored = 0
        self.bytes_in = 0

    # ---- backend hooks
    def _read(self, sha256: str) -> bytes | None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _write(self, sha256: str, data: bytes) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _has(self, sha256: str) -> bool:  # pragma: no cover - abstract
        raise NotImplementedError

    def digests(self) -> list[str]:  # pragma: no cover - abstract
        """Return the digests of every stored blob, sorted."""
        raise NotImplementedError

    # ---- public
    def put(self, data: bytes) -> str:
        """Store ``data`` (``bytes``, ``bytearray`` or ``memoryview``) and return its hex
        sha256.  Bytes already stored are not written again."""
        raw = _as_bytes(data)
        digest = sha256_bytes(raw)
        with self._lock:
            self.puts += 1
            self.bytes_in += len(raw)
            if not self._has(digest):
                self._write(digest, raw)
                self.stored += 1
        return digest

    def get(self, sha256: str) -> bytes:
        """Return the bytes filed under ``sha256``.  Raises :class:`MissingBlob` when the
        store does not hold them and :class:`CorruptBlob` when what it holds hashes to
        something else."""
        if not _is_digest(sha256):
            raise MissingBlob(sha256)
        with self._lock:
            data = self._read(sha256)
        if data is None:
            raise MissingBlob(sha256)
        if sha256_bytes(data) != sha256:
            raise CorruptBlob(sha256, "the stored bytes hash to another digest")
        return data

    def has(self, sha256: Any) -> bool:
        """Return True iff a blob is filed under ``sha256`` (its bytes are not checked)."""
        with self._lock:
            return _is_digest(sha256) and self._has(sha256)

    def __contains__(self, sha256: object) -> bool:
        return self.has(sha256)

    def __len__(self) -> int:
        return len(self.digests())

    def total_bytes(self) -> int:
        """Return the total size of the stored blobs (reads every blob)."""
        with self._lock:
            return sum(len(self._read(d) or b"") for d in self.digests())


class MemoryBlobStore(BlobStore):
    """A :class:`BlobStore` in process memory (lost when the process ends)."""

    def __init__(self) -> None:
        super().__init__()
        self._blobs: dict[str, bytes] = {}

    def _read(self, sha256: str) -> bytes | None:
        return self._blobs.get(sha256)

    def _write(self, sha256: str, data: bytes) -> None:
        self._blobs[sha256] = data

    def _has(self, sha256: str) -> bool:
        return sha256 in self._blobs

    def digests(self) -> list[str]:
        with self._lock:
            return sorted(self._blobs)


class DirectoryBlobStore(BlobStore):
    """A :class:`BlobStore` in a directory: one file ``<root>/<first 2 hex>/<digest>``.

    A blob is written to a temporary file in the same directory and renamed into place,
    so a reader never sees a partial blob under a final name.  Nothing is fsynced.  Several
    processes may share the directory (the rename is idempotent: equal content).
    """

    def __init__(self, root: str) -> None:
        super().__init__()
        self.root = os.fspath(root)
        os.makedirs(self.root, exist_ok=True)

    def _path(self, sha256: str) -> str:
        return os.path.join(self.root, sha256[:2], sha256)

    def _read(self, sha256: str) -> bytes | None:
        try:
            with open(self._path(sha256), "rb") as handle:
                return handle.read()
        except FileNotFoundError:
            return None

    def _write(self, sha256: str, data: bytes) -> None:
        folder = os.path.join(self.root, sha256[:2])
        os.makedirs(folder, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=folder)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(tmp, self._path(sha256))
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _has(self, sha256: str) -> bool:
        return os.path.isfile(self._path(sha256))

    def digests(self) -> list[str]:
        out: list[str] = []
        with self._lock:
            for folder in sorted(os.listdir(self.root)):
                path = os.path.join(self.root, folder)
                if len(folder) != 2 or not os.path.isdir(path):
                    continue
                out.extend(name for name in os.listdir(path) if _is_digest(name) and name[:2] == folder)
        return sorted(out)


class SQLiteBlobStore(BlobStore):
    """A :class:`BlobStore` in a SQLite file (``":memory:"`` for a private database).
    One row per blob; each ``put`` is one transaction with SQLite's default durability."""

    def __init__(self, path: str) -> None:
        super().__init__()
        self.path = str(path)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.execute("CREATE TABLE IF NOT EXISTS blobs (sha256 TEXT PRIMARY KEY, data BLOB NOT NULL)")

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._conn.close()

    def _read(self, sha256: str) -> bytes | None:
        row = self._conn.execute("SELECT data FROM blobs WHERE sha256 = ?", (sha256,)).fetchone()
        return None if row is None else bytes(row[0])

    def _write(self, sha256: str, data: bytes) -> None:
        self._conn.execute("INSERT OR IGNORE INTO blobs (sha256, data) VALUES (?, ?)", (sha256, data))

    def _has(self, sha256: str) -> bool:
        return self._conn.execute("SELECT 1 FROM blobs WHERE sha256 = ?", (sha256,)).fetchone() is not None

    def digests(self) -> list[str]:
        with self._lock:
            return [row[0] for row in self._conn.execute("SELECT sha256 FROM blobs ORDER BY sha256")]


# =========================================================================== helpers


def _check_store(store: Any) -> BlobStore:
    if not isinstance(store, BlobStore):
        raise TypeError("store must be a BlobStore")
    return store


def put_bytes(store: BlobStore, data: bytes, *, media: str = "bytes", meta: Mapping[str, Any] | None = None) -> BlobRef:
    """Store ``data`` and return its :class:`BlobRef` (same bytes, media and meta -> an
    equal reference)."""
    raw = _as_bytes(data)
    ref = BlobRef(sha256_bytes(raw), len(raw), media, meta)  # validate before storing
    _check_store(store).put(raw)
    return ref


def get_bytes(store: BlobStore, ref: BlobRef) -> bytes:
    """Return the bytes ``ref`` names.  Raises :class:`MissingBlob`, or
    :class:`CorruptBlob` when the stored bytes do not match the digest or the size."""
    if not isinstance(ref, BlobRef):
        raise TypeError("ref must be a BlobRef")
    data = _check_store(store).get(ref.sha256)
    if len(data) != ref.size:
        raise CorruptBlob(ref.sha256, f"{len(data)} bytes stored, the reference says {ref.size}")
    return data


def put_json(store: BlobStore, value: Any, *, meta: Mapping[str, Any] | None = None) -> BlobRef:
    """Store the canonical JSON (UTF-8) of any canonical value -- a plan, a history, a
    transcript -- and return a reference with media ``"json"``.  Equal values give equal
    references.  Raises :class:`~jepadag.canonical.SerializationError` for a value that
    is not canonical."""
    text = dumps_tree(to_canonical(value))
    return put_bytes(store, text.encode("utf-8"), media="json", meta=meta)


def get_json(store: BlobStore, ref: BlobRef) -> Any:
    """Return the decoded value a ``"json"`` reference names (codecs applied, so a
    process that decodes tensors must have registered the tensor codec).  Raises
    ``ValueError`` for another media type, :class:`MissingBlob` / :class:`CorruptBlob`,
    and :class:`CorruptBlob` when the bytes are not canonical JSON."""
    if not isinstance(ref, BlobRef):
        raise TypeError("ref must be a BlobRef")
    if ref.media != "json":
        raise ValueError(f"not a json reference (media {ref.media!r})")
    data = get_bytes(store, ref)
    try:
        tree = canonical_loads(data.decode("utf-8"))
        if dumps_tree(tree).encode("utf-8") != data:
            raise SerializationError("not canonical JSON")
    except (UnicodeDecodeError, SerializationError) as exc:
        raise CorruptBlob(ref.sha256, f"not canonical JSON: {exc}") from exc
    return decode(tree)


def _tensor_meta(dtype: Any, shape: Any) -> tuple[str, list[int], int]:
    if dtype not in TENSOR_ITEMSIZE:
        raise ValueError(f"unsupported tensor dtype {dtype!r}")
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Iterable):
        raise ValueError("shape must be a sequence of ints")
    dims = list(shape)
    if any(type(n) is not int or n < 0 for n in dims):
        raise ValueError("shape must hold non-negative ints")
    return dtype, dims, math.prod(dims) * TENSOR_ITEMSIZE[dtype]


def put_tensor_bytes(store: BlobStore, data: bytes, dtype: str, shape: Iterable[int]) -> BlobRef:
    """Store the C-contiguous little-endian bytes of a tensor and return a reference with
    media ``"tensor"`` and ``meta = {"dtype", "shape"}``.

    The blob is the raw bytes only, so tensors with equal bytes share one blob whatever
    their shape; dtype and shape live in the reference (and so in every hash that covers
    it).  Raises ``ValueError`` for an unknown dtype, a bad shape, or a byte length that
    is not ``numel * itemsize``.  This function does not import torch; see
    ``jepadag.adapters.intact.tensor_blob`` for the tensor side."""
    name, dims, expected = _tensor_meta(dtype, shape)
    raw = _as_bytes(data)
    if len(raw) != expected:
        raise ValueError(f"tensor data has {len(raw)} bytes, expected {expected} for {name}{dims}")
    return put_bytes(store, raw, media="tensor", meta={"dtype": name, "shape": dims})


def get_tensor_bytes(store: BlobStore, ref: BlobRef) -> tuple[bytes, str, list[int]]:
    """Return ``(bytes, dtype name, shape)`` for a ``"tensor"`` reference.  Raises
    ``ValueError`` for another media type or malformed meta, :class:`MissingBlob`, and
    :class:`CorruptBlob` (digest, size, or a size that does not fit dtype and shape)."""
    if not isinstance(ref, BlobRef):
        raise TypeError("ref must be a BlobRef")
    if ref.media != "tensor":
        raise ValueError(f"not a tensor reference (media {ref.media!r})")
    meta = ref.meta
    if set(meta) != {"dtype", "shape"}:
        raise ValueError("a tensor reference carries exactly dtype and shape")
    name, dims, expected = _tensor_meta(meta["dtype"], meta["shape"])
    data = get_bytes(store, ref)
    if len(data) != expected:
        raise CorruptBlob(ref.sha256, f"{len(data)} bytes do not fit {name}{dims}")
    return data, name, dims


def resolve_refs(
    store: BlobStore,
    value: Any,
    *,
    decoders: Mapping[str, Callable[[BlobStore, BlobRef], Any]] | None = None,
) -> Any:
    """Return a copy of the decoded ``value`` in which every :class:`BlobRef` inside
    lists, tuples and dicts is replaced by what it names.

    ``"json"`` references become their value (resolved recursively), ``"bytes"``
    references their bytes; any other media needs an entry in ``decoders``
    (``{media: fn(store, ref)}``; an entry for ``"json"`` or ``"bytes"`` overrides the
    default) and raises ``ValueError`` without one -- nothing is left half-resolved
    silently.  Raises :class:`MissingBlob` / :class:`CorruptBlob` as the getters do."""
    table = dict(decoders or {})

    def walk(cur: Any) -> Any:
        if isinstance(cur, BlobRef):
            fn = table.get(cur.media)
            if fn is not None:
                return fn(store, cur)
            if cur.media == "json":
                return walk(get_json(store, cur))
            if cur.media == "bytes":
                return get_bytes(store, cur)
            raise ValueError(f"no decoder for blob media {cur.media!r}")
        if type(cur) is dict:
            return {k: walk(v) for k, v in cur.items()}
        if type(cur) in (list, tuple):
            return [walk(v) for v in cur]
        return cur

    return walk(value)


# =========================================================================== verification


def iter_blob_refs(tree: Any) -> Iterator[BlobRef]:
    """Yield every blob reference inside a canonical *tree* (a logged payload), in
    document order, repeats included.  A malformed ``"blob"`` envelope raises
    :class:`~jepadag.canonical.SerializationError`.  References inside a stored blob (a
    ``"json"`` blob that itself mentions blobs) are not followed here."""
    stack = [tree]
    while stack:
        cur = stack.pop()
        if type(cur) is dict:
            if cur.get(CODEC_KEY) == BLOB_CODEC:
                yield BlobRef.from_fields(cur)
                continue
            stack.extend(cur[k] for k in sorted(cur, reverse=True))
        elif type(cur) is list:
            stack.extend(reversed(cur))


def run_blob_refs(source: Any, run_id: str | None = None) -> list[dict]:
    """List every blob reference a run's events mention: ``{"seq", "type", "node_id",
    "ref"}`` per occurrence, in log order.  ``source`` is an
    :class:`~jepadag.log.EventLog` (with ``run_id``; the hash chain is verified first) or
    an iterable of events."""
    if isinstance(source, EventLog):
        if run_id is None:
            raise ValueError("run_id is required with an EventLog")
        events = source.read(run_id)
        if not events:
            raise ValueError(f"unknown run {run_id!r}")
        verify_events(events, run_id)
    else:
        events = list(source)
    out: list[dict] = []
    for event in events:
        for ref in iter_blob_refs(event.payload):
            out.append({"seq": event.seq, "type": event.type, "node_id": event.node_id, "ref": ref})
    return out


@dataclass(frozen=True)
class BlobReport:
    """Result of :func:`verify_blobs`.  ``ok`` is true iff ``problems`` is empty.
    ``mentions`` counts reference occurrences in the run's events, ``distinct`` distinct
    digests, ``referenced_bytes`` the summed size of the distinct blobs (by the sizes the
    references declare) and ``inline_bytes_avoided`` the summed size over all mentions
    minus that (what storing each mention inline would have added, before base64).  Each
    problem is ``{"code", "sha256", "seq", "node_id", "detail"}`` with ``code`` one of
    ``missing_blob``, ``corrupt_blob``, ``size_mismatch``, ``malformed_ref``,
    ``nested_missing_blob`` / ``nested_corrupt_blob`` / ``nested_size_mismatch`` /
    ``nested_malformed_ref`` (a reference found inside a ``"json"`` blob)."""

    run_id: str
    ok: bool
    mentions: int
    distinct: int
    referenced_bytes: int
    inline_bytes_avoided: int
    problems: tuple


def verify_blobs(source: Any, run_id: str | None = None, *, store: BlobStore, nested: bool = True) -> BlobReport:
    """Check that every blob reference a run mentions resolves in ``store`` and matches.

    For each distinct reference: the store holds the digest (``missing_blob``), the
    stored bytes hash to it (``corrupt_blob``) and have the declared size
    (``size_mismatch``); a ``"tensor"`` reference's size fits its dtype and shape and a
    ``"json"`` blob is canonical JSON (``corrupt_blob``).  With ``nested=True``
    references inside ``"json"`` blobs are checked too, to any depth.  A malformed
    envelope in the log is ``malformed_ref``.  Problems are returned, never raised; only
    a broken hash chain (:class:`~jepadag.log.ChainError`) or an unknown run
    (``ValueError``) raises.  The check reads every referenced blob once."""
    _check_store(store)
    if isinstance(source, EventLog):
        if run_id is None:
            raise ValueError("run_id is required with an EventLog")
        events = source.read(run_id)
        if not events:
            raise ValueError(f"unknown run {run_id!r}")
        verify_events(events, run_id)
    else:
        events = list(source)
    problems: list[dict] = []
    checked: dict[BlobRef, bool] = {}
    top: dict[str, int] = {}
    mentions = 0
    total = 0

    def check(ref: BlobRef, seq: Any, node_id: Any, prefix: str = "") -> None:
        if ref in checked:
            return
        checked[ref] = True

        def problem(code: str, detail: str) -> None:
            problems.append({"code": prefix + code, "sha256": ref.sha256, "seq": seq,
                             "node_id": node_id, "detail": detail})

        try:
            data = store.get(ref.sha256)
        except MissingBlob as exc:
            problem("missing_blob", str(exc))
            return
        except CorruptBlob as exc:
            problem("corrupt_blob", str(exc))
            return
        if len(data) != ref.size:
            problem("size_mismatch", f"{len(data)} bytes stored, the reference says {ref.size}")
            return
        if ref.media == "tensor":
            try:
                get_tensor_bytes(store, ref)
            except (ValueError, BlobError) as exc:
                problem("corrupt_blob", f"not a valid tensor payload: {exc}")
        elif ref.media == "json":
            try:
                tree = canonical_loads(data.decode("utf-8"))
                if dumps_tree(tree).encode("utf-8") != data:
                    raise SerializationError("not canonical JSON")
            except (UnicodeDecodeError, SerializationError) as exc:
                problem("corrupt_blob", f"not canonical JSON: {exc}")
                return
            if nested:
                try:
                    inner = list(iter_blob_refs(tree))
                except SerializationError as exc:
                    problems.append({"code": "nested_malformed_ref", "sha256": ref.sha256, "seq": seq,
                                     "node_id": node_id, "detail": str(exc)})
                    return
                for child in inner:
                    check(child, seq, node_id, "nested_")

    for event in events:
        try:
            refs = list(iter_blob_refs(event.payload))
        except SerializationError as exc:
            problems.append({"code": "malformed_ref", "sha256": None, "seq": event.seq,
                             "node_id": event.node_id, "detail": str(exc)})
            continue
        for ref in refs:
            mentions += 1
            total += ref.size
            top.setdefault(ref.sha256, ref.size)
            check(ref, event.seq, event.node_id)
    distinct_bytes = sum(top.values())
    rid = run_id if run_id is not None else (events[0].run_id if events else "")
    return BlobReport(
        run_id=rid,
        ok=not problems,
        mentions=mentions,
        distinct=len(top),
        referenced_bytes=distinct_bytes,
        inline_bytes_avoided=max(0, total - distinct_bytes),
        problems=tuple(problems),
    )

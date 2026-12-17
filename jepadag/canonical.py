"""Strict canonical serialization (invariant J1).

Every value that enters the jepadag event log -- node outputs, node params, activity
requests and results, fingerprints -- passes through this module.  The contract:

* **Canonical JSON.**  ``json.dumps(tree, sort_keys=True, separators=(",", ":"),
  allow_nan=False, ensure_ascii=True)``.  The same value always yields the same bytes.
* **Exact JSON types only.**  ``None``, ``bool``, ``int``, ``float`` (finite), ``str``,
  ``list``, ``tuple`` and ``dict`` with ``str`` keys are accepted *by exact type*.
  Subclasses (``IntEnum``, ``numpy.float64``, ``OrderedDict``, named tuples, ...) are not
  silently coerced: they must be converted by the caller or handled by a registered
  codec.  Tuples are encoded as JSON arrays and therefore decode as lists; because the
  runner only ever folds the *logged* form, live and replayed graphs never diverge.
* **Floats round-trip exactly.**  Python's ``float.__repr__`` is the shortest string that
  parses back to the identical binary64 value (``-0.0`` and subnormals included).
  ``nan``/``inf`` raise :class:`SerializationError`.
* **Everything else goes through a codec or fails.**  A codec registered with
  :func:`register_codec` turns an object into ``{"__codec__": name, **fields}``;
  :func:`decode` reverses it.  An object with no matching codec raises
  :class:`SerializationError` -- nothing is ever ``str()``-ed (the DYNDAG
  ``store.py`` ``_json_default`` gap).
* **Reserved key.**  ``"__codec__"`` is reserved for codec envelopes.  A dict carrying it
  is accepted only as an already-encoded envelope of a *registered* codec (this keeps
  :func:`to_canonical` idempotent); otherwise :class:`SerializationError`.

Two layers are exposed:

* object layer -- :func:`to_canonical`, :func:`canonical_dumps`, :func:`canonical_bytes`,
  :func:`sha256_hex` apply codecs to arbitrary Python values;
* tree layer -- :func:`validate_tree`, :func:`dumps_tree`, :func:`tree_sha256` operate on
  values that are *already* plain JSON (e.g. read back from a log).  The tree layer never
  consults the codec registry, so a log containing tensor envelopes can be hashed and
  verified in a process that never imported torch.

Built-in codecs: ``bytes`` (base64) and ``fraction`` (exact numerator/denominator, so
attribution values never degrade to floats).  The torch tensor codec is registered by
``jepadag.adapters.intact``.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import threading
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Union

__all__ = [
    "CODEC_KEY",
    "SerializationError",
    "register_codec",
    "unregister_codec",
    "codec_names",
    "to_canonical",
    "canonical_dumps",
    "canonical_bytes",
    "canonical_loads",
    "sha256_hex",
    "decode",
    "roundtrip",
    "as_tree",
    "validate_tree",
    "dumps_tree",
    "tree_sha256",
]

#: The reserved key that marks a codec envelope.
CODEC_KEY = "__codec__"

_SCALAR_TYPES = (str, int, float, bool)


class SerializationError(TypeError, ValueError):
    """A value cannot be represented canonically.

    Raised for: objects with no registered codec, non-finite floats, non-``str`` dict
    keys, misuse of the reserved ``"__codec__"`` key, reference cycles, unknown codec
    names on decode, and malformed JSON text.  Subclasses both ``TypeError`` and
    ``ValueError`` so callers written against :func:`json.dumps` semantics still catch it.
    """


Matcher = Union[type, tuple, Callable[[Any], bool]]


@dataclass(frozen=True)
class _Codec:
    name: str
    matcher: Matcher
    encode: Callable[[Any], dict]
    decode: Callable[[dict], Any]

    def matches(self, obj: Any) -> bool:
        if isinstance(self.matcher, type) or (
            isinstance(self.matcher, tuple) and all(isinstance(t, type) for t in self.matcher)
        ):
            return isinstance(obj, self.matcher)
        return bool(self.matcher(obj))


_CODECS: dict[str, _Codec] = {}
_CODEC_LOCK = threading.Lock()


def register_codec(
    name: str,
    type_or_predicate: Matcher,
    encode: Callable[[Any], dict],
    decode: Callable[[dict], Any],
    *,
    replace: bool = False,
) -> None:
    """Register a codec that makes a non-JSON type serializable.

    Contract:
      * ``name`` -- non-empty ``str``; it becomes the ``"__codec__"`` value.
      * ``type_or_predicate`` -- a type (or tuple of types) matched with ``isinstance``,
        or a one-argument predicate.  Codecs are consulted in registration order, and
        only for values that are not exact JSON types.
      * ``encode(obj) -> dict`` -- returns the envelope fields (``str`` keys, not
        containing ``"__codec__"``); field values may themselves be any encodable value
        (including objects handled by other codecs).
      * ``decode(fields) -> obj`` -- receives the envelope fields with nested envelopes
        already decoded, and must invert ``encode`` exactly.
      * Registering an existing ``name`` raises ``ValueError`` unless ``replace=True`` or
        the matcher/encode/decode are the identical objects (idempotent re-registration).
    """
    if not isinstance(name, str) or not name:
        raise ValueError("codec name must be a non-empty str")
    if not (callable(encode) and callable(decode)):
        raise TypeError("codec encode and decode must be callable")
    is_type = isinstance(type_or_predicate, type) or (
        isinstance(type_or_predicate, tuple)
        and type_or_predicate
        and all(isinstance(t, type) for t in type_or_predicate)
    )
    if not is_type and not callable(type_or_predicate):
        raise TypeError("type_or_predicate must be a type, a tuple of types, or a callable")
    codec = _Codec(name, type_or_predicate, encode, decode)
    with _CODEC_LOCK:
        existing = _CODECS.get(name)
        if existing is not None and not replace:
            if (existing.matcher, existing.encode, existing.decode) == (
                codec.matcher,
                codec.encode,
                codec.decode,
            ):
                return
            raise ValueError(f"codec {name!r} is already registered (pass replace=True)")
        _CODECS[name] = codec


def unregister_codec(name: str) -> None:
    """Remove a codec by name.  Raises ``KeyError`` if it is not registered."""
    with _CODEC_LOCK:
        del _CODECS[name]


def codec_names() -> tuple[str, ...]:
    """Return the registered codec names in registration (= lookup) order."""
    with _CODEC_LOCK:
        return tuple(_CODECS)


def _find_codec(obj: Any) -> _Codec | None:
    with _CODEC_LOCK:
        codecs = tuple(_CODECS.values())
    for codec in codecs:
        if codec.matches(obj):
            return codec
    return None


def _describe(obj: Any) -> str:
    t = type(obj)
    return f"{t.__module__}.{t.__qualname__}"


def to_canonical(obj: Any) -> Any:
    """Encode ``obj`` into a fresh plain-JSON tree (codecs applied), or raise.

    The result contains only ``None``/``bool``/``int``/finite ``float``/``str``/``list``/
    ``dict[str, ...]`` and is safe to pass to :func:`dumps_tree`.  The function is
    idempotent: ``to_canonical(to_canonical(x)) == to_canonical(x)`` (envelopes of
    registered codecs are passed through with their fields re-validated).

    Raises :class:`SerializationError` as documented in the module docstring.
    """
    return _encode(obj, set())


def _encode(obj: Any, active: set[int]) -> Any:
    t = type(obj)
    if obj is None or t in _SCALAR_TYPES:
        if t is float and not math.isfinite(obj):
            raise SerializationError(f"non-finite float {obj!r} is not canonical JSON")
        return obj
    if t is dict:
        oid = id(obj)
        if oid in active:
            raise SerializationError("reference cycle in value")
        active.add(oid)
        try:
            if CODEC_KEY in obj:
                name = obj[CODEC_KEY]
                if not isinstance(name, str) or name not in codec_names():
                    raise SerializationError(
                        f"dict uses the reserved key {CODEC_KEY!r} but {name!r} is not a "
                        "registered codec"
                    )
            out: dict[str, Any] = {}
            for k, v in obj.items():
                if type(k) is not str:
                    raise SerializationError(
                        f"dict keys must be str, got {_describe(k)} ({k!r})"
                    )
                out[k] = _encode(v, active)
            return out
        finally:
            active.discard(oid)
    if t is list or t is tuple:
        oid = id(obj)
        if oid in active:
            raise SerializationError("reference cycle in value")
        active.add(oid)
        try:
            return [_encode(v, active) for v in obj]
        finally:
            active.discard(oid)
    codec = _find_codec(obj)
    if codec is None:
        raise SerializationError(
            f"cannot canonically serialize object of type {_describe(obj)}; convert it to "
            "a JSON type or register a codec with jepadag.canonical.register_codec"
        )
    fields = codec.encode(obj)
    if type(fields) is not dict:
        raise SerializationError(
            f"codec {codec.name!r} encode() must return a dict, got {_describe(fields)}"
        )
    if CODEC_KEY in fields:
        raise SerializationError(f"codec {codec.name!r} fields may not contain {CODEC_KEY!r}")
    oid = id(obj)
    if oid in active:
        raise SerializationError("reference cycle in value")
    active.add(oid)
    try:
        encoded = _encode(fields, active)
    finally:
        active.discard(oid)
    envelope = {CODEC_KEY: codec.name}
    envelope.update(encoded)
    return envelope


def validate_tree(tree: Any) -> None:
    """Check that ``tree`` is plain canonical JSON (no codec lookup), or raise.

    Accepted: exact ``None``/``bool``/``int``/finite ``float``/``str``, ``list`` and
    ``dict`` with ``str`` keys, recursively.  Tuples are *not* accepted here (a tree is
    what :func:`to_canonical` or a JSON parser produces).  Codec envelopes are ordinary
    dicts at this layer.  Raises :class:`SerializationError`.
    """
    _validate(tree, set())


def _validate(cur: Any, active: set[int]) -> None:
    t = type(cur)
    if cur is None or t in _SCALAR_TYPES:
        if t is float and not math.isfinite(cur):
            raise SerializationError(f"non-finite float {cur!r} in tree")
        return
    if t is dict or t is list:
        oid = id(cur)
        if oid in active:
            raise SerializationError("reference cycle in tree")
        active.add(oid)
        try:
            if t is dict:
                for k, v in cur.items():
                    if type(k) is not str:
                        raise SerializationError(
                            f"tree dict key must be str, got {_describe(k)}"
                        )
                    _validate(v, active)
            else:
                for v in cur:
                    _validate(v, active)
        finally:
            active.discard(oid)
        return
    raise SerializationError(f"value of type {_describe(cur)} is not a canonical JSON tree")


def dumps_tree(tree: Any) -> str:
    """Return the canonical JSON text of a plain-JSON ``tree`` (validated first)."""
    validate_tree(tree)
    return json.dumps(
        tree, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True
    )


def tree_sha256(tree: Any) -> str:
    """Return ``sha256(dumps_tree(tree).encode("utf-8")).hexdigest()``."""
    return hashlib.sha256(dumps_tree(tree).encode("utf-8")).hexdigest()


def canonical_dumps(obj: Any) -> str:
    """Return the canonical JSON text of ``obj`` (codecs applied).

    Equal values give byte-identical text; raises :class:`SerializationError` for values
    that are not canonically representable.
    """
    return dumps_tree(to_canonical(obj))


def canonical_bytes(obj: Any) -> bytes:
    """Return ``canonical_dumps(obj).encode("utf-8")`` (pure ASCII by construction)."""
    return canonical_dumps(obj).encode("utf-8")


def sha256_hex(obj: Any) -> str:
    """Return the hex SHA-256 of ``canonical_bytes(obj)``."""
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def _reject_constant(name: str) -> Any:
    raise SerializationError(f"non-finite JSON constant {name!r} is not canonical")


def canonical_loads(text: str) -> Any:
    """Parse canonical JSON text into a plain tree (no codec decoding).

    ``NaN``/``Infinity`` literals and malformed text raise :class:`SerializationError`.
    """
    try:
        return json.loads(text, parse_constant=_reject_constant)
    except SerializationError:
        raise
    except (TypeError, ValueError) as exc:
        raise SerializationError(f"malformed JSON: {exc}") from exc


def decode(obj: Any) -> Any:
    """Return a fresh Python value with every codec envelope in ``obj`` decoded.

    ``obj`` is a plain tree (as produced by :func:`to_canonical` or read from a log).
    Envelopes are decoded bottom-up: nested envelopes inside a codec's fields are decoded
    before that codec's ``decode`` is called.  Lists, dicts and scalars are copied.
    Unknown codec names, or a codec ``decode`` that raises, give
    :class:`SerializationError`.
    """
    t = type(obj)
    if obj is None or t in _SCALAR_TYPES:
        return obj
    if t is list or t is tuple:
        return [decode(v) for v in obj]
    if t is dict:
        if CODEC_KEY in obj:
            name = obj[CODEC_KEY]
            with _CODEC_LOCK:
                codec = _CODECS.get(name) if isinstance(name, str) else None
            if codec is None:
                raise SerializationError(f"unknown codec {name!r} in envelope")
            fields = {k: decode(v) for k, v in obj.items() if k != CODEC_KEY}
            try:
                return codec.decode(fields)
            except SerializationError:
                raise
            except Exception as exc:  # a broken envelope is a serialization failure
                raise SerializationError(f"codec {name!r} failed to decode: {exc}") from exc
        return {k: decode(v) for k, v in obj.items()}
    raise SerializationError(f"cannot decode value of type {_describe(obj)}")


def as_tree(obj: Any) -> Any:
    """Return a fresh plain-JSON tree for ``obj``.

    If ``obj`` already is a plain canonical tree (see :func:`validate_tree`) a deep copy is
    returned *without consulting the codec registry* -- so trees read back from a log,
    including envelopes of codecs not registered in this process, can be re-logged
    verbatim.  Otherwise ``obj`` is encoded with :func:`to_canonical`.
    """
    try:
        text = dumps_tree(obj)
    except SerializationError:
        return to_canonical(obj)
    return canonical_loads(text)


def roundtrip(obj: Any) -> Any:
    """Return ``decode(canonical_loads(canonical_dumps(obj)))``.

    This is exactly the value a replay observes, so executors that hand values to
    downstream consumers should be judged by it, not by the original object.
    """
    return decode(canonical_loads(canonical_dumps(obj)))


# ----------------------------------------------------------------- built-in codecs


def _bytes_encode(value: bytes) -> dict:
    return {"b64": base64.b64encode(value).decode("ascii")}


def _bytes_decode(fields: dict) -> bytes:
    data = fields.get("b64")
    if not isinstance(data, str):
        raise SerializationError("bytes envelope needs a str 'b64' field")
    try:
        return base64.b64decode(data.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError) as exc:
        raise SerializationError(f"invalid base64 in bytes envelope: {exc}") from exc


def _fraction_encode(value: Fraction) -> dict:
    return {"n": value.numerator, "d": value.denominator}


def _fraction_decode(fields: dict) -> Fraction:
    n, d = fields.get("n"), fields.get("d")
    if type(n) is not int or type(d) is not int or d <= 0:
        raise SerializationError("fraction envelope needs int 'n' and positive int 'd'")
    value = Fraction(n, d)
    if value.denominator != d:
        raise SerializationError("fraction envelope is not in lowest terms")
    return value


register_codec("bytes", bytes, _bytes_encode, _bytes_decode)
register_codec("fraction", Fraction, _fraction_encode, _fraction_decode)

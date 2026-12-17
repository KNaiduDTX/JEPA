"""J1: strict canonical serialization with a codec registry."""

from __future__ import annotations

import enum
import hashlib
import json
import math
import struct
from collections import OrderedDict
from fractions import Fraction

import pytest

from jepadag.canonical import (
    CODEC_KEY,
    SerializationError,
    as_tree,
    canonical_bytes,
    canonical_dumps,
    canonical_loads,
    codec_names,
    decode,
    dumps_tree,
    register_codec,
    roundtrip,
    sha256_hex,
    to_canonical,
    tree_sha256,
    unregister_codec,
    validate_tree,
)


def test_canonical_text_is_sorted_compact_and_order_independent():
    a = {"b": 1, "a": [1, 2.5, None, True, "x"], "c": {"z": 0, "y": -1}}
    b = {"c": {"y": -1, "z": 0}, "a": [1, 2.5, None, True, "x"], "b": 1}
    assert canonical_dumps(a) == canonical_dumps(b)
    assert canonical_dumps(a) == '{"a":[1,2.5,null,true,"x"],"b":1,"c":{"y":-1,"z":0}}'
    assert canonical_bytes(a) == canonical_dumps(a).encode("utf-8")
    assert sha256_hex(a) == hashlib.sha256(canonical_bytes(a)).hexdigest()


def test_non_ascii_is_escaped_deterministically():
    assert canonical_dumps({"k": "é∑"}) == '{"k":"\\u00e9\\u2211"}'
    assert roundtrip({"k": "é∑"}) == {"k": "é∑"}


@pytest.mark.parametrize(
    "value",
    [0.1, 1 / 3, -0.0, 5e-324, 2.2250738585072014e-308, 1e16, 123456789.123456789,
     math.pi, -1.7976931348623157e308, 2.0**-1074 * 3],
)
def test_floats_round_trip_bit_exactly(value):
    back = roundtrip({"x": value})["x"]
    assert type(back) is float
    assert struct.pack("<d", back) == struct.pack("<d", value)


def test_ints_and_bools_keep_their_types():
    big = 2**80 + 1
    out = roundtrip({"big": big, "t": True, "f": False, "one": 1, "onef": 1.0})
    assert out["big"] == big and type(out["big"]) is int
    assert out["t"] is True and out["f"] is False
    assert type(out["one"]) is int and type(out["onef"]) is float


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_floats_are_refused(bad):
    with pytest.raises(SerializationError):
        canonical_dumps({"x": bad})
    with pytest.raises(SerializationError):
        validate_tree([bad])


def test_nan_literals_are_refused_on_parse():
    with pytest.raises(SerializationError):
        canonical_loads('{"x": NaN}')
    with pytest.raises(SerializationError):
        canonical_loads("{not json")


class _Opaque:
    def __repr__(self) -> str:  # DYNDAG would silently log this string
        return "<tensor>"


class _Color(enum.IntEnum):
    RED = 1


@pytest.mark.parametrize(
    "bad",
    [
        _Opaque(),
        {1, 2},
        frozenset({1}),
        _Color.RED,
        OrderedDict(a=1),
        bytearray(b"x"),
        complex(1, 2),
        object(),
        type,
    ],
)
def test_unknown_objects_raise_instead_of_being_stringified(bad):
    with pytest.raises(SerializationError):
        canonical_dumps({"value": bad})


def test_serialization_error_is_both_type_and_value_error():
    assert issubclass(SerializationError, TypeError)
    assert issubclass(SerializationError, ValueError)


def test_non_string_keys_are_refused():
    with pytest.raises(SerializationError):
        canonical_dumps({1: "a"})
    with pytest.raises(SerializationError):
        canonical_dumps({("a",): 1})


def test_reference_cycles_are_refused():
    a: list = []
    a.append(a)
    with pytest.raises(SerializationError):
        canonical_dumps(a)
    d: dict = {}
    d["self"] = d
    with pytest.raises(SerializationError):
        canonical_dumps(d)


def test_shared_subtrees_are_fine():
    shared = [1, 2]
    assert roundtrip({"a": shared, "b": shared}) == {"a": [1, 2], "b": [1, 2]}


def test_tuples_encode_as_arrays():
    assert canonical_dumps({"t": (1, (2, 3))}) == '{"t":[1,[2,3]]}'
    assert roundtrip({"t": (1, 2)}) == {"t": [1, 2]}


def test_bytes_codec_round_trips_exactly():
    raw = bytes(range(256))
    tree = to_canonical({"blob": raw})
    assert tree["blob"][CODEC_KEY] == "bytes"
    assert decode(tree) == {"blob": raw}
    assert roundtrip(raw) == raw
    assert "bytes" in codec_names() and "fraction" in codec_names()


def test_fraction_codec_is_exact():
    value = {"phi": [Fraction(-7, 12), Fraction(5, 12), Fraction(0)]}
    assert roundtrip(value) == value
    with pytest.raises(SerializationError):
        decode({CODEC_KEY: "fraction", "n": 2, "d": 4})  # not in lowest terms


def test_reserved_codec_key_in_user_dict_is_refused():
    with pytest.raises(SerializationError):
        canonical_dumps({CODEC_KEY: "not-a-codec", "x": 1})


def test_to_canonical_is_idempotent_for_registered_envelopes():
    tree = to_canonical({"b": b"\x00\xff", "f": Fraction(1, 3)})
    assert to_canonical(tree) == tree
    assert canonical_dumps(tree) == canonical_dumps({"b": b"\x00\xff", "f": Fraction(1, 3)})


class _Vec:
    def __init__(self, xs):
        self.xs = list(xs)

    def __eq__(self, other):
        return isinstance(other, _Vec) and self.xs == other.xs


def test_custom_codec_registration_decode_and_unregister():
    def enc(v):
        return {"xs": v.xs, "raw": bytes(len(v.xs))}  # nested codec value (bytes)

    def dec(fields):
        assert fields["raw"] == bytes(len(fields["xs"]))  # nested envelope decoded first
        return _Vec(fields["xs"])

    register_codec("test_vec", _Vec, enc, dec)
    try:
        register_codec("test_vec", _Vec, enc, dec)  # identical re-registration is a no-op
        with pytest.raises(ValueError):
            register_codec("test_vec", _Vec, enc, lambda f: None)
        tree = to_canonical({"v": _Vec([1.5, 2])})
        assert tree["v"][CODEC_KEY] == "test_vec"
        assert decode(tree)["v"] == _Vec([1.5, 2])
    finally:
        unregister_codec("test_vec")
    with pytest.raises(SerializationError):
        decode(tree)  # unknown codec after unregistering
    with pytest.raises(SerializationError):
        to_canonical(_Vec([1]))


def test_predicate_codec_and_bad_encoders():
    register_codec("test_pred", lambda o: isinstance(o, complex), lambda c: {"re": c.real, "im": c.imag},
                   lambda f: complex(f["re"], f["im"]))
    register_codec("test_bad", lambda o: isinstance(o, range), lambda r: [r.start], lambda f: None)
    try:
        assert roundtrip(1 + 2j) == 1 + 2j
        with pytest.raises(SerializationError):
            to_canonical(range(3))  # encode() must return a dict
    finally:
        unregister_codec("test_pred")
        unregister_codec("test_bad")


def test_tree_layer_does_not_consult_codecs():
    foreign = {CODEC_KEY: "torch.tensor", "data": "AAAA"}
    validate_tree({"x": foreign})
    assert json.loads(dumps_tree({"x": foreign})) == {"x": foreign}
    assert len(tree_sha256(foreign)) == 64
    assert as_tree({"x": foreign}) == {"x": foreign}  # verbatim, even though unregistered
    with pytest.raises(SerializationError):
        validate_tree({"x": (1, 2)})  # tuples are not trees
    with pytest.raises(SerializationError):
        to_canonical({"x": foreign})  # the object layer is strict


def test_as_tree_encodes_objects_and_copies_trees():
    src = {"a": [1, {"b": 2}]}
    out = as_tree(src)
    assert out == src and out is not src and out["a"] is not src["a"]
    assert as_tree({"raw": b"x"})["raw"][CODEC_KEY] == "bytes"

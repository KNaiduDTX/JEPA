"""INTACT adapter, part 1: the torch tensor codec (I8), checkpoint fingerprints and the
symbolic pairing tables.  Torch is optional for the package; these tests skip without it."""

from __future__ import annotations

import base64
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from jepadag.adapters import intact  # noqa: E402
from jepadag.adapters.intact import (  # noqa: E402
    TENSOR_CODEC,
    checkpoint_fingerprint,
    context_pairing,
    decode_tensor,
    encode_tensor,
    register_tensor_codec,
    tensor_bytes,
    tiny_intact,
)
from jepadag.canonical import (  # noqa: E402
    SerializationError,
    canonical_dumps,
    canonical_loads,
    codec_names,
    decode,
    roundtrip,
    sha256_hex,
    to_canonical,
)

REPO = Path(__file__).resolve().parents[2]


def _bits_equal(a, b) -> bool:
    """Exact equality of dtype, shape and raw bytes (NaN payloads and -0.0 included)."""
    return a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape) and tensor_bytes(a) == tensor_bytes(b)


# ------------------------------------------------------------------------ tensor codec


def test_codec_is_registered_on_import():
    assert TENSOR_CODEC in codec_names()
    register_tensor_codec()  # idempotent
    assert codec_names().count(TENSOR_CODEC) == 1


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.int64, torch.int32,
     torch.int16, torch.int8, torch.uint8, torch.bool, torch.complex64, torch.complex128],
)
def test_tensor_round_trip_is_bit_exact_for_every_dtype(dtype):
    generator = torch.Generator().manual_seed(7)
    if dtype == torch.bool:
        value = torch.rand((3, 4), generator=generator) > 0.5
    elif dtype.is_complex:
        value = torch.randn((3, 4), generator=generator, dtype=dtype)
    elif dtype.is_floating_point:
        value = torch.randn((3, 4), generator=generator).to(dtype)
    else:
        value = torch.randint(-100 if dtype != torch.uint8 else 0, 100, (3, 4), generator=generator).to(dtype)
    back = roundtrip(value)
    assert torch.is_tensor(back) and _bits_equal(back, value)
    assert torch.equal(back, value)


def test_special_float_values_survive_exactly():
    value = torch.tensor([-0.0, 0.0, float("inf"), -float("inf"), float("nan"), 1e-45, 3.4e38])
    back = roundtrip(value)
    assert _bits_equal(back, value)
    assert torch.signbit(back[0]) and not torch.signbit(back[1])
    assert torch.isnan(back[4])


@pytest.mark.parametrize("shape", [(), (0,), (2, 0, 3), (1,), (2, 3, 4)])
def test_scalar_and_empty_shapes(shape):
    value = torch.arange(int(torch.tensor(shape).prod()) if shape else 1, dtype=torch.float32).reshape(shape)
    back = roundtrip(value)
    assert _bits_equal(back, value) and tuple(back.shape) == shape


def test_strides_device_and_grad_are_not_part_of_the_value():
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    transposed = base.t()
    assert not transposed.is_contiguous()
    assert canonical_dumps(transposed) == canonical_dumps(transposed.contiguous())
    leaf = base.clone().requires_grad_(True)
    assert canonical_dumps(leaf) == canonical_dumps(base)
    back = roundtrip(transposed)
    assert back.is_contiguous() and torch.equal(back, transposed)
    conj = torch.tensor([1 + 2j], dtype=torch.complex64).conj()
    assert torch.equal(roundtrip(conj), torch.tensor([1 - 2j], dtype=torch.complex64))


def test_envelope_layout_is_little_endian_base64():
    value = torch.tensor([1.5, -2.0], dtype=torch.float32)
    tree = to_canonical(value)
    assert tree == {
        "__codec__": TENSOR_CODEC,
        "dtype": "float32",
        "shape": [2],
        "data": base64.b64encode(b"\x00\x00\xc0?\x00\x00\x00\xc0").decode("ascii"),
    }
    assert encode_tensor(value) == {k: v for k, v in tree.items() if k != "__codec__"}
    assert _bits_equal(decode_tensor(encode_tensor(value)), value)


def test_nested_tensors_in_dicts_hash_deterministically():
    payload = {"plan": torch.ones(1, 2, 3), "meta": {"energy": 0.25, "ids": ("a", "b")}}
    assert sha256_hex(payload) == sha256_hex({"meta": {"ids": ["a", "b"], "energy": 0.25},
                                              "plan": torch.ones(1, 2, 3)})
    assert sha256_hex(payload) != sha256_hex({**payload, "plan": torch.ones(1, 2, 3, dtype=torch.float64)})
    decoded = decode(canonical_loads(canonical_dumps(payload)))
    assert torch.equal(decoded["plan"], payload["plan"]) and decoded["meta"]["ids"] == ["a", "b"]


@pytest.mark.parametrize(
    "fields",
    [
        {"dtype": "float32", "shape": [2], "data": base64.b64encode(b"\x00" * 7).decode()},
        {"dtype": "float31", "shape": [1], "data": base64.b64encode(b"\x00" * 4).decode()},
        {"dtype": "float32", "shape": [-1], "data": ""},
        {"dtype": "float32", "shape": [1.0], "data": base64.b64encode(b"\x00" * 4).decode()},
        {"dtype": "float32", "shape": [1], "data": "not base64!"},
        {"dtype": "bool", "shape": [2], "data": base64.b64encode(b"\x00\x02").decode()},
        {"dtype": "float32", "shape": [1]},
        {"dtype": "float32", "shape": [1], "data": base64.b64encode(b"\x00" * 4).decode(), "x": 1},
    ],
)
def test_malformed_envelopes_fail_closed(fields):
    with pytest.raises(SerializationError):
        decode({"__codec__": TENSOR_CODEC, **fields})


def test_unsupported_tensors_are_refused_not_stringified():
    with pytest.raises(SerializationError):
        to_canonical(torch.empty(2, device="meta"))
    with pytest.raises(SerializationError):
        to_canonical(torch.eye(2).to_sparse())


def test_importing_the_adapter_does_not_import_torch():
    code = (
        "import sys\n"
        "import jepadag.adapters.intact as m\n"
        "from jepadag.canonical import codec_names\n"
        "assert 'torch' not in sys.modules, 'adapter imported torch'\n"
        "assert m.TENSOR_CODEC in codec_names()\n"
        "assert not m.is_tensor(object())\n"
        "print(m.context_pairing('legacy', horizon=2, history_size=3))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    out = subprocess.run([sys.executable, "-c", code], cwd=str(REPO), env=env,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "zhat1" in out.stdout


# ------------------------------------------------------------------ checkpoint fingerprint


def test_checkpoint_fingerprint_identifies_exact_weights():
    a, b = tiny_intact(0), tiny_intact(0)
    assert checkpoint_fingerprint(a) == checkpoint_fingerprint(b)
    assert checkpoint_fingerprint(a) != checkpoint_fingerprint(tiny_intact(1))
    fresh = tiny_intact(5)
    fresh.load_state_dict(a.state_dict())
    assert checkpoint_fingerprint(fresh) == checkpoint_fingerprint(a)


def test_checkpoint_fingerprint_sees_a_single_bit_and_ignores_key_order():
    model = tiny_intact(0)
    before = checkpoint_fingerprint(model)
    state = model.state_dict()
    reordered = type("M", (), {"state_dict": lambda self: dict(reversed(list(state.items())))})()
    assert checkpoint_fingerprint(reordered) == before
    with torch.no_grad():
        weight = model.predictor.transformer.layers[0].modulation[-1].bias
        bits = weight.view(torch.int32)
        bits[0] ^= 1  # flip the least significant mantissa bit of one bias
    assert checkpoint_fingerprint(model) != before


# ----------------------------------------------------------------- symbolic pairing tables


def test_legacy_pairing_table_matches_rollout_one_step():
    calls = context_pairing("legacy", horizon=4, history_size=3)
    assert calls == [
        [("z_t", "a0")],
        [("z_t", "h-1"), ("zhat1", "a1")],
        [("z_t", "h-1"), ("zhat1", "a0"), ("zhat2", "a2")],
        [("zhat1", "a0"), ("zhat2", "a1"), ("zhat3", "a3")],
    ]


def test_aligned_pairing_table_pairs_every_latent_with_its_outgoing_action():
    calls = context_pairing("aligned", horizon=4, history_size=3)
    assert calls == [
        [("z_t", "a0")],
        [("z_t", "a0"), ("zhat1", "a1")],
        [("z_t", "a0"), ("zhat1", "a1"), ("zhat2", "a2")],
        [("zhat1", "a1"), ("zhat2", "a2"), ("zhat3", "a3")],
    ]
    for step, call in enumerate(calls):
        for latent, action in call:
            source = 0 if latent == "z_t" else int(latent[len("zhat"):])
            assert action == f"a{source}"  # outgoing: zhat_k is left by a_k
        assert call[-1][1] == f"a{step}"


def test_multi_frame_tables_use_history_as_outgoing_actions():
    aligned = context_pairing("aligned", horizon=1, history_size=3, observed=3, history=2)
    assert aligned == [[("z_t-2", "h-2"), ("z_t-1", "h-1"), ("z_t", "a0")]]
    legacy = context_pairing("legacy", horizon=1, history_size=3, observed=3, history=2)
    assert legacy == [[("z_t-1", "h-2"), ("z_t", "a0")]]  # incoming action of z_t-1
    short = context_pairing("aligned", horizon=1, history_size=3, observed=3, history=1)
    assert short == [[("z_t-1", "h-1"), ("z_t", "a0")]]


def test_pairing_tables_validate_arguments():
    with pytest.raises(ValueError):
        context_pairing("sideways", horizon=1, history_size=3)
    with pytest.raises(ValueError):
        context_pairing("aligned", horizon=0, history_size=3)
    with pytest.raises(ValueError):
        context_pairing("legacy", horizon=True, history_size=3)
    assert intact.PAIRINGS == ("legacy", "aligned")

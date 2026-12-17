"""J8: determinism fingerprints, regimes, probes and per-node keyed RNG."""

from __future__ import annotations

import hashlib
import random
import subprocess
import sys
from pathlib import Path

import pytest

from jepadag.canonical import SerializationError, canonical_bytes, canonical_dumps
from jepadag.determinism import (
    DETERMINISTIC_MODEL,
    EXACT_REGIMES,
    PURE,
    REGIMES,
    STOCHASTIC,
    classify_regime,
    fingerprint,
    is_exact_regime,
    probe,
    rng_for,
    seed_for,
)


def test_regimes():
    assert REGIMES == ("pure", "deterministic_model", "stochastic")
    assert EXACT_REGIMES == {PURE, DETERMINISTIC_MODEL}
    assert is_exact_regime(PURE) and is_exact_regime(DETERMINISTIC_MODEL)
    assert not is_exact_regime(STOCHASTIC)
    with pytest.raises(ValueError):
        is_exact_regime("mostly")
    assert classify_regime(True) == PURE
    assert classify_regime(False) == STOCHASTIC  # unprobed impure code is not exact
    assert classify_regime(False, DETERMINISTIC_MODEL) == DETERMINISTIC_MODEL
    with pytest.raises(ValueError):
        classify_regime(False, "pure")


def test_fingerprint_is_canonical_stable_and_extensible():
    fp = fingerprint(include_torch=False)
    for key in ("python", "implementation", "platform", "machine", "byteorder", "float_repr_style", "jepadag"):
        assert key in fp
    assert "torch" not in fp
    assert canonical_dumps(fp) == canonical_dumps(fingerprint(include_torch=False))
    extra = fingerprint(include_torch=False, checkpoint="abc123", batch_shape=(1, 5), seed=3)
    assert extra["checkpoint"] == "abc123" and extra["batch_shape"] == [1, 5]
    with pytest.raises(SerializationError):
        fingerprint(include_torch=False, device=object())


def test_fingerprint_with_torch():
    torch = pytest.importorskip("torch")
    fp = fingerprint(include_torch=True)
    assert fp["torch"]["version"] == torch.__version__
    assert isinstance(fp["torch"]["deterministic_algorithms"], bool)
    assert "sdpa_math" in fp["torch"] and "num_threads" in fp["torch"]
    # opt-in only: torch being imported now must not change the default fingerprint
    assert "torch" not in fingerprint() and fingerprint() == fingerprint(include_torch=False)
    canonical_bytes(fp)


def test_core_never_imports_torch_implicitly():
    root = Path(__file__).resolve().parents[2]
    code = (
        "import sys, jepadag; from jepadag.determinism import fingerprint; "
        "fp = fingerprint(); assert 'torch' not in sys.modules and 'torch' not in fp; "
        "assert 'numpy' not in sys.modules"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_probe_classifies_by_canonical_bytes():
    regime, outs = probe(lambda x: {"y": x * 2.0}, 1.5, n=3)
    assert regime == DETERMINISTIC_MODEL and outs == ({"y": 3.0},) * 3
    counter = iter(range(10))
    regime, outs = probe(lambda: {"y": next(counter)})
    assert regime == STOCHASTIC and outs == ({"y": 0}, {"y": 1})
    # canonically equal outputs are equal even if Python objects differ in type
    regime, _ = probe(lambda: {"t": (1, 2)} if random.random() < 2 else None)
    assert regime == DETERMINISTIC_MODEL
    with pytest.raises(ValueError):
        probe(lambda: 1, n=1)
    with pytest.raises(SerializationError):
        probe(lambda: object())


def test_seed_is_sha256_of_canonical_parts():
    digest = hashlib.sha256(canonical_bytes([0, "prop_00.g0", "sample"])).digest()
    assert seed_for(0, "prop_00.g0", "sample") == int.from_bytes(digest, "big")
    assert seed_for(0, "a.g0", None) != seed_for(1, "a.g0", None)
    assert seed_for(0, "a.g0", None) != seed_for(0, "b.g0", None)
    assert seed_for(0, "a.g0", "x") != seed_for(0, "a.g0", "y")


def test_rng_streams_are_fresh_keyed_and_never_shared():
    a1 = rng_for(0, "n.g0", "m")
    a2 = rng_for(0, "n.g0", "m")
    assert a1 is not a2
    xs = [a1.random() for _ in range(5)]
    assert xs == [a2.random() for _ in range(5)]
    # consuming one stream never shifts another (Guarded A's persistent generator would)
    b_first = rng_for(0, "other.g0", "m").random()
    _ = [rng_for(0, "n.g0", "m").random() for _ in range(100)]
    assert rng_for(0, "other.g0", "m").random() == b_first
    state = random.getstate()
    rng_for(5, "x.g0").random()
    assert random.getstate() == state

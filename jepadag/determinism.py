"""Determinism fingerprints, regimes, probes and keyed RNG (invariant J8).

* :func:`fingerprint` describes the numerical environment an activity ran in.  Passing
  it as ``ctx.record(..., fingerprint=fingerprint(checkpoint=sha, seed=s))`` makes it
  part of the activity's content address, so a pinned activity is never silently reused
  under a different checkpoint, library version or determinism setting: the re-executed
  request no longer matches the pin and the counterfactual refuses
  (:class:`jepadag.runner.CounterfactualViolation`).
* :data:`REGIMES` -- ``"pure"`` (declared: a deterministic function of its inputs, e.g. a
  phi merge), ``"deterministic_model"`` (a model call probed to reproduce byte-identical
  canonical output), ``"stochastic"`` (anything else).  A node is in the *exact* regime only
  if it is pure or probed deterministic (:func:`is_exact_regime`).
* :func:`probe` re-executes a callable and compares canonical bytes.
* :func:`rng_for` returns a fresh ``random.Random`` seeded by
  ``sha256(canonical([run_seed, node_id, material]))`` -- per-node, per-purpose streams
  with no shared state (Guarded A's persistent generator couples every solve to every
  earlier one; keyed streams cannot).

Standard library only.  Torch information is included in a fingerprint only when
explicitly requested (``include_torch=True``), so a fingerprint -- and every content
address built from it -- depends only on its arguments and the interpreter, never on
whether some unrelated code happened to import torch first.  Torch is never imported
implicitly.
"""

from __future__ import annotations

import hashlib
import platform
import random
import sys
from typing import Any, Callable

from ._version import __version__
from .canonical import canonical_bytes, to_canonical

__all__ = [
    "PURE",
    "DETERMINISTIC_MODEL",
    "STOCHASTIC",
    "REGIMES",
    "EXACT_REGIMES",
    "fingerprint",
    "probe",
    "classify_regime",
    "is_exact_regime",
    "seed_for",
    "rng_for",
]

PURE = "pure"
DETERMINISTIC_MODEL = "deterministic_model"
STOCHASTIC = "stochastic"

#: Every regime, from most to least exact.
REGIMES = (PURE, DETERMINISTIC_MODEL, STOCHASTIC)

#: Regimes in which counterfactual re-execution is bit-exact.
EXACT_REGIMES = frozenset({PURE, DETERMINISTIC_MODEL})


def _torch_info(torch: Any) -> dict:
    def safe(fn: Callable[[], Any]) -> Any:
        try:
            value = fn()
        except Exception:  # absent API on this build: record as unknown
            return None
        if value is None or type(value) in (bool, int, float, str):
            return value
        return str(value)

    backends = getattr(torch, "backends", None)
    cuda_backend = getattr(backends, "cuda", None) if backends is not None else None
    cudnn = getattr(backends, "cudnn", None) if backends is not None else None
    return {
        "version": safe(lambda: torch.__version__),
        "cuda_version": safe(lambda: torch.version.cuda),
        "cuda_available": safe(lambda: bool(torch.cuda.is_available())),
        "deterministic_algorithms": safe(lambda: bool(torch.are_deterministic_algorithms_enabled())),
        "cudnn_deterministic": safe(lambda: bool(cudnn.deterministic)),
        "cudnn_benchmark": safe(lambda: bool(cudnn.benchmark)),
        "num_threads": safe(lambda: int(torch.get_num_threads())),
        "default_dtype": safe(lambda: str(torch.get_default_dtype())),
        "sdpa_math": safe(lambda: bool(cuda_backend.math_sdp_enabled())),
        "sdpa_flash": safe(lambda: bool(cuda_backend.flash_sdp_enabled())),
        "sdpa_mem_efficient": safe(lambda: bool(cuda_backend.mem_efficient_sdp_enabled())),
    }


def fingerprint(*, include_torch: bool = False, **extra: Any) -> dict:
    """Return a canonical, JSON-safe description of the numerical environment.

    Always present: ``python``, ``implementation``, ``platform``, ``machine``,
    ``byteorder``, ``float_repr_style``, ``float_mant_dig``, ``jepadag``.  Torch details
    (version, CUDA, deterministic-algorithm and cuDNN flags, thread count, default dtype,
    SDPA backend switches) are added under ``"torch"`` only when ``include_torch`` is True
    (import attempted; ``None`` recorded if torch is absent); the default ``False`` never
    looks at torch, so the result does not depend on import order.  Keyword ``extra``
    items (checkpoint sha, device, batch shape, seed, ...) are merged in after canonical
    validation; they override built-in keys of the same name.  The result is
    deterministic within a process and contains no host names, paths or timestamps.

    Raises :class:`jepadag.canonical.SerializationError` if an ``extra`` value is not
    canonical and ``TypeError`` if ``include_torch`` is not a bool.
    """
    if type(include_torch) is not bool:
        raise TypeError("include_torch must be a bool")
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": sys.platform,
        "machine": platform.machine(),
        "byteorder": sys.byteorder,
        "float_repr_style": sys.float_repr_style,
        "float_mant_dig": sys.float_info.mant_dig,
        "jepadag": __version__,
    }
    if include_torch:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            try:
                import torch as torch_mod  # type: ignore[no-redef]
            except ImportError:
                torch_mod = None
        info["torch"] = None if torch_mod is None else _torch_info(torch_mod)
    for key, value in extra.items():
        info[key] = to_canonical(value)
    return to_canonical(info)


def probe(fn: Callable[..., Any], *args: Any, n: int = 2) -> tuple[str, tuple]:
    """Call ``fn(*args)`` ``n`` times and classify it by canonical output bytes.

    Returns ``(regime, outputs)`` where ``regime`` is ``"deterministic_model"`` when every
    call produced byte-identical canonical JSON and ``"stochastic"`` otherwise, and
    ``outputs`` is the tuple of raw return values in call order.  ``"pure"`` is never
    returned: purity is a declaration about code, not an observation.  Raises
    ``ValueError`` if ``n < 2`` and :class:`~jepadag.canonical.SerializationError` if an
    output is not canonically serializable.
    """
    if type(n) is not int or n < 2:
        raise ValueError("probe needs n >= 2 executions")
    outputs = tuple(fn(*args) for _ in range(n))
    encoded = {canonical_bytes(o) for o in outputs}
    return (DETERMINISTIC_MODEL if len(encoded) == 1 else STOCHASTIC), outputs


def classify_regime(declared_pure: bool, probed: str | None = None) -> str:
    """Combine a purity declaration with an optional probe verdict into a regime.

    ``declared_pure=True`` gives ``"pure"``; otherwise the probe verdict
    (``"deterministic_model"``/``"stochastic"``) is returned, and an unprobed impure node is
    ``"stochastic"`` (fail-closed).  Raises ``ValueError`` for an unknown verdict.
    """
    if declared_pure:
        return PURE
    if probed is None:
        return STOCHASTIC
    if probed not in (DETERMINISTIC_MODEL, STOCHASTIC):
        raise ValueError(f"unknown probe verdict {probed!r}")
    return probed


def is_exact_regime(regime: str) -> bool:
    """Return True iff ``regime`` is ``"pure"`` or ``"deterministic_model"``."""
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}")
    return regime in EXACT_REGIMES


def seed_for(run_seed: Any, node_id: str, material: Any = None) -> int:
    """Return the 256-bit integer ``sha256(canonical([run_seed, node_id, material]))``.

    All three parts must be canonically serializable; equal parts give equal seeds on
    every platform and Python version.
    """
    digest = hashlib.sha256(canonical_bytes([run_seed, node_id, material])).digest()
    return int.from_bytes(digest, "big")


def rng_for(run_seed: Any, node_id: str, material: Any = None) -> random.Random:
    """Return a *fresh* ``random.Random`` seeded with :func:`seed_for`.

    Every call constructs a new generator, so streams are never shared between nodes,
    calls or runs; the same ``(run_seed, node_id, material)`` always yields the same stream.
    The global ``random`` module state is never touched.
    """
    return random.Random(seed_for(run_seed, node_id, material))


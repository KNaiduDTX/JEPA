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
* :func:`rng_for_address` keys a stream by a declared *logical address* instead of a node
  id: ``sha256(canonical([run_seed, {"address": address}, material]))``.  The same
  ``(run_seed, address, material)`` gives the same stream wherever, and at whatever
  generation, the node that draws from it is created.
* :func:`invariance_probe` runs caller-built variants of one computation (batch size,
  thread count, attention kernel, ...) and reports which are byte-identical to a
  reference.  It certifies invariance over the listed variants on this machine and
  nothing else.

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
from typing import Any, Callable, Mapping

from ._version import __version__
from .canonical import canonical_bytes, sha256_hex, to_canonical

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
    "seed_for_address",
    "rng_for_address",
    "invariance_probe",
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



def seed_for_address(run_seed: Any, address: Any, material: Any = None) -> int:
    """Return the 256-bit integer
    ``sha256(canonical([run_seed, {"address": address}, material]))``.

    ``address`` is any canonical value other than ``None`` (a declared logical address
    such as ``["token", 37]``).  Wrapping it in ``{"address": ...}`` separates this
    namespace from :func:`seed_for`: a node id is a string, so no ``(run_seed, node_id,
    material)`` triple hashes the same bytes as an address-keyed one.  Equal parts give
    equal seeds on every platform and Python version.  Raises ``ValueError`` for a
    ``None`` address and :class:`~jepadag.canonical.SerializationError` for a
    non-canonical part.
    """
    if address is None:
        raise ValueError("an address-keyed seed needs an address (got None)")
    digest = hashlib.sha256(canonical_bytes([run_seed, {"address": address}, material])).digest()
    return int.from_bytes(digest, "big")


def rng_for_address(run_seed: Any, address: Any, material: Any = None) -> random.Random:
    """Return a *fresh* ``random.Random`` seeded with :func:`seed_for_address`.

    The same ``(run_seed, address, material)`` always yields the same stream, whichever
    node draws from it and at whatever generation that node was created.  Nothing here
    checks that an address is used by one node only: two nodes that draw with the same
    address and material get the same stream.
    """
    return random.Random(seed_for_address(run_seed, address, material))


def invariance_probe(
    variants: Mapping[str, Callable[[], Any]], *, reference: str | None = None
) -> dict:
    """Run each named thunk once and compare canonical output bytes with a reference.

    ``variants`` maps a name to a zero-argument callable; the caller builds the
    perturbations (batch size or composition, thread count, SDPA kernel, device, ...) into
    the thunks.  ``reference`` names the variant to compare against (default: the first
    one in mapping order).  Thunks run in mapping order, once each.  Returns the
    certificate::

        {"reference": name,
         "variants": {name: {"sha256": hex, "identical": bool}, ...},
         "invariant": bool}        # True iff every variant is byte-identical

    The certificate is a canonical value, so it can be logged or put in an activity's
    ``numerics``.  It certifies invariance **only** over the listed variants, for one
    execution of each, on this machine and library build: it says nothing about
    perturbations that were not listed, about other hardware, or about run-to-run
    nondeterminism of a single variant (use :func:`probe` for that).  It measures no
    numeric distance; ``identical`` is a bitwise verdict on canonical bytes.

    Raises ``ValueError`` for an empty mapping, a non-str or empty name, or an unknown
    ``reference``; ``TypeError`` for a non-callable variant;
    :class:`~jepadag.canonical.SerializationError` for a non-canonical output.  Exceptions
    raised by a thunk propagate.
    """
    if not isinstance(variants, Mapping) or not variants:
        raise ValueError("invariance_probe needs a non-empty mapping of variants")
    names = list(variants)
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValueError(f"variant names must be non-empty str, got {name!r}")
        if not callable(variants[name]):
            raise TypeError(f"variant {name!r} is not callable")
    ref = names[0] if reference is None else reference
    if ref not in variants:
        raise ValueError(f"unknown reference variant {ref!r}")
    digests = {name: sha256_hex(variants[name]()) for name in names}
    rows = {name: {"sha256": digests[name], "identical": digests[name] == digests[ref]} for name in names}
    return {
        "reference": ref,
        "variants": rows,
        "invariant": all(row["identical"] for row in rows.values()),
    }

"""INTACT adapter: tensors, checkpoints, Direct imagination and recorded JEPA executors.

This is the only jepadag module that touches torch, and it does so lazily: importing it
registers the tensor codec and the :class:`GuardedSelect` selector type without importing
torch; torch (and INTACT's top-level ``jepa``/``module``) are imported by the functions
that need them.

Contents
--------
* **Tensor codec** (:data:`TENSOR_CODEC`).  A ``torch.Tensor`` is encoded as
  ``{"__codec__": "torch_tensor", "dtype": "float32", "shape": [2, 5, 4], "data": b64}``
  where ``data`` is the base64 of the C-contiguous *little-endian* bytes.  Decoding gives a
  fresh contiguous CPU tensor with the identical dtype, shape and bits (``-0.0``, NaN
  payloads and subnormals included).  Device, ``requires_grad`` and strides are not part
  of the value.
* :func:`checkpoint_fingerprint` -- sha256 over every ``state_dict`` entry in sorted key
  order (key, dtype, shape and little-endian bytes); :func:`model_config_digest` -- sha256
  over the module tree's classes, scalar configuration attributes (``intent_mode``,
  ``predict_residual``, attention ``heads``, dropout ``p``, ...) and model source code,
  which weights alone do not determine.
* **Direct imagination.**  :func:`legacy_direct_plan` reproduces ``JEPA.get_action``
  bit for bit; :func:`aligned_direct_plan` makes the same actor calls but imagines latents
  with training's pairing.  Both return ``(plan, per-env diagnostics)`` and never mutate
  the model (``get_action`` stores ``last_direct_diagnostics`` on it).
* :func:`per_env_energy` -- the verifier energy ``model.get_cost`` per candidate, one
  candidate per call by default (batch-invariance safe) or batched on request.
* :class:`IntactProposerExecutor`, :class:`IntactVerifierExecutor` -- jepadag executors
  whose model calls are content-addressed activities (``ctx.record``) fingerprinted with
  the checkpoint sha *and* the model-configuration digest, so a pinned counterfactual
  refuses to reuse them under other weights or another configuration of the same
  weights.  Deterministic contract violations (missing observation keys, batch or frame
  mismatches, a model not in eval mode) fail the node with a never-retried
  :class:`~jepadag.runner.TerminalError` before any model call.
* :class:`GuardedSelect` -- Guarded A's merge rule as a phi selector:
  ``EnergyAnchored(margin=0)`` over a recorded pool.
* :func:`tiny_intact`, :func:`tiny_info` -- a CPU test model built from the *real*
  ``module.ARPredictor``, ``module.Embedder``, ``module.IntentActionActor`` and
  ``jepa.JEPA`` with a linear stand-in encoder and perturbed AdaLN modulation.

The pairing question
--------------------
Training pairs every latent with its *outgoing* action: ``emb[i]`` with ``action[i]``, the
action taken *from* frame ``i`` (``train.py`` ``predict_adjacent_latents`` on
``output["act_emb"]``), and ``JEPA.rollout`` (the ``get_cost`` verifier) does the same.
At evaluation the action history ``info["action"]`` is the *incoming* block (the action
that led into the current frame), which the actor correctly consumes as ``a_{t-1}``.
``JEPA.rollout_one_step`` overwrites only the *last* slot of the action context, so from
plan step 1 on, the legacy imagination pairs every earlier latent with its incoming action
(and drops ``a_1`` from step 2 on).  With one observed frame and predictor context 3:

==========  ================================  ================================
call        legacy (``get_action``)           aligned (training / ``rollout``)
==========  ================================  ================================
step 0      (z_t, a0)                          (z_t, a0)
step 1      (z_t, h-1) (zhat1, a1)             (z_t, a0) (zhat1, a1)
step 2      (z_t, h-1) (zhat1, a0) (zhat2, a2) (z_t, a0) (zhat1, a1) (zhat2, a2)
==========  ================================  ================================

:func:`context_pairing` returns these tables symbolically for any configuration.  With a
single observed frame (INTACT's evaluation protocol) the aligned imagination performs the
very arithmetic of ``JEPA.rollout``, so its terminal squared latent error equals
``get_cost(plan)``; the legacy one does not (test I3 and
``jepadag.experiments.pairing_gap``).
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import importlib
import inspect
import math
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from typing import Any, Iterator, Mapping, Sequence

from ..activities import Context
from ..canonical import SerializationError, canonical_bytes, register_codec, sha256_hex
from ..determinism import fingerprint
from ..runner import TerminalError
from ..selectors import EnergyAnchored, register_selector_type

__all__ = [
    "TENSOR_CODEC",
    "PAIRINGS",
    "SDPA_BACKENDS",
    "DirectDiagnostics",
    "is_tensor",
    "tensor_bytes",
    "encode_tensor",
    "decode_tensor",
    "register_tensor_codec",
    "intact_modules",
    "checkpoint_fingerprint",
    "model_config_digest",
    "context_pairing",
    "legacy_direct_plan",
    "aligned_direct_plan",
    "direct_plan",
    "expand_info",
    "per_env_energy",
    "rollout_terminal_latent",
    "sdpa_context",
    "intact_fingerprint",
    "IntactProposerExecutor",
    "IntactVerifierExecutor",
    "GuardedSelect",
    "perturb_modulation",
    "tiny_intact",
    "tiny_info",
]

#: Name of the torch tensor codec (the ``"__codec__"`` value of a tensor envelope).
TENSOR_CODEC = "torch_tensor"

#: The two imagination semantics of a Direct plan.
PAIRINGS = ("legacy", "aligned")

#: Supported scaled-dot-product-attention policies (same names as INTACT's sdpa_policy).
SDPA_BACKENDS = ("auto", "math")

_DTYPE_NAMES = (
    "bool",
    "uint8",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "complex64",
    "complex128",
)

_CHECKPOINT_FORMAT = "jepadag.intact.checkpoint/1"


def _torch() -> ModuleType:
    """Import torch on first use (the adapter never imports it at module import)."""
    import torch

    return torch


# =========================================================================== tensor codec


def is_tensor(obj: Any) -> bool:
    """Return True iff ``obj`` is a ``torch.Tensor``.  Never imports torch: if torch has not
    been imported in this process, no object can be a tensor."""
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(obj, torch.Tensor)


def _dtype_name(dtype: Any) -> str:
    name = str(dtype)
    if name.startswith("torch."):
        name = name[len("torch."):]
    if name not in _DTYPE_NAMES:
        raise SerializationError(f"tensor dtype {dtype} is not supported by the {TENSOR_CODEC} codec")
    return name


def _dtype_from_name(name: Any) -> Any:
    torch = _torch()
    if not isinstance(name, str) or name not in _DTYPE_NAMES:
        raise SerializationError(f"unsupported tensor dtype {name!r} in {TENSOR_CODEC} envelope")
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise SerializationError(f"this torch build has no dtype {name!r}")
    return dtype


def _plain_cpu(tensor: Any) -> Any:
    """Detached, CPU, strided, contiguous, conjugation/negation resolved copy-or-view."""
    if getattr(tensor, "is_quantized", False):
        raise SerializationError("quantized tensors are not supported by the tensor codec")
    if getattr(tensor, "is_nested", False):
        raise SerializationError("nested tensors are not supported by the tensor codec")
    torch = _torch()
    if tensor.layout != torch.strided:
        raise SerializationError(f"tensor layout {tensor.layout} is not supported (strided only)")
    if tensor.device.type == "meta":
        raise SerializationError("meta tensors carry no data and cannot be serialized")
    out = tensor.detach()
    if out.device.type != "cpu":
        out = out.to("cpu")
    if out.is_conj():
        out = out.resolve_conj()
    if out.is_neg():
        out = out.resolve_neg()
    return out.contiguous()


def tensor_bytes(tensor: Any) -> bytes:
    """Return the C-contiguous little-endian bytes of ``tensor`` (any supported dtype).

    The value is detached and moved to CPU first; strides and device do not affect the
    result.  Raises :class:`~jepadag.canonical.SerializationError` for quantized, sparse,
    nested, meta or unsupported-dtype tensors, and for any tensor torch cannot flatten to
    plain bytes (a torch ``RuntimeError`` is never let through).
    """
    torch = _torch()
    _dtype_name(tensor.dtype)
    try:
        return _tensor_bytes(torch, tensor)
    except RuntimeError as exc:
        raise SerializationError(f"tensor cannot be serialized by the {TENSOR_CODEC} codec: {exc}") from exc


def _tensor_bytes(torch: ModuleType, tensor: Any) -> bytes:
    flat = _plain_cpu(tensor).reshape(-1)
    itemsize = flat.element_size()
    if flat.numel() == 0:
        return b""
    raw = flat.view(torch.uint8)
    if sys.byteorder == "big" and itemsize > 1:
        raw = raw.reshape(-1, itemsize).flip(-1).reshape(-1)
    try:
        return raw.numpy().tobytes()
    except (RuntimeError, TypeError):  # torch built without numpy support
        return bytes(raw.tolist())


def encode_tensor(tensor: Any) -> dict:
    """Codec ``encode``: ``{"dtype": name, "shape": [ints], "data": base64(LE bytes)}``.

    Raises :class:`~jepadag.canonical.SerializationError` for any tensor
    :func:`tensor_bytes` refuses (checked before anything else is read from it)."""
    data = tensor_bytes(tensor)
    try:
        shape = [int(n) for n in tensor.shape]
    except RuntimeError as exc:
        raise SerializationError(f"tensor shape is not serializable: {exc}") from exc
    return {
        "dtype": _dtype_name(tensor.dtype),
        "shape": shape,
        "data": base64.b64encode(data).decode("ascii"),
    }


def decode_tensor(fields: Mapping[str, Any]) -> Any:
    """Codec ``decode``: rebuild the exact tensor (fresh, contiguous, on CPU).

    Validates the dtype name, the shape (non-negative ints), the base64 text (which must be
    the canonical encoding of its bytes: no non-zero padding bits, so decoding is
    injective), the byte length (``numel * itemsize``) and, for ``bool``, that every byte
    is 0 or 1.  Raises :class:`~jepadag.canonical.SerializationError` on any violation.
    """
    torch = _torch()
    if set(fields) != {"dtype", "shape", "data"}:
        raise SerializationError(f"{TENSOR_CODEC} envelope needs exactly dtype, shape and data")
    dtype = _dtype_from_name(fields["dtype"])
    shape = fields["shape"]
    if type(shape) is not list or any(type(n) is not int or n < 0 for n in shape):
        raise SerializationError(f"{TENSOR_CODEC} shape must be a list of non-negative ints")
    data = fields["data"]
    if not isinstance(data, str):
        raise SerializationError(f"{TENSOR_CODEC} data must be base64 text")
    try:
        raw = base64.b64decode(data.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError) as exc:
        raise SerializationError(f"invalid base64 in {TENSOR_CODEC} envelope: {exc}") from exc
    if base64.b64encode(raw).decode("ascii") != data:
        raise SerializationError(f"{TENSOR_CODEC} data is not canonical base64 (non-zero padding bits?)")
    numel = math.prod(shape)
    itemsize = torch.empty((), dtype=dtype).element_size()
    if len(raw) != numel * itemsize:
        raise SerializationError(
            f"{TENSOR_CODEC} data has {len(raw)} bytes, expected {numel * itemsize} for "
            f"{fields['dtype']}{shape}"
        )
    if numel == 0:
        return torch.empty(shape, dtype=dtype)
    if dtype == torch.bool and any(b > 1 for b in raw):
        raise SerializationError(f"{TENSOR_CODEC} bool data must contain only 0 and 1 bytes")
    buffer = bytearray(raw)
    if sys.byteorder == "big" and itemsize > 1:
        swapped = bytearray()
        for start in range(0, len(buffer), itemsize):
            swapped.extend(reversed(buffer[start:start + itemsize]))
        buffer = swapped
    return torch.frombuffer(buffer, dtype=dtype).reshape(shape).clone()


def register_tensor_codec() -> None:
    """Register the :data:`TENSOR_CODEC` codec with :mod:`jepadag.canonical` (idempotent).

    Called on import of this module.  The matcher is :func:`is_tensor`, so registration does
    not import torch.
    """
    register_codec(TENSOR_CODEC, is_tensor, encode_tensor, decode_tensor)


register_tensor_codec()


# =========================================================================== INTACT access


def intact_modules() -> tuple[ModuleType, ModuleType]:
    """Return INTACT's top-level ``(jepa, module)`` modules.

    They live at the root of the INTACT repository, so the repository root must be on
    ``sys.path`` (true when running ``python -m pytest`` or ``python -m ...`` from it).
    Raises ``ImportError`` with guidance when they cannot be imported, or when a module of
    the same name that is not INTACT's shadows them.
    """
    try:
        jepa = importlib.import_module("jepa")
        module = importlib.import_module("module")
    except ImportError as exc:
        raise ImportError(
            "INTACT's top-level modules 'jepa' and 'module' are not importable; run from the "
            "INTACT repository root or put it on PYTHONPATH"
        ) from exc
    missing = [
        name
        for owner, name in (
            (jepa, "JEPA"),
            (module, "ARPredictor"),
            (module, "Embedder"),
            (module, "IntentActionActor"),
        )
        if not hasattr(owner, name)
    ]
    if missing:
        raise ImportError(f"the imported 'jepa'/'module' are not INTACT's (missing {missing})")
    return jepa, module


def checkpoint_fingerprint(model: Any) -> str:
    """Return the hex sha256 of ``model.state_dict()``.

    Entries are hashed in sorted key order; each contributes the canonical JSON header
    ``{"key", "dtype", "shape", "nbytes"}`` followed by its little-endian bytes, after a
    format tag.  Equal weights (and buffers) give equal fingerprints regardless of device,
    strides or ``state_dict`` insertion order; changing any bit of any entry changes it.
    """
    state = model.state_dict()
    digest = hashlib.sha256(_CHECKPOINT_FORMAT.encode("ascii"))
    for key in sorted(state):
        value = state[key]
        if not is_tensor(value):
            raise TypeError(f"state_dict entry {key!r} is not a tensor")
        data = tensor_bytes(value)
        header = {
            "key": key,
            "dtype": _dtype_name(value.dtype),
            "shape": [int(n) for n in value.shape],
            "nbytes": len(data),
        }
        digest.update(canonical_bytes(header))
        digest.update(data)
    return digest.hexdigest()


_CONFIG_FORMAT = "jepadag.intact.model_config/1"
_SOURCE_DIGESTS: dict[str, str | None] = {}


def _config_value(value: Any) -> Any:
    """A canonical rendering of a configuration attribute, or ``_SKIP``."""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else repr(value)
    if type(value) in (tuple, list):
        items = [_config_value(v) for v in value]
        return _SKIP if any(v is _SKIP for v in items) else items
    if inspect.isfunction(value) or inspect.isbuiltin(value):
        return f"function:{getattr(value, '__module__', None)}.{getattr(value, '__qualname__', repr(value))}"
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, (torch.dtype, torch.device)):
        return str(value)
    return _SKIP


_SKIP = object()


def _source_digest(module_name: str) -> str | None:
    """sha256 of a Python module's source text (cached; ``None`` if unavailable)."""
    if module_name not in _SOURCE_DIGESTS:
        digest: str | None = None
        module = sys.modules.get(module_name)
        if module is not None:
            try:
                digest = hashlib.sha256(inspect.getsource(module).encode("utf-8")).hexdigest()
            except (OSError, TypeError):
                digest = None
        _SOURCE_DIGESTS[module_name] = digest
    return _SOURCE_DIGESTS[module_name]


def model_config_digest(model: Any) -> str:
    """Return the hex sha256 of everything about ``model``'s computation that its
    ``state_dict`` does not determine.

    Hashed, after a format tag, as canonical JSON: for every entry of
    ``model.named_modules()`` (in order) its path, its class (``module.qualname``) and its
    public scalar attributes from ``vars(module)`` -- ``None``/bool/int/str/float, lists
    and tuples of those, plain functions (by qualified name), torch dtypes and devices --
    which captures ``JEPA.intent_mode``, ``JEPA.predict_residual``, ``Attention.heads``,
    ``Dropout.p``, ``LayerNorm.eps``, activation choices and train/eval flags; plus, for
    every class not defined by torch itself, the sha256 of its defining module's source
    (``None`` when unavailable), so a code change is a configuration change.  Tensors,
    sub-modules and other objects (e.g. ``last_direct_diagnostics``) are not part of it.
    Equal configurations give equal digests across rebuilds and processes.
    """
    entries = []
    sources: dict[str, str | None] = {}
    for path, sub in model.named_modules():
        cls = type(sub)
        attrs = {}
        for name, value in sorted(vars(sub).items()):
            if name.startswith("_"):
                continue
            rendered = _config_value(value)
            if rendered is not _SKIP:
                attrs[name] = rendered
        entries.append([path, f"{cls.__module__}.{cls.__qualname__}", attrs])
        root = cls.__module__.split(".", 1)[0]
        if root != "torch" and cls.__module__ not in sources:
            sources[cls.__module__] = _source_digest(cls.__module__)
    digest = hashlib.sha256(_CONFIG_FORMAT.encode("ascii"))
    digest.update(canonical_bytes({"modules": entries, "sources": sources}))
    return digest.hexdigest()


def _check_eval(model: Any, node_id: str) -> None:
    """Refuse (terminally) a model with any sub-module in training mode."""
    if any(getattr(m, "training", False) for m in model.modules()):
        raise TerminalError(
            f"node {node_id}: the model (or one of its sub-modules) is in training mode; "
            "dropout/BatchNorm make calls stochastic and mutate state",
            reason="model_not_eval",
        )


def _check_observation(info: Mapping[str, Any], node_id: str, *, require: Sequence[str],
                       single_env: bool) -> int:
    """Validate an observation dict before any model call; return its batch size.

    ``require`` lists keys that must be present; ``pixels`` must be ``[B,T,...]``,
    ``goal`` ``[B,...]`` and ``action`` (if present) ``[B,A]`` or ``[B,T_h,A]`` with the same
    ``B``; with ``single_env`` also ``B == 1`` and ``T == 1`` (the verifier's contract).
    Violations raise ``TerminalError(reason="bad_inputs")`` -- they are deterministic, so
    retrying cannot help.
    """
    def bad(message: str) -> TerminalError:
        return TerminalError(f"node {node_id}: {message}", reason="bad_inputs")

    missing = [key for key in require if key not in info]
    if missing:
        raise bad(f"observation lacks {missing}")
    pixels = info["pixels"]
    if pixels.ndim < 2:
        raise bad(f"pixels must be [B,T,...], got shape {list(pixels.shape)}")
    batch = int(pixels.size(0))
    goal = info.get("goal")
    if goal is not None and (goal.ndim < 1 or int(goal.size(0)) != batch):
        raise bad(f"goal batch {list(goal.shape)[:1]} != pixels batch {batch}")
    action = info.get("action")
    if action is not None and (action.ndim not in (2, 3) or int(action.size(0)) != batch):
        raise bad(f"action history must be [B,A] or [B,T_h,A] with B={batch}, got {list(action.shape)}")
    if single_env:
        if batch != 1:
            raise bad(f"the verifier scores one environment; observation batch is {batch}")
        if int(pixels.size(1)) != 1:
            raise bad(f"the verifier needs one observed frame (T == 1), got T={int(pixels.size(1))}")
    return batch


# =========================================================================== pairing tables


def _positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")
    return value


def context_pairing(
    pairing: str,
    *,
    horizon: int,
    history_size: int,
    observed: int = 1,
    history: int = 1,
) -> list[list[tuple[str, str]]]:
    """Return the predictor context of every Direct imagination call, symbolically.

    One list per predictor call (``horizon`` calls), each a list of ``(latent, action)``
    pairs in context order.  Labels: ``z_t`` is the current observed frame, ``z_t-1`` ...
    earlier observed frames, ``zhatk`` the k-th imagined latent; ``h-1`` is the incoming
    history action of the current frame, ``h-2`` ... older ones; ``ak`` is plan step k.

    ``"legacy"`` replays ``JEPA.rollout_one_step``: context length ``min(history_size,
    #latents, #actions)`` with only the last action slot overwritten.  ``"aligned"`` pairs
    every latent with its outgoing action: an observed ``z_t-j`` with ``h-j`` (when the
    history reaches that far; latents without a known outgoing action are left out), the
    last latent with the action being planned.  Pure Python; no torch.
    """
    if pairing not in PAIRINGS:
        raise ValueError(f"pairing must be one of {PAIRINGS}, got {pairing!r}")
    horizon = _positive_int(horizon, "horizon")
    size_cap = _positive_int(history_size, "history_size")
    observed = _positive_int(observed, "observed")
    history = _positive_int(history, "history")
    frames = [("z_t" if j == 0 else f"z_t-{j}") for j in range(observed - 1, -1, -1)]
    calls: list[list[tuple[str, str]]] = []
    if pairing == "legacy":
        latents = list(frames)
        actions = [f"h-{j}" for j in range(history, 0, -1)]
        for step in range(horizon):
            size = min(size_cap, len(latents), len(actions))
            context_actions = actions[-size:]
            context_actions[-1] = f"a{step}"
            calls.append(list(zip(latents[-size:], context_actions, strict=True)))
            latents.append(f"zhat{step + 1}")
            actions.append(f"a{step}")
        return calls
    known = min(observed - 1, history)
    latents = frames[len(frames) - 1 - known:]
    actions = [f"h-{j}" for j in range(known, 0, -1)]
    for step in range(horizon):
        actions.append(f"a{step}")
        calls.append(list(zip(latents[-size_cap:], actions[-size_cap:], strict=True)))
        latents.append(f"zhat{step + 1}")
    return calls


# =========================================================================== Direct planning


@dataclass(frozen=True)
class DirectDiagnostics:
    """Per-environment diagnostics of one Direct plan (JSON-safe via :meth:`to_dict`).

    ``terminal_sq_error[b]`` is ``||zhat_H - z_goal||^2`` computed exactly as
    ``JEPA.criterion`` does (``mse_loss(reduction="none").sum(-1)``);
    ``terminal_latent_error[b]`` its square root as ``get_action`` computes it (``norm``);
    ``terminal_latent[b]`` the imagined terminal latent ``zhat_H`` itself;
    ``intent_norm[b]`` the mean intent norm over plan steps.  ``forward_calls`` counts
    predictor calls (prefix steps included); ``candidate_sequences`` is 0 (Direct searches
    nothing).
    """

    pairing: str
    horizon: int
    terminal_sq_error: tuple[float, ...]
    terminal_latent_error: tuple[float, ...]
    terminal_latent: tuple[tuple[float, ...], ...]
    intent_norm: tuple[float, ...]
    forward_calls: int
    candidate_sequences: int = 0

    def to_dict(self) -> dict:
        """Return a canonical-JSON-safe dict of the diagnostics."""
        return {
            "pairing": self.pairing,
            "horizon": self.horizon,
            "terminal_sq_error": list(self.terminal_sq_error),
            "terminal_latent_error": list(self.terminal_latent_error),
            "terminal_latent": [list(row) for row in self.terminal_latent],
            "intent_norm": list(self.intent_norm),
            "forward_calls": self.forward_calls,
            "candidate_sequences": self.candidate_sequences,
        }

    def batch_mean_terminal_latent_error(self) -> float:
        """The batch mean of ``terminal_latent_error`` (``get_action``'s scalar diagnostic)."""
        return math.fsum(self.terminal_latent_error) / len(self.terminal_latent_error)


def _check_model(model: Any) -> None:
    for name in ("encode", "predict", "action_encoder", "goal_intent", "rollout_one_step",
                 "_encode_goal", "_coerce_action_history", "get_action_dim"):
        if not hasattr(model, name):
            raise TypeError(f"model lacks INTACT's JEPA.{name}; expected a jepa.JEPA instance")
    if getattr(model, "intent_actor", None) is None:
        raise RuntimeError("Direct planning requires an intent_actor")
    if getattr(model, "training", False):
        raise ValueError(
            "model must be in eval mode: training-mode dropout and BatchNorm make plans "
            "stochastic and mutate running statistics"
        )


def _float_list(tensor: Any) -> tuple[float, ...]:
    return tuple(float(v) for v in tensor.detach().to("cpu", dtype=_torch().float64).reshape(-1).tolist())


def direct_plan(
    model: Any,
    info: Mapping[str, Any],
    horizon: int,
    *,
    pairing: str,
    prefix_actions: Any = None,
) -> tuple[Any, DirectDiagnostics]:
    """Compute a Direct plan under ``pairing`` (``"legacy"`` or ``"aligned"``).

    Contract shared by both pairings (and by ``JEPA.get_action``): ``info`` holds
    ``pixels`` ``[B,T,...]``, ``goal`` and the *incoming* action history ``action``
    ``[B,T_h,A]`` (coerced exactly like ``get_action``); the actor is called once per plan
    step with ``z = current latent``, ``m = goal_intent(z, z_goal, horizon - step)`` and
    ``A(a_prev)`` where ``a_prev`` is the last history block at step 0 (or the last prefix
    action) and the previously planned action afterwards.  They differ only in how the
    imagined latents are produced (see the module docstring).  ``prefix_actions``
    (committed outgoing actions, as in ``get_action``) are imagined first.

    Returns ``(plan [B,horizon,A], DirectDiagnostics)``; the plan is an ordinary tensor
    (not an inference tensor) on the model's device.  Runs under ``torch.inference_mode``;
    never mutates ``model`` or ``info``.  The model must be in
    eval mode and have an intent actor.  Raises ``ValueError`` for a bad horizon or
    history (INTACT's own checks).
    """
    if pairing not in PAIRINGS:
        raise ValueError(f"pairing must be one of {PAIRINGS}, got {pairing!r}")
    horizon = _positive_int(horizon, "horizon")
    _check_model(model)
    torch = _torch()
    functional = torch.nn.functional
    with torch.inference_mode():
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        info = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in info.items()
        }
        batch_size = info["pixels"].size(0)
        fallback = None
        if prefix_actions is not None:
            fallback = prefix_actions.size(-1)
        elif torch.is_tensor(info.get("action")):
            fallback = info["action"].size(-1)
        action_dim = model.get_action_dim(fallback)
        initial = {key: value for key, value in info.items() if torch.is_tensor(value)}
        initial["action"] = model._coerce_action_history(
            initial.get("action"),
            batch_size=batch_size,
            seq_len=info["pixels"].size(1),
            action_dim=action_dim,
            device=device,
            dtype=dtype,
        )
        initial = model.encode(initial)
        embeddings = initial["emb"]
        history = initial["action"]
        history_size = model.predictor.pos_embedding.size(1)
        goal = model._encode_goal(info)

        prefix = None
        if prefix_actions is not None and prefix_actions.numel() > 0:
            prefix = model._coerce_action_history(
                prefix_actions,
                batch_size=batch_size,
                seq_len=prefix_actions.size(1),
                action_dim=action_dim,
                device=device,
                dtype=history.dtype,
            )
        forward_calls = 0
        plan = []
        intent_norms = []
        if pairing == "legacy":
            actions_so_far = history
            if prefix is not None:
                for step in range(prefix.size(1)):
                    embeddings, actions_so_far = model.rollout_one_step(
                        embeddings, prefix[:, step], actions_so_far, history_size
                    )
                    forward_calls += 1
            for step in range(horizon):
                current = embeddings[:, -1]
                intent = model.goal_intent(current, goal, horizon - step)
                previous_embedding = model.action_encoder(actions_so_far[:, -1:])[:, -1]
                action = model.intent_actor.action_mean(current, intent, previous_embedding)
                plan.append(action)
                intent_norms.append(intent.norm(dim=-1))
                embeddings, actions_so_far = model.rollout_one_step(
                    embeddings, action, actions_so_far, history_size
                )
                forward_calls += 1
            terminal = embeddings[:, -1]
        else:
            observed = embeddings.size(1)
            known = min(observed - 1, history.size(1))
            # Latents whose outgoing action is known, and those outgoing actions: the
            # incoming history block of frame i+1 is the action taken from frame i.
            latents = embeddings[:, observed - 1 - known:]
            outgoing = history[:, history.size(1) - known:]
            previous = history[:, -1:]

            def advance(latents: Any, outgoing: Any, action: Any) -> tuple[Any, Any]:
                outgoing = torch.cat([outgoing, action[:, None]], dim=1)
                prediction = model.predict(
                    latents[:, -history_size:],
                    model.action_encoder(outgoing)[:, -history_size:],
                )[:, -1:]
                return torch.cat([latents, prediction], dim=1), outgoing

            if prefix is not None:
                for step in range(prefix.size(1)):
                    latents, outgoing = advance(latents, outgoing, prefix[:, step])
                    previous = prefix[:, step:step + 1]
                    forward_calls += 1
            for step in range(horizon):
                current = latents[:, -1]
                intent = model.goal_intent(current, goal, horizon - step)
                previous_embedding = model.action_encoder(previous)[:, -1]
                action = model.intent_actor.action_mean(current, intent, previous_embedding)
                plan.append(action)
                intent_norms.append(intent.norm(dim=-1))
                latents, outgoing = advance(latents, outgoing, action)
                previous = action[:, None]
                forward_calls += 1
            terminal = latents[:, -1]

        sq_error = functional.mse_loss(terminal, goal, reduction="none").sum(dim=-1)
        latent_error = (terminal - goal).norm(dim=-1)
        intent_norm = torch.stack(intent_norms, dim=0).mean(dim=0)
        terminal_latent = terminal
        result = torch.stack(plan, dim=1)
    # Cloning outside inference mode yields ordinary tensors, usable in autograd code.
    result = result.clone()
    diagnostics = DirectDiagnostics(
        pairing=pairing,
        horizon=horizon,
        terminal_sq_error=_float_list(sq_error),
        terminal_latent_error=_float_list(latent_error),
        terminal_latent=tuple(_float_list(row) for row in terminal_latent),
        intent_norm=_float_list(intent_norm),
        forward_calls=forward_calls,
    )
    return result, diagnostics


def legacy_direct_plan(
    model: Any, info: Mapping[str, Any], horizon: int, *, prefix_actions: Any = None
) -> tuple[Any, DirectDiagnostics]:
    """``JEPA.get_action`` without its side effect.

    Performs exactly ``get_action``'s operations (same calls, same order, including
    ``rollout_one_step``'s pairing), so the plan is ``torch.equal`` to
    ``model.get_action(info, horizon, prefix_actions)``; returns per-environment
    diagnostics instead of storing a batch mean on ``model.last_direct_diagnostics``.
    See :func:`direct_plan` for the full contract.
    """
    return direct_plan(model, info, horizon, pairing="legacy", prefix_actions=prefix_actions)


def aligned_direct_plan(
    model: Any, info: Mapping[str, Any], horizon: int, *, prefix_actions: Any = None
) -> tuple[Any, DirectDiagnostics]:
    """A Direct plan whose imagination pairs every latent with its outgoing action.

    The actor calls are ``get_action``'s (same intents ``goal_intent(z, z_goal, horizon -
    step)``, same previous-action semantics: the incoming history block at step 0, the
    action planned at step k-1 afterwards); only the predictor context differs: each
    latent is paired with the action taken from it, as in training and ``JEPA.rollout``.
    With one observed frame, ``diagnostics.terminal_sq_error`` equals
    ``model.get_cost(info, plan)`` -- with ``prefix_actions``, ``model.get_cost(info,
    cat(prefix_actions, plan))`` -- up to float32 rounding (the same arithmetic).  Without
    ``prefix_actions``, for ``horizon == 1`` the plan equals the legacy plan bitwise; with
    a prefix it does not in general, because the legacy imagination of the prefix is
    itself mis-paired (one observed frame and one prefix action agree up to rounding;
    longer prefixes or more frames differ).  See :func:`direct_plan` for the full contract.
    """
    return direct_plan(model, info, horizon, pairing="aligned", prefix_actions=prefix_actions)


# =========================================================================== verifier energy


def expand_info(info: Mapping[str, Any], samples: int) -> dict:
    """Insert a sample axis of length ``samples`` after the batch axis of every tensor
    (``[B,...] -> [B,S,...]``, an expanded view), the layout ``JEPA.get_cost`` expects.
    Non-tensor values are passed through.  Mirrors Guarded A's ``_expand_info``."""
    samples = _positive_int(samples, "samples")
    torch = _torch()
    out = {}
    for key, value in info.items():
        if torch.is_tensor(value):
            out[key] = value.unsqueeze(1).expand(value.shape[0], samples, *value.shape[1:])
        else:
            out[key] = value
    return out


def per_env_energy(
    model: Any,
    info: Mapping[str, Any],
    plans: Any,
    *,
    batched: bool = False,
    allow_multi_frame: bool = False,
) -> Any:
    """Return the verifier energy ``model.get_cost`` of every candidate plan.

    ``plans`` is ``[B,H,A]`` (one plan per environment; returns ``[B]``) or ``[B,S,H,A]``
    (S candidates per environment; returns ``[B,S]``); ``info`` holds ``[B,...]`` tensors.
    By default every candidate is scored alone (batch 1, sample 1), so an energy never
    depends on which other candidates or environments share the call; ``batched=True``
    (explicit) scores everything in one ``get_cost`` call, as Guarded A does.

    ``get_cost`` reads the first ``T`` candidate actions as the outgoing actions of the
    ``T`` observed frames, which matches a Direct plan only for ``T == 1`` (INTACT's
    evaluation protocol); other ``T`` raise ``ValueError`` unless ``allow_multi_frame``.
    Runs under ``torch.inference_mode``; the model must be in eval mode.  Raises
    ``FloatingPointError`` on a non-finite energy and ``ValueError`` on shape mismatches.
    The result is a float32 tensor on the model's device.
    """
    torch = _torch()
    if getattr(model, "training", False):
        raise ValueError("model must be in eval mode to score plans")
    if not torch.is_tensor(plans) or plans.ndim not in (3, 4):
        raise ValueError("plans must be a [B,H,A] or [B,S,H,A] tensor")
    pixels = info.get("pixels")
    if not torch.is_tensor(pixels) or pixels.ndim < 2:
        raise ValueError("info['pixels'] must be a [B,T,...] tensor")
    if pixels.size(1) != 1 and not allow_multi_frame:
        raise ValueError(
            f"get_cost pairs the first T={pixels.size(1)} candidate actions with the observed "
            "frames; a Direct plan is only comparable for T == 1 (pass allow_multi_frame=True "
            "to score anyway)"
        )
    single = plans.ndim == 3
    candidates = plans[:, None] if single else plans
    batch, samples = candidates.shape[:2]
    if pixels.size(0) != batch:
        raise ValueError(f"info has batch {pixels.size(0)} but plans have batch {batch}")
    with torch.inference_mode():
        if batched:
            costs = model.get_cost(expand_info(info, samples), candidates).float()
        else:
            rows = []
            for b in range(batch):
                info_b = {
                    key: value[b:b + 1] if torch.is_tensor(value) else value
                    for key, value in info.items()
                }
                expanded = expand_info(info_b, 1)
                row = [
                    model.get_cost(expanded, candidates[b:b + 1, s:s + 1]).float().reshape(())
                    for s in range(samples)
                ]
                rows.append(torch.stack(row))
            costs = torch.stack(rows)
        if tuple(costs.shape) != (batch, samples):
            raise ValueError(f"cost shape {tuple(costs.shape)} != {(batch, samples)}")
        if not torch.isfinite(costs).all():
            raise FloatingPointError("get_cost produced non-finite energies")
    costs = costs.clone()
    return costs[:, 0] if single else costs


def rollout_terminal_latent(model: Any, info: Mapping[str, Any], plans: Any) -> Any:
    """Return the terminal latent ``JEPA.rollout`` predicts for each ``[B,H,A]`` plan.

    This is the state ``get_cost`` compares with the goal embedding, computed one
    environment per call (batch 1, sample 1) under ``torch.inference_mode``.  Same
    single-observed-frame contract as :func:`per_env_energy`.  Returns ``[B,D]``.
    """
    torch = _torch()
    if getattr(model, "training", False):
        raise ValueError("model must be in eval mode")
    if not torch.is_tensor(plans) or plans.ndim != 3:
        raise ValueError("plans must be a [B,H,A] tensor")
    pixels = info.get("pixels")
    if not torch.is_tensor(pixels) or pixels.ndim < 2 or pixels.size(1) != 1:
        raise ValueError("rollout_terminal_latent needs info['pixels'] of shape [B,1,...]")
    if pixels.size(0) != plans.size(0):
        raise ValueError("info and plans disagree on the batch size")
    device = next(model.parameters()).device
    rows = []
    with torch.inference_mode():
        for b in range(plans.size(0)):
            info_b = {
                key: value[b:b + 1].to(device) if torch.is_tensor(value) else value
                for key, value in info.items()
            }
            rolled = model.rollout(expand_info(info_b, 1), plans[b:b + 1, None].to(device))
            rows.append(rolled["predicted_emb"][0, 0, -1])
        latents = torch.stack(rows)
    return latents.clone()


# =========================================================================== executors


def sdpa_context(backend: str) -> contextlib.AbstractContextManager:
    """Return a context applying an SDPA policy: ``"math"`` restricts every
    ``scaled_dot_product_attention`` call to the math kernel, ``"auto"`` changes nothing
    (INTACT's ``sdpa_policy.sdpa_kernel_context`` semantics)."""
    if backend not in SDPA_BACKENDS:
        raise ValueError(f"sdpa backend must be one of {SDPA_BACKENDS}, got {backend!r}")
    if backend == "auto":
        return contextlib.nullcontext()
    torch = _torch()
    return torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)


def intact_fingerprint(model: Any, info: Mapping[str, Any], *, sdpa_backend: str,
                       **extra: Any) -> dict:
    """Return the J8 fingerprint of an INTACT model call: :func:`jepadag.determinism.
    fingerprint` with torch details plus ``checkpoint`` (:func:`checkpoint_fingerprint`),
    ``model_config`` (:func:`model_config_digest`), ``device``, ``param_dtype``,
    ``sdpa_backend``, ``batch_shape`` (pixels shape) and any ``extra`` items.  Part of every
    activity key the executors record, so a pin answers only the same weights *and* the
    same configuration and code."""
    torch = _torch()
    parameter = next(model.parameters())
    pixels = info.get("pixels")
    return fingerprint(
        include_torch=True,
        checkpoint=checkpoint_fingerprint(model),
        model_config=model_config_digest(model),
        device=str(parameter.device),
        param_dtype=str(parameter.dtype),
        sdpa_backend=sdpa_backend,
        batch_shape=[int(n) for n in pixels.shape] if torch.is_tensor(pixels) else None,
        **extra,
    )


def _activity_cost(cost: Any) -> float:
    """Validate an executor's per-call activity cost (finite number >= 0)."""
    if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) \
            or cost < 0:
        raise ValueError(f"cost must be a finite number >= 0, got {cost!r}")
    return float(cost)


def _info_from(ctx: Context, param: str, default: Mapping[str, Any] | None) -> dict:
    """Observation source, in order: ``ctx.params[param]``; the first completed input whose
    output carries ``param``; the executor's ``default``."""
    value = ctx.params.get(param)
    if value is None:
        for output in ctx.completed_inputs().values():
            if isinstance(output, Mapping) and output.get(param) is not None:
                value = output[param]
                break
    if value is None:
        value = default
    if not isinstance(value, Mapping) or not value:
        raise TerminalError(
            f"node {ctx.node_id}: no observation {param!r} in params, inputs or executor default",
            reason="missing_observation",
        )
    for key, tensor in value.items():
        if not is_tensor(tensor):
            raise TerminalError(
                f"node {ctx.node_id}: observation entry {key!r} is not a tensor",
                reason="malformed_observation",
            )
    return dict(value)


class IntactProposerExecutor:
    """System-1 executor: a Direct plan from INTACT's amortized actor, as an activity.

    ``executor(ctx)`` reads the observation (``pixels``, ``goal``, ``action`` history
    tensors) from ``ctx.params[info_param]`` (or an input / the constructor ``info``), and
    optional params ``horizon``, ``pairing``, ``anchor`` (bool), ``noise_std`` (>= 0) and
    ``noise_material``.  The plan is computed inside ``ctx.record("intact.direct_plan",
    request, fn, fingerprint=..., cost=cost)`` where the request holds the observation
    tensors, horizon, pairing and noise seed, and the fingerprint holds the checkpoint
    sha, the model-configuration digest and the numerical environment -- so replays are
    free and a pin never answers different weights, configuration or code.  Before any
    model call the observation must hold ``pixels`` ``[B,T,...]``, ``goal`` and ``action``
    with one batch size and every sub-module must be in eval mode; otherwise the node fails
    with a never-retried ``TerminalError`` (``"bad_inputs"`` / ``"model_not_eval"``).  An
    INTACT ``ValueError``/``KeyError``/``IndexError`` inside the plan computation (a
    deterministic contract violation) is likewise terminal (``"bad_inputs"``).  With
    ``noise_std > 0`` Gaussian noise from a generator seeded by
    ``ctx.rng(("plan_noise", noise_material))`` is added (deterministic per node; used to
    build candidate pools).

    Output: ``plan`` (tensor), ``plan_sha256``, ``final_answer`` (= ``plan_sha256``),
    ``anchor``, ``pairing``, ``horizon``, ``checkpoint``, ``diagnostics``; plus ``info``
    when ``echo_info`` (so per-lineage verifiers can read the observation from their input).
    ``model_calls`` counts actual model invocations (misses that passed validation), for
    audits.
    """

    ACTIVITY_KIND = "intact.direct_plan"

    def __init__(
        self,
        model: Any,
        *,
        horizon: int = 5,
        pairing: str = "aligned",
        info_param: str = "info",
        info: Mapping[str, Any] | None = None,
        sdpa_backend: str = "math",
        cost: float = 1.0,
        echo_info: bool = False,
    ) -> None:
        _check_model(model)
        if pairing not in PAIRINGS:
            raise ValueError(f"pairing must be one of {PAIRINGS}, got {pairing!r}")
        if sdpa_backend not in SDPA_BACKENDS:
            raise ValueError(f"sdpa_backend must be one of {SDPA_BACKENDS}")
        self.model = model
        self.horizon = _positive_int(horizon, "horizon")
        self.pairing = pairing
        self.info_param = info_param
        self.default_info = dict(info) if info is not None else None
        self.sdpa_backend = sdpa_backend
        self.cost = _activity_cost(cost)
        self.echo_info = bool(echo_info)
        self.model_calls = 0

    def __call__(self, ctx: Context) -> dict:
        """Execute one proposer node (see the class docstring for the contract)."""
        info = _info_from(ctx, self.info_param, self.default_info)
        _check_eval(self.model, ctx.node_id)
        _check_observation(info, ctx.node_id, require=("pixels", "goal", "action"), single_env=False)
        try:
            horizon = _positive_int(ctx.params.get("horizon", self.horizon), "horizon")
        except ValueError as exc:
            raise TerminalError(str(exc), reason="bad_params") from exc
        pairing = ctx.params.get("pairing", self.pairing)
        if pairing not in PAIRINGS:
            raise TerminalError(f"unknown pairing {pairing!r}", reason="bad_params")
        anchor = ctx.params.get("anchor", False)
        if type(anchor) is not bool:
            raise TerminalError("param 'anchor' must be a bool", reason="bad_params")
        noise_std = ctx.params.get("noise_std", 0.0)
        if isinstance(noise_std, bool) or not isinstance(noise_std, (int, float)) \
                or not math.isfinite(noise_std) or noise_std < 0:
            raise TerminalError("param 'noise_std' must be a finite number >= 0", reason="bad_params")
        noise_std = float(noise_std)
        noise = None
        if noise_std > 0:
            material = ctx.params.get("noise_material", "")
            seed = ctx.rng(["plan_noise", material]).getrandbits(63)
            noise = {"std": noise_std, "seed": seed}
        request = {
            "op": "direct_plan",
            "pairing": pairing,
            "horizon": horizon,
            "info": info,
            "noise": noise,
        }
        fp = intact_fingerprint(self.model, info, sdpa_backend=self.sdpa_backend)

        def compute() -> dict:
            self.model_calls += 1
            torch = _torch()
            with sdpa_context(self.sdpa_backend):
                try:
                    plan, diagnostics = direct_plan(self.model, info, horizon, pairing=pairing)
                except (ValueError, KeyError, IndexError) as exc:
                    raise TerminalError(
                        f"node {ctx.node_id}: Direct plan rejected its inputs: {exc}", reason="bad_inputs"
                    ) from exc
            plan = plan.detach().to("cpu")
            if noise is not None:
                generator = torch.Generator().manual_seed(noise["seed"])
                plan = plan + noise["std"] * torch.randn(
                    plan.shape, generator=generator, dtype=plan.dtype
                )
            if not torch.isfinite(plan).all():
                raise TerminalError("Direct plan is not finite", reason="non_finite_plan")
            summary = diagnostics.to_dict()
            values = summary["terminal_sq_error"] + summary["terminal_latent_error"] \
                + summary["intent_norm"] + [v for row in summary["terminal_latent"] for v in row]
            if not all(math.isfinite(v) for v in values):
                raise TerminalError("Direct imagination is not finite", reason="non_finite_plan")
            return {"plan": plan, "diagnostics": summary}

        result = ctx.record(self.ACTIVITY_KIND, request, compute, fingerprint=fp, cost=self.cost)
        plan = result["plan"]
        plan_sha = sha256_hex(plan)
        output = {
            "plan": plan,
            "plan_sha256": plan_sha,
            "final_answer": plan_sha,
            "anchor": anchor,
            "pairing": pairing,
            "horizon": horizon,
            "checkpoint": fp["checkpoint"],
            "diagnostics": result["diagnostics"],
        }
        if self.echo_info:
            output[self.info_param] = info
        return output


class IntactVerifierExecutor:
    """System-2 executor: the JEPA verifier energy of one plan, as an activity.

    The plan comes from ``ctx.params[plan_field]`` or else from the single completed input
    whose output carries ``plan_field`` (a proposer); the observation as for the proposer.
    The plan must be ``[1,H,A]`` (one environment).  The energy is computed inside
    ``ctx.record("intact.energy", request, fn, fingerprint=..., cost=cost)`` with
    :func:`per_env_energy` (batch 1 unless ``batched``), request = observation + plan, and
    the checkpoint sha in the fingerprint.  A non-finite energy fails the node with
    ``TerminalError(reason="non_finite_energy")`` (fail-closed; never retried).  Before any
    model call the observation must hold ``pixels`` ``[1,1,...]`` (one environment, one
    observed frame: ``get_cost``'s contract for a Direct plan) and ``goal`` ``[1,...]``,
    and every sub-module must be in eval mode; violations fail the node with a
    never-retried ``TerminalError`` (``"bad_inputs"`` / ``"model_not_eval"``), as does an
    INTACT ``ValueError``/``KeyError``/``IndexError`` while scoring.

    Output: ``energy`` (float, the exact float32 value), ``plan``, ``plan_sha256``,
    ``final_answer`` (= ``plan_sha256``), ``anchor`` (copied from the proposer or params),
    ``proposer`` (input node id or ``None``), ``checkpoint``.  ``model_calls`` counts actual
    ``get_cost`` invocations (misses that passed validation).
    """

    ACTIVITY_KIND = "intact.energy"

    def __init__(
        self,
        model: Any,
        *,
        plan_field: str = "plan",
        info_param: str = "info",
        info: Mapping[str, Any] | None = None,
        sdpa_backend: str = "math",
        batched: bool = False,
        cost: float = 1.0,
    ) -> None:
        if getattr(model, "training", False):
            raise ValueError("model must be in eval mode")
        if sdpa_backend not in SDPA_BACKENDS:
            raise ValueError(f"sdpa_backend must be one of {SDPA_BACKENDS}")
        self.model = model
        self.plan_field = plan_field
        self.info_param = info_param
        self.default_info = dict(info) if info is not None else None
        self.sdpa_backend = sdpa_backend
        self.batched = bool(batched)
        self.cost = _activity_cost(cost)
        self.model_calls = 0

    def _plan_source(self, ctx: Context) -> tuple[Any, str | None, Mapping[str, Any] | None]:
        plan = ctx.params.get(self.plan_field)
        if plan is not None:
            return plan, None, ctx.params
        sources = [
            (node_id, output)
            for node_id, output in ctx.completed_inputs().items()
            if isinstance(output, Mapping) and output.get(self.plan_field) is not None
        ]
        if len(sources) != 1:
            raise TerminalError(
                f"node {ctx.node_id}: expected exactly one input carrying {self.plan_field!r}, "
                f"found {len(sources)}",
                reason="bad_inputs",
            )
        node_id, output = sources[0]
        return output[self.plan_field], node_id, output

    def __call__(self, ctx: Context) -> dict:
        """Execute one verifier node (see the class docstring for the contract)."""
        plan, proposer, source = self._plan_source(ctx)
        if not is_tensor(plan) or plan.ndim != 3 or plan.size(0) != 1:
            raise TerminalError(f"node {ctx.node_id}: plan must be a [1,H,A] tensor", reason="bad_plan")
        info = _info_from(ctx, self.info_param, self.default_info)
        _check_eval(self.model, ctx.node_id)
        _check_observation(info, ctx.node_id, require=("pixels", "goal"), single_env=True)
        anchor = ctx.params.get("anchor", source.get("anchor", False) if source else False)
        if type(anchor) is not bool:
            raise TerminalError("anchor flag must be a bool", reason="bad_params")
        request = {"op": "get_cost", "info": info, "plan": plan, "batched": self.batched}
        fp = intact_fingerprint(self.model, info, sdpa_backend=self.sdpa_backend)

        def compute() -> dict:
            self.model_calls += 1
            with sdpa_context(self.sdpa_backend):
                try:
                    energy = per_env_energy(self.model, info, plan, batched=self.batched)
                except FloatingPointError as exc:
                    raise TerminalError(str(exc), reason="non_finite_energy") from exc
                except (ValueError, KeyError, IndexError) as exc:
                    raise TerminalError(
                        f"node {ctx.node_id}: get_cost rejected its inputs: {exc}", reason="bad_inputs"
                    ) from exc
            return {"energy": float(energy.reshape(()).item())}

        result = ctx.record(self.ACTIVITY_KIND, request, compute, fingerprint=fp, cost=self.cost)
        plan_sha = sha256_hex(plan)
        return {
            "energy": result["energy"],
            "plan": plan,
            "plan_sha256": plan_sha,
            "final_answer": plan_sha,
            "anchor": anchor,
            "proposer": proposer,
            "checkpoint": fp["checkpoint"],
        }


# =========================================================================== selector


class GuardedSelect(EnergyAnchored):
    """Guarded A's merge rule as a pure phi selector: ``EnergyAnchored(margin=0)``.

    The anchor is the candidate whose ``output[anchor_field] is True`` (else the first in
    declared order).  It is replaced only by an alternative with *strictly* lower energy
    (exact comparison of the recorded binary64 energies); equal energies keep the anchor.
    Hence the chosen energy is never above the anchor's.  ``margin`` is fixed at 0 (any
    other value raises ``ValueError``) and stays in ``params`` so the identity is
    rebuildable by :func:`jepadag.selectors.selector_from_spec`.  The answer ``key``
    defaults to ``plan_sha256`` (what :class:`IntactVerifierExecutor` outputs).
    """

    name = "intact_guarded_select"

    def __init__(
        self,
        key: str = "plan_sha256",
        energy_field: str = "energy",
        margin: float = 0.0,
        anchor_field: str = "anchor",
        norm: str | None = None,
        tie_break: str = "lowest_order",
    ) -> None:
        if isinstance(margin, bool) or not isinstance(margin, (int, float)) or margin != 0:
            raise ValueError("GuardedSelect fixes margin=0 (use EnergyAnchored for other margins)")
        super().__init__(
            key=key,
            energy_field=energy_field,
            margin=0.0,
            anchor_field=anchor_field,
            norm=norm,
            tie_break=tie_break,
        )


register_selector_type(GuardedSelect)


# =========================================================================== test factory


def perturb_modulation(model: Any, *, scale: float, generator: Any) -> int:
    """Overwrite every AdaLN modulation ``Linear`` (weight AND bias) of the predictor's
    ``ConditionalBlock`` layers with ``N(0, scale^2)`` draws from ``generator``.

    AdaLN-Zero zero-initializes them (``module.py`` ``ConditionalBlock``), which makes a
    fresh predictor ignore its action condition; perturbing them makes predictions depend on
    the paired actions of every context position.  Returns the number of layers perturbed.
    """
    torch = _torch()
    if not (isinstance(scale, (int, float)) and math.isfinite(scale) and scale > 0):
        raise ValueError("scale must be a finite number > 0")
    count = 0
    with torch.no_grad():
        for layer in model.predictor.transformer.layers:
            linear = layer.modulation[-1]
            linear.weight.copy_(torch.randn(linear.weight.shape, generator=generator) * scale)
            linear.bias.copy_(torch.randn(linear.bias.shape, generator=generator) * scale)
            count += 1
    return count


_ENCODER_CLASS: list[type] = []


def _stand_in_encoder_class() -> type:
    """The linear stand-in for INTACT's ViT encoder (class created once, lazily)."""
    if _ENCODER_CLASS:
        return _ENCODER_CLASS[0]
    torch = _torch()

    class LinearStandInEncoder(torch.nn.Module):
        """Flatten each frame and map it linearly to one CLS-like token.

        Honours the ViT call signature ``encoder(pixels, interpolate_pos_encoding=True)``
        and returns an object with ``last_hidden_state`` ``[N, 1, D]``.
        """

        def __init__(self, in_features: int, embed_dim: int) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(in_features, embed_dim)

        def forward(self, pixels: Any, interpolate_pos_encoding: bool = False) -> SimpleNamespace:
            if type(interpolate_pos_encoding) is not bool:
                raise TypeError("interpolate_pos_encoding must be a bool")
            tokens = self.proj(pixels.reshape(pixels.size(0), -1))
            return SimpleNamespace(last_hidden_state=tokens[:, None, :])

    _ENCODER_CLASS.append(LinearStandInEncoder)
    return LinearStandInEncoder


@contextlib.contextmanager
def _isolated_rng(seed: int) -> Iterator[None]:
    """Seed torch's global CPU generator inside the block and restore it afterwards."""
    torch = _torch()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        yield


def tiny_intact(
    seed: int,
    *,
    embed_dim: int = 16,
    action_dim: int = 4,
    history_size: int = 3,
    depth: int = 2,
    heads: int = 2,
    dim_head: int = 8,
    mlp_dim: int = 32,
    image_shape: Sequence[int] = (3, 4, 4),
    modulation_scale: float = 1.0,
    intent_mode: str = "goal_displacement",
    predict_residual: bool = False,
) -> Any:
    """Build a small, deterministic, eval-mode INTACT ``jepa.JEPA`` for CPU tests.

    Components are INTACT's real modules: ``module.ARPredictor`` (``num_frames =
    history_size``, ``depth`` layers, ``heads`` heads, no dropout), ``module.Embedder``,
    ``module.IntentActionActor`` and ``module.MLP`` projector/pred-projector (LayerNorm),
    plus a linear stand-in encoder.  The AdaLN modulation weights and biases are perturbed
    (:func:`perturb_modulation`), so the predictor depends on context and actions.  The same
    arguments always give bitwise-identical weights; torch's global RNG state is restored.
    Requires INTACT's top-level modules (:func:`intact_modules`).
    """
    torch = _torch()
    jepa, module = intact_modules()
    _positive_int(seed, "seed", minimum=0)
    in_features = math.prod(_positive_int(n, "image dim") for n in image_shape)
    with _isolated_rng(seed):
        encoder = _stand_in_encoder_class()(in_features, embed_dim)
        predictor = module.ARPredictor(
            num_frames=history_size,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            input_dim=embed_dim,
            hidden_dim=embed_dim,
            output_dim=embed_dim,
            dim_head=dim_head,
            dropout=0.0,
            emb_dropout=0.0,
        )
        action_encoder = module.Embedder(input_dim=action_dim, emb_dim=embed_dim, mlp_scale=2)
        intent_actor = module.IntentActionActor(
            embed_dim=embed_dim,
            action_emb_dim=embed_dim,
            action_dim=action_dim,
            hidden_dim=2 * mlp_dim,
            depth=2,
        )
        projector = module.MLP(embed_dim, 2 * embed_dim, embed_dim, norm_fn=torch.nn.LayerNorm)
        pred_proj = module.MLP(embed_dim, 2 * embed_dim, embed_dim, norm_fn=torch.nn.LayerNorm)
        model = jepa.JEPA(
            encoder=encoder,
            predictor=predictor,
            action_encoder=action_encoder,
            projector=projector,
            pred_proj=pred_proj,
            intent_actor=intent_actor,
            intent_mode=intent_mode,
            predict_residual=predict_residual,
        )
        generator = torch.Generator().manual_seed(seed + 1)
        perturb_modulation(model, scale=modulation_scale, generator=generator)
    model.eval()
    return model


def tiny_info(
    seed: int,
    *,
    batch: int = 2,
    action_dim: int = 4,
    image_shape: Sequence[int] = (3, 4, 4),
    frames: int = 1,
    history: int = 1,
) -> dict:
    """Return a deterministic observation dict for :func:`tiny_intact` models.

    ``pixels`` ``[batch, frames, *image_shape]``, ``goal`` ``[batch, 1, *image_shape]`` and
    the incoming action history ``action`` ``[batch, history, action_dim]`` (float32,
    standard normal from a generator seeded with ``seed``; torch's global RNG untouched).
    """
    torch = _torch()
    _positive_int(seed, "seed", minimum=0)
    generator = torch.Generator().manual_seed(seed)
    shape = tuple(_positive_int(n, "image dim") for n in image_shape)
    return {
        "pixels": torch.randn((batch, frames, *shape), generator=generator),
        "goal": torch.randn((batch, 1, *shape), generator=generator),
        "action": torch.randn((batch, history, action_dim), generator=generator),
    }

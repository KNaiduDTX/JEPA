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
* :class:`InfoSources` -- a declaration of which input supplies each observation field
  (``pixels``, ``goal``, ``action``).  Without it the executors keep their lookup
  (params, then the single input carrying the observation, then the executor default)
  but fail the node with reason ``"ambiguous_observation"`` when more than one completed
  input carries one.
* :class:`ModelHandle`, :class:`ModelStore` -- a private frozen copy of a model whose
  identity is computed once and re-verified at run boundaries, and an in-memory table of
  such handles so that a model can be handed to an executor through the graph
  (``output["model_ref"]``, ``model_input=``).  An executor that would ignore a model
  reference on one of its inputs fails the node (``"model_input_ignored"``).
* :class:`IntactPlanNoiseExecutor` -- a pure node that adds keyed Gaussian noise to one
  recorded Direct plan, so a K-sample pool costs one actor call.
* :func:`prefix_energies` -- the verifier energy of every plan prefix from one rollout.
* ``fingerprint_mode="identity"`` (opt-in, :data:`IDENTITY_FIELDS`) keeps only the model
  identity in the content address and records the full environment fingerprint as the
  activity's numerics profile; the default ``"strict"`` is unchanged.
* :class:`GuardedSelect` -- Guarded A's merge rule as a phi selector:
  ``EnergyAnchored(margin=0)`` over a recorded pool (``anchor_by`` / ``on_missing_anchor``
  pass through; the defaults keep the identity it always had).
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
import copy
import hashlib
import importlib
import inspect
import math
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from typing import Any, Iterator, Mapping, Sequence

from ..activities import Context
from .. import blobs as _blobs
from ..blobs import BlobError, BlobRef, MissingBlob, get_tensor_bytes, put_tensor_bytes
from ..canonical import SerializationError, canonical_bytes, register_codec, sha256_hex
from ..determinism import fingerprint
from ..graph import split_id
from ..runner import ConfigurationError, TerminalError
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
    "tensor_blob",
    "blob_tensor",
    "intact_modules",
    "checkpoint_fingerprint",
    "model_config_digest",
    "ModelMutatedError",
    "ModelHandle",
    "ModelStore",
    "InfoSources",
    "FINGERPRINT_MODES",
    "IDENTITY_FIELDS",
    "context_pairing",
    "legacy_direct_plan",
    "aligned_direct_plan",
    "direct_plan",
    "expand_info",
    "per_env_energy",
    "prefix_energies",
    "rollout_terminal_latent",
    "sdpa_context",
    "intact_fingerprint",
    "IntactProposerExecutor",
    "IntactVerifierExecutor",
    "IntactPlanNoiseExecutor",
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


def tensor_blob(store: _blobs.BlobStore, tensor: Any) -> BlobRef:
    """Store ``tensor`` in a blob store and return its reference (opt-in, see
    :mod:`jepadag.blobs`).

    The blob holds :func:`tensor_bytes` (C-contiguous little-endian bytes of the detached
    CPU value); dtype and shape are in the reference.  Tensors with the same dtype, shape
    and values give equal references whatever their device, strides or memory, so an
    observation shared by many candidates is stored once.  Raises
    :class:`~jepadag.canonical.SerializationError` for tensors the tensor codec refuses.
    """
    if not is_tensor(tensor):
        raise TypeError("tensor_blob expects a torch tensor")
    data = tensor_bytes(tensor)
    return put_tensor_bytes(store, data, _dtype_name(tensor.dtype), [int(n) for n in tensor.shape])


def blob_tensor(store: _blobs.BlobStore, ref: BlobRef) -> Any:
    """Return the tensor a ``"tensor"`` reference names (fresh, contiguous, on CPU),
    bit-identical to the tensor that was stored.  Raises
    :class:`~jepadag.blobs.MissingBlob` / :class:`~jepadag.blobs.CorruptBlob` when the
    store cannot produce matching bytes, ``ValueError`` for a reference of another media
    type and :class:`~jepadag.canonical.SerializationError` for a malformed payload."""
    data, dtype, shape = get_tensor_bytes(store, ref)
    return decode_tensor({"dtype": dtype, "shape": shape, "data": base64.b64encode(data).decode("ascii")})


def _check_blobs(blobs: Any) -> _blobs.BlobStore | None:
    if blobs is not None and not isinstance(blobs, _blobs.BlobStore):
        raise TypeError("blobs must be a jepadag.blobs.BlobStore or None")
    return blobs


def _from_blob(value: Any, blobs: _blobs.BlobStore | None, ctx: Context, what: str) -> Any:
    """Resolve a tensor reference with the executor's blob store; any other value is
    returned as it is.  A reference without a store, a missing or corrupt blob, or a
    reference that is not a tensor fails the node with a never-retried ``TerminalError``
    (``"missing_blob"`` / ``"corrupt_blob"`` / ``"malformed_observation"``)."""
    if not isinstance(value, BlobRef):
        return value
    if blobs is None:
        raise TerminalError(
            f"node {ctx.node_id}: {what} is a blob reference but the executor has no blob store "
            "(build it with blobs=...)",
            reason="missing_blob",
        )
    try:
        return blob_tensor(blobs, value)
    except BlobError as exc:
        reason = "missing_blob" if isinstance(exc, MissingBlob) else "corrupt_blob"
        raise TerminalError(f"node {ctx.node_id}: {what}: {exc}", reason=reason) from exc
    except (ValueError, SerializationError) as exc:
        raise TerminalError(
            f"node {ctx.node_id}: {what} is not a tensor reference: {exc}", reason="malformed_observation"
        ) from exc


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


# =========================================================================== model handles


class ModelMutatedError(TerminalError, ConfigurationError):
    """A :class:`ModelHandle`'s private module no longer hashes to its registered identity.

    It is a :class:`~jepadag.runner.ConfigurationError` (the configuration the run was
    started with no longer exists) and a :class:`~jepadag.runner.TerminalError` with
    reason ``"model_mutated"``, so a node that hits it fails permanently and is never
    retried.
    """

    def __init__(self, message: str = "model mutated after registration") -> None:
        TerminalError.__init__(self, message, reason="model_mutated")


class ModelHandle:
    """A registered model: a private frozen copy with its identity computed once.

    ``ModelHandle(model)`` deep-copies ``model``, puts the copy in eval mode, sets
    ``requires_grad`` to False on every parameter and computes
    :func:`checkpoint_fingerprint` and :func:`model_config_digest` of the copy exactly
    once (``handle.checkpoint``, ``handle.model_config``; ``handle.ref`` is
    ``{"checkpoint": sha, "model_config": digest}``).  ``handle.module`` is the copy; it is
    what executors run.

    Cost: one extra copy of the weights for the lifetime of the handle, plus one full
    hash per verification.

    Guarantee, exactly: the caller's original module and the handle share no tensor, so
    no write to the original (in place, through ``.data``, by an optimizer or by
    ``load_state_dict``) can reach the handle.  A write to ``handle.module`` itself is
    *not* prevented and is *not* noticed when it happens: it is caught by the next
    :meth:`verify`, which re-hashes every ``state_dict`` entry and the configuration and
    raises :class:`ModelMutatedError` (``"model mutated after registration"``) on any
    difference.  Activities recorded between such a write and the next verification carry
    the registered identity although they ran other weights; ``verify_every=1`` closes
    that window at the cost of one full hash per call.  The handle never consults tensor
    ``_version`` counters or ``data_ptr`` (writes through ``.data`` bypass both).

    Executors verify at the first call of each run id (a change of ``ctx.run_id``) and,
    when ``verify_every`` is ``N > 0``, at every N-th call.  After a failed verification
    the handle stays refused: every later use raises again.
    """

    def __init__(self, model: Any, *, verify_every: int = 0) -> None:
        if isinstance(model, ModelHandle):
            raise TypeError("ModelHandle wraps a module, not another ModelHandle")
        if type(verify_every) is not int or verify_every < 0:
            raise ValueError(f"verify_every must be an int >= 0, got {verify_every!r}")
        for name in ("state_dict", "named_modules", "parameters", "eval"):
            if not callable(getattr(model, name, None)):
                raise TypeError(f"model lacks torch.nn.Module.{name}; expected a module")
        module = copy.deepcopy(model)
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
        self._module = module
        self.verify_every = verify_every
        self.checkpoint = checkpoint_fingerprint(module)
        self.model_config = model_config_digest(module)
        #: Number of executor calls that used this handle.
        self.calls = 0
        #: Number of full verifications performed (the registration hash is not counted).
        self.verifications = 0
        self._last_run_id: Any = _UNSET
        self._mutated = False

    @property
    def module(self) -> Any:
        """The private eval-mode copy executors run.  Do not write to it."""
        return self._module

    @property
    def ref(self) -> dict:
        """``{"checkpoint": sha, "model_config": digest}``: the dataflow reference of this
        model (what a node emits as ``output["model_ref"]``)."""
        return {"checkpoint": self.checkpoint, "model_config": self.model_config}

    def verify(self) -> None:
        """Re-hash the private module fully and compare with the registered identity.

        Raises :class:`ModelMutatedError` if the weights, buffers, configuration or
        train/eval flags differ (and on every later call once that has happened)."""
        if self._mutated:
            raise ModelMutatedError()
        self.verifications += 1
        if checkpoint_fingerprint(self._module) != self.checkpoint \
                or model_config_digest(self._module) != self.model_config:
            self._mutated = True
            raise ModelMutatedError()

    def checked(self, run_id: Any = None) -> Any:
        """Count one executor call, verify if a boundary is due (first call under
        ``run_id``, or every ``verify_every`` calls) and return :attr:`module`."""
        if self._mutated:
            raise ModelMutatedError()
        self.calls += 1
        due = self._last_run_id is _UNSET or run_id != self._last_run_id
        self._last_run_id = run_id
        if self.verify_every and self.calls % self.verify_every == 0:
            due = True
        if due:
            self.verify()
        return self._module

    def __repr__(self) -> str:
        return f"ModelHandle(checkpoint={self.checkpoint[:12]}, model_config={self.model_config[:12]})"


_UNSET = object()


def _model_ref(value: Any) -> tuple[str, str] | None:
    """``(checkpoint, model_config)`` of a well-formed model reference, else ``None``."""
    if not isinstance(value, Mapping):
        return None
    checkpoint, config = value.get("checkpoint"), value.get("model_config")
    if not isinstance(checkpoint, str) or not isinstance(config, str):
        return None
    return checkpoint, config


class ModelStore:
    """An in-memory table of registered models, addressed by identity.

    ``register(model_or_handle)`` stores a :class:`ModelHandle` (a bare module is wrapped
    in one, i.e. copied) under ``(checkpoint sha, model-config digest)`` and returns its
    reference ``{"checkpoint": sha, "model_config": digest}``; registering an identity that
    is already present keeps the first handle.  ``resolve(ref)`` returns the handle or
    raises ``KeyError``.  A node that trains or loads a model registers it and emits the
    reference as ``output["model_ref"]``; an executor built with ``model_input=`` and
    ``models=`` resolves it.  The store lives in process memory only: weights are not
    written to the event log, so a counterfactual in another process must be given a store
    holding the same models (an unknown reference fails closed).
    """

    def __init__(self) -> None:
        self._handles: dict[tuple[str, str], ModelHandle] = {}

    def register(self, model: Any, *, verify_every: int = 0) -> dict:
        """Register ``model`` (a :class:`ModelHandle`, or a module to wrap) and return its
        reference.  ``verify_every`` applies only when a module is wrapped here."""
        handle = model if isinstance(model, ModelHandle) else ModelHandle(model, verify_every=verify_every)
        self._handles.setdefault((handle.checkpoint, handle.model_config), handle)
        return handle.ref

    def resolve(self, ref: Any) -> ModelHandle:
        """Return the handle registered under ``ref`` (``KeyError`` if malformed or unknown)."""
        identity = _model_ref(ref)
        if identity is None or identity not in self._handles:
            raise KeyError(f"unknown model reference {ref!r}")
        return self._handles[identity]

    def __contains__(self, ref: object) -> bool:
        identity = _model_ref(ref)
        return identity is not None and identity in self._handles

    def __len__(self) -> int:
        return len(self._handles)

    def refs(self) -> list[dict]:
        """The registered references, sorted."""
        return [{"checkpoint": c, "model_config": m} for c, m in sorted(self._handles)]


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


def prefix_energies(model: Any, info: Mapping[str, Any], plan: Any) -> Any:
    """Return the verifier energy of every prefix of each plan, from one rollout per plan.

    ``plan`` is ``[B,H,A]`` and ``info`` holds ``[B,...]`` tensors with a single observed
    frame (``pixels`` ``[B,1,...]``; other ``T`` raise ``ValueError``).  The result is a
    float32 ``[B,H]`` tensor on the model's device whose column ``h-1`` is ``||zhat_h -
    z_goal||^2`` for the latent ``JEPA.rollout`` predicts after the first ``h`` actions,
    reduced exactly as ``JEPA.criterion`` does.  Every environment is rolled out alone
    (batch 1, sample 1), once, where ``H`` separate ``get_cost`` calls on the prefixes
    ``plan[:, :h]`` make ``H(H+1)/2`` predictor steps.

    Agreement with those separate calls.  The predictor is causal and each rollout step
    feeds it the same context a shorter rollout would, so the two are the same arithmetic.
    Measured on :func:`tiny_intact` (CPU, float32, math SDPA kernel, 5 model seeds, H = 6):
    column ``h-1`` is bitwise equal to ``per_env_energy(model, info, plan[:, :h])`` for
    every ``h``, and the last column to ``per_env_energy(model, info, plan)``
    (``test_prefix_energies_equal_separate_prefix_scorings``).  That is an observation on
    that configuration, not a guarantee for other kernels, devices or dtypes, where
    batched kernels may round a longer sequence differently.

    Runs under ``torch.inference_mode``; the model must be in eval mode; never mutates
    ``model`` or ``info``.  Raises ``FloatingPointError`` on a non-finite energy and
    ``ValueError`` on shape mismatches.
    """
    torch = _torch()
    if getattr(model, "training", False):
        raise ValueError("model must be in eval mode to score plans")
    if not torch.is_tensor(plan) or plan.ndim != 3 or plan.size(1) < 1:
        raise ValueError("plan must be a [B,H,A] tensor with H >= 1")
    pixels = info.get("pixels")
    if not torch.is_tensor(pixels) or pixels.ndim < 2 or pixels.size(1) != 1:
        raise ValueError("prefix_energies needs info['pixels'] of shape [B,1,...] (one observed frame)")
    if pixels.size(0) != plan.size(0):
        raise ValueError(f"info has batch {pixels.size(0)} but plan has batch {plan.size(0)}")
    device = next(model.parameters()).device
    functional = torch.nn.functional
    rows = []
    with torch.inference_mode():
        for b in range(plan.size(0)):
            info_b = {
                key: value[b:b + 1].to(device) if torch.is_tensor(value) else value
                for key, value in info.items()
            }
            # get_cost's own steps: goal from the collapsed info, rollout of the expanded one.
            goal = model._encode_goal({k: v for k, v in info_b.items() if torch.is_tensor(v)})
            rolled = model.rollout(expand_info(info_b, 1), plan[b:b + 1, None].to(device))
            predicted = rolled["predicted_emb"][:, 0, 1:]  # [1, H, D]: zhat_1 .. zhat_H
            target = goal[:, None].expand_as(predicted)
            rows.append(functional.mse_loss(predicted, target.detach(), reduction="none").sum(dim=-1)[0].float())
        energies = torch.stack(rows)
        if tuple(energies.shape) != (plan.size(0), plan.size(1)):
            raise ValueError(f"energy shape {tuple(energies.shape)} != {(plan.size(0), plan.size(1))}")
        if not torch.isfinite(energies).all():
            raise FloatingPointError("the rollout produced non-finite prefix energies")
    return energies.clone()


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


#: Executor fingerprint modes: what goes into an activity's content address.
FINGERPRINT_MODES = ("strict", "identity")

#: The fingerprint fields that form the content address under ``fingerprint_mode="identity"``.
IDENTITY_FIELDS = ("checkpoint", "model_config", "param_dtype", "sdpa_backend", "batch_shape")


def intact_fingerprint(model: Any, info: Mapping[str, Any], *, sdpa_backend: str,
                       **extra: Any) -> dict:
    """Return the J8 fingerprint of an INTACT model call: :func:`jepadag.determinism.
    fingerprint` with torch details plus ``checkpoint`` (:func:`checkpoint_fingerprint`),
    ``model_config`` (:func:`model_config_digest`), ``device``, ``param_dtype``,
    ``sdpa_backend``, ``batch_shape`` (pixels shape) and any ``extra`` items.  Part of every
    activity key the executors record, so a pin answers only the same weights *and* the
    same configuration and code.

    ``model`` is a module (both digests are computed by this call, hashing every weight)
    or a :class:`ModelHandle` (its cached identity is used and nothing is hashed; the
    handle's own verification boundaries are what keep that identity true)."""
    torch = _torch()
    if isinstance(model, ModelHandle):
        module, checkpoint, config = model.module, model.checkpoint, model.model_config
    else:
        module, checkpoint, config = model, checkpoint_fingerprint(model), model_config_digest(model)
    parameter = next(module.parameters())
    pixels = info.get("pixels")
    return fingerprint(
        include_torch=True,
        checkpoint=checkpoint,
        model_config=config,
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


def _lineage_key(node_id: str) -> str:
    """The lineage key of an input id (the id itself if it is not ``key.gN``)."""
    try:
        return split_id(node_id)[0]
    except (ValueError, TypeError):
        return node_id


def _checked_tensors(value: Any, ctx: Context, param: str, blobs: _blobs.BlobStore | None = None) -> dict:
    if not isinstance(value, Mapping) or not value:
        raise TerminalError(
            f"node {ctx.node_id}: no observation {param!r} in params, inputs or executor default",
            reason="missing_observation",
        )
    if any(isinstance(entry, BlobRef) for entry in value.values()):
        value = {
            key: _from_blob(entry, blobs, ctx, f"observation entry {key!r}") for key, entry in value.items()
        }
    for key, tensor in value.items():
        if not is_tensor(tensor):
            raise TerminalError(
                f"node {ctx.node_id}: observation entry {key!r} is not a tensor",
                reason="malformed_observation",
            )
    return dict(value)


def _info_from(ctx: Context, param: str, default: Mapping[str, Any] | None,
               blobs: _blobs.BlobStore | None = None) -> dict:
    """Observation source, in order: ``ctx.params[param]``; the single completed input
    whose output carries ``param``; the executor's ``default``.  When the params carry no
    observation and more than one completed input does, the node fails with
    ``TerminalError(reason="ambiguous_observation")`` (use :class:`InfoSources`)."""
    value = ctx.params.get(param)
    if value is None:
        carriers = [
            node_id
            for node_id, output in ctx.completed_inputs().items()
            if isinstance(output, Mapping) and output.get(param) is not None
        ]
        if len(carriers) > 1:
            raise TerminalError(
                f"node {ctx.node_id}: inputs {carriers} all carry an observation {param!r}; "
                "declare which input supplies which field with sources=InfoSources(...)",
                reason="ambiguous_observation",
            )
        if carriers:
            value = ctx.inputs[carriers[0]][param]
    if value is None:
        value = default
    return _checked_tensors(value, ctx, param, blobs)


_INFO_FIELDS = ("pixels", "goal", "action")


@dataclass(frozen=True)
class InfoSources:
    """Where each observation field of an INTACT executor comes from.

    Each of ``pixels``, ``goal`` and ``action`` is ``None`` (the field is not supplied) or
    ``(input_key, field_path)``: ``input_key`` is the *lineage key* of one of the node's
    inputs (the part of its id before ``.gN``) and ``field_path`` a dotted path into that
    input's output (``"info.pixels"``, ``"subgoal"``).  At least one field must be given.

    :meth:`resolve` reads every field from exactly the completed input whose lineage key
    matches.  Zero matches (the input is not declared, failed or was removed) or several
    (two generations of one key) fail the node with
    ``TerminalError(reason="ambiguous_observation")``; a path that does not lead to a value
    gives ``"missing_observation"`` and a value that is not a tensor
    ``"malformed_observation"``.  Nothing is taken from ``ctx.params`` or an executor
    default: with sources, an observation in the params is itself
    ``"ambiguous_observation"``.  Which field path is read is fixed by this object; which
    *node* it was read from is echoed by the executors as ``output["info_sources"]``
    (``{field: input node id}``).  The composed observation enters the activity request
    exactly as a hand-composed one would, so the content address is that of the same
    tensors supplied through ``params``.
    """

    pixels: tuple[str, str] | None = None
    goal: tuple[str, str] | None = None
    action: tuple[str, str] | None = None

    def __post_init__(self) -> None:
        given = 0
        for name in _INFO_FIELDS:
            value = getattr(self, name)
            if value is None:
                continue
            if type(value) not in (tuple, list) or len(value) != 2 \
                    or not all(isinstance(part, str) and part for part in value) \
                    or not all(value[1].split(".")):
                raise ValueError(
                    f"InfoSources.{name} must be (input_key, 'dotted.field.path'), got {value!r}"
                )
            object.__setattr__(self, name, (value[0], value[1]))
            given += 1
        if not given:
            raise ValueError("InfoSources needs at least one of pixels, goal, action")

    def to_dict(self) -> dict:
        """``{field: [input_key, field_path]}`` for the declared fields (canonical)."""
        return {name: list(getattr(self, name)) for name in _INFO_FIELDS if getattr(self, name) is not None}

    def resolve(self, ctx: Context, blobs: _blobs.BlobStore | None = None) -> tuple[dict, dict]:
        """Return ``(info, info_sources)``: the composed observation and ``{field: input
        node id}``.  Raises ``TerminalError`` as described in the class docstring.  A field
        that is a tensor blob reference is resolved through ``blobs`` (``TerminalError``
        ``"missing_blob"`` without a store or without the blob)."""
        completed = ctx.completed_inputs()
        info: dict = {}
        origin: dict = {}
        for name in _INFO_FIELDS:
            declared = getattr(self, name)
            if declared is None:
                continue
            input_key, path = declared
            matches = [node_id for node_id in completed if _lineage_key(node_id) == input_key]
            if len(matches) != 1:
                raise TerminalError(
                    f"node {ctx.node_id}: observation field {name!r} is declared to come from "
                    f"input {input_key!r}, which matches {len(matches)} completed inputs "
                    f"({matches})",
                    reason="ambiguous_observation",
                )
            value: Any = completed[matches[0]]
            for part in path.split("."):
                if not isinstance(value, Mapping) or value.get(part) is None:
                    raise TerminalError(
                        f"node {ctx.node_id}: input {matches[0]} has no field {path!r} "
                        f"(observation field {name!r})",
                        reason="missing_observation",
                    )
                value = value[part]
            value = _from_blob(value, blobs, ctx, f"{matches[0]}:{path} (observation field {name!r})")
            if not is_tensor(value):
                raise TerminalError(
                    f"node {ctx.node_id}: {matches[0]}:{path} (observation field {name!r}) "
                    "is not a tensor",
                    reason="malformed_observation",
                )
            info[name] = value
            origin[name] = matches[0]
        return info, origin


class _IntactModelExecutor:
    """Shared model binding, observation lookup and fingerprinting of the INTACT executors.

    Model binding (exactly one of):

    * ``model=<module>`` -- legacy: the module is run as is and both identity digests are
      re-computed (every weight hashed) on every call.
    * ``model=<ModelHandle>`` -- the handle's private copy is run and its cached identity
      used; the handle is fully verified at the first call of each run id and every
      ``verify_every`` calls (see :class:`ModelHandle` for the exact guarantee).
    * ``model_input=<lineage key>, models=<ModelStore>`` -- the model is dataflow: the
      completed input with that lineage key must carry ``output["model_ref"]``, which is
      resolved through the store; its identity is the fingerprint's.  No such input, no
      reference or an unregistered one fails the node with
      ``TerminalError(reason="unknown_model_ref")``; a resolved model that does not meet
      the executor's requirements with ``"bad_model"``.

    Without ``model_input``, a completed input whose output carries a ``model_ref`` that
    is not this executor's own model identity (or is malformed) fails the node with
    ``TerminalError(reason="model_input_ignored")`` before any model call: the executor
    would otherwise score with a model the graph did not hand it.  With ``model_input``
    only the declared input is read; references on other inputs are not checked.

    ``fingerprint_mode``: ``"strict"`` (default) puts the whole :func:`intact_fingerprint`
    in the content address.  ``"identity"`` puts only :data:`IDENTITY_FIELDS` there and
    records the whole fingerprint as the activity's ``numerics`` profile (logged and
    hash-covered, outside the key).  ``"identity"`` lets a pin be reused when library
    versions, thread counts, device or SDPA switches differ, and therefore does **not**
    guarantee that re-execution under those other numerics would be bit-identical; the
    recorded numerics profile is what an auditor compares.  Nothing here compares it.

    ``blobs=<BlobStore>`` (opt-in, default off) moves tensors out of the activity request:
    each observation tensor (and the verifier's plan) is stored once in the blob store by
    the sha256 of its bytes and the request carries a small reference (sha256, size,
    dtype, shape) instead of the base64 tensor.  Guarantees with it on: equal tensors
    give equal references, so the same observation and plan give the same content key and
    replay the same pin; the event hash and the content key cover the reference (hence
    the digest of the bytes), not the bytes; the model sees bit-identical tensors.  An
    observation entry or plan that already *is* a tensor reference (in params or in an
    input's output) is resolved through the store, and ``echo_info`` echoes references.
    Not guaranteed: a key written with ``blobs`` off never matches one written with it on
    (the request differs), activity *results* and node outputs still carry their tensors
    inline, and a reference whose blob is gone fails the node with
    ``TerminalError(reason="missing_blob")``.  With ``blobs=None`` a reference in the
    observation fails the same way and nothing else changes.
    """

    model: Any
    handle: ModelHandle | None
    model_input: str | None
    models: ModelStore | None
    sources: InfoSources | None
    fingerprint_mode: str
    sdpa_backend: str
    info_param: str
    default_info: dict | None
    blobs: _blobs.BlobStore | None = None

    def _bind_model(self, model: Any, model_input: Any, models: Any, sources: Any,
                    fingerprint_mode: Any, info: Any) -> None:
        if fingerprint_mode not in FINGERPRINT_MODES:
            raise ValueError(f"fingerprint_mode must be one of {FINGERPRINT_MODES}, got {fingerprint_mode!r}")
        if sources is not None and not isinstance(sources, InfoSources):
            raise TypeError("sources must be an InfoSources or None")
        if sources is not None and info is not None:
            raise ValueError("pass either sources or a default info, not both")
        self.fingerprint_mode = fingerprint_mode
        self.sources = sources
        self.handle = None
        if model_input is not None:
            if model is not None:
                raise ValueError("pass either model or model_input, not both")
            if not isinstance(model_input, str) or not model_input:
                raise ValueError("model_input must be the lineage key of an input (non-empty str)")
            if not isinstance(models, ModelStore):
                raise TypeError("model_input requires models=<ModelStore>")
            self.model = None
        else:
            if model is None:
                raise ValueError("a model (module or ModelHandle) or model_input is required")
            if models is not None:
                raise ValueError("models is only used together with model_input")
            if isinstance(model, ModelHandle):
                self.handle = model
                model = model.module
            self._require(model)
            self.model = model
        self.model_input = model_input
        self.models = models

    def _require(self, model: Any) -> None:  # overridden
        raise NotImplementedError

    def _observation(self, ctx: Context) -> tuple[dict, dict | None]:
        if self.sources is None:
            return _info_from(ctx, self.info_param, self.default_info, self.blobs), None
        if ctx.params.get(self.info_param) is not None:
            raise TerminalError(
                f"node {ctx.node_id}: params carry an observation {self.info_param!r} although "
                "the executor reads it from declared input sources",
                reason="ambiguous_observation",
            )
        return self.sources.resolve(ctx, self.blobs)

    def _stored(self, value: Any) -> Any:
        """What a request carries for ``value``: with a blob store, every tensor (also
        inside a mapping) becomes its reference; without one the value itself."""
        if self.blobs is None:
            return value
        if isinstance(value, Mapping):
            return {key: self._stored(entry) for key, entry in value.items()}
        if is_tensor(value):
            return tensor_blob(self.blobs, value)
        return value

    def _model_for(self, ctx: Context) -> tuple[Any, Any, str | None]:
        """Return ``(module to run, identity source for the fingerprint, model input id)``."""
        if self.model_input is None:
            if self.handle is not None:
                return self.handle.checked(ctx.run_id), self.handle, None
            return self.model, self.model, None
        matches = [
            (node_id, output)
            for node_id, output in ctx.completed_inputs().items()
            if _lineage_key(node_id) == self.model_input
        ]
        if len(matches) != 1:
            raise TerminalError(
                f"node {ctx.node_id}: model input {self.model_input!r} matches {len(matches)} "
                "completed inputs",
                reason="unknown_model_ref",
            )
        node_id, output = matches[0]
        ref = output.get("model_ref") if isinstance(output, Mapping) else None
        assert self.models is not None
        try:
            handle = self.models.resolve(ref)
        except KeyError as exc:
            raise TerminalError(
                f"node {ctx.node_id}: input {node_id} carries model_ref {ref!r}, which is not "
                "registered in the executor's ModelStore",
                reason="unknown_model_ref",
            ) from exc
        module = handle.checked(ctx.run_id)
        try:
            self._require(module)
        except (TypeError, RuntimeError, ValueError) as exc:
            raise TerminalError(
                f"node {ctx.node_id}: the model referenced by {node_id} cannot be used here: {exc}",
                reason="bad_model",
            ) from exc
        return module, handle, node_id

    def _fingerprints(self, ctx: Context, identity: Any, info: Mapping[str, Any]) -> tuple[dict, dict | None]:
        """Return ``(content-address fingerprint, numerics profile or None)`` and enforce
        the ``model_input_ignored`` contract."""
        full = intact_fingerprint(identity, info, sdpa_backend=self.sdpa_backend)
        if self.model_input is None:
            own = (full["checkpoint"], full["model_config"])
            for node_id, output in ctx.completed_inputs().items():
                if isinstance(output, Mapping) and output.get("model_ref") is not None \
                        and _model_ref(output["model_ref"]) != own:
                    raise TerminalError(
                        f"node {ctx.node_id}: input {node_id} carries a model_ref that is not "
                        "this executor's model; build the executor with model_input= to use it",
                        reason="model_input_ignored",
                    )
        if self.fingerprint_mode == "strict":
            return full, None
        return {name: full[name] for name in IDENTITY_FIELDS}, full

    @staticmethod
    def _record(ctx: Context, kind: str, request: Any, fn: Any, fp: dict, numerics: dict | None,
                cost: float) -> Any:
        if numerics is None:
            return ctx.record(kind, request, fn, fingerprint=fp, cost=cost)
        return ctx.record(kind, request, fn, fingerprint=fp, cost=cost, numerics=numerics)


class IntactProposerExecutor(_IntactModelExecutor):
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
    build candidate pools; each such node makes its own actor call -- see
    :class:`IntactPlanNoiseExecutor` for pools that cost one).

    Observation lookup: when the params carry no observation and more than one completed
    input does, the node fails with ``TerminalError(reason="ambiguous_observation")``
    instead of taking the first.  ``sources=InfoSources(...)`` reads each field from a
    declared input instead and adds ``info_sources`` to the output.  ``model`` may be a
    module or a :class:`ModelHandle`; ``model_input``/``models`` and ``fingerprint_mode``
    are described in :class:`_IntactModelExecutor`'s contract (same for both executors):
    a model read from an input adds ``model_input`` (that input's id) to the output, an
    input carrying a foreign ``model_ref`` fails the node (``"model_input_ignored"``).

    Output: ``plan`` (tensor), ``plan_sha256``, ``final_answer`` (= ``plan_sha256``),
    ``anchor``, ``pairing``, ``horizon``, ``checkpoint``, ``diagnostics``; plus ``info``
    when ``echo_info`` (so per-lineage verifiers can read the observation from their input).
    ``model_calls`` counts actual model invocations (misses that passed validation), for
    audits.
    """

    ACTIVITY_KIND = "intact.direct_plan"
    __doc__ = (__doc__ or "") + "\n    Shared contract:\n" + (_IntactModelExecutor.__doc__ or "")

    def __init__(
        self,
        model: Any = None,
        *,
        horizon: int = 5,
        pairing: str = "aligned",
        info_param: str = "info",
        info: Mapping[str, Any] | None = None,
        sdpa_backend: str = "math",
        cost: float = 1.0,
        echo_info: bool = False,
        sources: InfoSources | None = None,
        model_input: str | None = None,
        models: ModelStore | None = None,
        fingerprint_mode: str = "strict",
        blobs: _blobs.BlobStore | None = None,
    ) -> None:
        self._bind_model(model, model_input, models, sources, fingerprint_mode, info)
        self.blobs = _check_blobs(blobs)
        if pairing not in PAIRINGS:
            raise ValueError(f"pairing must be one of {PAIRINGS}, got {pairing!r}")
        if sdpa_backend not in SDPA_BACKENDS:
            raise ValueError(f"sdpa_backend must be one of {SDPA_BACKENDS}")
        self.horizon = _positive_int(horizon, "horizon")
        self.pairing = pairing
        self.info_param = info_param
        self.default_info = dict(info) if info is not None else None
        self.sdpa_backend = sdpa_backend
        self.cost = _activity_cost(cost)
        self.echo_info = bool(echo_info)
        self.model_calls = 0

    def _require(self, model: Any) -> None:
        _check_model(model)

    def __call__(self, ctx: Context) -> dict:
        """Execute one proposer node (see the class docstring for the contract)."""
        info, info_sources = self._observation(ctx)
        model, identity, model_node = self._model_for(ctx)
        _check_eval(model, ctx.node_id)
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
            "info": self._stored(info),
            "noise": noise,
        }
        fp, numerics = self._fingerprints(ctx, identity, info)

        def compute() -> dict:
            self.model_calls += 1
            torch = _torch()
            with sdpa_context(self.sdpa_backend):
                try:
                    plan, diagnostics = direct_plan(model, info, horizon, pairing=pairing)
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

        result = self._record(ctx, self.ACTIVITY_KIND, request, compute, fp, numerics, self.cost)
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
            output[self.info_param] = self._stored(info)
        if info_sources is not None:
            output["info_sources"] = info_sources
        if model_node is not None:
            output["model_input"] = model_node
        return output


class IntactVerifierExecutor(_IntactModelExecutor):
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

    Observation lookup, ``sources``, :class:`ModelHandle` models, ``model_input``/
    ``models`` and ``fingerprint_mode`` behave exactly as for
    :class:`IntactProposerExecutor` (ambiguous observations and ignored model inputs fail
    the node before any model call).

    Output: ``energy`` (float, the exact float32 value), ``plan``, ``plan_sha256``,
    ``final_answer`` (= ``plan_sha256``), ``anchor`` (copied from the proposer or params),
    ``proposer`` (input node id or ``None``), ``checkpoint``; plus ``info_sources`` with
    ``sources`` and ``model_input`` (the input id) with ``model_input``.  ``model_calls``
    counts actual ``get_cost`` invocations (misses that passed validation).
    """

    ACTIVITY_KIND = "intact.energy"
    __doc__ = (__doc__ or "") + "\n    Shared contract:\n" + (_IntactModelExecutor.__doc__ or "")

    def __init__(
        self,
        model: Any = None,
        *,
        plan_field: str = "plan",
        info_param: str = "info",
        info: Mapping[str, Any] | None = None,
        sdpa_backend: str = "math",
        batched: bool = False,
        cost: float = 1.0,
        sources: InfoSources | None = None,
        model_input: str | None = None,
        models: ModelStore | None = None,
        fingerprint_mode: str = "strict",
        blobs: _blobs.BlobStore | None = None,
    ) -> None:
        self._bind_model(model, model_input, models, sources, fingerprint_mode, info)
        self.blobs = _check_blobs(blobs)
        if sdpa_backend not in SDPA_BACKENDS:
            raise ValueError(f"sdpa_backend must be one of {SDPA_BACKENDS}")
        self.plan_field = plan_field
        self.info_param = info_param
        self.default_info = dict(info) if info is not None else None
        self.sdpa_backend = sdpa_backend
        self.batched = bool(batched)
        self.cost = _activity_cost(cost)
        self.model_calls = 0

    def _require(self, model: Any) -> None:
        if getattr(model, "training", False):
            raise ValueError("model must be in eval mode")
        if not callable(getattr(model, "get_cost", None)):
            raise TypeError("model lacks INTACT's JEPA.get_cost")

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
        plan = _from_blob(plan, self.blobs, ctx, f"plan {self.plan_field!r}")
        if not is_tensor(plan) or plan.ndim != 3 or plan.size(0) != 1:
            raise TerminalError(f"node {ctx.node_id}: plan must be a [1,H,A] tensor", reason="bad_plan")
        info, info_sources = self._observation(ctx)
        model, identity, model_node = self._model_for(ctx)
        _check_eval(model, ctx.node_id)
        _check_observation(info, ctx.node_id, require=("pixels", "goal"), single_env=True)
        anchor = ctx.params.get("anchor", source.get("anchor", False) if source else False)
        if type(anchor) is not bool:
            raise TerminalError("anchor flag must be a bool", reason="bad_params")
        request = {"op": "get_cost", "info": self._stored(info), "plan": self._stored(plan),
                   "batched": self.batched}
        fp, numerics = self._fingerprints(ctx, identity, info)

        def compute() -> dict:
            self.model_calls += 1
            with sdpa_context(self.sdpa_backend):
                try:
                    energy = per_env_energy(model, info, plan, batched=self.batched)
                except FloatingPointError as exc:
                    raise TerminalError(str(exc), reason="non_finite_energy") from exc
                except (ValueError, KeyError, IndexError) as exc:
                    raise TerminalError(
                        f"node {ctx.node_id}: get_cost rejected its inputs: {exc}", reason="bad_inputs"
                    ) from exc
            return {"energy": float(energy.reshape(()).item())}

        result = self._record(ctx, self.ACTIVITY_KIND, request, compute, fp, numerics, self.cost)
        plan_sha = sha256_hex(plan)
        output = {
            "energy": result["energy"],
            "plan": plan,
            "plan_sha256": plan_sha,
            "final_answer": plan_sha,
            "anchor": anchor,
            "proposer": proposer,
            "checkpoint": fp["checkpoint"],
        }
        if info_sources is not None:
            output["info_sources"] = info_sources
        if model_node is not None:
            output["model_input"] = model_node
        return output


class IntactPlanNoiseExecutor:
    """A pure sample node: one recorded Direct plan plus keyed Gaussian noise.

    The node's single completed input carrying ``plan_field`` (normally an
    :class:`IntactProposerExecutor` node without noise) supplies the base plan; the output
    plan is ``base + std * randn(base.shape)`` drawn on CPU from a ``torch.Generator``
    seeded by ``ctx.rng(["plan_noise", noise_material]).getrandbits(63)`` -- or by the
    address-keyed stream ``ctx.rng([...], address=True)`` when the node declares an address,
    so a re-created node at the same address draws the same noise.  ``std`` is the param
    ``noise_std`` (finite, >= 0) or else the constructor default; ``noise_material`` is the
    param of that name (default ``""``).

    The executor holds no model, records no activity and makes no model call: it is a
    function of its input, its params and its ``ctx.rng`` stream, so a pool of K samples
    costs the one actor call of the base node, and re-drawing one sample (a counterfactual
    ``resample_seeds``) costs none.  Its bits depend on torch's CPU ``randn`` for the given
    seed, which the runner cannot pin (no activity): replay within one torch build is exact,
    and a pinned-replay counterfactual under a torch whose generator differs fails closed
    as a :class:`~jepadag.runner.CounterfactualViolation` rather than silently differing.

    The node fails terminally with ``"bad_inputs"`` unless exactly one completed input
    carries a plan, ``"bad_plan"`` if it is not a floating-point tensor, ``"bad_params"``
    for a bad ``noise_std`` and ``"non_finite_plan"`` for a non-finite result.

    Output: ``plan``, ``plan_sha256``, ``final_answer`` (= ``plan_sha256``), ``anchor``
    (always ``False``: a noisy sample is never the reference), ``base`` (``{"node": input
    id, "plan_sha256": sha of the base plan}``), ``noise`` (``{"std", "seed", "keyed_by":
    "address" | "node"}``), the base's ``pairing``, ``horizon`` and ``checkpoint`` when it
    has them, and the base's observation under ``info_param`` when ``echo_info`` is set and
    the base carries one.
    """

    def __init__(
        self,
        *,
        noise_std: float | None = None,
        plan_field: str = "plan",
        info_param: str = "info",
        echo_info: bool = False,
    ) -> None:
        self.noise_std = None if noise_std is None else self._std(noise_std, ValueError)
        self.plan_field = plan_field
        self.info_param = info_param
        self.echo_info = bool(echo_info)

    @staticmethod
    def _std(value: Any, error: type) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value) or value < 0:
            if error is TerminalError:
                raise TerminalError("param 'noise_std' must be a finite number >= 0", reason="bad_params")
            raise ValueError("noise_std must be a finite number >= 0")
        return float(value)

    def __call__(self, ctx: Context) -> dict:
        """Execute one sample node (see the class docstring for the contract)."""
        torch = _torch()
        carriers = [
            (node_id, output)
            for node_id, output in ctx.completed_inputs().items()
            if isinstance(output, Mapping) and output.get(self.plan_field) is not None
        ]
        if len(carriers) != 1:
            raise TerminalError(
                f"node {ctx.node_id}: expected exactly one input carrying {self.plan_field!r}, "
                f"found {len(carriers)}",
                reason="bad_inputs",
            )
        base_id, base = carriers[0]
        base_plan = base[self.plan_field]
        if not is_tensor(base_plan) or not base_plan.is_floating_point():
            raise TerminalError(
                f"node {ctx.node_id}: the base plan must be a floating-point tensor", reason="bad_plan"
            )
        std = ctx.params.get("noise_std", self.noise_std)
        if std is None:
            raise TerminalError("no 'noise_std' in params or executor default", reason="bad_params")
        std = self._std(std, TerminalError)
        material = ["plan_noise", ctx.params.get("noise_material", "")]
        by_address = ctx.address is not None
        rng = ctx.rng(material, address=True) if by_address else ctx.rng(material)
        seed = rng.getrandbits(63)
        base_plan = base_plan.detach().to("cpu")
        generator = torch.Generator().manual_seed(seed)
        plan = base_plan + std * torch.randn(base_plan.shape, generator=generator, dtype=base_plan.dtype)
        if not torch.isfinite(plan).all():
            raise TerminalError("noisy plan is not finite", reason="non_finite_plan")
        plan_sha = sha256_hex(plan)
        output = {
            "plan": plan,
            "plan_sha256": plan_sha,
            "final_answer": plan_sha,
            "anchor": False,
            "base": {"node": base_id, "plan_sha256": sha256_hex(base_plan)},
            "noise": {"std": std, "seed": seed, "keyed_by": "address" if by_address else "node"},
        }
        for name in ("pairing", "horizon", "checkpoint"):
            if base.get(name) is not None:
                output[name] = base[name]
        if self.echo_info and base.get(self.info_param) is not None:
            output[self.info_param] = base[self.info_param]
        return output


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
    ``anchor_by`` and ``on_missing_anchor`` are passed through to
    :class:`~jepadag.selectors.EnergyAnchored` (re-scored copies of the reference as one
    anchor; fail instead of promoting the first candidate); at their defaults the params
    and identity are unchanged.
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
        anchor_by: str = "flag",
        on_missing_anchor: str = "first",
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
            anchor_by=anchor_by,
            on_missing_anchor=on_missing_anchor,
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

"""A multi-round cross-entropy-method (CEM) run as explicit, replayable nodes.

CEM and MPPI-style planners repeat one loop: *sample* a population from a Gaussian,
*score* every member with System 2 (an energy), *refit* the Gaussian to the lowest-energy
members (the elites), *resample*.  INTACT's CEM solvers and its Guarded A solver are
instances.  :func:`build_cem` writes that loop as a static jepadag graph, so every draw,
every S2 call and every refit is a node that can be replayed, removed, resampled and
attributed::

    <tag>_dist_r0                    initial distribution (params, or a reference plan)
    <tag>_r0_x0 .. x{n-1}            round-0 samples (pure, one keyed draw each)
    <S1 seed nodes of the caller>    round-0 seeds (drop layout: extra population members)
    <tag>_score_r0_s*, _x*           one S2 energy per population member
    <tag>_elite_r0                   TopK merge: the elite set, with the full ranking logged
    <tag>_dist_r1                    refit of the elites (EliteRefit + declared smoothing)
    ...                              rounds 1 .. R-1 sample from <tag>_dist_r<r>
    <tag>_r<R>_mean, _score_r<R>_mean  the final mean, scored once
    <tag>_guard                      a selector over every scored member (the final guard)

Why the elite set and the refit are two nodes.  The elite node logs the whole ranking, so
its output changes whenever the population changes.  The refit node reads only the elite
set that node selected.  Removing a member that was *not* an elite therefore changes the
elite node's record but leaves the refit node's output byte-identical, and with
``reuse_unchanged=True`` every later round is reproduced from its pins without one S2
call.  Removing an elite changes the refit, and exactly its cone is re-executed.

Randomness.  Every sample node declares the logical address
``[tag, "sample", round, index]`` and draws from ``ctx.rng(..., address=True)``, so a draw
depends on the run seed and that address only: not on the node id, not on which other
members exist, not on how many seeds were supplied.  Draws are standard normals made by
the Marsaglia polar method from the stream's uniforms, with the logarithm and square root
evaluated by :mod:`decimal` at 50 digits (:data:`DRAW_SCHEME`); a sample is
``mean + std * z`` in exact rational arithmetic, written as the nearest binary64.  The
same address gives the same sample on every platform.

Layouts (how seeds enter round 0).  The layout is declared at build time, written into the
params of every CEM node (so it is in the log and covered by the hashes), and checked
from the log by :func:`check_layout`:

* ``"drop"`` -- round 0 is the seeds present *plus* ``n_fresh`` fresh draws.  An absent
  seed is simply not in the population.  When ``n_fresh >= elites`` a seed whose energy is
  worse than every fresh draw's can never be an elite in any coalition, so it is an exact
  null player of the refit (``layout["far_seed_null"]`` is then True).
* ``"slot"`` -- round 0 has a fixed size; seed ``j`` owns slot ``j`` and an absent seed's
  slot holds the slot's own keyed draw (the shape of Guarded A's forced slots).  A far
  seed is *not* a null player here: removing it puts a fresh draw into the population.
  ``far_seed_null`` is False and :func:`require_null_player_layout` refuses the claim.

What is guaranteed: a run built here replays and verifies like any jepadag run; the pure
nodes (init, sample, elite, refit, entry, guard) are functions of their inputs, params and
address-keyed draws; refits are exact as :class:`~jepadag.merges.EliteRefit` states.

What is not: this is not a bit-for-bit port of INTACT's ``GuardedCEMSolver``.  That solver
draws a whole round from one generator shared across solves, forces the reference into
slot 0 and the best-so-far into slot 1 of every round, and refits in float32 with
``torch.std``; here draws are keyed per sample, the reference enters round 0 only, and the
refit is exact rational arithmetic with a declared rounding.  Energies of a batched S2
call may depend on the batch composition (the executor of the call decides); the entry
nodes of a batched round are players of the *pin* game only.

Standard library only; :class:`TorchPlanSpace` imports torch when it is first used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import ROUND_HALF_EVEN, Context as _DecimalContext, Decimal
from fractions import Fraction
from typing import Any, Callable, Iterable, Mapping, Sequence

from .activities import Context, is_failed_input
from .attribution import MAX_PLAYERS, Game
from .canonical import canonical_dumps, decode, sha256_hex
from .games import Absent, CounterfactualGame
from .graph import Graph, NodeSpec, split_id
from .hybrid import PhiExecutor, ValidityFilter
from .log import EventLog
from .merges import (
    EliteRefit,
    MergeError,
    MergeExecutor,
    MergeView,
    TopK,
    encode_number,
    exact_number,
    flatten_numbers,
    resolve_merge,
)
from .runner import Runner, TerminalError, load_run, verify_run
from .selectors import ArgminEnergy, Candidate, Selector, SelectorError, natural_key

__all__ = [
    "LAYOUT_VERSION",
    "LAYOUTS",
    "SCORINGS",
    "DRAW_SCHEME",
    "CemLayoutError",
    "standard_normals",
    "ListSpace",
    "TorchPlanSpace",
    "CemInitExecutor",
    "CemSampleExecutor",
    "CemScoreExecutor",
    "CemBatchScoreExecutor",
    "CemEntryExecutor",
    "CemRefitExecutor",
    "CemPlan",
    "build_cem",
    "check_layout",
    "require_null_player_layout",
    "reevaluate_refit",
    "refit_game",
    "seed_game",
    "far_seed_probe",
]

#: Version of the layout record written into node params.
LAYOUT_VERSION = "1"

#: The declared ways seeds enter round 0 (see the module docstring).
LAYOUTS = ("drop", "slot")

#: How a round is scored: one S2 call per member, or one batched call plus entry nodes.
SCORINGS = ("per_sample", "batched")

#: Name of the draw scheme: Marsaglia polar method on the address-keyed stream's uniforms,
#: ``ln`` and ``sqrt`` by :mod:`decimal` at 50 digits half-even, result as nearest binary64.
DRAW_SCHEME = "polar-decimal50/1"

_KINDS = {"init": "cem.init", "sample": "cem.sample", "score": "cem.score", "batch": "cem.batch",
          "entry": "cem.entry", "elite": "cem.elite", "refit": "cem.refit", "guard": "cem.guard"}


class CemLayoutError(ValueError):
    """A recorded CEM run does not have the layout it declares, or a claim was requested
    that the declared layout does not support."""


# ---------------------------------------------------------------------------- draws


def _draw_context() -> _DecimalContext:
    return _DecimalContext(prec=50, rounding=ROUND_HALF_EVEN, Emax=999_999, Emin=-999_999)


def standard_normals(rng: Any, n: int) -> list[float]:
    """``n`` standard-normal draws from ``rng`` (a ``random.Random``), platform independent.

    Marsaglia's polar method: draw ``u, v`` uniform on ``(-1, 1)`` from ``rng.random()``
    (exact 53-bit uniforms of the Mersenne Twister), reject unless ``0 < s = u*u + v*v <
    1`` (tested in exact rational arithmetic), and return ``u * f`` and ``v * f`` with
    ``f = sqrt(-2 ln(s) / s)``.  ``ln``, the division and ``sqrt`` are evaluated by
    :mod:`decimal` at 50 significant digits, half-even, each correctly rounded, and the
    products are converted to the nearest binary64.  No ``libm`` function is involved, so
    equal generator states give equal floats everywhere.  The draws follow the normal
    distribution to about 50 digits before the final rounding."""
    if type(n) is not int or n < 0:
        raise ValueError("n must be an int >= 0")
    ctx = _draw_context()
    out: list[float] = []
    while len(out) < n:
        u = 2 * Fraction(rng.random()) - 1
        v = 2 * Fraction(rng.random()) - 1
        s = u * u + v * v
        if not 0 < s < 1:
            continue
        s_dec = ctx.divide(Decimal(s.numerator), Decimal(s.denominator))
        factor = ctx.sqrt(ctx.divide(ctx.multiply(Decimal(-2), ctx.ln(s_dec)), s_dec))
        for w in (u, v):
            w_dec = ctx.divide(Decimal(w.numerator), Decimal(w.denominator))
            out.append(float(ctx.multiply(w_dec, factor)))
    return out[:n]


# --------------------------------------------------------------------------- spaces


class ListSpace:
    """The plain search space: a point is a flat list of JSON numbers under ``field``.

    ``emit(x)`` returns ``(x, {})`` (nothing is rounded, nothing is added) and
    ``read(output)`` returns ``output[field]`` as a list of floats, or ``None`` when the
    output does not carry one."""

    def __init__(self, field: str = "x") -> None:
        if not isinstance(field, str) or not field:
            raise TypeError("field must be a non-empty str")
        self.field = field

    def describe(self) -> dict:
        """Canonical descriptor of the space (logged with the executors that use it)."""
        return {"space": "list", "field": self.field}

    def emit(self, x: Sequence[float]) -> tuple[list[float], dict]:
        """The point as it will be scored, and the extra output fields that carry it."""
        return [float(v) for v in x], {}

    def read(self, output: Mapping[str, Any]) -> list[float] | None:
        """The point an output carries, or ``None``."""
        value = output.get(self.field)
        if value is None:
            return None
        flat, _ = flatten_numbers(value, self.field)
        return [encode_number(v, "float") for v in flat]


class TorchPlanSpace:
    """A search space whose points are torch plans (for the INTACT executors).

    ``shape`` is the plan shape (for example ``[1, H, A]``) and ``dtype`` its floating
    dtype.  ``emit(x)`` builds ``torch.tensor(x, dtype).reshape(shape)`` -- converting a
    binary64 to float32 rounds to nearest, which is the one extra rounding this space
    adds -- and returns the *rounded* point (the tensor's own values as a flat list, which
    is what was scored and what a refit must see) together with ``{plan_field: tensor}``.
    ``read(output)`` returns ``output[plan_field]`` flattened, falling back to a plain
    ``"x"`` list.  torch is imported on first use; the module itself does not need it."""

    def __init__(self, shape: Sequence[int], *, dtype: str = "float32", plan_field: str = "plan",
                 field: str = "x") -> None:
        self.shape = [int(n) for n in shape]
        if not self.shape or any(n < 1 for n in self.shape):
            raise ValueError("shape must be a non-empty list of positive ints")
        self.dtype = str(dtype)
        self.plan_field = plan_field
        self.field = field

    @property
    def size(self) -> int:
        """Number of scalars in one plan."""
        return math.prod(self.shape)

    def describe(self) -> dict:
        """Canonical descriptor of the space."""
        return {"space": "torch_plan", "shape": list(self.shape), "dtype": self.dtype,
                "plan_field": self.plan_field, "field": self.field}

    def _torch(self) -> Any:
        import torch  # noqa: PLC0415 - optional dependency, imported on first use

        return torch

    def emit(self, x: Sequence[float]) -> tuple[list[float], dict]:
        torch = self._torch()
        if len(x) != self.size:
            raise ValueError(f"a plan of shape {self.shape} needs {self.size} numbers, got {len(x)}")
        plan = torch.tensor([float(v) for v in x], dtype=getattr(torch, self.dtype)).reshape(self.shape)
        return [float(v) for v in plan.reshape(-1).tolist()], {self.plan_field: plan}

    def read(self, output: Mapping[str, Any]) -> list[float] | None:
        plan = output.get(self.plan_field)
        if plan is not None and hasattr(plan, "reshape") and hasattr(plan, "tolist"):
            return [float(v) for v in plan.reshape(-1).tolist()]
        return ListSpace(self.field).read(output)


def _space_of(space: Any) -> Any:
    space = ListSpace() if space is None else space
    for name in ("describe", "emit", "read"):
        if not callable(getattr(space, name, None)):
            raise TypeError("space must provide describe(), emit(x) and read(output)")
    return space


# ------------------------------------------------------------------------ executors


def _meta(ctx: Context) -> dict:
    """The compact ``cem`` echo of a node: role, round, index and tag from its params."""
    declared = ctx.params.get("cem")
    if not isinstance(declared, Mapping):
        return {}
    return {k: declared[k] for k in ("tag", "role", "round", "index") if k in declared}


def _vector(value: Any, what: str) -> list[Fraction]:
    try:
        flat, shape = flatten_numbers(value, what)
    except SelectorError as exc:
        raise TerminalError(str(exc), reason="bad_params") from exc
    if not isinstance(shape, list) or any(s is not None for s in shape) or not flat:
        raise TerminalError(f"{what} must be a non-empty flat list of numbers", reason="bad_params")
    return flat


class CemInitExecutor:
    """The initial distribution of a CEM run, as a pure node.

    The mean is the param ``mean`` (a flat list), or else the point carried by the node's
    single completed input (a reference plan read through ``space``).  The standard
    deviation is the param ``std``: a flat list of the same length, or one number used for
    every coordinate.  Output: ``mean``, ``std`` (lists of floats, exactly the given
    values) and ``cem``.  Bad or missing params fail the node terminally
    (``"bad_params"`` / ``"bad_inputs"``)."""

    def __init__(self, space: Any = None) -> None:
        self.space = _space_of(space)

    def describe(self) -> dict:
        """Executor identity logged in ``RUN_STARTED``."""
        return {"executor": "jepadag.cem.CemInitExecutor", "space": self.space.describe()}

    def __call__(self, ctx: Context) -> dict:
        mean = ctx.params.get("mean")
        if mean is None:
            points = [(nid, self.space.read(out)) for nid, out in ctx.completed_inputs().items()
                      if isinstance(out, Mapping)]
            points = [(nid, x) for nid, x in points if x is not None]
            if len(points) != 1:
                raise TerminalError(f"node {ctx.node_id}: no 'mean' param and {len(points)} input(s) "
                                    "carrying a point", reason="bad_inputs")
            mean_list = [float(v) for v in points[0][1]]
        else:
            mean_list = [encode_number(v, "float") for v in _vector(mean, "mean")]
        std = ctx.params.get("std")
        if isinstance(std, (list, tuple)):
            std_list = [encode_number(v, "float") for v in _vector(std, "std")]
        else:
            try:
                std_list = [encode_number(exact_number(std, "std"), "float")] * len(mean_list)
            except SelectorError as exc:
                raise TerminalError(str(exc), reason="bad_params") from exc
        if len(std_list) != len(mean_list) or any(s < 0 for s in std_list):
            raise TerminalError("std must be >= 0 and as long as the mean", reason="bad_params")
        return {"mean": mean_list, "std": std_list, "cem": _meta(ctx)}


class CemSampleExecutor:
    """One population member, as a pure node.

    Inputs: one distribution node (an output with ``mean`` and ``std``) and, in the slot
    layout, optionally the seed that owns this slot.  Params: ``cem`` (the layout record
    of :func:`build_cem`) and ``scale`` (default 1; 0 emits the mean itself and draws
    nothing).

    * A completed seed input that carries a point is passed through (``source: "seed"``).
    * Otherwise the node draws ``z`` = :func:`standard_normals` from
      ``ctx.rng(["cem.draw", DRAW_SCHEME], address=True)`` -- the stream of the node's own
      declared address -- and emits ``mean + scale * std * z`` computed exactly and
      rounded to the nearest binary64 (``source: "draw"``, or ``"mean"`` for scale 0).

    The point then passes through ``space.emit`` (a :class:`TorchPlanSpace` rounds it to
    the plan dtype and adds the plan tensor).  Output: ``x`` (the point as scored),
    ``source``, ``draw`` (``{"scheme", "address"}``, or ``None`` when nothing was drawn),
    the space's extra fields, ``dist`` (the distribution node id) and ``cem``.

    The node holds no model and records no activity.  A node that has to draw but declares
    no address fails terminally (``"bad_params"``), as does one without exactly one
    distribution input (``"bad_inputs"``)."""

    def __init__(self, space: Any = None) -> None:
        self.space = _space_of(space)

    def describe(self) -> dict:
        """Executor identity logged in ``RUN_STARTED``."""
        return {"executor": "jepadag.cem.CemSampleExecutor", "space": self.space.describe(),
                "draws": DRAW_SCHEME}

    def __call__(self, ctx: Context) -> dict:
        dists, seeds = [], []
        for nid, out in ctx.completed_inputs().items():
            if not isinstance(out, Mapping):
                continue
            if out.get("mean") is not None and out.get("std") is not None:
                dists.append((nid, out))
            else:
                point = self.space.read(out)
                if point is not None:
                    seeds.append((nid, point))
        if len(dists) != 1 or len(seeds) > 1:
            raise TerminalError(f"node {ctx.node_id}: expected one distribution input and at most one "
                                f"seed, found {len(dists)} and {len(seeds)}", reason="bad_inputs")
        dist_id, dist = dists[0]
        draw = None
        if seeds:
            point, source, origin = seeds[0][1], "seed", seeds[0][0]
        else:
            mean, std = _vector(dist["mean"], "mean"), _vector(dist["std"], "std")
            if len(mean) != len(std):
                raise TerminalError("mean and std differ in length", reason="bad_inputs")
            try:
                scale = exact_number(ctx.params.get("scale", 1), "scale")
            except SelectorError as exc:
                raise TerminalError(str(exc), reason="bad_params") from exc
            origin = None
            if scale == 0:
                point, source = [encode_number(m, "float") for m in mean], "mean"
            else:
                if ctx.address is None:
                    raise TerminalError(f"node {ctx.node_id}: a sample node needs a declared address",
                                        reason="bad_params")
                z = standard_normals(ctx.rng(["cem.draw", DRAW_SCHEME], address=True), len(mean))
                point = [encode_number(m + scale * s * Fraction(zi), "float")
                         for m, s, zi in zip(mean, std, z)]
                source, draw = "draw", {"scheme": DRAW_SCHEME, "address": ctx.address}
        x, extra = self.space.emit(point)
        output = {"x": x, "source": source, "draw": draw, "dist": dist_id, "cem": _meta(ctx)}
        if origin is not None:
            output["seed"] = origin
        output.update(extra)
        return output


def _point_input(ctx: Context, space: Any) -> tuple[str, Mapping[str, Any], list[float]]:
    carriers = []
    for nid, out in ctx.completed_inputs().items():
        if isinstance(out, Mapping):
            point = space.read(out)
            if point is not None:
                carriers.append((nid, out, point))
    if len(carriers) != 1:
        raise TerminalError(f"node {ctx.node_id}: expected exactly one input carrying a point, "
                            f"found {len(carriers)}", reason="bad_inputs")
    return carriers[0]


def _finite_energy(value: Any, node_id: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise TerminalError(f"node {node_id}: energy {value!r} is not a finite number",
                            reason="non_finite_energy")
    return float(value)


class CemScoreExecutor:
    """The S2 energy of one population member.

    Exactly one of:

    * ``energy`` -- a callable ``energy(x) -> float`` on the point (a flat list).  The
      call is one recorded activity ``ctx.record(kind, {"x": x, **request_extra}, ...)``
      with the given ``fingerprint``, ``cost`` and ``effect``, so replays and pins never
      call it again;
    * ``inner`` -- another executor (for example
      :class:`~jepadag.adapters.intact.IntactVerifierExecutor`) that is called with the
      same context and must return a dict with a finite ``energy``.  Its own activities
      are recorded through the context as usual.

    The member is the node's single completed input that carries a point (read through
    ``space``).  Output: the inner executor's output if any, plus ``x``, ``energy``,
    ``member`` (the input id), ``final_answer`` (kept if the inner executor set one,
    otherwise the sha256 of the canonical point) and ``cem``.  A non-finite energy fails
    the node terminally (``"non_finite_energy"``); nothing is silently clipped."""

    def __init__(self, energy: Callable[[list[float]], Any] | None = None, *, inner: Any = None,
                 space: Any = None, kind: str = "cem.energy", cost: float = 1.0,
                 fingerprint: Any = None, effect: str | None = None,
                 request_extra: Mapping[str, Any] | None = None) -> None:
        if (energy is None) == (inner is None) or not callable(energy if inner is None else inner):
            raise TypeError("pass exactly one callable: energy=fn(x) or inner=executor")
        self.energy = energy
        self.inner = inner
        self.space = _space_of(space)
        self.kind = kind
        self.cost = float(cost)
        self.fingerprint = fingerprint
        self.effect = effect
        self.request_extra = dict(request_extra or {})
        self.calls = 0

    def describe(self) -> dict | None:
        """Executor identity: the space, the activity kind and, for ``inner``, the inner
        executor's own descriptor when it declares one.  A bare ``energy`` callable is
        named, not identified."""
        out: dict[str, Any] = {"executor": "jepadag.cem.CemScoreExecutor", "space": self.space.describe()}
        if self.inner is not None:
            inner = getattr(self.inner, "describe", None)
            out["inner"] = inner() if callable(inner) else type(self.inner).__name__
        else:
            out["kind"] = self.kind
            out["energy"] = getattr(self.energy, "__qualname__", type(self.energy).__name__)
        return out

    def __call__(self, ctx: Context) -> dict:
        member, _, x = _point_input(ctx, self.space)
        if self.inner is not None:
            output = self.inner(ctx)
            if not isinstance(output, dict):
                raise TerminalError("the inner executor must return a dict", reason="bad_inner_output")
            output = dict(output)
            energy = _finite_energy(output.get("energy"), ctx.node_id)
        else:
            def compute() -> dict:
                self.calls += 1
                return {"energy": _finite_energy(self.energy(list(x)), ctx.node_id)}  # type: ignore[misc]

            result = ctx.record(self.kind, {"x": x, **self.request_extra}, compute,
                                fingerprint=self.fingerprint, cost=self.cost, effect=self.effect)
            output, energy = {}, _finite_energy(result["energy"], ctx.node_id)
        output.update({"x": x, "energy": energy, "member": member, "cem": _meta(ctx)})
        output.setdefault("final_answer", sha256_hex(x))
        return output


class CemBatchScoreExecutor:
    """One batched S2 call for a whole round.

    Inputs: the round's population nodes (declare the node with
    ``allow_failed_inputs=True``; members that failed or were removed are left out of the
    batch).  ``energy_batch(entries) -> list of floats`` receives one dict per present
    member, in natural id order: ``{"key": lineage key, "id": node id, "x": point}`` plus
    the member's own output fields under ``"output"``.  The call is **one** recorded
    activity whose request lists the members' keys and points (and ``request_extra``).

    Output: ``entries`` (``{member key: {"x", "energy", "member"}}``), ``n`` and ``cem``.
    The entries become separate nodes through :class:`CemEntryExecutor`, which is what
    makes them players.

    Not guaranteed: that an entry's energy is what the member would get alone or in
    another batch.  Removing a *member* re-executes this call with a different request, and
    the model decides whether the other energies move; removing an *entry node* does not
    re-execute it (the pin game)."""

    def __init__(self, energy_batch: Callable[[list[dict]], Sequence[Any]], *, space: Any = None,
                 kind: str = "cem.energy_batch", cost: float = 1.0, fingerprint: Any = None,
                 effect: str | None = None, request_extra: Mapping[str, Any] | None = None) -> None:
        if not callable(energy_batch):
            raise TypeError("energy_batch must be callable")
        self.energy_batch = energy_batch
        self.space = _space_of(space)
        self.kind = kind
        self.cost = float(cost)
        self.fingerprint = fingerprint
        self.effect = effect
        self.request_extra = dict(request_extra or {})
        self.calls = 0

    def describe(self) -> dict:
        """Executor identity (the callable is named, not identified)."""
        return {"executor": "jepadag.cem.CemBatchScoreExecutor", "space": self.space.describe(),
                "kind": self.kind,
                "energy_batch": getattr(self.energy_batch, "__qualname__", type(self.energy_batch).__name__)}

    def __call__(self, ctx: Context) -> dict:
        members = []
        for nid in sorted(ctx.completed_inputs(), key=natural_key):
            out = ctx.inputs[nid]
            point = self.space.read(out) if isinstance(out, Mapping) else None
            if point is not None:
                members.append({"key": split_id(nid)[0], "id": nid, "x": point, "output": out})
        if not members:
            raise TerminalError(f"node {ctx.node_id}: no member to score", reason="bad_inputs")

        def compute() -> dict:
            self.calls += 1
            energies = list(self.energy_batch([dict(m) for m in members]))
            if len(energies) != len(members):
                raise TerminalError("energy_batch returned the wrong number of energies",
                                    reason="bad_batch_output")
            return {"energies": [_finite_energy(e, ctx.node_id) for e in energies]}

        request = {"keys": [m["key"] for m in members], "xs": [m["x"] for m in members], **self.request_extra}
        result = ctx.record(self.kind, request, compute, fingerprint=self.fingerprint, cost=self.cost,
                            effect=self.effect)
        entries = {m["key"]: {"x": m["x"], "energy": _finite_energy(e, ctx.node_id), "member": m["id"]}
                   for m, e in zip(members, result["energies"])}
        return {"entries": entries, "n": len(entries), "cem": _meta(ctx)}


class CemEntryExecutor:
    """One entry of a batched S2 call, projected into a node of its own (pure).

    Input: the batch node.  Param ``entry``: the member's lineage key.  Output: the
    entry's ``x``, ``energy`` and ``member``, plus ``batch`` (the batch node id),
    ``final_answer`` (sha256 of the canonical point) and ``cem``.  A member that is not in
    the batch (it failed or was removed upstream) fails the node terminally with reason
    ``"entry_missing"``, so the merges downstream exclude it with that reason.

    This is the candidate identity below the batch node: an entry node can be removed,
    replaced or targeted like any node, without re-running the batched call."""

    def describe(self) -> dict:
        """Executor identity logged in ``RUN_STARTED``."""
        return {"executor": "jepadag.cem.CemEntryExecutor"}

    def __call__(self, ctx: Context) -> dict:
        batches = [(nid, out) for nid, out in ctx.completed_inputs().items()
                   if isinstance(out, Mapping) and isinstance(out.get("entries"), Mapping)]
        key = ctx.params.get("entry")
        if len(batches) != 1 or not isinstance(key, str):
            raise TerminalError(f"node {ctx.node_id}: needs one batch input and an 'entry' param",
                                reason="bad_inputs")
        batch_id, batch = batches[0]
        entry = batch["entries"].get(key)
        if entry is None:
            raise TerminalError(f"node {ctx.node_id}: member {key!r} is not in the batch", reason="entry_missing")
        return {"x": entry["x"], "energy": entry["energy"], "member": entry["member"], "batch": batch_id,
                "final_answer": sha256_hex(entry["x"]), "cem": _meta(ctx)}


class CemRefitExecutor:
    """The distribution update of one round, as a pure node.

    Inputs: the round's elite node (a :class:`~jepadag.merges.MergeExecutor` with a
    :class:`~jepadag.merges.TopK`, whose output lists ``selected`` and
    ``selected_outputs``) and, when ``alpha != 1``, the distribution the round sampled
    from.  The update is declared and exact:

    1. ``refit`` (an :class:`~jepadag.merges.EliteRefit`) gives the elite mean and the
       elite standard deviation, the latter truncated to ``std_digits`` decimal digits;
    2. ``mean = (1 - alpha) * previous mean + alpha * elite mean`` and the same for the
       standard deviation, in exact rationals (``alpha = 1`` is the plain CEM update);
    3. the standard deviation is clamped to ``[std_floor, std_cap]`` when these are set;
    4. both are written as the nearest binary64.

    Output: ``mean``, ``std``, ``elites`` (ids, best first), ``n_elites``, ``refit``
    (``{"merge": descriptor, "basis": ..., "update": {"alpha", "std_floor", "std_cap"}}``)
    and ``cem``.  The output depends on the elite *set* only, not on the rest of the
    ranking the elite node logged.  Node params that declare another policy, or an elite
    input that is missing, fail the node terminally (:class:`~jepadag.merges.MergeError`).
    """

    def __init__(self, refit: EliteRefit, *, alpha: float = 1.0, std_floor: float | None = None,
                 std_cap: float | None = None) -> None:
        if not isinstance(refit, EliteRefit):
            raise TypeError("refit must be an EliteRefit")
        for name, value in (("alpha", alpha), ("std_floor", std_floor), ("std_cap", std_cap)):
            if value is None and name != "alpha":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise TypeError(f"{name} must be a finite number")
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if std_floor is not None and std_floor < 0:
            raise ValueError("std_floor must be >= 0")
        if std_floor is not None and std_cap is not None and std_cap < std_floor:
            raise ValueError("std_cap must be >= std_floor")
        self.refit = refit
        self.update = {"alpha": alpha, "std_floor": std_floor, "std_cap": std_cap}

    @property
    def node_params(self) -> dict:
        """The policy to log in the node's params: ``{"refit": descriptor, "update": ...}``."""
        return {"refit": self.refit.describe(), "update": dict(self.update)}

    def describe(self) -> dict:
        """Executor identity logged in ``RUN_STARTED``."""
        return {"executor": "jepadag.cem.CemRefitExecutor", **self.node_params}

    def evaluate(self, elite_output: Mapping[str, Any], previous: Mapping[str, Any] | None) -> dict:
        """The refit fields for an elite node output and, when ``alpha != 1``, the
        previous distribution output.  Pure; raises :class:`~jepadag.merges.MergeError`."""
        selected, outputs = elite_output.get("selected"), elite_output.get("selected_outputs")
        if not isinstance(selected, list) or not isinstance(outputs, Mapping) or not selected:
            raise MergeError("the elite input lists no selected candidates", reason="no_candidates")
        try:
            result = self.refit.merge([Candidate(cid, dict(outputs[cid])) for cid in selected])
        except MergeError:
            raise
        except (SelectorError, KeyError) as exc:
            raise MergeError(f"elite candidate rejected: {exc}", reason="malformed_candidate") from exc
        mean, std = list(result.exact["mean"]), list(result.exact["std"])
        alpha = Fraction(self.update["alpha"])
        if alpha != 1:
            if previous is None:
                raise MergeError("alpha != 1 needs the previous distribution as an input", reason="bad_inputs")
            try:
                prev_mean, _ = flatten_numbers(previous["mean"], "previous mean")
                prev_std, _ = flatten_numbers(previous["std"], "previous std")
            except (SelectorError, KeyError) as exc:
                raise MergeError(f"bad previous distribution: {exc}", reason="bad_inputs") from exc
            if len(prev_mean) != len(mean) or len(prev_std) != len(std):
                raise MergeError("the previous distribution has another dimension", reason="bad_inputs")
            mean = [(1 - alpha) * p + alpha * m for p, m in zip(prev_mean, mean)]
            std = [(1 - alpha) * p + alpha * s for p, s in zip(prev_std, std)]
        low, high = self.update["std_floor"], self.update["std_cap"]
        if low is not None:
            std = [max(s, Fraction(low)) for s in std]
        if high is not None:
            std = [min(s, Fraction(high)) for s in std]
        return {
            "mean": [encode_number(m, "float") for m in mean],
            "std": [encode_number(s, "float") for s in std],
            "elites": list(result.members),
            "n_elites": len(result.members),
            "refit": {"merge": self.refit.describe(), "basis": result.basis, "update": dict(self.update)},
        }

    def _split(self, inputs: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any] | None]:
        elite, previous = None, None
        for out in inputs.values():
            if is_failed_input(out) or not isinstance(out, Mapping):
                continue
            if "selected" in out and "selected_outputs" in out:
                elite = out
            elif out.get("mean") is not None and out.get("std") is not None:
                previous = out
        if elite is None:
            raise MergeError("the refit has no elite input", reason="no_candidates")
        return elite, previous

    def __call__(self, ctx: Context) -> dict:
        expected = self.node_params
        for name in ("refit", "update"):
            if name in ctx.params and canonical_dumps(ctx.params[name]) != canonical_dumps(expected[name]):
                raise MergeError(f"refit node {ctx.node_id} declares another {name} than the executor applies",
                                 reason=f"{name}_mismatch")
        elite, previous = self._split(ctx.inputs)
        output = self.evaluate(elite, previous)
        output["cem"] = _meta(ctx)
        return output


# ---------------------------------------------------------------------------- build


@dataclass(frozen=True)
class CemPlan:
    """What :func:`build_cem` returns.

    ``specs`` are the CEM nodes (run them together with your own seed and context nodes,
    with ``terminal=plan.terminal``); ``layout`` is the record written into every node's
    params; the remaining fields name the nodes by lineage key, round by round:
    ``samples[r]`` (keys of the sample nodes of round ``r``), ``members[r]`` (keys of the
    population members, seeds included), ``scores[r]`` (keys of the per-member energy
    nodes, aligned with ``members[r]``), ``batches[r]`` (the batched S2 node, or ``None``),
    ``elites[r]``, ``dists[r]`` (the distribution round ``r`` samples from;
    ``dists[rounds]`` is the final refit), ``final_score`` and ``guard`` (or ``None``),
    ``terminal``.  ``topk`` / ``refit`` / ``guard_selector`` are the policies.
    """

    specs: tuple[NodeSpec, ...]
    layout: dict
    kinds: dict
    seeds: tuple[str, ...]
    samples: tuple[tuple[str, ...], ...]
    members: tuple[tuple[str, ...], ...]
    scores: tuple[tuple[str, ...], ...]
    batches: tuple[str | None, ...]
    elites: tuple[str, ...]
    dists: tuple[str, ...]
    final_sample: str | None
    final_score: str | None
    guard: str | None
    terminal: str
    topk: TopK
    refit: CemRefitExecutor
    guard_selector: Selector | None
    _validity: ValidityFilter = field(default=ValidityFilter(finite_fields=("energy",), timeout_field="timed_out"),
                                      repr=False)

    def executors(self, *, energy: Callable[[list[float]], Any] | None = None, score: Any = None,
                  energy_batch: Callable[[list[dict]], Sequence[Any]] | None = None, space: Any = None,
                  **score_options: Any) -> dict[str, Any]:
        """The executor registry for this plan's node kinds.

        Give the S2 scorer as ``energy=fn(x)`` (recorded as one activity per member),
        ``score=<executor>`` (wrapped as ``CemScoreExecutor(inner=...)``), or, for a plan
        built with ``scoring="batched"``, ``energy_batch=fn(entries)``.  ``space`` is the
        search space of the sample, init and score nodes (default :class:`ListSpace`);
        ``score_options`` pass to the score executor (``cost``, ``fingerprint``,
        ``effect``, ``request_extra``, ``kind``).  Merge the result with the executors of
        your own node kinds."""
        k = self.kinds
        batched = self.layout["scoring"] == "batched"
        if batched != (energy_batch is not None) or (not batched and (energy is None) == (score is None)):
            raise TypeError("a batched plan needs energy_batch=; a per-sample plan needs exactly one of "
                            "energy= or score=")
        registry: dict[str, Any] = {
            k["init"]: CemInitExecutor(space),
            k["sample"]: CemSampleExecutor(space),
            k["elite"]: MergeExecutor(self.topk, self._validity),
            k["refit"]: self.refit,
        }
        if batched:
            registry[k["batch"]] = CemBatchScoreExecutor(energy_batch, space=space, **score_options)  # type: ignore[arg-type]
            registry[k["entry"]] = CemEntryExecutor()
        else:
            registry[k["score"]] = CemScoreExecutor(energy, inner=score, space=space, **score_options)
        if self.guard_selector is not None:
            registry[k["guard"]] = PhiExecutor(self.guard_selector, self._validity)
        return registry

    def node_id(self, graph: Graph, key: str) -> str:
        """The node id of lineage ``key`` in a folded run of this plan (its latest
        generation); ``KeyError`` when the run has no such node."""
        nid = graph.latest(key)
        if nid is None:
            raise KeyError(key)
        return nid


def _keys(values: Any, what: str) -> tuple[str, ...]:
    if isinstance(values, str):
        raise TypeError(f"{what} must be a sequence of node keys, not a str")
    out = tuple(values)
    if len(set(out)) != len(out) or not all(isinstance(v, str) and v for v in out):
        raise ValueError(f"{what} must be distinct non-empty node keys")
    return out


def build_cem(*, rounds: int, population: int, elites: int, seeds: Iterable[str] = (),
              n_fresh: int | None = None, layout: str = "drop",
              init_mean: Sequence[float] | None = None, init_std: Any = None, init_from: str | None = None,
              alpha: float = 1.0, std_floor: float | None = None, std_cap: float | None = None,
              ddof: int = 0, std_digits: int = 18, tie_break: str = "lowest_order",
              scoring: str = "per_sample", score_inputs: Iterable[str] = (),
              final_mean: bool = True, guard: Selector | bool | None = True,
              tag: str = "cem", kinds: Mapping[str, str] | None = None) -> CemPlan:
    """Write a multi-round CEM as jepadag node specs (see the module docstring).

    ``rounds`` (>= 1) rounds of ``population`` samples, ``elites`` of which refit the
    distribution.  ``seeds`` are lineage keys of *your* S1 nodes whose outputs carry a
    point; they join round 0 according to ``layout``:

    * ``"drop"`` -- round 0 = the seeds plus ``n_fresh`` fresh draws (default
      ``population``);
    * ``"slot"`` -- round 0 = ``population`` slots, the first ``len(seeds)`` owned by the
      seeds (``n_fresh`` is then ``population - len(seeds)`` and may not be given).

    The initial distribution is ``init_mean`` / ``init_std`` (a list, or one number for
    every coordinate), or ``init_from=<key>`` to use the point of one of your nodes as the
    mean (every round-0 draw then descends from that node).  ``alpha``, ``std_floor``,
    ``std_cap``, ``ddof``, ``std_digits`` and ``tie_break`` declare the update
    (:class:`CemRefitExecutor`, :class:`~jepadag.merges.EliteRefit`).

    ``scoring="per_sample"`` gives every member its own S2 node; ``"batched"`` gives each
    round one batched S2 node plus one pure entry node per member (the entry nodes take
    the place of the per-member score nodes, so the rest of the graph is the same).
    ``score_inputs`` are keys of your nodes that every S2 node also reads (an observation,
    a model reference).  ``final_mean`` scores the final mean once more; ``guard`` adds a
    final selector over every scored member of every round (``True``:
    ``ArgminEnergy()``, whose lowest-order tie-break prefers the earlier round; a
    :class:`~jepadag.selectors.Selector` to choose another; ``None``/``False``: no guard,
    the terminal is then the final score or the final refit).

    Returns a :class:`CemPlan`.  Nothing is executed.  ``ValueError`` for an inconsistent
    request; ``population`` must be at least ``elites``.  A drop layout with ``n_fresh <
    elites`` is built (round 0 then refits on fewer members when seeds are absent) but its
    record says ``far_seed_null: False``."""
    for name, value in (("rounds", rounds), ("population", population), ("elites", elites)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be an int >= 1")
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
    if scoring not in SCORINGS:
        raise ValueError(f"scoring must be one of {SCORINGS}, got {scoring!r}")
    if not isinstance(tag, str) or not tag:
        raise ValueError("tag must be a non-empty str")
    seed_keys = _keys(seeds, "seeds")
    extra_inputs = _keys(score_inputs, "score_inputs")
    if layout == "drop":
        n_fresh = population if n_fresh is None else n_fresh
        if type(n_fresh) is not int or n_fresh < 0:
            raise ValueError("n_fresh must be an int >= 0")
    else:
        if n_fresh is not None:
            raise ValueError("the slot layout fixes n_fresh = population - len(seeds); do not pass it")
        if len(seed_keys) > population:
            raise ValueError("the slot layout needs population >= len(seeds)")
        n_fresh = population - len(seed_keys)
    if population < elites:
        raise ValueError("population must be >= elites")
    if (init_mean is None) == (init_from is None):
        raise ValueError("pass exactly one of init_mean= or init_from=")
    if init_std is None:
        raise ValueError("init_std is required")
    kind = dict(_KINDS)
    kind.update(kinds or {})
    if guard is True:
        guard_selector: Selector | None = ArgminEnergy()
    elif guard in (None, False):
        guard_selector = None
    elif isinstance(guard, Selector):
        guard_selector = guard
    else:
        raise TypeError("guard must be True, None/False or a Selector")

    topk = TopK(k=elites, energy_field="energy", tie_break=tie_break, carry=("x", "energy"))
    refit = CemRefitExecutor(
        EliteRefit(k=elites, value_field="x", energy_field="energy", tie_break=tie_break, ddof=ddof,
                   std_digits=std_digits),
        alpha=alpha, std_floor=std_floor, std_cap=std_cap)
    record = {
        "version": LAYOUT_VERSION, "tag": tag, "layout": layout, "rounds": rounds,
        "population": population, "elites": elites, "seeds": list(seed_keys), "n_fresh": n_fresh,
        "draws": DRAW_SCHEME, "address": [tag, "sample", "<round>", "<index>"], "scoring": scoring,
        "init_from": init_from, "far_seed_null": layout == "drop" and n_fresh >= elites,
    }

    def params(role: str, rnd: int, index: int | None = None, **more: Any) -> dict:
        return {"cem": {"tag": tag, "role": role, "round": rnd, "index": index, "layout": record}, **more}

    elite_exec = MergeExecutor(topk, ValidityFilter(finite_fields=("energy",), timeout_field="timed_out"))
    specs: list[NodeSpec] = []
    dists = [f"{tag}_dist_r0"]
    init_params = params("dist", 0, std=init_std)
    if init_mean is not None:
        init_params["mean"] = [float(v) for v in init_mean]
    specs.append(NodeSpec(dists[0], kind["init"], inputs=() if init_from is None else (init_from,),
                          params=init_params))
    samples, members, scores, batches, elite_keys = [], [], [], [], []
    for r in range(rounds):
        count = n_fresh if (r == 0 and layout == "drop") else population
        sample_keys, member_keys, score_keys = [], [], []
        if r == 0 and layout == "drop":
            for j, seed in enumerate(seed_keys):
                member_keys.append(seed)
                score_keys.append(f"{tag}_score_r0_s{j}")
        for j in range(count):
            key = f"{tag}_r{r}_x{j}"
            inputs: tuple[str, ...] = (dists[r],)
            slot_seed = r == 0 and layout == "slot" and j < len(seed_keys)
            if slot_seed:
                inputs += (seed_keys[j],)
            specs.append(NodeSpec(key, kind["sample"], inputs=inputs, params=params("sample", r, j),
                                  address=[tag, "sample", r, j], allow_failed_inputs=slot_seed))
            sample_keys.append(key)
            member_keys.append(key)
            score_keys.append(f"{tag}_score_r{r}_x{j}")
        if scoring == "batched":
            batch = f"{tag}_batch_r{r}"
            specs.append(NodeSpec(batch, kind["batch"], inputs=tuple(member_keys) + extra_inputs,
                                  params=params("batch", r), address=[tag, "batch", r],
                                  allow_failed_inputs=True))
            for j, (member, score) in enumerate(zip(member_keys, score_keys)):
                specs.append(NodeSpec(score, kind["entry"], inputs=(batch,),
                                      params=params("entry", r, j, entry=member),
                                      address=[tag, "score", r, score.rsplit("_", 1)[1]]))
        else:
            batch = None
            for j, (member, score) in enumerate(zip(member_keys, score_keys)):
                specs.append(NodeSpec(score, kind["score"], inputs=(member,) + extra_inputs,
                                      params=params("score", r, j),
                                      address=[tag, "score", r, score.rsplit("_", 1)[1]]))
        elite = f"{tag}_elite_r{r}"
        specs.append(NodeSpec(elite, kind["elite"], inputs=tuple(score_keys),
                              params={**params("elite", r), **elite_exec.node_params},
                              allow_failed_inputs=True))
        nxt = f"{tag}_dist_r{r + 1}"
        specs.append(NodeSpec(nxt, kind["refit"], inputs=(elite,) if alpha == 1 else (elite, dists[r]),
                              params={**params("dist", r + 1), **refit.node_params}))
        dists.append(nxt)
        samples.append(tuple(sample_keys))
        members.append(tuple(member_keys))
        scores.append(tuple(score_keys))
        batches.append(batch)
        elite_keys.append(elite)

    final_sample = final_score = guard_key = None
    if final_mean:
        final_sample, final_score = f"{tag}_r{rounds}_mean", f"{tag}_score_r{rounds}_mean"
        specs.append(NodeSpec(final_sample, kind["sample"], inputs=(dists[rounds],),
                              params=params("mean", rounds, None, scale=0),
                              address=[tag, "sample", rounds, "mean"]))
        if scoring == "batched":
            batch = f"{tag}_batch_r{rounds}"
            specs.append(NodeSpec(batch, kind["batch"], inputs=(final_sample,) + extra_inputs,
                                  params=params("batch", rounds), address=[tag, "batch", rounds],
                                  allow_failed_inputs=True))
            specs.append(NodeSpec(final_score, kind["entry"], inputs=(batch,),
                                  params=params("entry", rounds, None, entry=final_sample),
                                  address=[tag, "score", rounds, "mean"]))
        else:
            specs.append(NodeSpec(final_score, kind["score"], inputs=(final_sample,) + extra_inputs,
                                  params=params("score", rounds), address=[tag, "score", rounds, "mean"]))
    if guard_selector is not None:
        guard_key = f"{tag}_guard"
        pool = [s for row in scores for s in row] + ([final_score] if final_score else [])
        phi = PhiExecutor(guard_selector, ValidityFilter(finite_fields=("energy",), timeout_field="timed_out"))
        specs.append(NodeSpec(guard_key, kind["guard"], inputs=tuple(pool),
                              params={**params("guard", rounds), **phi.node_params},
                              allow_failed_inputs=True))
    terminal = guard_key or final_score or dists[rounds]
    return CemPlan(tuple(specs), record, kind, seed_keys, tuple(samples), tuple(members), tuple(scores),
                   tuple(batches), tuple(elite_keys), tuple(dists), final_sample, final_score, guard_key,
                   terminal, topk, refit, guard_selector)


# ------------------------------------------------------------------- reading a run


def _cem_nodes(graph: Graph, tag: str) -> dict[str, dict]:
    out = {}
    for nid, rec in graph.nodes.items():
        declared = decode(rec.params).get("cem") if isinstance(rec.params, dict) else None
        if isinstance(declared, Mapping) and declared.get("tag") == tag:
            out[nid] = dict(declared)
    return out


def check_layout(log: EventLog, run_id: str, tag: str = "cem", *, verify: bool = True) -> dict:
    """Check, from the log alone, that a recorded CEM run has the layout it declares, and
    return the layout record.

    Checked: every node tagged ``tag`` carries the same record; every sample node's
    declared address is ``[tag, "sample", round, index]`` for its recorded round and
    index; the number of sample nodes per round is what the layout says (``n_fresh`` or
    ``population`` in round 0, ``population`` after); every completed sample that drew
    reports the draw scheme and its own address; in the drop layout no sample node reads a
    seed, and in the slot layout exactly the first ``len(seeds)`` slots do.  Raises
    :class:`CemLayoutError` on any difference.

    Not checked: that the executor which ran the sample nodes really drew from the
    address-keyed stream (replay verification covers that the outputs are reproduced, not
    how they were made)."""
    graph = load_run(log, run_id, verify=True)
    if verify:
        verify_run(log, run_id, strict=True)
    nodes = _cem_nodes(graph, tag)
    if not nodes:
        raise CemLayoutError(f"run {run_id!r} has no CEM nodes tagged {tag!r}")
    records = {canonical_dumps(n["layout"]) for n in nodes.values()}
    if len(records) != 1:
        raise CemLayoutError("the CEM nodes do not all carry the same layout record")
    layout = next(iter(nodes.values()))["layout"]
    if layout.get("version") != LAYOUT_VERSION or layout.get("layout") not in LAYOUTS \
            or layout.get("draws") != DRAW_SCHEME:
        raise CemLayoutError(f"unknown layout record {layout!r}")
    per_round: dict[int, list[int]] = {}
    seed_keys = list(layout["seeds"])
    for nid, declared in nodes.items():
        if declared["role"] != "sample":
            continue
        rec = graph.nodes[nid]
        r, j = declared["round"], declared["index"]
        if graph.address_of(nid) != [tag, "sample", r, j]:
            raise CemLayoutError(f"{nid}: address {graph.address_of(nid)!r} is not [{tag!r}, 'sample', {r}, {j}]")
        per_round.setdefault(r, []).append(j)
        reads_seed = [split_id(i)[0] for i in rec.inputs if split_id(i)[0] in seed_keys]
        owns = layout["layout"] == "slot" and r == 0 and j < len(seed_keys)
        if reads_seed != ([seed_keys[j]] if owns else []):
            raise CemLayoutError(f"{nid}: reads seeds {reads_seed}, the {layout['layout']} layout says "
                                 f"{[seed_keys[j]] if owns else []}")
        if isinstance(rec.output, dict):
            out = decode(rec.output)
            if out.get("source") == "draw" and out.get("draw") != {"scheme": DRAW_SCHEME,
                                                                  "address": [tag, "sample", r, j]}:
                raise CemLayoutError(f"{nid}: recorded draw {out.get('draw')!r} does not match its address")
    for r in range(layout["rounds"]):
        want = layout["n_fresh"] if (r == 0 and layout["layout"] == "drop") else layout["population"]
        if sorted(per_round.get(r, [])) != list(range(want)):
            raise CemLayoutError(f"round {r} has sample indices {sorted(per_round.get(r, []))}, "
                                 f"the layout says 0..{want - 1}")
    if layout["far_seed_null"] != (layout["layout"] == "drop" and layout["n_fresh"] >= layout["elites"]):
        raise CemLayoutError("the record's far_seed_null flag contradicts its own layout")
    return dict(layout)


def require_null_player_layout(layout: Mapping[str, Any]) -> None:
    """Refuse (:class:`CemLayoutError`) the claim "a seed that is worse than every fresh
    draw gets exactly zero credit" for a layout that does not support it.

    The claim holds for the drop layout with ``n_fresh >= elites``: such a seed is outside
    the elite set of every coalition, and no draw depends on which seeds are present.  It
    does not hold for the slot layout, where removing a seed puts a fresh draw into the
    population, nor for a drop layout with fewer fresh draws than elites."""
    if not layout.get("far_seed_null"):
        raise CemLayoutError(
            f"layout {layout.get('layout')!r} (n_fresh={layout.get('n_fresh')}, elites={layout.get('elites')}) "
            "does not make a far seed a null player")


def _refit_parts(log: EventLog, run_id: str, round_index: int, tag: str,
                 verify: bool) -> tuple[Graph, MergeView, CemRefitExecutor, str, Mapping[str, Any] | None]:
    view_graph = load_run(log, run_id, verify=True)
    elite_id = view_graph.latest(f"{tag}_elite_r{round_index}")
    refit_id = view_graph.latest(f"{tag}_dist_r{round_index + 1}")
    if elite_id is None or refit_id is None:
        raise ValueError(f"run {run_id!r} has no CEM round {round_index} tagged {tag!r}")
    view = MergeView.load(log, run_id, elite_id, verify=verify)
    rec = view.graph.nodes[refit_id]
    params = decode(rec.params)
    merge = resolve_merge(params.get("refit"))
    if not isinstance(merge, EliteRefit) or not isinstance(params.get("update"), Mapping):
        raise CemLayoutError(f"{refit_id} does not declare an elite refit and its update")
    executor = CemRefitExecutor(merge, **params["update"])
    previous = None
    for inp, out in view.graph.inputs_of(refit_id).items():
        if inp != elite_id and isinstance(out, Mapping) and out.get("mean") is not None:
            previous = out
    return view.graph, view, executor, refit_id, previous


def reevaluate_refit(log: EventLog, run_id: str, round_index: int, coalition: Iterable[str] | None = None,
                     *, tag: str = "cem", verify: bool = True) -> dict:
    """Recompute the refit of one round from the log, with zero executor calls.

    ``coalition`` is a collection of the round's score node ids (the inputs of the elite
    node); ``None`` means all of them, and the result must then equal the logged refit
    fields byte for byte (:class:`~jepadag.merges.MergeReplayMismatch` otherwise).  For a
    sub-coalition the elite merge and the refit are re-applied to the recorded energies
    and points of those members only (the pin game: the distribution they were drawn
    from is held fixed).  Returns the refit fields (``mean``, ``std``, ``elites``,
    ``n_elites``, ``refit``)."""
    from .merges import MergeReplayMismatch  # local: only needed here

    graph, view, executor, refit_id, previous = _refit_parts(log, run_id, round_index, tag, verify)
    evaluation = view.evaluate(coalition) if coalition is not None else view.full
    if evaluation is None:
        raise view.full_error  # type: ignore[misc]
    fields = executor.evaluate(evaluation.output, previous)
    if coalition is None:
        logged = decode(graph.nodes[refit_id].output)
        got = dict(fields, cem=logged.get("cem"))
        if canonical_dumps(got) != canonical_dumps(logged):
            raise MergeReplayMismatch(f"re-evaluated refit {refit_id} differs from the log")
    return fields


def refit_game(log: EventLog, run_id: str, round_index: int, value: Callable[[dict], Any], *,
               tag: str = "cem", on_failure: Any = "refuse", verify: bool = True) -> Game:
    """The coalition game of one round's refit, from the log alone.

    Players are the round's valid score nodes; ``v(S) = value(refit fields)`` with the
    refit recomputed over the members in ``S`` (:func:`reevaluate_refit`).  ``value`` must
    return an int, a Fraction or a finite float (taken as its exact binary64 value).  A
    coalition the elite merge fails on (the empty one) has the value ``on_failure``, or
    raises when it is ``"refuse"``.

    This is the pin game of the refit.  It has **no closed form**; ``game.shapley()``
    enumerates (up to :data:`~jepadag.attribution.MAX_PLAYERS` players, ``ValueError``
    above) and :func:`jepadag.attribution.shapley_estimate` samples for larger rounds."""
    if not callable(value):
        raise TypeError("value must be callable")
    _, view, executor, _, previous = _refit_parts(log, run_id, round_index, tag, verify)
    failure = None if on_failure == "refuse" else Fraction(on_failure)

    def v(coalition: frozenset) -> Fraction:
        try:
            fields = executor.evaluate(view.evaluate(coalition).output, previous)
        except MergeError:
            if failure is None:
                raise
            return failure
        raw = value(fields)
        if isinstance(raw, bool) or not isinstance(raw, (int, float, Fraction)) \
                or (isinstance(raw, float) and not math.isfinite(raw)):
            raise TypeError(f"value must return a finite number, got {raw!r}")
        return Fraction(raw)

    game = Game(view.players, v, max_players=max(MAX_PLAYERS, len(view.players)))
    game.view = view  # type: ignore[attr-defined]
    game.semantics = "pin"  # type: ignore[attr-defined]
    return game


def seed_game(runner: Runner, run_id: str, value: Callable[[Any], Any], *, tag: str = "cem",
              **game_options: Any) -> CounterfactualGame:
    """The re-execution game whose players are the S1 seeds of a recorded CEM run.

    The layout is checked from the log first (:func:`check_layout`).  A seed that is not
    in the coalition is *removed* from the source run (``Absent.remove``): in the drop
    layout it drops out of round 0, in the slot layout its slot draws instead.  Every
    coalition is a verified counterfactual run; ``value(RunResult)`` is the caller's.
    ``game_options`` pass to :class:`~jepadag.games.CounterfactualGame` (which reuses
    unchanged nodes by default, so later rounds that an absent seed did not change cost no
    S2 call).  The game carries the checked record as ``game.layout``.  A seed that is
    also the ``init_from`` node is not a player (every draw descends from it).

    Exact for the recorded draws: every coalition uses the same address-keyed draws.  It
    says nothing about other run seeds unless ``seeds=`` is passed for an expected-value
    game."""
    layout = check_layout(runner.log, run_id, tag)
    graph = load_run(runner.log, run_id, verify=True)
    players = {}
    for key in layout["seeds"]:
        if key == layout.get("init_from"):
            continue  # the initial mean descends from it: it is not a removable player
        nid = graph.latest(key)
        if nid is None:
            raise CemLayoutError(f"the layout names seed {key!r}, which the run does not have")
        players[key] = Absent.remove(nid)
    if not players:
        raise CemLayoutError("the recorded CEM run has no seeds")
    game = CounterfactualGame(runner, run_id, players, value=value, **game_options)
    game.layout = layout  # type: ignore[attr-defined]
    return game


def far_seed_probe(game: CounterfactualGame, dummy: str) -> dict:
    """The layout contract probe for a far seed: is ``v({dummy}) == v(empty)``?

    Removing the dummy from the *full* seed set is not a sufficient probe (it can pass
    while the dummy is not a null player); the probe compares the two smallest coalitions
    instead, which is where a fresh draw displaced by the dummy shows.  Refuses
    (:class:`CemLayoutError`) when the recorded layout does not support the null-player
    claim (:func:`require_null_player_layout`).  Returns ``{"passes", "v_dummy",
    "v_empty", "layout"}``.  A pass is evidence for the recorded draws, not a proof for
    all seeds; the structural argument is in :func:`require_null_player_layout`."""
    layout = getattr(game, "layout", None)
    if not isinstance(layout, Mapping):
        raise CemLayoutError("the game carries no checked layout (build it with seed_game)")
    require_null_player_layout(layout)
    if dummy not in game.players:
        raise ValueError(f"{dummy!r} is not a seed of this game")
    v_dummy, v_empty = game([dummy]), game([])
    return {"passes": v_dummy == v_empty, "v_dummy": v_dummy, "v_empty": v_empty, "layout": dict(layout)}

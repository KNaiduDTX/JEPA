"""Merges that are not a single selection: top-k, combining and prefix acceptance.

A :class:`~jepadag.selectors.Selector` picks one candidate.  The merges here return
something else, and each of them is still a pure function with a declared identity:

* :class:`TopK` -- an *ordered set*: the ``k`` lowest-energy candidates, best first;
* :class:`WeightedMean` -- a *combination*: the weighted mean of the candidates' values
  (uniform, per-candidate weights, or Boltzmann weights ``exp(-E/T)`` as MPPI uses);
* :class:`EliteRefit` -- a *refit*: the mean and standard deviation of the ``k``
  lowest-energy candidates' values (the update step of the cross-entropy method);
* :class:`PrefixAccept` -- a *prefix*: the longest prefix of an ordered sequence whose
  energy stays under a bound (draft/verify acceptance).

Identity.  Every merge has a ``name``, canonical ``params`` and
``identity = sha256(canonical({"merge": name, "params": params, "version": VERSION}))``.
The hashed object uses the key ``"merge"`` where a selector uses ``"name"``, so a merge
identity never equals a selector identity.  As for the built-in selectors, the identity
covers name, params and the module-wide :data:`VERSION`, not the code.

Arithmetic contract.  Inputs are JSON numbers (``int``, finite ``float``) or
``Fraction``; a float is read as its exact binary64 value.  Rankings, sums, means,
variances and bound comparisons are computed in :class:`fractions.Fraction`, so they do
not depend on the platform or on the order in which candidates arrive.  Three steps are
not rational, and each has a declared rounding that is part of the params:

* a standard deviation is ``floor(sqrt(variance) * 10**std_digits) / 10**std_digits``
  (integer square root; a truncation, exact to ``std_digits`` decimal digits);
* Boltzmann weights are ``exp`` evaluated by :mod:`decimal` at 60 significant digits,
  round-half-even (``Decimal.exp`` is correctly rounded), then used as exact rationals;
* with ``number_format="float"`` every output number is the binary64 nearest to the exact
  rational (ties to even; CPython's ``int / int`` division is correctly rounded);
  ``number_format="fraction"`` writes the exact ``Fraction`` instead.

Ties.  Where a merge ranks candidates, equal energies are ordered by the declared
``tie_break`` (``"lowest_order"``: the candidate met first in natural id order wins;
``"highest_order"``: the last).  :class:`WeightedMean` is a symmetric function and
:class:`PrefixAccept` reads a declared order, so neither can tie; their ``tie_break`` is
the literal ``"none"``.

In a run and offline.  :class:`MergeExecutor` runs a merge as a node: validity filter
(the same :class:`~jepadag.hybrid.ValidityFilter` a phi uses), quorum, merge.  The node
output holds the merge's result fields plus ``"merge": {"merge": descriptor, "basis":
..., "validity": ...}``.  :class:`MergeView` folds a stored run, resolves the merge by its
logged identity and re-evaluates it over any coalition of its inputs with zero executor
calls; loading refuses (:class:`MergeReplayMismatch`) when the full re-evaluation does not
reproduce the logged output byte for byte.

Attribution.  :func:`merge_game` builds the coalition game of a stored merge node:
``v(S)`` is a caller-declared value of the merge output when only the inputs in ``S`` are
present.  The value is either a callable on the merge output, or ``item_values``: one
number per input, read through the merge (sum over the selected or accepted set, weighted
mean with the merge's own weights, mean over the elites).  The game re-evaluates the merge
over *recorded* outputs: it is the direct effect of removing merge inputs with everything
upstream held fixed (the "pin" game), and the report says so.  Shapley values are exact by
enumeration up to :data:`~jepadag.attribution.MAX_PLAYERS` players, exact by closed form
for the cases listed in :meth:`Merge.closed_form`, and otherwise only estimated
(:meth:`MergeGame.estimate`, the permutation sampler of
:func:`jepadag.attribution.shapley_estimate`).

Where no closed form exists.  There is none here for :class:`EliteRefit` (membership is a
rank statistic and the result is normalized by the number of elites present, then passed
through a square root), for :class:`WeightedMean` with non-uniform weights, for
:class:`PrefixAccept` in ``"sum"`` mode, for a merge with a quorum above 1, or for any
value given as a callable.  Those games are enumerated or estimated;
:meth:`MergeGame.shapley` with ``method="closed_form"`` raises :class:`NoClosedForm`
naming the reason.

Not guaranteed: that the value function means anything (it is the caller's, and is named,
not identified); that the pin game equals the effect of removing an upstream producer
(it does only when the players do not share ancestors, see
:meth:`MergeView.nested_players`); that an exact number is exact in the inputs' own
semantics (a float energy is taken at face value).

Standard library only.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import ROUND_HALF_EVEN, Context as _DecimalContext, Decimal, DivisionByZero, InvalidOperation, Overflow
from fractions import Fraction
from typing import Any, Callable, ClassVar, Iterable, Mapping, Sequence

from .activities import Context
from .attribution import MAX_PLAYERS, Game, ShapleyEstimate, check_axioms, shapley_estimate
from .attribution import shapley as _enumerate_shapley
from .canonical import canonical_dumps, decode
from .graph import Graph, NodeState
from .hybrid import PhiError, TooManyPlayers, ValidityFilter, ValidityReport
from .log import EventLog
from .runner import load_run, verify_run
from .selectors import (
    TIE_BREAKS,
    Candidate,
    EmptyCandidates,
    MalformedCandidate,
    SelectorError,
    canonical_json,
    natural_key,
    order_candidates,
    sha256_of,
)

__all__ = [
    "VERSION",
    "NUMBER_FORMATS",
    "MERGE_RESERVED_KEYS",
    "MergeError",
    "MergeReplayMismatch",
    "UnknownMerge",
    "MergeIdentityMismatch",
    "NoClosedForm",
    "merge_identity",
    "MergeResult",
    "Merge",
    "TopK",
    "WeightedMean",
    "EliteRefit",
    "PrefixAccept",
    "MERGE_TYPES",
    "register_merge_type",
    "merge_from_spec",
    "resolve_merge",
    "MergeEvaluation",
    "MergeExecutor",
    "MergeView",
    "reevaluate_merge",
    "MergeGame",
    "merge_game",
    "topk_closed_form",
    "prefix_closed_form",
    "uniform_mean_closed_form",
    "exact_number",
    "flatten_numbers",
    "rebuild_numbers",
    "encode_number",
    "sqrt_floor",
]

#: Version folded into every merge identity.  Bump it when the semantics of a built-in
#: merge change, so old logged identities refuse to resolve to new code.
VERSION = "1"

#: How output numbers are written (see the module docstring).
NUMBER_FORMATS = ("float", "fraction")

#: Output keys :class:`MergeExecutor` writes itself; a merge may not use them as fields.
MERGE_RESERVED_KEYS = ("merge",)

_ON_SHORT = ("all", "fail")


# --------------------------------------------------------------------------- errors


class MergeError(PhiError):
    """A merge node failed closed (terminal, never retried: a pure function cannot succeed
    on retry).  ``reason`` is a short code: ``"quorum_not_met"``, ``"no_candidates"``,
    ``"malformed_candidate"``, ``"too_few_candidates"``, ``"zero_weight"``,
    ``"std_undefined"``, ``"not_representable"``, or ``"<name>_mismatch"`` for node params
    that declare another policy.  It is a :class:`~jepadag.hybrid.PhiError`, so code that
    handles a failed phi handles a failed merge."""


class MergeReplayMismatch(RuntimeError):
    """Offline re-evaluation of a stored merge node does not reproduce its logged
    settlement; :meth:`MergeView.load` refuses instead of using it."""


class UnknownMerge(ValueError):
    """No merge type is registered under the requested name, or a node carries no merge
    descriptor."""


class MergeIdentityMismatch(ValueError):
    """A logged merge identity, name, params or version disagrees with the merge that
    would re-evaluate it; re-evaluation is refused."""


class NoClosedForm(ValueError):
    """A closed-form Shapley vector was requested for a game that has none here.  The
    message names the reason; the game can still be enumerated (small pools) or estimated."""


# ------------------------------------------------------------------ exact numbers


def exact_number(value: Any, what: str = "value") -> Fraction:
    """Return ``value`` as an exact :class:`~fractions.Fraction`.

    Accepts ``int``, finite ``float`` (its exact binary64 value, not a rounding of its
    decimal text) and ``Fraction``.  ``bool``, non-finite floats and every other type
    raise :class:`~jepadag.selectors.MalformedCandidate`."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise MalformedCandidate(f"{what}: expected a number, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise MalformedCandidate(f"{what}: non-finite value {value!r}")
    return Fraction(value)


def flatten_numbers(value: Any, what: str = "value") -> tuple[list[Fraction], Any]:
    """Flatten a number or an arbitrarily nested list of numbers.

    Returns ``(flat, shape)``: the numbers as exact Fractions in depth-first order and a
    ``shape`` that :func:`rebuild_numbers` uses to restore the nesting (``None`` for a
    scalar, a list of child shapes for a list).  Two values can be combined only when
    their shapes are equal.  Tuples are read as lists; anything that is not a number or a
    list raises :class:`~jepadag.selectors.MalformedCandidate`."""
    flat: list[Fraction] = []

    def walk(item: Any) -> Any:
        if isinstance(item, (list, tuple)):
            return [walk(child) for child in item]
        flat.append(exact_number(item, what))
        return None

    return flat, walk(value)


def rebuild_numbers(flat: Sequence[Any], shape: Any) -> Any:
    """Inverse of :func:`flatten_numbers`: nest ``flat`` according to ``shape``."""
    it = iter(flat)

    def build(node: Any) -> Any:
        if node is None:
            return next(it)
        return [build(child) for child in node]

    out = build(shape)
    for _ in it:
        raise ValueError("more numbers than the shape holds")
    return out


def encode_number(value: Fraction, number_format: str) -> Any:
    """Write an exact rational in the declared ``number_format``.

    ``"fraction"`` returns the Fraction itself (canonical JSON stores it through the
    ``fraction`` codec).  ``"float"`` returns the nearest binary64, ties to even; a value
    outside the binary64 range raises :class:`MergeError` (``"not_representable"``)."""
    if number_format == "fraction":
        return Fraction(value)
    try:
        return value.numerator / value.denominator
    except OverflowError:
        raise MergeError(f"{value} is outside the binary64 range", reason="not_representable") from None


def sqrt_floor(value: Fraction, digits: int) -> Fraction:
    """``floor(sqrt(value) * 10**digits) / 10**digits`` for ``value >= 0``, exactly.

    Computed with an integer square root, so the result is the same on every platform.
    It is a truncation: ``0 <= sqrt(value) - result < 10**-digits``."""
    if value < 0:
        raise ValueError("sqrt_floor needs a non-negative value")
    scale = 10 ** digits
    return Fraction(math.isqrt(value.numerator * scale * scale // value.denominator), scale)


def _decimal_context() -> _DecimalContext:
    """The fixed decimal context of the Boltzmann weights: 60 digits, half-even (the same
    settings :class:`~jepadag.selectors.EnergyWeightedVote` uses)."""
    return _DecimalContext(prec=60, rounding=ROUND_HALF_EVEN, Emax=999_999, Emin=-999_999,
                           traps=[InvalidOperation, DivisionByZero, Overflow])


def _field(value: Any, name: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value:
        raise TypeError(f"{name} must be a non-empty str, got {value!r}")
    if value in MERGE_RESERVED_KEYS:
        raise ValueError(f"{name} {value!r} collides with a reserved merge output key")
    return value


def _positive_int(value: Any, name: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")
    return value


def _param_number(value: Any, name: str, *, optional: bool = False) -> Any:
    """A numeric param: JSON number, kept as given (so the identity is canonical)."""
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _carry(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        raise TypeError("carry must be a sequence of field names or None, not a str")
    out = list(value)
    for name in out:
        if not isinstance(name, str) or not name:
            raise TypeError(f"carry entries must be non-empty str, got {name!r}")
    if len(set(out)) != len(out):
        raise ValueError(f"duplicate carry entries: {out}")
    return out


def _carried(candidate: Candidate, carry: Sequence[str] | None) -> dict:
    if carry is None:
        return dict(candidate.output)
    return {name: candidate.output[name] for name in carry if name in candidate.output}


def merge_identity(name: str, params: Mapping[str, Any], version: str = VERSION) -> str:
    """Identity of a merge: ``sha256(canonical({"merge": name, "params": params,
    "version": version}))`` (hex).  Two merges share an identity iff they have the same
    name, canonical params and version."""
    return sha256_of({"merge": name, "params": dict(params), "version": version})


# ----------------------------------------------------------------------- the base


@dataclass(frozen=True)
class MergeResult:
    """What a merge returns.

    ``output``   the result fields that go into the node output (JSON-safe);
    ``basis``    a JSON-safe record of why: ordered candidate ids, energies, the ranking,
                 flags such as ``cutoff_tie``;
    ``members``  the candidate ids the result is built from, in the merge's own order
                 (selected, elites, accepted, or every contributor);
    ``weights``  ``{member id: Fraction}``: the weight with which each member's item
                 value enters :meth:`item_value` (1 for a selected or accepted member, the
                 normalized weight for a weighted mean, ``1/len(elites)`` for a refit);
    ``exact``    exact intermediate results that are not logged (for example the
                 ``mean`` and ``std`` of a refit as Fractions before output rounding).
    """

    output: dict
    basis: dict
    members: tuple[str, ...]
    weights: Mapping[str, Fraction]
    exact: Mapping[str, Any] = field(default_factory=dict)

    def item_value(self, values: Mapping[str, Fraction]) -> Fraction:
        """``sum(weights[i] * values[i] for i in members)``: the declared item-value
        reading of this result (see :func:`merge_game`)."""
        return sum((self.weights[i] * values[i] for i in self.members), Fraction(0))


class Merge(ABC):
    """Base class of the pure, non-selecting merges.

    Subclasses set ``name`` and implement :meth:`_merge`.  Their ``__init__`` keyword
    arguments coincide with the keys of ``params``, so :func:`merge_from_spec` can rebuild
    a merge from a logged ``(name, params)``.

    Guaranteed: :meth:`merge` is a function of the candidates' ids and outputs only; it
    does not depend on the order in which they are passed (they are put in natural id
    order first) and never mutates them.  Not guaranteed: anything about a custom
    subclass's code (the identity covers name, params and :data:`VERSION` only).
    """

    name: ClassVar[str] = ""

    def __init__(self, params: Mapping[str, Any]) -> None:
        if not self.name:
            raise TypeError(f"{type(self).__name__} must define a non-empty class attribute 'name'")
        params = dict(params)
        canonical_json(params)
        self._params = params
        self._identity = merge_identity(self.name, params)

    @property
    def params(self) -> dict[str, Any]:
        """A copy of the canonical params."""
        return dict(self._params)

    @property
    def identity(self) -> str:
        """:func:`merge_identity` of this merge."""
        return self._identity

    @property
    def version(self) -> str:
        """The merge semantics version folded into the identity."""
        return VERSION

    @property
    def tie_break(self) -> str:
        """The declared tie-break (``"none"`` for a merge that cannot tie)."""
        return self._params.get("tie_break", "none")

    @property
    def required_fields(self) -> tuple[str, ...]:
        """Output fields a candidate must carry; :class:`MergeExecutor` adds them to the
        validity filter, so a contributor without them is excluded with a reason."""
        return ()

    def describe(self) -> dict[str, Any]:
        """JSON-safe descriptor: ``name``, ``params``, ``version``, ``identity``,
        ``tie_break``.  The identity is recomputable from the descriptor alone."""
        return {"name": self.name, "params": self.params, "version": VERSION,
                "identity": self._identity, "tie_break": self.tie_break}

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Merge) and type(other) is type(self) and other.identity == self.identity

    def __hash__(self) -> int:
        return hash(self._identity)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(f'{k}={v!r}' for k, v in self._params.items())})"

    def merge(self, candidates: Iterable[Candidate]) -> MergeResult:
        """Merge ``candidates``.  Pure.  Raises
        :class:`~jepadag.selectors.EmptyCandidates` for none,
        :class:`~jepadag.selectors.MalformedCandidate` for a candidate the merge cannot
        read, and :class:`MergeError` for a declared fail-closed outcome."""
        ordered = order_candidates(candidates)
        return self._merge(ordered)

    @abstractmethod
    def _merge(self, ordered: Sequence[Candidate]) -> MergeResult:
        """Merge candidates given in natural id order."""

    def closed_form(self, candidates: Iterable[Candidate],
                    values: Mapping[str, Any]) -> dict[str, Fraction] | None:
        """Exact Shapley values of the item-value game over ``candidates``, or ``None``.

        The game is ``v(S) = merge(S).item_value(values)`` with ``v(empty) = 0``.  A merge
        returns ``None`` when it has no closed form for its configuration;
        :meth:`no_closed_form_reason` then says why.  Closed forms exist here for
        :class:`TopK` (``on_short="all"``), :class:`WeightedMean` with uniform weights and
        :class:`PrefixAccept` in ``"each"`` mode."""
        return None

    def no_closed_form_reason(self) -> str:
        """Why :meth:`closed_form` returns ``None`` for this merge."""
        return f"merge {self.name!r} has no closed form"

    # ---- shared helpers -------------------------------------------------------

    def _energy(self, candidate: Candidate, energy_field: str) -> Fraction:
        if energy_field not in candidate.output:
            raise MalformedCandidate(f"{candidate.id}: missing {energy_field!r}")
        return exact_number(candidate.output[energy_field], f"{candidate.id}.{energy_field}")

    @staticmethod
    def _ranked(ordered: Sequence[Candidate], energies: Mapping[str, Fraction],
                tie_break: str) -> list[Candidate]:
        """Candidates by ascending energy; equal energies by the declared tie-break."""
        sign = 1 if tie_break == "lowest_order" else -1
        indexed = list(enumerate(ordered))
        indexed.sort(key=lambda pair: (energies[pair[1].id], sign * pair[0]))
        return [cand for _, cand in indexed]


def _check_tie_break(tie_break: Any) -> str:
    if tie_break not in TIE_BREAKS:
        raise ValueError(f"tie_break must be one of {TIE_BREAKS}, got {tie_break!r}")
    return tie_break


def _check_format(number_format: Any) -> str:
    if number_format not in NUMBER_FORMATS:
        raise ValueError(f"number_format must be one of {NUMBER_FORMATS}, got {number_format!r}")
    return number_format


def _exact_values(ids: Sequence[str], values: Mapping[str, Any]) -> dict[str, Fraction]:
    missing = [i for i in ids if i not in values]
    if missing:
        raise ValueError(f"no item value for {missing}")
    out: dict[str, Fraction] = {}
    for i in ids:
        value = values[i]
        if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
            raise TypeError(f"item value of {i!r} must be a number, got {value!r}")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"item value of {i!r} is not finite")
        out[i] = Fraction(value)
    return out


# ---------------------------------------------------------------------------- top-k


def topk_closed_form(ranked_ids: Sequence[str], values: Mapping[str, Fraction], k: int) -> dict[str, Fraction]:
    """Exact Shapley values of the top-k sum game, in ``O(n)`` rational operations.

    ``ranked_ids`` is the strict ranking (best first) and the game is ``v(S) = sum of
    values over the k best-ranked members of S`` (all of ``S`` when it has fewer than
    ``k``), ``v(empty) = 0``.  With ``r`` the number of players ranked ahead of a player
    (0 for the best):

    ``phi_i = u_i * min(1, k / (r_i + 1)) - k * sum_{j: r_j > r_i, r_j >= k} u_j / (r_j * (r_j + 1))``

    The first term is the chance that fewer than ``k`` better players precede ``i`` in a
    random order; the second charges ``i`` for each worse player ``j`` it pushes out of
    the top ``k``.  Holds only for a ranking that does not depend on the coalition."""
    n = len(ranked_ids)
    out: dict[str, Fraction] = {}
    tail = Fraction(0)  # k * sum over worse players j with r_j >= k of u_j / (r_j (r_j + 1))
    for r in range(n - 1, -1, -1):
        player = ranked_ids[r]
        own = values[player] * min(Fraction(1), Fraction(k, r + 1))
        out[player] = own - tail
        if r >= k:
            tail += Fraction(k, r * (r + 1)) * values[player]
    return {p: out[p] for p in ranked_ids}


class TopK(Merge):
    """The ``k`` lowest-energy candidates, as an ordered set (best first).

    Params: ``k`` (>= 1), ``energy_field``, ``tie_break`` (decides the order of equal
    energies, and so who is inside when the tie straddles the cut), ``on_short`` (fewer
    than ``k`` candidates: ``"all"`` returns them all, ``"fail"`` raises
    :class:`MergeError` ``"too_few_candidates"``) and ``carry`` (the output fields copied
    for each selected candidate; ``None`` copies the whole output).

    Output: ``selected`` (ids, best first), ``n_selected``, ``selected_outputs``
    (``{id: carried fields}``).  Basis: ``candidate_ids``, ``energies``, ``ranking`` (all
    ids, best first), ``selected``, ``cutoff_tie`` (the last selected and the first
    rejected candidate have equal energy, so the tie-break decided membership), ``short``.

    Energies are compared as exact rationals.  Item value: the sum of the selected
    candidates' item values.  Closed form: :func:`topk_closed_form` (``on_short="all"``).
    """

    name = "top_k"

    def __init__(self, k: int = 1, energy_field: str = "energy", tie_break: str = "lowest_order",
                 on_short: str = "all", carry: Sequence[str] | None = None) -> None:
        if on_short not in _ON_SHORT:
            raise ValueError(f"on_short must be one of {_ON_SHORT}, got {on_short!r}")
        super().__init__({"k": _positive_int(k, "k"), "energy_field": _field(energy_field, "energy_field"),
                          "tie_break": _check_tie_break(tie_break), "on_short": on_short,
                          "carry": _carry(carry)})

    @property
    def k(self) -> int:
        """How many candidates are selected."""
        return self._params["k"]

    @property
    def required_fields(self) -> tuple[str, ...]:
        return (self._params["energy_field"],)

    def rank(self, candidates: Iterable[Candidate]) -> list[Candidate]:
        """All candidates, best first (exact energies, declared tie-break)."""
        ordered = order_candidates(candidates)
        energies = {c.id: self._energy(c, self._params["energy_field"]) for c in ordered}
        return self._ranked(ordered, energies, self._params["tie_break"])

    def _merge(self, ordered: Sequence[Candidate]) -> MergeResult:
        p = self._params
        energies = {c.id: self._energy(c, p["energy_field"]) for c in ordered}
        ranked = self._ranked(ordered, energies, p["tie_break"])
        short = len(ranked) < p["k"]
        if short and p["on_short"] == "fail":
            raise MergeError(f"top-{p['k']} over {len(ranked)} candidate(s)", reason="too_few_candidates")
        chosen = ranked[: p["k"]]
        ids = [c.id for c in chosen]
        cutoff_tie = len(ranked) > len(chosen) and energies[chosen[-1].id] == energies[ranked[len(chosen)].id]
        output = {"selected": ids, "n_selected": len(ids),
                  "selected_outputs": {c.id: _carried(c, p["carry"]) for c in chosen}}
        basis = {"candidate_ids": [c.id for c in ordered],
                 "energies": {c.id: c.output[p["energy_field"]] for c in ordered},
                 "ranking": [c.id for c in ranked], "selected": ids,
                 "cutoff_tie": cutoff_tie, "short": short}
        return MergeResult(output, basis, tuple(ids), {i: Fraction(1) for i in ids})

    def closed_form(self, candidates, values):
        if self._params["on_short"] != "all":
            return None
        ranked = [c.id for c in self.rank(candidates)]
        return topk_closed_form(ranked, _exact_values(ranked, values), self._params["k"])

    def no_closed_form_reason(self) -> str:
        return "top_k with on_short='fail' fails closed on small coalitions, so its game is not the top-k sum game"


# -------------------------------------------------------------------- weighted mean


def uniform_mean_closed_form(ids: Sequence[str], values: Mapping[str, Fraction]) -> dict[str, Fraction]:
    """Exact Shapley values of the mean game ``v(S) = mean of values over S``,
    ``v(empty) = 0``:

    ``phi_i = (u_i + (u_i - mean of the others) * (H_n - 1)) / n``

    with ``H_n`` the n-th harmonic number (``phi = u`` for a single player)."""
    n = len(ids)
    if n == 0:
        return {}
    total = sum((values[i] for i in ids), Fraction(0))
    if n == 1:
        return {ids[0]: values[ids[0]]}
    harmonic = sum((Fraction(1, s) for s in range(2, n + 1)), Fraction(0))  # H_n - 1
    out = {}
    for i in ids:
        others = (total - values[i]) / (n - 1)
        out[i] = (values[i] + (values[i] - others) * harmonic) / n
    return out


class WeightedMean(Merge):
    """The weighted mean of the candidates' values.

    Params: ``value_field`` (a number or a nested list of numbers; all candidates must
    have the same nesting), ``weighting``:

    * ``"uniform"`` -- every candidate has weight 1;
    * ``"field"`` -- the weight is the candidate's ``weight_field`` (a number >= 0);
    * ``"boltzmann"`` -- ``exp(-(E - E_min) / temperature)`` with ``E`` the candidate's
      ``energy_field`` and ``E_min`` the lowest energy present (the MPPI weight; the shift
      by ``E_min`` only avoids underflow).  ``exp`` is evaluated by :mod:`decimal` at 60
      significant digits, half-even, so the weights are the same on every platform; they
      are 60-digit approximations of the real exponentials, used exactly from there on.

    and ``number_format``.  Output: ``<value_field>`` (the mean, same nesting) and
    ``n``.  Basis: ``candidate_ids``, ``weighting`` and ``weights`` (normalized, in
    ``number_format``).  A total weight of zero raises :class:`MergeError`
    ``"zero_weight"``.

    The mean is ``sum(w_i * x_i) / sum(w_i)`` in exact rationals: it does not depend on
    the order of the candidates.  ``tie_break`` is ``"none"`` (nothing is ranked).  Item
    value: the weighted mean of the item values with the same weights.  Closed form:
    :func:`uniform_mean_closed_form` for ``"uniform"`` only; none for the other
    weightings.
    """

    name = "weighted_mean"
    WEIGHTINGS = ("uniform", "field", "boltzmann")

    def __init__(self, value_field: str = "value", weighting: str = "uniform",
                 weight_field: str | None = None, energy_field: str | None = None,
                 temperature: float | None = None, number_format: str = "float") -> None:
        if weighting not in self.WEIGHTINGS:
            raise ValueError(f"weighting must be one of {self.WEIGHTINGS}, got {weighting!r}")
        weight_field = _field(weight_field, "weight_field", optional=True)
        energy_field = _field(energy_field, "energy_field", optional=True)
        temperature = _param_number(temperature, "temperature", optional=True)
        needs = {"uniform": (None, None, None), "field": (weight_field, None, None),
                 "boltzmann": (None, energy_field, temperature)}[weighting]
        if (weight_field, energy_field, temperature) != needs or (weighting == "field" and weight_field is None) \
                or (weighting == "boltzmann" and (energy_field is None or temperature is None)):
            raise ValueError(
                "weighting='uniform' takes no weight_field/energy_field/temperature; 'field' needs "
                "exactly weight_field; 'boltzmann' needs exactly energy_field and temperature")
        if temperature is not None and temperature <= 0:
            raise ValueError("temperature must be > 0")
        super().__init__({"value_field": _field(value_field, "value_field"), "weighting": weighting,
                          "weight_field": weight_field, "energy_field": energy_field,
                          "temperature": temperature, "number_format": _check_format(number_format)})

    @property
    def required_fields(self) -> tuple[str, ...]:
        p = self._params
        return tuple(f for f in (p["value_field"], p["weight_field"], p["energy_field"]) if f is not None)

    def weights(self, ordered: Sequence[Candidate]) -> dict[str, Fraction]:
        """Unnormalized exact weights of candidates given in natural order."""
        p = self._params
        if p["weighting"] == "uniform":
            return {c.id: Fraction(1) for c in ordered}
        if p["weighting"] == "field":
            out = {}
            for c in ordered:
                if p["weight_field"] not in c.output:
                    raise MalformedCandidate(f"{c.id}: missing {p['weight_field']!r}")
                w = exact_number(c.output[p["weight_field"]], f"{c.id}.{p['weight_field']}")
                if w < 0:
                    raise MalformedCandidate(f"{c.id}: negative weight {w}")
                out[c.id] = w
            return out
        energies = {c.id: self._energy(c, p["energy_field"]) for c in ordered}
        low = min(energies.values())
        temperature = Fraction(p["temperature"])
        ctx = _decimal_context()
        out = {}
        for c in ordered:
            exponent = -(energies[c.id] - low) / temperature
            as_decimal = ctx.divide(Decimal(exponent.numerator), Decimal(exponent.denominator))
            out[c.id] = Fraction(ctx.exp(as_decimal))
        return out

    def _merge(self, ordered: Sequence[Candidate]) -> MergeResult:
        p = self._params
        raw = self.weights(ordered)
        total = sum(raw.values(), Fraction(0))
        if total == 0:
            raise MergeError("the weights sum to zero", reason="zero_weight")
        weights = {i: w / total for i, w in raw.items()}
        shape: Any = None
        sums: list[Fraction] = []
        for index, c in enumerate(ordered):
            if p["value_field"] not in c.output:
                raise MalformedCandidate(f"{c.id}: missing {p['value_field']!r}")
            flat, this = flatten_numbers(c.output[p["value_field"]], f"{c.id}.{p['value_field']}")
            if index == 0:
                shape, sums = this, [Fraction(0)] * len(flat)
            elif this != shape:
                raise MalformedCandidate(f"{c.id}: {p['value_field']!r} has a different shape")
            w = weights[c.id]
            if w:
                sums = [s + w * x for s, x in zip(sums, flat)]
        fmt = p["number_format"]
        output = {p["value_field"]: rebuild_numbers([encode_number(s, fmt) for s in sums], shape),
                  "n": len(ordered)}
        basis = {"candidate_ids": [c.id for c in ordered], "weighting": p["weighting"],
                 "weights": {i: encode_number(w, fmt) for i, w in weights.items()}}
        return MergeResult(output, basis, tuple(c.id for c in ordered), weights,
                           {"mean": rebuild_numbers(sums, shape)})

    def closed_form(self, candidates, values):
        if self._params["weighting"] != "uniform":
            return None
        ids = [c.id for c in order_candidates(candidates)]
        return uniform_mean_closed_form(ids, _exact_values(ids, values))

    def no_closed_form_reason(self) -> str:
        return (f"weighted_mean with weighting={self._params['weighting']!r}: a ratio of two "
                "coalition-dependent sums with unequal weights has no closed form here")


# ---------------------------------------------------------------------- elite refit


class EliteRefit(Merge):
    """Refit a diagonal Gaussian to the ``k`` lowest-energy candidates.

    Params: ``k`` (>= 1), ``value_field`` (a number or nested list of numbers, same
    nesting for all), ``energy_field``, ``tie_break`` (order of equal energies, hence
    membership when a tie straddles the cut), ``on_short`` (``"all"``: refit on every
    candidate when fewer than ``k``; ``"fail"``: :class:`MergeError`
    ``"too_few_candidates"``), ``ddof`` (0: population variance, as INTACT's
    ``std(unbiased=False)``; 1: sample variance, which needs two elites or fails with
    ``"std_undefined"``), ``std_digits`` (the declared truncation of the square root),
    ``min_std`` / ``max_std`` (optional clamps, applied after the square root) and
    ``number_format``.

    Output: ``mean`` and ``std`` (same nesting as the values), ``elites`` (ids, best
    first), ``n_elites``.  Basis: ``candidate_ids``, ``energies``, ``elites``,
    ``cutoff_tie``, ``short``.

    Exactness: the mean and the variance are exact rationals of the exact input values;
    ``std = floor(sqrt(var) * 10**std_digits) / 10**std_digits`` (:func:`sqrt_floor`),
    then clamped, then written in ``number_format``.  The result is byte-identical for
    any arrival order of the candidates and on any platform.  It is *not* the
    floating-point result of ``torch.std``: the two agree to rounding only.

    Item value: the mean of the elites' item values.  **No closed form exists here**
    (:meth:`closed_form` returns ``None``): who is an elite depends on the coalition and
    the result is divided by the number of elites present.  The game is enumerated up to
    :data:`~jepadag.attribution.MAX_PLAYERS` players and estimated above.
    """

    name = "elite_refit"

    def __init__(self, k: int = 1, value_field: str = "value", energy_field: str = "energy",
                 tie_break: str = "lowest_order", on_short: str = "all", ddof: int = 0,
                 std_digits: int = 18, min_std: float | None = None, max_std: float | None = None,
                 number_format: str = "float") -> None:
        if on_short not in _ON_SHORT:
            raise ValueError(f"on_short must be one of {_ON_SHORT}, got {on_short!r}")
        if ddof not in (0, 1) or type(ddof) is not int:
            raise ValueError("ddof must be 0 or 1")
        if type(std_digits) is not int or not 0 <= std_digits <= 300:
            raise ValueError("std_digits must be an int in [0, 300]")
        min_std = _param_number(min_std, "min_std", optional=True)
        max_std = _param_number(max_std, "max_std", optional=True)
        if min_std is not None and min_std < 0:
            raise ValueError("min_std must be >= 0")
        if min_std is not None and max_std is not None and max_std < min_std:
            raise ValueError("max_std must be >= min_std")
        super().__init__({"k": _positive_int(k, "k"), "value_field": _field(value_field, "value_field"),
                          "energy_field": _field(energy_field, "energy_field"),
                          "tie_break": _check_tie_break(tie_break), "on_short": on_short, "ddof": ddof,
                          "std_digits": std_digits, "min_std": min_std, "max_std": max_std,
                          "number_format": _check_format(number_format)})

    @property
    def k(self) -> int:
        """How many elites the refit uses."""
        return self._params["k"]

    @property
    def required_fields(self) -> tuple[str, ...]:
        return (self._params["value_field"], self._params["energy_field"])

    def _merge(self, ordered: Sequence[Candidate]) -> MergeResult:
        p = self._params
        energies = {c.id: self._energy(c, p["energy_field"]) for c in ordered}
        ranked = self._ranked(ordered, energies, p["tie_break"])
        short = len(ranked) < p["k"]
        if short and p["on_short"] == "fail":
            raise MergeError(f"refit needs {p['k']} elites, got {len(ranked)} candidate(s)",
                             reason="too_few_candidates")
        elites = ranked[: p["k"]]
        n = len(elites)
        if n - p["ddof"] < 1:
            raise MergeError(f"std with ddof={p['ddof']} is undefined for {n} elite(s)", reason="std_undefined")
        shape: Any = None
        rows: list[list[Fraction]] = []
        for c in elites:
            if p["value_field"] not in c.output:
                raise MalformedCandidate(f"{c.id}: missing {p['value_field']!r}")
            flat, this = flatten_numbers(c.output[p["value_field"]], f"{c.id}.{p['value_field']}")
            if rows and this != shape:
                raise MalformedCandidate(f"{c.id}: {p['value_field']!r} has a different shape")
            shape = this
            rows.append(flat)
        mean = [sum(col, Fraction(0)) / n for col in zip(*rows)]
        low = None if p["min_std"] is None else Fraction(p["min_std"])
        high = None if p["max_std"] is None else Fraction(p["max_std"])
        std: list[Fraction] = []
        for m, col in zip(mean, zip(*rows)):
            variance = sum(((x - m) ** 2 for x in col), Fraction(0)) / (n - p["ddof"])
            s = sqrt_floor(variance, p["std_digits"])
            if low is not None and s < low:
                s = low
            if high is not None and s > high:
                s = high
            std.append(s)
        ids = [c.id for c in elites]
        fmt = p["number_format"]
        cutoff_tie = len(ranked) > n and energies[elites[-1].id] == energies[ranked[n].id]
        output = {"mean": rebuild_numbers([encode_number(m, fmt) for m in mean], shape),
                  "std": rebuild_numbers([encode_number(s, fmt) for s in std], shape),
                  "elites": ids, "n_elites": n}
        basis = {"candidate_ids": [c.id for c in ordered],
                 "energies": {c.id: c.output[p["energy_field"]] for c in ordered},
                 "elites": ids, "cutoff_tie": cutoff_tie, "short": short}
        return MergeResult(output, basis, tuple(ids), {i: Fraction(1, n) for i in ids},
                           {"mean": mean, "std": std, "shape": shape})

    def no_closed_form_reason(self) -> str:
        return ("elite_refit: elite membership is a rank statistic of the coalition and the result is "
                "normalized by the number of elites present; no closed form exists here")


# ------------------------------------------------------------------ prefix acceptance


def prefix_closed_form(ordered_ids: Sequence[str], accepts: Mapping[str, bool],
                       values: Mapping[str, Fraction], on_gap: str,
                       gap_before: Mapping[str, bool] | None = None) -> dict[str, Fraction]:
    """Exact Shapley values of the prefix-acceptance sum game in ``"each"`` mode.

    ``ordered_ids`` is the sequence, ``accepts[i]`` whether candidate ``i`` alone passes
    the bound, and the game is ``v(S) = sum of values over the accepted prefix of S``,
    ``v(empty) = 0``.

    ``on_gap="stop"`` (a missing position ends the prefix): with ``L`` the length of the
    grand coalition's accepted prefix, ``v`` is a sum of unanimity games and
    ``phi_i = sum_{j >= i, j < L} u_j / (j + 1)`` for the first ``L`` players, 0 for the
    rest.  ``gap_before[i]`` marks a candidate that a position gap of the grand coalition
    already cuts off.

    ``on_gap="close"`` (the sequence closes up): a candidate ``j`` is counted iff it is
    present and no *rejecting* candidate ahead of it is present.  With ``q_j`` rejecting
    candidates ahead of an accepting ``j``: ``j`` gets ``u_j / (q_j + 1)`` and each of
    those rejecting candidates loses ``u_j / (q_j * (q_j + 1))``."""
    out = {i: Fraction(0) for i in ordered_ids}
    if on_gap == "stop":
        prefix: list[str] = []
        for i in ordered_ids:
            if (gap_before or {}).get(i) or not accepts[i]:
                break
            prefix.append(i)
        tail = Fraction(0)
        for j in range(len(prefix) - 1, -1, -1):
            tail += values[prefix[j]] / (j + 1)
            out[prefix[j]] = tail
        return out
    rejecting: list[str] = []
    for j in ordered_ids:
        if not accepts[j]:
            rejecting.append(j)
            continue
        q = len(rejecting)
        out[j] += values[j] / (q + 1)
        for f in rejecting:
            out[f] -= values[j] / (q * (q + 1))
    return out


class PrefixAccept(Merge):
    """Accept the longest prefix of an ordered sequence whose energy stays under a bound.

    Params:

    * ``energy_field`` and ``bound`` -- the per-candidate energy and the bound;
    * ``inclusive`` -- ``True``: an energy equal to the bound is accepted (``<=``);
      ``False``: it is rejected (``<``).  The comparison is exact, so this is the whole
      boundary rule;
    * ``mode`` -- ``"each"``: every accepted candidate's own energy passes the bound;
      ``"sum"``: the running sum of the prefix's energies passes it;
    * ``position_field`` -- an integer output field that orders the sequence (unique per
      candidate); ``None`` orders by natural id order;
    * ``on_gap`` -- what a missing position does.  ``"close"``: nothing, the sequence is
      whatever candidates are present.  ``"stop"`` (needs ``position_field``): positions
      must run ``start, start+1, ...`` and the prefix ends at the first missing one, the
      right rule when each block continues the previous one;
    * ``start`` -- the first position under ``on_gap="stop"``;
    * ``carry`` -- the fields copied for each accepted candidate (``None``: all).

    Output: ``accepted`` (ids in sequence order), ``n_accepted``, ``stopped_by``
    (``"bound"``, ``"gap"`` or ``"end"``), ``stopped_at`` (the id that failed the bound,
    the missing position, or ``None``), ``accepted_outputs``.  An empty prefix is a valid
    result, not a failure.  Basis: ``candidate_ids`` (sequence order), ``energies``,
    ``positions`` (when ordered by a field) and, in ``"sum"`` mode, ``running_sums`` (the
    exact running sums, as Fractions).

    ``tie_break`` is ``"none"``: the order is declared, never decided by energy.  Item
    value: the sum of the accepted candidates' item values.  Closed form:
    :func:`prefix_closed_form` in ``"each"`` mode; none in ``"sum"`` mode (whether a
    candidate passes then depends on which earlier ones are present).

    Not guaranteed: that accepting a prefix preserves any distribution (a certificate for
    draft/verify exactness is a separate, open item).
    """

    name = "prefix_accept"
    MODES = ("each", "sum")
    ON_GAP = ("close", "stop")

    def __init__(self, energy_field: str = "energy", bound: float = 0.0, inclusive: bool = True,
                 mode: str = "each", position_field: str | None = None, on_gap: str = "close",
                 start: int = 0, carry: Sequence[str] | None = None) -> None:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        if on_gap not in self.ON_GAP:
            raise ValueError(f"on_gap must be one of {self.ON_GAP}, got {on_gap!r}")
        if type(inclusive) is not bool:
            raise TypeError("inclusive must be a bool")
        if type(start) is not int:
            raise TypeError("start must be an int")
        position_field = _field(position_field, "position_field", optional=True)
        if on_gap == "stop" and position_field is None:
            raise ValueError("on_gap='stop' needs a position_field: a gap is a missing position")
        super().__init__({"energy_field": _field(energy_field, "energy_field"),
                          "bound": _param_number(bound, "bound"), "inclusive": inclusive, "mode": mode,
                          "position_field": position_field, "on_gap": on_gap, "start": start,
                          "carry": _carry(carry)})

    @property
    def required_fields(self) -> tuple[str, ...]:
        p = self._params
        return tuple(f for f in (p["energy_field"], p["position_field"]) if f is not None)

    def sequence(self, ordered: Sequence[Candidate]) -> tuple[list[Candidate], dict[str, int] | None]:
        """Candidates in sequence order and, when ordered by a field, their positions."""
        field_name = self._params["position_field"]
        if field_name is None:
            return list(ordered), None
        positions: dict[str, int] = {}
        for c in ordered:
            value = c.output.get(field_name)
            if type(value) is not int:
                raise MalformedCandidate(f"{c.id}: {field_name!r} must be an int, got {value!r}")
            positions[c.id] = value
        if len(set(positions.values())) != len(positions):
            raise MalformedCandidate(f"duplicate {field_name!r} values: {sorted(positions.values())}")
        return sorted(ordered, key=lambda c: positions[c.id]), positions

    def _passes(self, energy: Fraction) -> bool:
        bound = Fraction(self._params["bound"])
        return energy <= bound if self._params["inclusive"] else energy < bound

    def _merge(self, ordered: Sequence[Candidate]) -> MergeResult:
        p = self._params
        sequence, positions = self.sequence(ordered)
        energies = {c.id: self._energy(c, p["energy_field"]) for c in sequence}
        accepted: list[Candidate] = []
        stopped_by, stopped_at = "end", None
        running = Fraction(0)
        sums: dict[str, Fraction] = {}
        expected = p["start"]
        for c in sequence:
            if p["on_gap"] == "stop" and positions is not None and positions[c.id] != expected:
                stopped_by, stopped_at = "gap", expected
                break
            running += energies[c.id]
            sums[c.id] = running
            if not self._passes(energies[c.id] if p["mode"] == "each" else running):
                stopped_by, stopped_at = "bound", c.id
                break
            accepted.append(c)
            expected += 1
        ids = [c.id for c in accepted]
        output = {"accepted": ids, "n_accepted": len(ids), "stopped_by": stopped_by,
                  "stopped_at": stopped_at,
                  "accepted_outputs": {c.id: _carried(c, p["carry"]) for c in accepted}}
        basis: dict[str, Any] = {"candidate_ids": [c.id for c in sequence],
                                 "energies": {c.id: c.output[p["energy_field"]] for c in sequence}}
        if positions is not None:
            basis["positions"] = {c.id: positions[c.id] for c in sequence}
        if p["mode"] == "sum":
            basis["running_sums"] = dict(sums)
        return MergeResult(output, basis, tuple(ids), {i: Fraction(1) for i in ids})

    def closed_form(self, candidates, values):
        p = self._params
        if p["mode"] != "each":
            return None
        sequence, positions = self.sequence(order_candidates(candidates))
        ids = [c.id for c in sequence]
        accepts = {c.id: self._passes(self._energy(c, p["energy_field"])) for c in sequence}
        gap_before = None
        if p["on_gap"] == "stop" and positions is not None:
            gap_before, expected, broken = {}, p["start"], False
            for i in ids:
                broken = broken or positions[i] != expected
                gap_before[i] = broken
                expected += 1
        return prefix_closed_form(ids, accepts, _exact_values(ids, values), p["on_gap"], gap_before)

    def no_closed_form_reason(self) -> str:
        return ("prefix_accept in 'sum' mode: whether a candidate passes the bound depends on which "
                "earlier candidates are present; no closed form exists here")


# ------------------------------------------------------------------------- registry

#: ``name -> class`` of the merge types :func:`merge_from_spec` can rebuild.
MERGE_TYPES: dict[str, type[Merge]] = {cls.name: cls for cls in (TopK, WeightedMean, EliteRefit, PrefixAccept)}
_BUILTIN_MERGES = frozenset(MERGE_TYPES)


def register_merge_type(cls: type[Merge], *, replace: bool = False) -> None:
    """Register a custom :class:`Merge` subclass under its ``name`` so logged merges of
    that type can be rebuilt.  Built-in names can never be replaced; a custom name only
    with ``replace=True``.  The identity does not cover the class's code: version the
    name when the behaviour changes."""
    if not (isinstance(cls, type) and issubclass(cls, Merge)) or not cls.name:
        raise TypeError("register_merge_type expects a Merge subclass with a non-empty name")
    if cls.name in _BUILTIN_MERGES:
        raise ValueError(f"built-in merge {cls.name!r} cannot be replaced")
    if cls.name in MERGE_TYPES and not replace:
        raise ValueError(f"merge type {cls.name!r} already registered (pass replace=True)")
    MERGE_TYPES[cls.name] = cls


def merge_from_spec(name: str, params: Mapping[str, Any], *, identity: str | None = None,
                    version: str | None = None) -> Merge:
    """Rebuild a merge from a logged ``(name, params)`` and verify it.

    The rebuilt merge's canonical params must equal ``params`` exactly, ``version`` (if
    given) must equal :data:`VERSION` and ``identity`` (if given) the rebuilt identity;
    otherwise :class:`MergeIdentityMismatch`.  Unknown names raise :class:`UnknownMerge`."""
    cls = MERGE_TYPES.get(name)
    if cls is None:
        raise UnknownMerge(f"no merge type named {name!r}")
    if version is not None and version != VERSION:
        raise MergeIdentityMismatch(f"logged merge version {version!r} != current version {VERSION!r}")
    try:
        merge = cls(**dict(params))
    except (TypeError, ValueError) as exc:
        raise MergeIdentityMismatch(f"cannot rebuild {name!r} from {dict(params)!r}: {exc}") from exc
    if canonical_json(merge.params) != canonical_json(dict(params)):
        raise MergeIdentityMismatch(f"rebuilt params {merge.params!r} differ from logged {dict(params)!r}")
    if identity is not None and identity != merge.identity:
        raise MergeIdentityMismatch(f"logged identity {identity} != rebuilt identity {merge.identity}")
    return merge


def resolve_merge(descriptor: Any) -> Merge:
    """Resolve a logged merge descriptor (``Merge.describe()``) to a merge, checking that
    the rebuilt merge reproduces the descriptor byte for byte."""
    if not isinstance(descriptor, Mapping):
        raise UnknownMerge("the node carries no merge descriptor")
    try:
        identity, name, params, version = (descriptor["identity"], descriptor["name"],
                                           descriptor["params"], descriptor["version"])
    except KeyError as exc:
        raise MergeIdentityMismatch(f"merge descriptor lacks {exc}") from None
    merge = merge_from_spec(name, params, identity=identity, version=version)
    if canonical_dumps(merge.describe()) != canonical_dumps(dict(descriptor)):
        raise MergeIdentityMismatch("resolved merge does not reproduce the logged descriptor")
    return merge


# ------------------------------------------------------------------------- executor


@dataclass(frozen=True)
class MergeEvaluation:
    """One merge evaluation: the :class:`MergeResult`, the validity report it was applied
    after, and the node output built from them."""

    result: MergeResult
    validity: ValidityReport
    output: dict


class MergeExecutor:
    """A pure merge node: validity filter, quorum, then a :class:`Merge`.

    ``executor(ctx) -> dict`` with output::

        {**merge result fields,                       # e.g. "selected", "mean", "accepted"
         "merge": {"merge": merge.describe(),         # name, params, version, identity, tie_break
                   "basis": result.basis,
                   "validity": {"filter", "min_valid", "inputs", "valid", "excluded",
                                "n_valid", "n_excluded"}}}

    Contract:
      * The validity filter applied (and logged) is ``validity`` extended to require the
        merge's own fields; with ``validity=None`` it is those fields plus the
        ``"timed_out"`` flag.  A contributor that fails it is excluded with a reason and
        the merge runs over the rest.  A contributor that passes the filter but that the
        merge cannot read (for example a non-numeric energy) fails the whole node; list
        such fields in ``finite_fields`` to exclude instead.
      * Candidates are the valid inputs; the merge puts them in natural id order.
      * Fewer than ``min_valid`` (>= 1) valid contributors, a merge error, or node params
        that declare another merge, filter or quorum raise :class:`MergeError` (terminal).
      * Pure: the output depends only on the inputs, so replay, counterfactual replay and
        offline re-evaluation reproduce it byte for byte.

    Declare the node with ``allow_failed_inputs=True`` so failed or removed contributors
    reach the filter instead of blocking the merge, and put :attr:`node_params` into the
    node's params so the policy is logged and checked before the merge runs.
    """

    def __init__(self, merge: Merge, validity: ValidityFilter | None = None, *, min_valid: int = 1) -> None:
        if not isinstance(merge, Merge):
            raise TypeError(f"merge must be a Merge, got {type(merge).__name__}")
        if validity is None:
            validity = ValidityFilter(timeout_field="timed_out")
        if not isinstance(validity, ValidityFilter):
            raise TypeError("validity must be a ValidityFilter")
        if merge.required_fields:
            validity = validity.requiring(*merge.required_fields)
        if type(min_valid) is not int or min_valid < 1:
            raise ValueError("min_valid must be an int >= 1")
        self.merge_policy = merge
        self.validity = validity
        self.min_valid = min_valid

    @property
    def node_params(self) -> dict:
        """The policy descriptor to log in the node's params:
        ``{"merge": ..., "validity": ..., "min_valid": ...}``."""
        return {"merge": self.merge_policy.describe(), "validity": self.validity.to_dict(),
                "min_valid": self.min_valid}

    def describe(self) -> dict:
        """Executor identity logged in ``RUN_STARTED``: the policy descriptor."""
        return {"executor": "jepadag.merges.MergeExecutor", **self.node_params}

    def __repr__(self) -> str:
        return f"MergeExecutor({self.merge_policy!r}, {self.validity!r}, min_valid={self.min_valid})"

    def evaluate(self, inputs: Mapping[str, Any]) -> MergeEvaluation:
        """Apply the filter, the quorum and the merge to ``inputs`` (``{input id: output
        or failed-input record}``).  Pure; raises :class:`MergeError`."""
        report = self.validity.partition(inputs)
        if report.n_valid < self.min_valid:
            raise MergeError(
                f"merge has {report.n_valid} valid contributor(s), quorum is {self.min_valid}; "
                f"excluded: {dict(report.excluded)}", reason="quorum_not_met")
        candidates = [Candidate(cid, dict(inputs[cid])) for cid in report.valid]
        try:
            result = self.merge_policy.merge(candidates)
        except MergeError:
            raise
        except EmptyCandidates as exc:
            raise MergeError(f"merge has no candidates: {exc}", reason="no_candidates") from exc
        except SelectorError as exc:
            raise MergeError(f"merge candidate rejected: {exc}", reason="malformed_candidate") from exc
        clash = sorted(set(result.output) & set(MERGE_RESERVED_KEYS))
        if clash:
            raise MergeError(f"merge output uses reserved keys {clash}", reason="malformed_candidate")
        output = dict(result.output)
        output["merge"] = {
            "merge": self.merge_policy.describe(),
            "basis": result.basis,
            "validity": {"filter": self.validity.to_dict(), "min_valid": self.min_valid, **report.to_dict()},
        }
        return MergeEvaluation(result, report, output)

    def merge(self, inputs: Mapping[str, Any]) -> dict:
        """The node output for ``inputs`` (see :meth:`evaluate`)."""
        return self.evaluate(inputs).output

    def check_params(self, params: Mapping[str, Any], node_id: str = "?") -> None:
        """Refuse (:class:`MergeError`) when ``params`` declare another merge, filter or
        quorum than this executor applies.  Absent declarations are not checked."""
        expected = self.node_params
        for name in ("merge", "validity", "min_valid"):
            if name in params and canonical_dumps(params[name]) != canonical_dumps(expected[name]):
                raise MergeError(
                    f"merge node {node_id} declares {name} {params[name]!r}, but the executor applies "
                    f"{expected[name]!r}", reason=f"{name}_mismatch")

    def __call__(self, ctx: Context) -> dict:
        """Executor entry point: check the declared policy, then merge the inputs."""
        self.check_params(ctx.params, ctx.node_id)
        return self.merge(ctx.inputs)


# ------------------------------------------------------------------- offline view


class MergeView:
    """A stored merge node prepared for pure re-evaluation (zero executor calls).

    Build with :meth:`load`.  ``graph`` is the folded run, ``executor`` a
    :class:`MergeExecutor` rebuilt from the logged policy, ``report`` the validity
    partition of the full input set (``players`` are its valid ids), ``full`` the
    full-input evaluation or ``None`` when the logged node failed closed (``full_error``
    then holds the reproduced :class:`MergeError`).  ``evaluations`` counts merges
    computed through the view.
    """

    def __init__(self, run_id: str, node_id: str, graph: Graph, executor: MergeExecutor) -> None:
        self.run_id = run_id
        self.node_id = node_id
        self.graph = graph
        self.executor = executor
        self._inputs_full = graph.inputs_of(node_id)
        self.report = executor.validity.partition(self._inputs_full)
        self.full: MergeEvaluation | None = None
        self.full_error: MergeError | None = None
        self.evaluations = 1
        try:
            self.full = executor.evaluate(self._inputs_full)
        except MergeError as exc:
            self.full_error = exc

    @classmethod
    def load(cls, log: EventLog, run_id: str, node_id: str, *, verify: bool = True) -> "MergeView":
        """Fold ``run_id`` and prepare ``node_id`` for re-evaluation.

        The hash chain is always verified; with ``verify`` the run's strict replay check
        must pass too.  The merge descriptor is read from the node's params and/or its
        logged output (they must agree) and resolved by identity
        (:class:`UnknownMerge`, :class:`MergeIdentityMismatch`).  Raises
        :class:`MergeReplayMismatch` when re-evaluating the full input set does not
        reproduce the logged settlement byte for byte (or, for a failed node, its reason).
        """
        graph = load_run(log, run_id, verify=True)
        if verify:
            verify_run(log, run_id, strict=True)
        rec = graph.nodes.get(node_id)
        if rec is None:
            raise ValueError(f"run {run_id!r} has no node {node_id!r}")
        params = decode(rec.params)
        logged: dict = {}
        if rec.state == NodeState.COMPLETED and isinstance(rec.output, dict) \
                and isinstance(rec.output.get("merge"), dict):
            logged = decode(rec.output["merge"])
        logged_validity = logged.get("validity") if isinstance(logged.get("validity"), dict) else {}

        def pick(name: str, declared: Any, recorded: Any) -> Any:
            if declared is not None and recorded is not None \
                    and canonical_dumps(declared) != canonical_dumps(recorded):
                raise MergeIdentityMismatch(f"node params and logged output disagree on {name}")
            return declared if declared is not None else recorded

        descriptor = pick("merge", params.get("merge"), logged.get("merge"))
        validity = pick("validity", params.get("validity"), logged_validity.get("filter"))
        min_valid = pick("min_valid", params.get("min_valid"), logged_validity.get("min_valid"))
        if descriptor is None:
            raise UnknownMerge(f"node {node_id} carries no merge descriptor in params or output")
        if validity is None or min_valid is None:
            raise ValueError(f"node {node_id} carries no validity filter / quorum in params or output")
        executor = MergeExecutor(resolve_merge(descriptor), ValidityFilter.from_dict(validity),
                                 min_valid=min_valid)
        if canonical_dumps(executor.validity.to_dict()) != canonical_dumps(validity):
            raise MergeIdentityMismatch("the logged validity filter does not require the merge's fields")
        view = cls(run_id, node_id, graph, executor)
        if rec.state == NodeState.COMPLETED:
            if view.full is None:
                raise MergeReplayMismatch(
                    f"logged merge {node_id} completed but re-evaluation fails: {view.full_error}")
            if canonical_dumps(view.full.output) != canonical_dumps(decode(rec.output)):
                raise MergeReplayMismatch(f"re-evaluated merge {node_id} output differs from the log")
        elif rec.state == NodeState.FAILED:
            logged_reason = (rec.error or {}).get("reason")
            if view.full_error is None or view.full_error.reason != logged_reason:
                raise MergeReplayMismatch(
                    f"logged merge {node_id} failed with {logged_reason!r}; re-evaluation gives "
                    f"{'success' if view.full_error is None else view.full_error.reason!r}")
        else:
            raise MergeReplayMismatch(f"node {node_id} is not settled ({rec.state})")
        return view

    @property
    def merge(self) -> Merge:
        """The resolved merge."""
        return self.executor.merge_policy

    @property
    def inputs(self) -> tuple[str, ...]:
        """All input ids in declared order."""
        return tuple(self._inputs_full)

    @property
    def players(self) -> tuple[str, ...]:
        """The valid contributors (natural order): the players of the merge game."""
        return self.report.valid

    @property
    def excluded(self) -> dict[str, str]:
        """``{input id: reason}`` of the excluded inputs."""
        return dict(self.report.excluded)

    def candidates(self, coalition: Iterable[str] | None = None) -> list[Candidate]:
        """The valid contributors (restricted to ``coalition``) as candidates."""
        members = set(self.players) if coalition is None else set(coalition)
        return [Candidate(cid, dict(self._inputs_full[cid])) for cid in self.players if cid in members]

    def evaluate(self, coalition: Iterable[str] | None = None) -> MergeEvaluation:
        """Re-evaluate the merge with only the inputs in ``coalition`` present (``None``:
        all).  Absent inputs are omitted, as a counterfactual removal followed by the
        validity filter leaves them.  Pure; raises :class:`MergeError` when the merge
        fails closed on that coalition."""
        if coalition is None:
            inputs = self._inputs_full
        else:
            if isinstance(coalition, str):
                raise TypeError("coalition must be a collection of input ids, not a str")
            members = frozenset(coalition)
            unknown = members.difference(self._inputs_full)
            if unknown:
                raise ValueError(f"not inputs of {self.node_id}: {sorted(unknown, key=natural_key)}")
            inputs = {cid: out for cid, out in self._inputs_full.items() if cid in members}
        self.evaluations += 1
        return self.executor.evaluate(inputs)

    def nested_players(self) -> list[tuple[str, str]]:
        """Pairs ``(a, b)`` of players where ``a`` is an ancestor of ``b``.  When the list
        is non-empty the pin game is certainly not the game of removing producers: removing
        ``a`` in a real run would also change ``b``.  An empty list does not prove the
        opposite (players may still share an upstream ancestor)."""
        players = set(self.players)
        out = []
        for b in self.players:
            for a in sorted(self.graph.ancestors(b) & players, key=natural_key):
                out.append((a, b))
        return out


def reevaluate_merge(log: EventLog, run_id: str, node_id: str,
                     coalition: Iterable[str] | None = None, *, verify: bool = True) -> MergeEvaluation:
    """Re-evaluate a stored merge node over ``coalition`` (``None``: all its inputs) from
    the log alone, with zero executor calls (see :class:`MergeView`)."""
    view = MergeView.load(log, run_id, node_id, verify=verify)
    if coalition is None:
        if view.full is None:
            raise view.full_error  # type: ignore[misc]
        return view.full
    return view.evaluate(coalition)


# ----------------------------------------------------------------------------- game


def _game_number(value: Any, what: str) -> Fraction:
    if isinstance(value, bool):
        return Fraction(int(value))
    if isinstance(value, (int, Fraction)):
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{what} is not finite: {value!r}")
        return Fraction(value)
    raise TypeError(f"{what} must be an int, Fraction or float, got {type(value).__name__}: {value!r}")


class MergeGame(Game):
    """The coalition game of a stored merge node (see :func:`merge_game`).

    ``v(S)`` re-evaluates the merge with only the inputs in ``S`` present and values the
    result: ``value(node output)`` for a callable, or the merge's item-value reading of
    ``item_values``.  A float value is converted to its exact binary64 rational
    (``float_values`` is then True: the game is exact for those floats, not for the reals
    they approximate).  A coalition on which the merge fails closed (empty, below quorum,
    too few candidates) has the declared ``on_failure`` value, or raises
    :class:`MergeError` when ``on_failure="refuse"``.

    ``semantics`` is always ``"pin"``: recorded outputs are held fixed.  Zero executor
    calls are made; ``view.evaluations`` counts the merges computed.
    """

    def __init__(self, view: MergeView, value: Callable[[dict], Any] | None = None, *,
                 item_values: Mapping[str, Any] | None = None, on_failure: Any = None,
                 players: Iterable[str] | None = None) -> None:
        if (value is None) == (item_values is None):
            raise ValueError("pass exactly one of value= (a callable on the merge output) or item_values=")
        if value is not None and not callable(value):
            raise TypeError("value must be callable")
        ids = tuple(view.players) if players is None else tuple(sorted(players, key=natural_key))
        unknown = [i for i in ids if i not in view.players]
        if unknown:
            raise ValueError(f"not valid contributors of {view.node_id}: {unknown}")
        fixed = frozenset(view.players) - frozenset(ids)
        if on_failure is None:
            on_failure = 0 if item_values is not None else "refuse"
        failure: Fraction | None = None
        if not (isinstance(on_failure, str) and on_failure == "refuse"):
            failure = _game_number(on_failure, "on_failure")
        self.view = view
        self.value_name = "item_values" if value is None else getattr(value, "__qualname__", repr(value))
        self.item_values = None if item_values is None else _exact_values(view.players, item_values)
        self.on_failure = failure
        self.fixed = tuple(sorted(fixed, key=natural_key))
        self.semantics = "pin"
        self.float_values = False
        self.failed_coalitions = 0
        game = self

        def v(coalition: frozenset) -> Fraction:
            try:
                evaluation = view.evaluate(coalition | fixed)
            except MergeError:
                if failure is None:
                    raise
                game.failed_coalitions += 1
                return failure
            if game.item_values is not None:
                return evaluation.result.item_value(game.item_values)
            raw = value(evaluation.output)  # type: ignore[misc]
            if isinstance(raw, float):
                game.float_values = True
            return _game_number(raw, "value of the merge output")

        super().__init__(ids, v, max_players=max(MAX_PLAYERS, len(ids)))

    @property
    def merge(self) -> Merge:
        """The resolved merge."""
        return self.view.merge

    def _closed_form_blocker(self) -> str | None:
        if self.item_values is None:
            return "the value is a callable on the merge output, about which nothing is known"
        if self.fixed:
            return "some contributors are fixed (not players)"
        if self.view.executor.min_valid != 1:
            return f"the quorum is {self.view.executor.min_valid}, so small coalitions fail closed"
        if self.on_failure != 0:
            return "the declared value of a failed (empty) coalition is not 0"
        return None

    def closed_form(self) -> dict[str, Fraction] | None:
        """Exact Shapley values by the merge's closed form, or ``None`` when none applies
        (:meth:`closed_form_reason` says why).  Used only for an ``item_values`` game with
        quorum 1, no fixed contributors and ``on_failure=0``."""
        if not self.players or self._closed_form_blocker() is not None:
            return None
        phi = self.merge.closed_form(self.view.candidates(self.players), self.item_values)
        return None if phi is None else {p: phi[p] for p in self.players}

    def closed_form_reason(self) -> str | None:
        """Why no closed form applies (``None`` when one does)."""
        blocker = self._closed_form_blocker()
        if blocker is not None:
            return blocker
        if self.closed_form() is None:
            return self.merge.no_closed_form_reason()
        return None

    def _resolve(self, method: str) -> tuple[str, dict[str, Fraction]]:
        if method not in ("auto", "enumerate", "closed_form"):
            raise ValueError(f"method must be 'auto', 'enumerate' or 'closed_form', got {method!r}")
        if method != "enumerate":
            phi = self.closed_form()
            if phi is not None:
                return "closed_form", phi
            if method == "closed_form":
                raise NoClosedForm(f"no closed form for merge node {self.view.node_id}: "
                                   f"{self.closed_form_reason()}")
        n = len(self.players)
        if n > MAX_PLAYERS:
            raise TooManyPlayers(
                f"merge node {self.view.node_id} has {n} players: exact Shapley by enumeration needs "
                f"2^{n} merges (limit {MAX_PLAYERS}) and no closed form applies "
                f"({self.closed_form_reason()}).  Use MergeGame.estimate(n_permutations, seed, ...) "
                f"for a sampled estimate with an interval.")
        return "enumerate", _enumerate_shapley(self.players, self, max_players=MAX_PLAYERS)

    def shapley(self, method: str = "auto") -> dict[str, Fraction]:  # type: ignore[override]
        """Exact Shapley values (Fractions, players order).

        ``"auto"`` uses the closed form when one applies (any player count), otherwise
        enumerates all ``2^n`` coalitions for ``n <= MAX_PLAYERS``, otherwise raises
        :class:`~jepadag.hybrid.TooManyPlayers`.  ``"enumerate"`` forces enumeration;
        ``"closed_form"`` raises :class:`NoClosedForm` when none applies.  Both routes are
        exact and return equal vectors."""
        return self._resolve(method)[1]

    def estimate(self, n_permutations: int, seed: int, **kwargs: Any) -> ShapleyEstimate:
        """A sampled *estimate* of the Shapley values for any player count
        (:func:`jepadag.attribution.shapley_estimate`; ``antithetic``, ``marginal_range``
        and ``confidence`` pass through).  It is an estimate with an interval, not the
        Shapley vector.  Costs ``1 + n * n_permutations`` merges and zero executor calls."""
        return shapley_estimate(self, n_permutations, seed=seed, **kwargs)

    def axioms(self, phi: Mapping[Any, Fraction] | None = None) -> dict[str, Any]:
        """Enumerative axiom report; :class:`~jepadag.hybrid.TooManyPlayers` above the limit."""
        if len(self.players) > MAX_PLAYERS:
            raise TooManyPlayers(f"the axiom checks enumerate 2^{len(self.players)} coalitions")
        return check_axioms(self.players, self, phi, max_players=MAX_PLAYERS)

    def report(self, method: str = "auto") -> dict[str, Any]:
        """Attribution report: ``run_id``, ``node_id``, ``merge`` (descriptor), ``players``,
        ``n_valid`` / ``n_excluded`` / ``excluded``, ``fixed``, ``value`` (its name),
        ``semantics`` (``"pin"``), ``nested_players``, ``method`` (``"closed_form"`` or
        ``"enumerate"``), ``closed_form_reason`` (why none applied, else ``None``),
        ``shapley``, ``grand``, ``empty``, ``efficiency`` (the values sum to
        ``grand - empty``), ``float_values``, ``failed_coalitions`` and ``evaluations``."""
        used, phi = self._resolve(method)
        grand, empty = self(self.players), self(())
        return {
            "run_id": self.view.run_id, "node_id": self.view.node_id, "merge": self.merge.describe(),
            "players": list(self.players), "n_valid": self.view.report.n_valid,
            "n_excluded": self.view.report.n_excluded, "excluded": self.view.excluded,
            "fixed": list(self.fixed), "value": self.value_name, "semantics": self.semantics,
            "nested_players": self.view.nested_players(), "method": used,
            "closed_form_reason": self.closed_form_reason(), "shapley": phi, "grand": grand,
            "empty": empty, "efficiency": sum(phi.values(), Fraction(0)) == grand - empty,
            "float_values": self.float_values, "failed_coalitions": self.failed_coalitions,
            "evaluations": self.view.evaluations,
        }


def merge_game(log: EventLog, run_id: str, node_id: str, value: Callable[[dict], Any] | None = None, *,
               item_values: Mapping[str, Any] | None = None, on_failure: Any = None,
               players: Iterable[str] | None = None, verify: bool = True) -> MergeGame:
    """The coalition game of a stored merge node, from the log alone.

    Players are the node's valid contributors (or the subset ``players``; the others are
    then always present).  ``v(S)`` is the caller-declared value of the merge output when
    only the players in ``S`` are present:

    * ``value`` -- a callable ``value(node output) -> number``.  Nothing is assumed about
      it, so no closed form applies; ``on_failure`` (the value of a coalition on which the
      merge fails closed, the empty one included) defaults to ``"refuse"``;
    * ``item_values`` -- ``{input id: number}``, read through the merge: the sum over the
      selected (:class:`TopK`) or accepted (:class:`PrefixAccept`) set, the weighted mean
      with the merge's weights (:class:`WeightedMean`), the mean over the elites
      (:class:`EliteRefit`).  ``on_failure`` defaults to 0.

    The run is verified first (hash chain, strict replay unless ``verify=False``) and the
    merge is resolved by its logged identity.  No executor is called.  See
    :class:`MergeGame` for exact, closed-form and estimated attribution."""
    view = MergeView.load(log, run_id, node_id, verify=verify)
    return MergeGame(view, value, item_values=item_values, on_failure=on_failure, players=players)

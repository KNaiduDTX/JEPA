"""Pure phi-merge selectors with content-addressed identity (invariant J6).

A *selector* is the merge policy of a phi node: a pure, deterministic function from a
set of competing candidate outputs to one chosen candidate plus a JSON-safe *basis*
that records why it was chosen.  Every selector here has

* ``name``      -- a stable string naming the policy;
* ``params``    -- a flat dict of JSON primitives (the declared tie-break included);
* ``identity``  -- ``sha256(canonical({"name", "params", "version"}))`` (hex), so a logged
  phi decision can be re-evaluated later only by the *same* policy (see
  :class:`SelectorRegistry`);
* ``tie_break`` -- an explicit, declared rule: ``"lowest_order"`` (default) or
  ``"highest_order"``.

Candidate order is never the lexicographic order of ids.  Candidates are ordered by
their ``order_key`` when given, otherwise by :func:`natural_key` of their id, so
``solver_2`` precedes ``solver_10`` (DYNDAG sorts id strings, which inverts this).

Arithmetic contract: every comparison that decides a winner is exact.  Score and
energy sums use :class:`fractions.Fraction` over the exact binary64 values, margins
are compared in exact rational arithmetic (``E_alt < E_anchor - margin`` is evaluated
without rounding), and the Boltzmann weights of :class:`EnergyWeightedVote` are computed
with :mod:`decimal` at fixed precision (``Decimal.exp`` is correctly rounded), so the
same inputs give the same winner on every platform.

This module is standard-library only and imports no other jepadag module.  Identity
hashing is implemented locally (canonical JSON: ``sort_keys``, compact separators,
``ensure_ascii=True``, ``allow_nan=False``), matching ``jepadag.canonical`` on plain JSON.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import ROUND_HALF_EVEN, Context, Decimal, DivisionByZero, InvalidOperation, Overflow
from fractions import Fraction
from typing import Any, Callable, ClassVar, Iterable, Iterator, Mapping, Sequence

__all__ = [
    "VERSION",
    "TIE_BREAKS",
    "SelectorError",
    "MalformedCandidate",
    "EmptyCandidates",
    "UnknownSelector",
    "SelectorIdentityMismatch",
    "natural_key",
    "canonical_json",
    "sha256_of",
    "selector_identity",
    "register_normalizer",
    "get_normalizer",
    "normalizer_names",
    "Candidate",
    "Selection",
    "order_candidates",
    "candidates_from_outputs",
    "Selector",
    "MajorityVote",
    "EnergyTieBreakMajority",
    "ArgminEnergy",
    "EnergyAnchored",
    "EnergyWeightedVote",
    "GreedyAnchored",
    "SELECTOR_TYPES",
    "register_selector_type",
    "selector_from_spec",
    "SelectorRegistry",
]

#: Version folded into every selector identity.  Bump it when the semantics of any
#: built-in selector change, so old logged identities refuse to resolve to new code.
VERSION = "1"

#: The declared tie-break rules every selector supports.
TIE_BREAKS = ("lowest_order", "highest_order")


# --------------------------------------------------------------------------- errors


class SelectorError(ValueError):
    """Base class for every selector failure (all are fail-closed)."""


class MalformedCandidate(SelectorError):
    """A candidate cannot be merged: missing/null answer key, missing or non-finite
    energy, non-numeric score, duplicate id, ambiguous anchors, or a non-mapping output."""


class EmptyCandidates(SelectorError):
    """A selector was asked to choose among zero candidates (degenerate phi input)."""


class UnknownSelector(SelectorError):
    """No selector (or selector type) is registered under the requested identity/name."""


class SelectorIdentityMismatch(SelectorError):
    """A logged selector identity, name, params or version disagrees with the selector
    that would be used to re-evaluate it; re-evaluation is refused."""


# ------------------------------------------------------------------ canonical hashing

_DIGIT_RUN = re.compile(r"([0-9]+)")


def natural_key(text: str) -> tuple:
    """Return a total-order sort key that compares embedded ASCII digit runs numerically.

    Contract: ``sorted(ids, key=natural_key)`` puts ``"solver_2"`` before ``"solver_10"``
    and ``"b9"`` before ``"b10"``.  The key is ``(parts, text)`` where ``parts`` alternates
    text and integer chunks (text at even positions, ints at odd positions, so chunks at the
    same position always have the same type); the trailing raw ``text`` breaks the
    remaining ties (``"x02"`` vs ``"x2"``), making the order total and deterministic.
    """
    if not isinstance(text, str):
        raise TypeError(f"natural_key expects str, got {type(text).__name__}")
    chunks = _DIGIT_RUN.split(text)
    parts = tuple(int(chunk) if index % 2 else chunk for index, chunk in enumerate(chunks))
    return (parts, text)


def canonical_json(obj: Any) -> str:
    """Serialize ``obj`` as canonical JSON: sorted keys, compact separators, ASCII-only
    (``ensure_ascii=True``), no NaN/inf -- the same text format as ``jepadag.canonical``
    for plain JSON values, so identities agree byte for byte.

    Raises :class:`TypeError` for objects JSON cannot represent and :class:`ValueError`
    for non-finite floats.  Floats are emitted with ``repr`` (exact round trip).
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)


def sha256_of(obj: Any) -> str:
    """Hex SHA-256 of the UTF-8 bytes of :func:`canonical_json` of ``obj``."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def selector_identity(name: str, params: Mapping[str, Any], version: str = VERSION) -> str:
    """Identity of a selector: ``sha256_of({"name": name, "params": params, "version": version})``.

    Two selectors share an identity iff they have the same name, canonical params (which
    include the tie-break) and version.
    """
    return sha256_of({"name": name, "params": dict(params), "version": version})


# ---------------------------------------------------------------------- normalizers

_NORMALIZER_NAME = re.compile(r"^[A-Za-z0-9_.:\-]+$")
_THOUSANDS = re.compile(r"^[+-]?[0-9]{1,3}(,[0-9]{3})+(\.[0-9]+)?$")
_DECIMAL = re.compile(r"^[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?$")
_MAX_DECIMAL_EXPONENT = 1000


def _norm_strip(text: str) -> str:
    """Strip surrounding whitespace."""
    return text.strip()


def _norm_casefold(text: str) -> str:
    """Strip surrounding whitespace and casefold."""
    return text.strip().casefold()


def _norm_numeric(text: str) -> str:
    """Canonicalize plain decimal numbers; leave everything else stripped.

    ``"18.90" -> "18.9"``, ``"1,024" -> "1024"`` (only well-formed thousands groups),
    ``"0.50" -> "0.5"``, ``"-0.0" -> "0"``, ``"1e3" -> "1000"``.  Strings that are not plain
    decimals (expressions, tuples such as ``"1,2"``) are returned stripped and unchanged.
    """
    stripped = text.strip()
    candidate = stripped.replace(",", "") if _THOUSANDS.match(stripped) else stripped
    if not _DECIMAL.match(candidate):
        return stripped
    value = Decimal(candidate)
    if not value.is_finite() or abs(value.adjusted()) > _MAX_DECIMAL_EXPONENT:
        return stripped
    if value == 0:
        return "0"
    exact = Context(prec=max(28, len(value.as_tuple().digits)))  # normalize without rounding
    return format(value.normalize(exact), "f")


_BUILTIN_NORMALIZERS: dict[str, Callable[[str], str]] = {
    "strip": _norm_strip,
    "casefold": _norm_casefold,
    "numeric": _norm_numeric,
}
_NORMALIZERS: dict[str, Callable[[str], str]] = dict(_BUILTIN_NORMALIZERS)


def register_normalizer(name: str, fn: Callable[[str], str], *, replace: bool = False) -> None:
    """Register a pure ``str -> str`` answer normalizer under ``name``.

    Selectors refer to normalizers *by name* so that their identity stays canonical.  The
    built-in names (``strip``, ``casefold``, ``numeric``) can never be replaced; a user name
    can be replaced only with ``replace=True``.  Because the identity covers the name and
    not the code, version user normalizer names (e.g. ``"mathnorm.v2"``) when the function
    changes.
    """
    if not isinstance(name, str) or not _NORMALIZER_NAME.match(name):
        raise ValueError(f"invalid normalizer name {name!r}")
    if not callable(fn):
        raise TypeError("normalizer must be callable")
    if name in _BUILTIN_NORMALIZERS:
        raise ValueError(f"built-in normalizer {name!r} cannot be replaced")
    if name in _NORMALIZERS and not replace:
        raise ValueError(f"normalizer {name!r} already registered (pass replace=True)")
    _NORMALIZERS[name] = fn


def get_normalizer(name: str) -> Callable[[str], str]:
    """Return the normalizer registered under ``name`` (raises :class:`UnknownSelector`)."""
    try:
        return _NORMALIZERS[name]
    except KeyError:
        raise UnknownSelector(f"no normalizer registered under {name!r}") from None


def normalizer_names() -> tuple[str, ...]:
    """Sorted names of all registered normalizers."""
    return tuple(sorted(_NORMALIZERS))


# ------------------------------------------------------------- candidates/selection


@dataclass(frozen=True)
class Candidate:
    """One competing input of a phi merge.

    ``id`` is the producer node id (non-empty str).  ``output`` is the producer's output
    mapping; a shallow copy is stored so later mutation of the caller's dict cannot change
    the candidate.  ``order_key`` (optional, comparable) fixes the candidate's position in
    the declared order; when ``None`` the order is :func:`natural_key` of ``id``.  Within
    one selection either every candidate has an ``order_key`` or none has.
    """

    id: str
    output: dict[str, Any]
    order_key: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise MalformedCandidate(f"candidate id must be a non-empty str, got {self.id!r}")
        if not isinstance(self.output, Mapping):
            raise MalformedCandidate(
                f"{self.id}: output must be a mapping, got {type(self.output).__name__}")
        object.__setattr__(self, "output", dict(self.output))

    def without_fields(self, fields: Iterable[str]) -> "Candidate":
        """Return a copy whose output lacks every key in ``fields`` (same id and order)."""
        drop = frozenset(fields)
        return Candidate(self.id, {k: v for k, v in self.output.items() if k not in drop},
                         self.order_key)


@dataclass(frozen=True)
class Selection:
    """The result of a selector: the chosen candidate id, a shallow copy of its output,
    and the JSON-safe ``basis`` explaining the decision.

    Every basis contains at least: ``selector`` (name), ``identity``, ``params``,
    ``version``, ``tie_break``, ``candidate_ids`` (in declared order), ``answers``
    (id -> normalized answer), ``winner`` (normalized answer of the chosen candidate),
    ``selected_from`` (= ``chosen_id``), ``decided_by_tie`` (bool: the declared order
    tie-break chose between >= 2 *different* answers that the policy otherwise ranks
    equal) and ``tied`` (those answers, in decision order; empty when no tie), plus
    ``votes`` and/or ``energies`` depending on the policy.
    """

    chosen_id: str
    output: dict[str, Any]
    basis: dict[str, Any] = field(default_factory=dict)

    @property
    def winner(self) -> str:
        """Normalized answer of the chosen candidate."""
        return self.basis["winner"]

    @property
    def decided_by_tie(self) -> bool:
        """Whether the declared order tie-break decided the winning answer."""
        return bool(self.basis["decided_by_tie"])


def order_candidates(candidates: Iterable[Candidate]) -> list[Candidate]:
    """Validate candidates and return them in declared ascending order.

    Order is ``(order_key, natural_key(id))`` when every candidate has an ``order_key``,
    otherwise ``natural_key(id)``.  Raises :class:`EmptyCandidates` for no candidates and
    :class:`MalformedCandidate` for non-Candidate items, duplicate ids, or a mix of
    candidates with and without ``order_key``.  The result does not depend on the input
    iteration order.
    """
    items = list(candidates)
    if not items:
        raise EmptyCandidates("phi merge has no candidates")
    for item in items:
        if not isinstance(item, Candidate):
            raise MalformedCandidate(f"expected Candidate, got {type(item).__name__}")
    ids = [c.id for c in items]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1}, key=natural_key)
        raise MalformedCandidate(f"duplicate candidate ids: {dupes}")
    keyed = [c.order_key is not None for c in items]
    if any(keyed) and not all(keyed):
        raise MalformedCandidate("either every candidate has an order_key or none has")
    if all(keyed):
        try:
            return sorted(items, key=lambda c: (c.order_key, natural_key(c.id)))
        except TypeError as exc:
            raise MalformedCandidate(f"order_keys are not mutually comparable: {exc}") from None
    return sorted(items, key=lambda c: natural_key(c.id))


def candidates_from_outputs(outputs: Mapping[str, Mapping[str, Any]]) -> list[Candidate]:
    """Build candidates (no ``order_key``) from an ``{id: output}`` mapping, in natural order."""
    return order_candidates(Candidate(cid, out) for cid, out in outputs.items())


# ---------------------------------------------------------------- numeric helpers


def _finite_number(value: Any, what: str) -> float:
    """Return ``value`` as a finite float or raise MalformedCandidate (bools rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MalformedCandidate(f"{what}: expected a finite number, got {value!r}")
    as_float = float(value)
    if not math.isfinite(as_float):
        raise MalformedCandidate(f"{what}: non-finite value {value!r}")
    return as_float


def _param_number(value: Any, name: str, *, minimum: float | None = None,
                  strictly_positive: bool = False) -> float:
    """Validate a numeric selector parameter and return it as a finite float."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    as_float = float(value)
    if not math.isfinite(as_float):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strictly_positive and as_float <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if minimum is not None and as_float < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return as_float


def _field_name(value: Any, name: str, *, optional: bool = False) -> str | None:
    """Validate a field-name parameter (non-empty str, or None when optional)."""
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value:
        raise TypeError(f"{name} must be a non-empty str, got {value!r}")
    return value


def _decimal_context() -> Context:
    """Fixed decimal context for EnergyWeightedVote (precision 60, half-even)."""
    return Context(prec=60, rounding=ROUND_HALF_EVEN, Emax=999_999, Emin=-999_999,
                   traps=[InvalidOperation, DivisionByZero, Overflow])


# ----------------------------------------------------------------- selector base


@dataclass(frozen=True)
class _Decision:
    """Internal result of a policy: the chosen candidate, tied answers, and extra basis."""

    chosen: Candidate
    tied: tuple[str, ...]
    details: dict[str, Any]


class Selector(ABC):
    """Base class of pure phi-merge policies with identity (J6).

    Subclasses set the class attribute ``name`` and implement :meth:`_decide`.  Their
    ``__init__`` keyword arguments must coincide with the keys of ``params`` so that
    :func:`selector_from_spec` can rebuild a selector from a logged ``(name, params)``.

    Common params: ``key`` (output field holding the answer), ``norm`` (name of a
    registered normalizer or ``None``) and ``tie_break`` (one of :data:`TIE_BREAKS`).
    ``"lowest_order"`` means: whenever the policy ranks two options equal, the one met
    first in ascending declared order wins (DYNDAG's id-sorted ``max``/``next`` rule, with
    natural instead of lexicographic order).  ``"highest_order"`` applies the same rule to
    the reversed order.  The anchor fallback of anchored selectors (no flagged anchor)
    is always the first candidate in ascending order; it is not a tie-break.
    """

    name: ClassVar[str] = ""

    def __init__(self, *, key: str, norm: str | None, tie_break: str,
                 extra: Mapping[str, Any]) -> None:
        if not self.name:
            raise TypeError(f"{type(self).__name__} must define a non-empty class attribute 'name'")
        key = _field_name(key, "key")
        if norm is not None and not isinstance(norm, str):
            raise TypeError("norm must be the name of a registered normalizer (str) or None; "
                            "register callables with register_normalizer()")
        if tie_break not in TIE_BREAKS:
            raise ValueError(f"tie_break must be one of {TIE_BREAKS}, got {tie_break!r}")
        self._norm_fn = get_normalizer(norm) if norm is not None else None
        params: dict[str, Any] = {"key": key, "norm": norm, "tie_break": tie_break}
        for pname, pvalue in extra.items():
            if pname in params:
                raise TypeError(f"duplicate selector parameter {pname!r}")
            params[pname] = pvalue
        canonical_json(params)  # params must be canonical JSON primitives
        self._params = params
        self._identity = selector_identity(self.name, params)

    # ---- identity -------------------------------------------------------------

    @property
    def params(self) -> dict[str, Any]:
        """A copy of the canonical params (JSON primitives, tie-break included)."""
        return dict(self._params)

    @property
    def identity(self) -> str:
        """``selector_identity(name, params, VERSION)``."""
        return self._identity

    @property
    def version(self) -> str:
        """The selector semantics version folded into the identity."""
        return VERSION

    @property
    def tie_break(self) -> str:
        """The declared tie-break rule."""
        return self._params["tie_break"]

    @property
    def key(self) -> str:
        """The output field that holds the answer."""
        return self._params["key"]

    @property
    def norm(self) -> str | None:
        """Name of the answer normalizer, or ``None``."""
        return self._params["norm"]

    def describe(self) -> dict[str, Any]:
        """JSON-safe description: name, params, version, identity and tie-break."""
        return {"name": self.name, "params": self.params, "version": VERSION,
                "identity": self._identity, "tie_break": self.tie_break}

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Selector) and type(other) is type(self) \
            and other.identity == self.identity

    def __hash__(self) -> int:
        return hash(self._identity)

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self._params.items())
        return f"{type(self).__name__}({args})"

    # ---- answers --------------------------------------------------------------

    @staticmethod
    def answer_text(value: Any) -> str:
        """The answer as text before normalization: ``value`` itself if it is a str,
        else its canonical JSON (``13 -> "13"``).  Non-JSON or non-finite values raise
        :class:`MalformedCandidate`."""
        if isinstance(value, str):
            return value
        try:
            return canonical_json(value)
        except (TypeError, ValueError) as exc:
            raise MalformedCandidate(f"answer {value!r} is not canonical JSON: {exc}") from None

    def normalize_value(self, value: Any) -> str:
        """Normalized answer text: ``norm(answer_text(value))`` (identity when norm is None)."""
        text = self.answer_text(value)
        if self._norm_fn is None:
            return text
        normalized = self._norm_fn(text)
        if not isinstance(normalized, str):
            raise MalformedCandidate(f"normalizer {self.norm!r} returned non-str {normalized!r}")
        return normalized

    def raw_answer(self, output: Mapping[str, Any], cid: str = "?") -> Any:
        """The raw answer value ``output[key]``; missing or ``None`` raises MalformedCandidate."""
        value = output.get(self.key)
        if value is None:
            raise MalformedCandidate(f"{cid}: missing or null answer field {self.key!r}")
        return value

    def answer_of(self, output: Mapping[str, Any], cid: str = "?") -> str:
        """Normalized answer of one candidate output (fail-closed on a missing key)."""
        return self.normalize_value(self.raw_answer(output, cid))

    # ---- selection ------------------------------------------------------------

    def select(self, candidates: Iterable[Candidate]) -> Selection:
        """Choose one candidate.  Pure: the result depends only on the candidate set
        (ids, outputs, order keys), never on the iteration order or on any state.

        Raises :class:`EmptyCandidates` or :class:`MalformedCandidate` (fail-closed).
        """
        ordered = order_candidates(candidates)
        answers = {c.id: self.answer_of(c.output, c.id) for c in ordered}
        decision_order = ordered if self.tie_break == "lowest_order" else ordered[::-1]
        decision = self._decide(ordered, decision_order, answers)
        chosen = decision.chosen
        basis: dict[str, Any] = {
            "selector": self.name,
            "identity": self._identity,
            "params": self.params,
            "version": VERSION,
            "tie_break": self.tie_break,
            "candidate_ids": [c.id for c in ordered],
            "answers": answers,
            "winner": answers[chosen.id],
            "selected_from": chosen.id,
            "decided_by_tie": len(decision.tied) > 1,
            "tied": list(decision.tied) if len(decision.tied) > 1 else [],
        }
        for dkey, dvalue in decision.details.items():
            if dkey in basis:
                raise RuntimeError(f"selector detail {dkey!r} collides with a basis key")
            basis[dkey] = dvalue
        return Selection(chosen.id, dict(chosen.output), basis)

    @abstractmethod
    def _decide(self, ordered: Sequence[Candidate], decision_order: Sequence[Candidate],
                answers: Mapping[str, str]) -> _Decision:
        """Policy core.  ``ordered`` is ascending declared order; ``decision_order`` is the
        order in which ties are resolved (first wins); ``answers`` maps id -> normalized
        answer.  Must be pure."""

    # ---- shared helpers for subclasses ------------------------------------------

    def _energy(self, candidate: Candidate, energy_field: str) -> float:
        """Finite energy of ``candidate`` or :class:`MalformedCandidate`."""
        if energy_field not in candidate.output:
            raise MalformedCandidate(f"{candidate.id}: missing energy field {energy_field!r}")
        return _finite_number(candidate.output[energy_field],
                              f"{candidate.id}: energy field {energy_field!r}")

    @staticmethod
    def _first_seen(decision_order: Sequence[Candidate],
                    answers: Mapping[str, str]) -> tuple[list[str], dict[str, Candidate], dict[str, int]]:
        """Distinct answers in decision first-seen order, their representatives (first
        candidate in decision order) and their vote counts."""
        values: list[str] = []
        reps: dict[str, Candidate] = {}
        counts: dict[str, int] = {}
        for cand in decision_order:
            value = answers[cand.id]
            if value not in reps:
                values.append(value)
                reps[value] = cand
                counts[value] = 0
            counts[value] += 1
        return values, reps, counts

    @staticmethod
    def _votes_in_order(ordered: Sequence[Candidate], answers: Mapping[str, str]) -> dict[str, int]:
        """Vote counts keyed by answer, in ascending first-seen order (for the basis)."""
        votes: dict[str, int] = {}
        for cand in ordered:
            votes[answers[cand.id]] = votes.get(answers[cand.id], 0) + 1
        return votes

    def _anchor(self, ordered: Sequence[Candidate], anchor_field: str) -> tuple[Candidate, bool]:
        """The flagged anchor (``output[anchor_field] is True``) or, if none is flagged,
        the first candidate in ascending order.  Two flagged anchors are malformed."""
        flagged = [c for c in ordered if c.output.get(anchor_field) is True]
        if len(flagged) > 1:
            raise MalformedCandidate(
                f"ambiguous anchors {[c.id for c in flagged]} (field {anchor_field!r})")
        if flagged:
            return flagged[0], True
        return ordered[0], False


# --------------------------------------------------------------- built-in selectors


class MajorityVote(Selector):
    """Self-consistency: the most frequent normalized answer wins.

    Ranking per answer value: vote count, then -- only when ``score_field`` is not None --
    the exact sum of the candidates' ``output[score_field]`` (missing/None counts as 0,
    as in DYNDAG's ``majority_vote``), then the declared tie-break (first-seen value in
    decision order).  The representative is that value's first candidate in decision
    order.  With ``score_field=None`` scores are never read: this is the clean fallback
    for verifier-absent coalitions.

    Basis extras: ``votes`` (answer -> count), ``count_tie`` (several answers share the
    top count) and, when scoring, ``score_sums`` (answer -> float of the exact sum).
    """

    name = "majority_vote"

    def __init__(self, key: str = "final_answer", norm: str | None = None,
                 tie_break: str = "lowest_order", score_field: str | None = None) -> None:
        super().__init__(key=key, norm=norm, tie_break=tie_break,
                         extra={"score_field": _field_name(score_field, "score_field",
                                                           optional=True)})

    def _decide(self, ordered, decision_order, answers) -> _Decision:
        values, reps, counts = self._first_seen(decision_order, answers)
        score_field = self._params["score_field"]
        sums: dict[str, Fraction] = {v: Fraction(0) for v in values}
        if score_field is not None:
            for cand in ordered:
                raw = cand.output.get(score_field)
                if raw is not None:
                    sums[answers[cand.id]] += Fraction(
                        _finite_number(raw, f"{cand.id}: score field {score_field!r}"))

        def rank(value: str) -> tuple:
            return (counts[value], sums[value]) if score_field is not None else (counts[value],)

        best = max(rank(v) for v in values)
        top = [v for v in values if rank(v) == best]
        top_count = max(counts.values())
        details: dict[str, Any] = {
            "votes": self._votes_in_order(ordered, answers),
            "count_tie": sum(1 for v in values if counts[v] == top_count) > 1,
        }
        if score_field is not None:
            details["score_sums"] = {v: float(sums[v]) for v in values}
        return _Decision(reps[top[0]], tuple(top), details)


class EnergyTieBreakMajority(Selector):
    """DYNDAG policy b0: majority vote whose count ties are broken by verifier energy.

    Ranking per answer value: vote count (higher wins), then the exact sum of the
    candidates' energies (lower wins -- identical to DYNDAG's ``majority_vote`` reading
    ``score = -energy``), then the declared tie-break.  Every candidate must carry a finite
    energy (fail-closed).  Basis extras: ``votes``, ``energies`` (id -> energy),
    ``energy_sums`` (answer -> float of exact sum), ``count_tie``.
    """

    name = "energy_tiebreak_majority"

    def __init__(self, key: str = "final_answer", energy_field: str = "energy",
                 norm: str | None = None, tie_break: str = "lowest_order") -> None:
        super().__init__(key=key, norm=norm, tie_break=tie_break,
                         extra={"energy_field": _field_name(energy_field, "energy_field")})

    def _decide(self, ordered, decision_order, answers) -> _Decision:
        field_name = self._params["energy_field"]
        energies = {c.id: self._energy(c, field_name) for c in ordered}
        values, reps, counts = self._first_seen(decision_order, answers)
        sums: dict[str, Fraction] = {v: Fraction(0) for v in values}
        for cand in ordered:
            sums[answers[cand.id]] += Fraction(energies[cand.id])
        best = max((counts[v], -sums[v]) for v in values)
        top = [v for v in values if (counts[v], -sums[v]) == best]
        top_count = max(counts.values())
        details = {
            "votes": self._votes_in_order(ordered, answers),
            "energies": energies,
            "energy_sums": {v: float(sums[v]) for v in values},
            "count_tie": sum(1 for v in values if counts[v] == top_count) > 1,
        }
        return _Decision(reps[top[0]], tuple(top), details)


class ArgminEnergy(Selector):
    """DYNDAG policy b1: the candidate with the lowest energy wins.

    Equal minimum energies are resolved by the declared tie-break (first in decision
    order).  ``decided_by_tie`` is True only if the tied minimum-energy candidates carry
    different answers.  Basis extras: ``energies`` (id -> energy), ``tied_ids``.
    """

    name = "argmin_energy"

    def __init__(self, key: str = "final_answer", energy_field: str = "energy",
                 norm: str | None = None, tie_break: str = "lowest_order") -> None:
        super().__init__(key=key, norm=norm, tie_break=tie_break,
                         extra={"energy_field": _field_name(energy_field, "energy_field")})

    def _decide(self, ordered, decision_order, answers) -> _Decision:
        field_name = self._params["energy_field"]
        energies = {c.id: self._energy(c, field_name) for c in ordered}
        lowest = min(energies.values())
        top = [c for c in decision_order if energies[c.id] == lowest]
        tied_answers = tuple(dict.fromkeys(answers[c.id] for c in top))
        details = {"energies": energies,
                   "tied_ids": [c.id for c in top] if len(top) > 1 else []}
        return _Decision(top[0], tied_answers, details)


class EnergyAnchored(Selector):
    """DYNDAG policy b3 / Guarded-A semantics: keep the anchor unless an alternative is
    strictly better by more than ``margin``.

    The anchor is the candidate whose ``output[anchor_field] is True`` (two flagged
    anchors are malformed); if none is flagged, the first candidate in ascending order.
    Let ``E_a`` be the anchor's energy and ``m`` the minimum energy over the *other*
    candidates.  The anchor is overridden iff ``m < E_a - margin``, evaluated exactly in
    rational arithmetic on the binary64 values (``0.4 < 0.9 - 0.5`` is False: keep the
    anchor).  Among alternatives sharing ``m``, the declared tie-break picks the winner.
    At ``margin=0`` this is Guarded A: never worse than the anchor in energy.

    ``margin`` must be finite and >= 0.  Basis extras: ``energies``, ``anchor``,
    ``anchor_flagged``, ``anchor_energy``, ``margin``, ``best_alternative`` (id or None),
    ``overridden``.
    """

    name = "energy_anchored"

    def __init__(self, key: str = "final_answer", energy_field: str = "energy",
                 margin: float = 0.0, anchor_field: str = "anchor", norm: str | None = None,
                 tie_break: str = "lowest_order") -> None:
        super().__init__(key=key, norm=norm, tie_break=tie_break, extra={
            "energy_field": _field_name(energy_field, "energy_field"),
            "margin": _param_number(margin, "margin", minimum=0.0),
            "anchor_field": _field_name(anchor_field, "anchor_field"),
        })

    @property
    def margin(self) -> float:
        """The override margin (binary64)."""
        return self._params["margin"]

    def _decide(self, ordered, decision_order, answers) -> _Decision:
        field_name = self._params["energy_field"]
        energies = {c.id: self._energy(c, field_name) for c in ordered}
        anchor, flagged = self._anchor(ordered, self._params["anchor_field"])
        alternatives = [c for c in decision_order if c.id != anchor.id]
        best_alt: Candidate | None = None
        overridden = False
        tied: tuple[str, ...] = ()
        if alternatives:
            lowest = min(energies[c.id] for c in alternatives)
            top = [c for c in alternatives if energies[c.id] == lowest]
            best_alt = top[0]
            threshold = Fraction(energies[anchor.id]) - Fraction(self._params["margin"])
            overridden = Fraction(lowest) < threshold
            if overridden:
                tied = tuple(dict.fromkeys(answers[c.id] for c in top))
        chosen = best_alt if (overridden and best_alt is not None) else anchor
        details = {
            "energies": energies,
            "anchor": anchor.id,
            "anchor_flagged": flagged,
            "anchor_energy": energies[anchor.id],
            "margin": self._params["margin"],
            "best_alternative": best_alt.id if best_alt is not None else None,
            "overridden": overridden,
        }
        return _Decision(chosen, tied, details)


class EnergyWeightedVote(Selector):
    """DYNDAG policy b2: Boltzmann-weighted vote, ``w_i = exp(-(E_i - E_min) / tau)``.

    Weights are shifted by the minimum energy, so the best candidate has weight exactly 1
    and the total weight never underflows to zero.  They are computed with :mod:`decimal`
    at precision 60 (correctly rounded ``exp``), so the result is platform independent.
    Ranking per answer value: total weight, then vote count, then the declared tie-break.
    ``tau -> inf`` recovers majority vote; ``tau -> 0`` recovers argmin.  ``tau`` must be
    finite and > 0.  Basis extras: ``energies``, ``weights`` (id -> float),
    ``answer_weights`` (answer -> float), ``votes``, ``tau``.
    """

    name = "energy_weighted_vote"

    def __init__(self, key: str = "final_answer", energy_field: str = "energy",
                 tau: float = 1.0, norm: str | None = None,
                 tie_break: str = "lowest_order") -> None:
        super().__init__(key=key, norm=norm, tie_break=tie_break, extra={
            "energy_field": _field_name(energy_field, "energy_field"),
            "tau": _param_number(tau, "tau", strictly_positive=True),
        })

    def _decide(self, ordered, decision_order, answers) -> _Decision:
        field_name = self._params["energy_field"]
        energies = {c.id: self._energy(c, field_name) for c in ordered}
        ctx = _decimal_context()
        tau = Decimal(self._params["tau"])
        e_min = Decimal(min(energies.values()))
        weights: dict[str, Decimal] = {}
        for cand in ordered:
            shifted = ctx.subtract(Decimal(energies[cand.id]), e_min)
            weights[cand.id] = ctx.exp(ctx.minus(ctx.divide(shifted, tau)))
        values, reps, counts = self._first_seen(decision_order, answers)
        totals: dict[str, Decimal] = {v: Decimal(0) for v in values}
        for cand in ordered:  # fixed ascending summation order
            value = answers[cand.id]
            totals[value] = ctx.add(totals[value], weights[cand.id])
        best = max((totals[v], counts[v]) for v in values)
        top = [v for v in values if (totals[v], counts[v]) == best]
        details = {
            "energies": energies,
            "weights": {cid: float(w) for cid, w in weights.items()},
            "answer_weights": {v: float(totals[v]) for v in values},
            "votes": self._votes_in_order(ordered, answers),
            "tau": self._params["tau"],
        }
        return _Decision(reps[top[0]], tuple(top), details)


class GreedyAnchored(Selector):
    """DYNDAG's ``greedy_anchored_select`` (kept for comparison).

    Corroboration of an answer value is the exact sum of ``output[score_field]`` over its
    candidates, a missing/None score counting 1.0 (DYNDAG semantics).  The anchor is the
    flagged candidate, else the first in ascending order.  Let ``best`` be the value with
    the highest corroboration (declared tie-break among equals).  The anchor is overridden
    iff ``best != anchor value`` and ``corr[best] > corr[anchor] + margin`` (exact; anchor
    1.0 vs alternative 2.0 with margin 1.0 keeps the anchor).  ``margin`` must be finite
    and >= 0.  Basis extras: ``anchor``, ``anchor_flagged``, ``anchor_value``,
    ``corroboration`` (answer -> float), ``margin``, ``overridden``, ``votes``.
    """

    name = "greedy_anchored"

    def __init__(self, key: str = "final_answer", score_field: str = "score",
                 margin: float = 1.0, anchor_field: str = "anchor", norm: str | None = None,
                 tie_break: str = "lowest_order") -> None:
        super().__init__(key=key, norm=norm, tie_break=tie_break, extra={
            "score_field": _field_name(score_field, "score_field"),
            "margin": _param_number(margin, "margin", minimum=0.0),
            "anchor_field": _field_name(anchor_field, "anchor_field"),
        })

    def _decide(self, ordered, decision_order, answers) -> _Decision:
        score_field = self._params["score_field"]
        anchor, flagged = self._anchor(ordered, self._params["anchor_field"])
        anchor_value = answers[anchor.id]
        values, reps, _counts = self._first_seen(decision_order, answers)
        corroboration: dict[str, Fraction] = {v: Fraction(0) for v in values}
        for cand in ordered:
            raw = cand.output.get(score_field)
            weight = Fraction(1) if raw is None else Fraction(
                _finite_number(raw, f"{cand.id}: score field {score_field!r}"))
            corroboration[answers[cand.id]] += weight
        best_score = max(corroboration.values())
        top = [v for v in values if corroboration[v] == best_score]
        best = top[0]
        margin = Fraction(self._params["margin"])
        overridden = best != anchor_value and \
            corroboration[best] > corroboration[anchor_value] + margin
        chosen = reps[best] if overridden else anchor
        details = {
            "anchor": anchor.id,
            "anchor_flagged": flagged,
            "anchor_value": anchor_value,
            "corroboration": {v: float(corroboration[v]) for v in values},
            "margin": self._params["margin"],
            "overridden": overridden,
            "votes": self._votes_in_order(ordered, answers),
        }
        return _Decision(chosen, tuple(top) if overridden else (), details)


# ------------------------------------------------------------- types and registry

SELECTOR_TYPES: dict[str, type[Selector]] = {
    cls.name: cls for cls in (MajorityVote, EnergyTieBreakMajority, ArgminEnergy,
                              EnergyAnchored, EnergyWeightedVote, GreedyAnchored)
}
_BUILTIN_TYPE_NAMES = frozenset(SELECTOR_TYPES)


def register_selector_type(cls: type[Selector], *, replace: bool = False) -> None:
    """Make a custom :class:`Selector` subclass rebuildable by :func:`selector_from_spec`.

    Built-in names cannot be replaced; another class under an existing custom name needs
    ``replace=True``.
    """
    if not (isinstance(cls, type) and issubclass(cls, Selector)) or not cls.name:
        raise TypeError("register_selector_type expects a Selector subclass with a name")
    if cls.name in _BUILTIN_TYPE_NAMES and SELECTOR_TYPES[cls.name] is not cls:
        raise ValueError(f"built-in selector type {cls.name!r} cannot be replaced")
    existing = SELECTOR_TYPES.get(cls.name)
    if existing is not None and existing is not cls and not replace:
        raise ValueError(f"selector type {cls.name!r} already registered (pass replace=True)")
    SELECTOR_TYPES[cls.name] = cls


def selector_from_spec(name: str, params: Mapping[str, Any], *,
                       identity: str | None = None, version: str | None = None) -> Selector:
    """Rebuild a selector from a logged ``(name, params)`` and verify it.

    The rebuilt selector's canonical params must equal ``params`` exactly (no defaulted
    or coerced fields), ``version`` (if given) must equal :data:`VERSION`, and
    ``identity`` (if given) must equal the rebuilt identity; otherwise
    :class:`SelectorIdentityMismatch`.  Unknown names raise :class:`UnknownSelector`.
    """
    cls = SELECTOR_TYPES.get(name)
    if cls is None:
        raise UnknownSelector(f"no selector type named {name!r}")
    if version is not None and version != VERSION:
        raise SelectorIdentityMismatch(
            f"logged selector version {version!r} != current version {VERSION!r}")
    try:
        selector = cls(**dict(params))
    except (TypeError, ValueError) as exc:
        raise SelectorIdentityMismatch(f"cannot rebuild {name!r} from {dict(params)!r}: {exc}") from exc
    if canonical_json(selector.params) != canonical_json(dict(params)):
        raise SelectorIdentityMismatch(
            f"rebuilt params {selector.params!r} differ from logged {dict(params)!r}")
    if identity is not None and identity != selector.identity:
        raise SelectorIdentityMismatch(
            f"logged identity {identity} != rebuilt identity {selector.identity}")
    return selector


class SelectorRegistry:
    """Selectors keyed by identity; re-evaluation resolves *by identity* and refuses on
    any mismatch (J6).

    ``register`` is idempotent for equal selectors.  ``resolve`` checks that the stored
    selector still hashes to the requested identity and, when the logged name, params or
    version are supplied, that they agree with it.
    """

    def __init__(self, selectors: Iterable[Selector] = ()) -> None:
        self._by_identity: dict[str, Selector] = {}
        for selector in selectors:
            self.register(selector)

    def register(self, selector: Selector) -> str:
        """Register ``selector`` and return its identity.

        Registering an equal selector again is a no-op (the first instance stays bound);
        a different selector hashing to a bound identity raises
        :class:`SelectorIdentityMismatch`.
        """
        if not isinstance(selector, Selector):
            raise TypeError(f"expected Selector, got {type(selector).__name__}")
        identity = selector.identity
        existing = self._by_identity.get(identity)
        if existing is not None:
            if existing != selector:
                raise SelectorIdentityMismatch(
                    f"identity {identity} already bound to {existing!r}, refusing {selector!r}")
            return identity  # idempotent: the first registered instance stays bound
        self._by_identity[identity] = selector
        return identity

    def get(self, identity: str) -> Selector:
        """The selector registered under ``identity`` (raises :class:`UnknownSelector`)."""
        try:
            return self._by_identity[identity]
        except KeyError:
            raise UnknownSelector(f"no selector registered under identity {identity!r}") from None

    def resolve(self, identity: str, *, name: str | None = None,
                params: Mapping[str, Any] | None = None, version: str | None = None) -> Selector:
        """Resolve a logged selector by identity, verifying name/params/version if given.

        Raises :class:`UnknownSelector` when the identity is not registered and
        :class:`SelectorIdentityMismatch` when anything disagrees.
        """
        selector = self.get(identity)
        recomputed = selector_identity(selector.name, selector.params)
        if recomputed != identity:
            raise SelectorIdentityMismatch(
                f"registered selector now hashes to {recomputed}, not {identity}")
        if name is not None and name != selector.name:
            raise SelectorIdentityMismatch(f"logged name {name!r} != registered {selector.name!r}")
        if params is not None and canonical_json(dict(params)) != canonical_json(selector.params):
            raise SelectorIdentityMismatch(
                f"logged params {dict(params)!r} != registered {selector.params!r}")
        if version is not None and version != VERSION:
            raise SelectorIdentityMismatch(f"logged version {version!r} != {VERSION!r}")
        return selector

    def resolve_basis(self, basis: Mapping[str, Any]) -> Selector:
        """Resolve the selector that produced a logged :class:`Selection` basis."""
        try:
            identity = basis["identity"]
        except KeyError:
            raise SelectorIdentityMismatch("basis carries no selector identity") from None
        return self.resolve(identity, name=basis.get("selector"), params=basis.get("params"),
                            version=basis.get("version"))

    def __contains__(self, identity: object) -> bool:
        return identity in self._by_identity

    def __len__(self) -> int:
        return len(self._by_identity)

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._by_identity))

    def identities(self) -> tuple[str, ...]:
        """Sorted registered identities."""
        return tuple(sorted(self._by_identity))

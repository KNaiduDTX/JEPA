"""Exact counterfactual attribution at pure merges.

Every credit value is a :class:`fractions.Fraction`; coalition values must be exact
(``int``, ``bool`` or ``Fraction`` -- floats are refused).  The module provides

* exact Shapley values over all ``2^n`` coalitions (:func:`shapley`) and leave-one-out
  effects (:func:`loo`);
* the three Shapley axioms checked *in axiom form* (:func:`efficiency_ok`,
  :func:`symmetric_pairs` / :func:`symmetry_ok`, :func:`null_players` /
  :func:`null_player_ok`): symmetry means "equal marginal effect in every coalition",
  never "same answer";
* games built from a pure selector over recorded candidates (:func:`game_from_selector`),
  including the verifier-as-player game (:func:`verifier_player_game`) whose
  verifier-absent coalitions see the candidates *stripped* of the verifier's fields;
* the closed form of Shapley under an argmin merge (:func:`argmin_closed_form`) and its
  dispatch for recorded selections (:func:`selection_closed_form`, exact, O(K log K), or
  ``None`` where no proven closed form exists; :func:`selection_value_game` is the
  brute-force game it equals);
* a seeded permutation-sampling estimator for games too large to enumerate
  (:func:`shapley_estimate`; its values are estimates with a stated interval, never
  presented as exact);
* structure helpers: grouped players (:func:`group_game`), the Owen value
  (:func:`owen`), the Banzhaf value (:func:`banzhaf`) and the pairwise Shapley
  interaction index (:func:`interaction_index`), all exact;
* the help/hurt ledger of a merge (:func:`help_hurt`, :func:`net_identity_check`).

Leave-one-out sign convention (as in the paper's certificate):
``loo(players, v)[i] = v(N \\ {i}) - v(N)``, i.e. the change in value when ``i`` is
removed (+1: removing ``i`` would make the merge correct).  The verifier ledger
``delta_v = v(N) - v(N \\ {V})`` is the opposite-signed quantity for the verifier.

Standard-library only; imports nothing from jepadag but :mod:`jepadag.selectors`.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import factorial
from statistics import NormalDist
from typing import Any, Callable, Hashable, Iterable, Mapping, Sequence

from .selectors import (
    Abstention,
    ArgminEnergy,
    Candidate,
    EnergyAnchored,
    FirstAccept,
    MissingAnchor,
    Selection,
    Selector,
    ThresholdAccept,
    order_candidates,
)

__all__ = [
    "MAX_PLAYERS",
    "Game",
    "shapley",
    "loo",
    "efficiency_ok",
    "symmetric_pairs",
    "symmetry_ok",
    "null_players",
    "null_player_ok",
    "check_axioms",
    "game_from_selector",
    "verifier_player_game",
    "argmin_closed_form",
    "rank_game",
    "selection_value_game",
    "selection_closed_form",
    "ShapleyEstimate",
    "shapley_estimate",
    "group_game",
    "owen",
    "banzhaf",
    "interaction_index",
    "HelpHurt",
    "help_hurt",
    "net_identity_check",
]

#: Largest player count accepted by the exact (2^n) routines unless overridden.
MAX_PLAYERS = 20

ValueFunction = Callable[[frozenset], Any]


# ------------------------------------------------------------------- validation


def _exact(value: Any, where: str) -> Fraction:
    """Coerce an exact coalition value to Fraction; floats and other types are refused."""
    if isinstance(value, bool):
        return Fraction(int(value))
    if isinstance(value, (int, Fraction)):
        return Fraction(value)
    raise TypeError(f"coalition value for {where} must be int, bool or Fraction (exact), "
                    f"got {type(value).__name__}: {value!r}")


def _players(players: Iterable[Hashable], max_players: int) -> tuple:
    """Validate players: hashable, unique, at most ``max_players``."""
    items = tuple(players)
    if len(set(items)) != len(items):
        raise ValueError(f"players must be unique, got {items!r}")
    if len(items) > max_players:
        raise ValueError(f"{len(items)} players exceed max_players={max_players} "
                         f"(exact Shapley enumerates 2^n coalitions)")
    return items


def _value_table(players: tuple, v: ValueFunction) -> list[Fraction]:
    """``table[mask] = v(frozenset of players whose bit is set in mask)``, each evaluated once."""
    n = len(players)
    table: list[Fraction] = []
    for mask in range(1 << n):
        coalition = frozenset(players[i] for i in range(n) if mask >> i & 1)
        table.append(_exact(v(coalition), f"coalition {sorted(map(repr, coalition))}"))
    return table


# ------------------------------------------------------------------- the game


class Game:
    """A cooperative game ``(players, v)`` with exact, memoized coalition values.

    ``value`` maps a ``frozenset`` of players to an exact number.  Calling the game with
    any iterable of players returns ``Fraction`` and refuses non-players.  Memoization is
    sound because the games built here are pure functions of the coalition.
    """

    def __init__(self, players: Sequence[Hashable], value: ValueFunction, *,
                 max_players: int = MAX_PLAYERS) -> None:
        self.players: tuple = _players(players, max_players)
        self._value = value
        self._memo: dict[frozenset, Fraction] = {}
        self._max_players = max_players

    def __call__(self, coalition: Iterable[Hashable]) -> Fraction:
        key = frozenset(coalition)
        unknown = key.difference(self.players)
        if unknown:
            raise ValueError(f"not players of this game: {sorted(map(repr, unknown))}")
        if key not in self._memo:
            self._memo[key] = _exact(self._value(key), f"coalition {sorted(map(repr, key))}")
        return self._memo[key]

    @property
    def grand(self) -> frozenset:
        """The grand coalition N."""
        return frozenset(self.players)

    def shapley(self) -> dict[Hashable, Fraction]:
        """Exact Shapley values (see :func:`shapley`)."""
        return shapley(self.players, self, max_players=self._max_players)

    def loo(self) -> dict[Hashable, Fraction]:
        """Leave-one-out effects ``v(N \\ {i}) - v(N)`` (see :func:`loo`)."""
        return loo(self.players, self, max_players=self._max_players)

    def axioms(self, phi: Mapping[Hashable, Fraction] | None = None) -> dict[str, Any]:
        """Axiom report for ``phi`` (default: this game's Shapley values)."""
        return check_axioms(self.players, self, phi, max_players=self._max_players)


# ------------------------------------------------------------------- Shapley


def shapley(players: Sequence[Hashable], v: ValueFunction, *,
            max_players: int = MAX_PLAYERS) -> dict[Hashable, Fraction]:
    """Exact Shapley values of the game ``(players, v)`` by full enumeration.

    ``phi_i = sum_{S subset N\\{i}} |S|! (n-|S|-1)! / n! * (v(S | {i}) - v(S))`` over all
    ``2^(n-1)`` coalitions, in rational arithmetic.  ``v`` receives ``frozenset``s and must
    return exact numbers; ``v(empty)`` is evaluated, not assumed 0.  Returns a dict in
    ``players`` order.  Raises ``ValueError`` for duplicate players or ``n > max_players``.
    """
    items = _players(players, max_players)
    n = len(items)
    if n == 0:
        return {}
    table = _value_table(items, v)
    weights = [Fraction(factorial(k) * factorial(n - k - 1), factorial(n)) for k in range(n)]
    result: dict[Hashable, Fraction] = {}
    for i, player in enumerate(items):
        bit = 1 << i
        total = Fraction(0)
        for mask in range(1 << n):
            if mask & bit:
                continue
            total += weights[bin(mask).count("1")] * (table[mask | bit] - table[mask])
        result[player] = total
    return result


def loo(players: Sequence[Hashable], v: ValueFunction, *,
        max_players: int = MAX_PLAYERS) -> dict[Hashable, Fraction]:
    """Leave-one-out effects ``{i: v(N \\ {i}) - v(N)}`` (exact, in ``players`` order).

    +1 certifies that removing ``i`` alone would raise the value (e.g. turn a wrong merge
    correct); 0 means ``i`` is not individually decisive.
    """
    items = _players(players, max_players)
    grand = frozenset(items)
    full = _exact(v(grand), "grand coalition")
    return {p: _exact(v(grand - {p}), f"N without {p!r}") - full for p in items}


# ------------------------------------------------------------------- axioms


def _subsets(pool: Sequence[Hashable]) -> Iterable[frozenset]:
    """All subsets of ``pool`` as frozensets (including the empty set and ``pool``)."""
    for size in range(len(pool) + 1):
        for combo in combinations(pool, size):
            yield frozenset(combo)


def efficiency_ok(players: Sequence[Hashable], v: ValueFunction,
                  phi: Mapping[Hashable, Fraction], *, max_players: int = MAX_PLAYERS) -> bool:
    """Efficiency: ``sum_i phi_i == v(N) - v(empty)`` exactly."""
    items = _players(players, max_players)
    total = sum((_exact(phi[p], f"phi[{p!r}]") for p in items), Fraction(0))
    return total == _exact(v(frozenset(items)), "N") - _exact(v(frozenset()), "empty")


def symmetric_pairs(players: Sequence[Hashable], v: ValueFunction, *,
                    max_players: int = MAX_PLAYERS) -> list[tuple[Hashable, Hashable]]:
    """Pairs ``(i, j)`` (``i`` before ``j`` in ``players``) that are symmetric in AXIOM form:
    ``v(S | {i}) == v(S | {j})`` for every ``S`` subset of ``N \\ {i, j}``.

    Two players with the same answer are *not* necessarily symmetric (positional
    tie-breaks break anonymity); this function decides symmetry from ``v`` alone.
    """
    items = _players(players, max_players)
    memo: dict[frozenset, Fraction] = {}

    def value(coalition: frozenset) -> Fraction:
        if coalition not in memo:
            memo[coalition] = _exact(v(coalition), f"coalition {sorted(map(repr, coalition))}")
        return memo[coalition]

    pairs: list[tuple[Hashable, Hashable]] = []
    for i, j in combinations(items, 2):
        rest = [p for p in items if p != i and p != j]
        if all(value(s | {i}) == value(s | {j}) for s in _subsets(rest)):
            pairs.append((i, j))
    return pairs


def symmetry_ok(players: Sequence[Hashable], v: ValueFunction,
                phi: Mapping[Hashable, Fraction], *, max_players: int = MAX_PLAYERS) -> bool:
    """Symmetry axiom: every axiom-form symmetric pair has equal ``phi``."""
    return all(phi[i] == phi[j]
               for i, j in symmetric_pairs(players, v, max_players=max_players))


def null_players(players: Sequence[Hashable], v: ValueFunction, *,
                 max_players: int = MAX_PLAYERS) -> list[Hashable]:
    """Players ``i`` with ``v(S | {i}) == v(S)`` for every ``S`` subset of ``N \\ {i}``."""
    items = _players(players, max_players)
    memo: dict[frozenset, Fraction] = {}

    def value(coalition: frozenset) -> Fraction:
        if coalition not in memo:
            memo[coalition] = _exact(v(coalition), f"coalition {sorted(map(repr, coalition))}")
        return memo[coalition]

    nulls: list[Hashable] = []
    for i in items:
        rest = [p for p in items if p != i]
        if all(value(s | {i}) == value(s) for s in _subsets(rest)):
            nulls.append(i)
    return nulls


def null_player_ok(players: Sequence[Hashable], v: ValueFunction,
                   phi: Mapping[Hashable, Fraction], *, max_players: int = MAX_PLAYERS) -> bool:
    """Null-player axiom: every null player has ``phi == 0``."""
    return all(phi[i] == 0 for i in null_players(players, v, max_players=max_players))


def check_axioms(players: Sequence[Hashable], v: ValueFunction,
                 phi: Mapping[Hashable, Fraction] | None = None, *,
                 max_players: int = MAX_PLAYERS) -> dict[str, Any]:
    """Report all three axioms for ``phi`` (default: exact Shapley of ``(players, v)``).

    Returns ``{"efficiency", "symmetry", "null_player": bool, "symmetric_pairs": [...],
    "null_players": [...], "phi": {...}}``.
    """
    if phi is None:
        phi = shapley(players, v, max_players=max_players)
    pairs = symmetric_pairs(players, v, max_players=max_players)
    nulls = null_players(players, v, max_players=max_players)
    return {
        "efficiency": efficiency_ok(players, v, phi, max_players=max_players),
        "symmetry": all(phi[i] == phi[j] for i, j in pairs),
        "null_player": all(phi[i] == 0 for i in nulls),
        "symmetric_pairs": pairs,
        "null_players": nulls,
        "phi": dict(phi),
    }


# ------------------------------------------------------------ selector games


def _is_correct(selector: Selector, selection: Selection, gold: Any,
                judge: Callable[[str, str], bool] | None) -> bool:
    """Correctness of a selection: ``judge(answer_text, gold_text)`` when a judge is
    given, else equality of normalized answers under ``selector``."""
    if judge is not None:
        raw = selector.raw_answer(selection.output, selection.chosen_id)
        return bool(judge(selector.answer_text(raw), selector.answer_text(gold)))
    return selection.basis["winner"] == selector.normalize_value(gold)


def game_from_selector(candidates: Iterable[Candidate], selector: Selector, gold: Any = None,
                       value: str = "corr", *,
                       judge: Callable[[str, str], bool] | None = None) -> Game:
    """The merge game over recorded candidates: players are candidate ids (declared order).

    ``v(empty) = 0``; for non-empty ``S``, ``m(S) = selector.select(candidates in S)`` and

    * ``value="corr"``: ``v(S) = 1[m(S) is correct]`` (``gold`` required; correctness by
      ``judge(answer_text, gold_text)`` if given, else normalized equality under
      ``selector``);
    * ``value="ans"``:  ``v(S) = 1[winner(m(S)) == winner(m(N))]`` (agreement with the
      full merge; ``gold`` unused).

    Every coalition is a pure re-evaluation of the selector: zero executor calls.
    Selector errors (e.g. :class:`~jepadag.selectors.MalformedCandidate`) propagate.
    """
    if value not in ("corr", "ans"):
        raise ValueError(f"value must be 'corr' or 'ans', got {value!r}")
    if value == "corr" and gold is None:
        raise ValueError("value='corr' requires gold")
    ordered = order_candidates(candidates)
    by_id = {c.id: c for c in ordered}
    players = tuple(by_id)
    target = selector.select(ordered).basis["winner"] if value == "ans" else None

    def v(coalition: frozenset) -> int:
        if not coalition:
            return 0
        selection = selector.select(by_id[p] for p in players if p in coalition)
        if value == "corr":
            return int(_is_correct(selector, selection, gold, judge))
        return int(selection.basis["winner"] == target)

    return Game(players, v)


def verifier_player_game(candidates: Iterable[Candidate], with_v: Selector, without_v: Selector,
                         gold: Any, strip_fields: Sequence[str] = ("energy", "score"), *,
                         verifier: str = "V", value: str = "corr",
                         judge: Callable[[str, str], bool] | None = None) -> dict[str, Any]:
    """The verifier as a Shapley player: players are the candidate ids plus ``verifier``.

    For a coalition ``S`` with proposers ``P = S \\ {V}``: ``v(S) = 0`` if ``P`` is empty;
    otherwise the merge is ``with_v.select(P)`` when ``V in S`` and the *declared fallback*
    ``without_v.select(P stripped of strip_fields)`` when ``V not in S``.  Stripping keeps
    the verifier's information out of verifier-absent coalitions; if ``without_v`` needs a
    stripped field it fails closed with ``MalformedCandidate``.

    ``value="corr"``: ``v(S) = 1[merge correct]`` (judged with the selector that produced
    the merge, or ``judge``).  ``value="ans"``: agreement with the full merge's answer,
    compared under ``with_v``'s normalization.  Both selectors must read the same ``key``.

    Returns ``{"players", "verifier", "shapley" (Fractions, players order), "delta_v"
    (= v(N) - v(N \\ {V})), "loo" (v(N \\ {i}) - v(N) for every player), "v_full",
    "v_without_verifier", "fallback_keys" (sorted output keys visible to the fallback),
    "game"}``.
    """
    if value not in ("corr", "ans"):
        raise ValueError(f"value must be 'corr' or 'ans', got {value!r}")
    if with_v.key != without_v.key:
        raise ValueError(f"with_v reads {with_v.key!r} but without_v reads {without_v.key!r}")
    if isinstance(strip_fields, str):
        raise TypeError("strip_fields must be a sequence of field names, not a str")
    ordered = order_candidates(candidates)
    proposer_ids = tuple(c.id for c in ordered)
    if verifier in proposer_ids:
        raise ValueError(f"verifier player id {verifier!r} collides with a candidate id")
    if value == "corr" and gold is None:
        raise ValueError("value='corr' requires gold")
    full_by_id = {c.id: c for c in ordered}
    stripped_by_id = {c.id: c.without_fields(strip_fields) for c in ordered}
    fallback_keys = sorted({k for c in stripped_by_id.values() for k in c.output})
    players = proposer_ids + (verifier,)

    def merge(coalition: frozenset) -> tuple[Selector, Selection] | None:
        chosen_ids = [p for p in proposer_ids if p in coalition]
        if not chosen_ids:
            return None
        if verifier in coalition:
            return with_v, with_v.select(full_by_id[p] for p in chosen_ids)
        return without_v, without_v.select(stripped_by_id[p] for p in chosen_ids)

    target: str | None = None
    if value == "ans":
        full_selection = with_v.select(ordered)  # the grand coalition's merge
        target = with_v.normalize_value(
            with_v.raw_answer(full_selection.output, full_selection.chosen_id))

    def v(coalition: frozenset) -> int:
        result = merge(coalition)
        if result is None:
            return 0
        selector, selection = result
        if value == "corr":
            return int(_is_correct(selector, selection, gold, judge))
        raw = selector.raw_answer(selection.output, selection.chosen_id)
        return int(with_v.normalize_value(raw) == target)

    game = Game(players, v)
    grand = game.grand
    return {
        "players": list(players),
        "verifier": verifier,
        "shapley": game.shapley(),
        "delta_v": game(grand) - game(grand - {verifier}),
        "loo": game.loo(),
        "v_full": game(grand),
        "v_without_verifier": game(grand - {verifier}),
        "fallback_keys": fallback_keys,
        "game": game,
    }


# ------------------------------------------------------------ argmin closed form


def argmin_closed_form(correct_by_rank: Sequence[Any]) -> list[Fraction]:
    """Shapley values of the argmin-merge game in closed form.

    Branches are listed by energy rank (rank 1 = lowest energy, the one argmin picks) and
    ``c_r`` is the value of the rank-``r`` branch (``1[correct]``; any exact number is
    accepted since the game ``v(S) = c_{best rank in S}`` is linear in ``c``).  Then

    ``phi_r = c_r / r - sum_{j > r} c_j / (j (j - 1))``  and  ``sum_r phi_r = c_1``.

    Returns ``[phi_1, ..., phi_K]`` as Fractions (O(K) via a suffix sum).
    """
    values = [_exact(c, f"c[{index + 1}]") for index, c in enumerate(correct_by_rank)]
    k = len(values)
    result = [Fraction(0)] * k
    suffix = Fraction(0)
    for rank in range(k, 0, -1):
        c_r = values[rank - 1]
        result[rank - 1] = c_r / rank - suffix
        if rank > 1:
            suffix += c_r / (rank * (rank - 1))
    return result


def rank_game(correct_by_rank: Sequence[Any]) -> Game:
    """The brute-force argmin game: players ``1..K`` (ranks), ``v(S) = c_{min(S)}``,
    ``v(empty) = 0``.  ``rank_game(c).shapley()`` equals :func:`argmin_closed_form`."""
    values = [_exact(c, f"c[{index + 1}]") for index, c in enumerate(correct_by_rank)]

    def v(coalition: frozenset) -> Fraction:
        return values[min(coalition) - 1] if coalition else Fraction(0)

    return Game(range(1, len(values) + 1), v)


# ------------------------------------------------- closed forms for recorded selections


def _exact_values(ids: Sequence[str], values: Mapping[str, Any]) -> dict[str, Fraction]:
    """Exact value of every candidate id (all ids must be present in ``values``)."""
    missing = [cid for cid in ids if cid not in values]
    if missing:
        raise ValueError(f"values lacks candidate ids {missing}")
    return {cid: _exact(values[cid], f"values[{cid!r}]") for cid in ids}


def selection_value_game(selector: Selector, candidates: Iterable[Candidate],
                         values: Mapping[str, Any], *, abstain_value: Any = 0,
                         missing_anchor_value: Any = 0,
                         max_players: int = MAX_PLAYERS) -> Game:
    """The selection game over recorded candidates with a per-candidate value.

    Players are the candidate ids (declared order).  ``v(empty) = 0``.  For a non-empty
    coalition ``S`` the selector is re-evaluated on the candidates in ``S`` and

    * ``v(S) = values[chosen id]`` when it selects a candidate;
    * ``v(S) = abstain_value`` when it abstains (:class:`~jepadag.selectors.Abstention`);
    * ``v(S) = missing_anchor_value`` when it raises
      :class:`~jepadag.selectors.MissingAnchor` (an anchor-required policy evaluated on a
      coalition without the anchor).

    Every other selector error propagates.  ``values`` must give an exact number
    (int, bool, Fraction) for every candidate id; e.g. ``1[candidate is correct]``.  Each
    coalition is a pure re-evaluation; enumeration (``.shapley()``) costs ``2^K``
    selections and is refused above ``max_players``.
    """
    ordered = order_candidates(candidates)
    by_id = {c.id: c for c in ordered}
    players = tuple(by_id)
    exact = _exact_values(players, values)
    abstain = _exact(abstain_value, "abstain_value")
    missing = _exact(missing_anchor_value, "missing_anchor_value")

    def v(coalition: frozenset) -> Fraction:
        if not coalition:
            return Fraction(0)
        try:
            outcome = selector.select_or_abstain(by_id[p] for p in players if p in coalition)
        except MissingAnchor:
            return missing
        if isinstance(outcome, Abstention):
            return abstain
        return exact[outcome.chosen_id]

    return Game(players, v, max_players=max_players)


def _ranked_shapley(ranked_ids: Sequence[str], exact: Mapping[str, Fraction],
                    all_ids: Sequence[str]) -> dict[str, Fraction]:
    """Shapley values of ``v(S) = value of the best-ranked member of S among ranked_ids``
    (0 if S holds none of them); ids outside ``ranked_ids`` are null players."""
    phi = dict.fromkeys(all_ids, Fraction(0))
    for cid, credit in zip(ranked_ids, argmin_closed_form([exact[cid] for cid in ranked_ids])):
        phi[cid] = credit
    return phi


def selection_closed_form(selector: Selector, candidates: Iterable[Candidate],
                          values: Mapping[str, Any], *, abstain_value: Any = 0,
                          missing_anchor_value: Any = 0) -> dict[str, Fraction] | None:
    """Exact Shapley values of :func:`selection_value_game` in closed form, or ``None``.

    Returns ``{candidate id: Fraction}`` in declared order, equal to
    ``selection_value_game(selector, candidates, values, ...).shapley()``, in
    ``O(K log K)`` arithmetic operations instead of ``2^K`` selections -- for exactly the
    configurations listed here, each of which reduces to a fixed ranking of the
    candidates (the winner of every coalition is its best-ranked member):

    * :class:`~jepadag.selectors.ArgminEnergy`, both tie-breaks: rank by
      (energy, decision order).
    * :class:`~jepadag.selectors.ThresholdAccept` with ``fallback="argmin"`` (same
      ranking) or ``fallback="abstain"`` (the acceptable candidates ranked by
      (energy, decision order); a coalition without one is worth ``abstain_value``).
    * :class:`~jepadag.selectors.FirstAccept` with ``fallback="argmin"`` (acceptable
      candidates by decision order, then the rest by (energy, decision order)) or
      ``fallback="abstain"`` (acceptable candidates by decision order).
    * :class:`~jepadag.selectors.EnergyAnchored` (and subclasses that do not override the
      policy, e.g. the INTACT adapter's ``GuardedSelect``) with ``margin == 0`` and
      ``anchor_by="flag"``, in two cases.  (a) ``on_missing_anchor="first"`` with
      ``tie_break="lowest_order"``: the flagged anchor is an ordinary player and the game
      is the rank game of (energy, anchor first, declared order); coalitions without the
      flagged anchor re-anchor on their first candidate, which this ranking reproduces.
      (b) ``on_missing_anchor="fail"``, both tie-breaks: the anchor is *required*, a
      coalition without it is worth ``missing_anchor_value``; only alternatives with
      strictly lower energy than the anchor can win, ranked by (energy, decision order).

    ``None`` is returned for everything else -- ``margin > 0``, ``anchor_by="content"``,
    ``tie_break="highest_order"`` with the first-candidate fallback, ``fallback="anchor"``,
    voting selectors, and any subclass that overrides the policy (``select``,
    ``select_or_abstain``, ``_decide``, ``_energy``, or the anchor/threshold helpers of the
    supported selectors) -- never an approximate
    value.  The candidates are validated exactly as the selector would validate the full
    pool (malformed candidates raise).  ``values`` must give an exact number for every
    candidate id.  The result satisfies efficiency exactly: it sums to ``v(N)``.
    """
    ordered = order_candidates(candidates)
    ids = [c.id for c in ordered]
    exact = _exact_values(ids, values)
    abstain = _exact(abstain_value, "abstain_value")
    missing = _exact(missing_anchor_value, "missing_anchor_value")
    kind = type(selector)
    if kind.select_or_abstain is not Selector.select_or_abstain or kind.select is not Selector.select:
        return None
    if kind._energy is not Selector._energy:
        return None  # the ranking below reads the energy field directly
    decide = kind._decide
    supported = (ArgminEnergy._decide, ThresholdAccept._decide, FirstAccept._decide,
                 EnergyAnchored._decide)
    if decide not in supported:
        return None
    if decide is EnergyAnchored._decide and (
            kind._anchor_copies is not EnergyAnchored._anchor_copies
            or kind._anchor is not Selector._anchor):
        return None
    if decide in (ThresholdAccept._decide, FirstAccept._decide) and (
            kind._threshold_inputs is not ThresholdAccept._threshold_inputs
            or kind._fall_back is not ThresholdAccept._fall_back):
        return None
    params = selector.params
    try:  # validate the pool exactly as the full merge would (fail-closed on bad input)
        selector.select_or_abstain(ordered)
    except MissingAnchor:
        pass
    k = len(ids)
    step = 1 if selector.tie_break == "lowest_order" else -1
    position = {cid: step * index for index, cid in enumerate(ids)}  # decision order
    energy = {c.id: float(c.output[params["energy_field"]]) for c in ordered}

    def by_energy(pool: Iterable[str]) -> list[str]:
        return sorted(pool, key=lambda cid: (energy[cid], position[cid]))

    def with_null_outcome(ranked: list[str], null_value: Fraction) -> dict[str, Fraction]:
        # v(S) = rank game on `ranked` + null_value * (1[S nonempty] - 1[S meets ranked])
        phi = _ranked_shapley(ranked, exact, ids)
        if null_value != 0:
            for cid in ids:
                phi[cid] += null_value / k
            for cid in ranked:
                phi[cid] -= null_value / len(ranked)
        return phi

    if decide is ArgminEnergy._decide:
        return _ranked_shapley(by_energy(ids), exact, ids)

    if decide in (ThresholdAccept._decide, FirstAccept._decide):
        tau = Fraction(params["tau"])
        acceptable = [cid for cid in ids if Fraction(energy[cid]) <= tau]
        first = decide is FirstAccept._decide
        ranked_ok = (sorted(acceptable, key=position.__getitem__) if first
                     else by_energy(acceptable))
        if params["fallback"] == "abstain":
            return with_null_outcome(ranked_ok, abstain)
        if params["fallback"] == "argmin":
            if not first:
                return _ranked_shapley(by_energy(ids), exact, ids)
            accepted = set(acceptable)
            rest = by_energy(cid for cid in ids if cid not in accepted)
            return _ranked_shapley(ranked_ok + rest, exact, ids)
        return None

    # EnergyAnchored
    if Fraction(params["margin"]) != 0 or params.get("anchor_by", "flag") != "flag":
        return None
    flagged = [c.id for c in ordered if c.output.get(params["anchor_field"]) is True]
    if params.get("on_missing_anchor", "first") == "first":
        if selector.tie_break != "lowest_order":
            return None
        anchor_set = set(flagged)
        ranked = sorted(ids, key=lambda cid: (energy[cid], cid not in anchor_set, position[cid]))
        return _ranked_shapley(ranked, exact, ids)
    # anchor required: v(S) = missing if the anchor is absent, else the rank game above
    if not flagged:  # every non-empty coalition is anchor-free
        return {cid: missing / k for cid in ids}
    anchor = flagged[0]
    c_anchor = exact[anchor]
    better = by_energy(cid for cid in ids if cid != anchor and energy[cid] < energy[anchor])
    phi = dict.fromkeys(ids, Fraction(0))
    # with a required anchor a and d_r = c_r - c_a over the better alternatives (rank r):
    #   phi_r = d_r / (r (r + 1)) - sum_{j > r} 2 d_j / ((j - 1) j (j + 1))
    suffix = Fraction(0)
    for rank in range(len(better), 0, -1):
        delta = exact[better[rank - 1]] - c_anchor
        phi[better[rank - 1]] = delta / (rank * (rank + 1)) - suffix
        if rank > 1:
            suffix += 2 * delta / ((rank - 1) * rank * (rank + 1))
    full = exact[better[0]] if better else c_anchor
    phi[anchor] = full - sum(phi.values(), Fraction(0))  # efficiency of the anchored part
    if missing != 0:  # + missing * (1[S nonempty] - 1[a in S])
        for cid in ids:
            phi[cid] += missing / k
        phi[anchor] -= missing
    return phi


# ------------------------------------------------------------- sampling estimator


@dataclass(frozen=True)
class ShapleyEstimate:
    """Result of :func:`shapley_estimate` -- an *estimate*, not an exact attribution.

    ``values``         per player, the exact mean (a Fraction) of the sampled marginals;
    ``stderr``         per player, the float standard error of that mean (sample standard
                       deviation of the independent units / sqrt(units));
    ``ci``             per player, ``(lo, hi)`` Fractions around the mean; empty when
                       ``ci_method == "none"``;
    ``ci_method``      ``"hoeffding_union"``, ``"normal_approx"`` or ``"none"``;
    ``confidence``     the requested level;
    ``n_permutations`` permutations evaluated; ``n_units`` independent sampling units
                       (antithetic pairs count once);
    ``evaluations``    number of coalition values computed;
    ``antithetic`` / ``seed``  how the permutations were drawn (``seed`` is None for
                       explicitly supplied permutations).
    """

    values: dict
    stderr: dict
    ci: dict
    ci_method: str
    confidence: float
    n_permutations: int
    n_units: int
    evaluations: int
    antithetic: bool
    seed: int | None


def _game_parts(game: Any) -> tuple[tuple, Callable[[frozenset], Fraction]]:
    """Players and an *unmemoized* exact value function of a game-like object."""
    if isinstance(game, Game):
        raw = game._value
        return game.players, lambda s: _exact(raw(s), "sampled coalition")
    players = getattr(game, "players", None)
    if players is None or not callable(game):
        raise TypeError("shapley_estimate needs a Game or a callable with a .players attribute")
    items = tuple(players)
    if len(set(items)) != len(items):
        raise ValueError("players must be unique")
    return items, lambda s: _exact(game(s), "sampled coalition")


def _range_number(value: Any, what: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise TypeError(f"{what} must be a number, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{what} must be finite")
    return Fraction(value)


def shapley_estimate(game: Any, n_permutations: int | None = None, *, seed: int | None = None,
                     antithetic: bool = True, marginal_range: tuple[Any, Any] | None = None,
                     confidence: float = 0.95,
                     permutations: Iterable[Sequence[Hashable]] | None = None) -> ShapleyEstimate:
    """Estimate Shapley values by sampling permutations (no ``2^n`` table; any player count).

    For each sampled permutation the players are added one at a time and every player's
    marginal contribution ``v(prefix + i) - v(prefix)`` is recorded; the estimate for a
    player is the exact (Fraction) mean of its sampled marginals.  This is an unbiased
    estimate of the Shapley value, not the Shapley value.  Cost: ``1 + n * n_permutations``
    coalition evaluations, all through the game's value function without memoization.

    Sampling.  Permutations are drawn with ``random.Random(seed).shuffle`` on the game's
    player order, so the result is a deterministic function of ``(game, n_permutations,
    seed, antithetic)`` (for the ``random`` module of the running Python).  ``seed`` is
    required and must be an int.  With ``antithetic=True`` each drawn permutation is
    followed by its reverse; ``n_permutations`` must then be even, and the independent
    sampling unit is the pair (its two marginals averaged).  At least two units are needed.

    Interval.  With ``marginal_range=(a, b)`` -- bounds the caller asserts on every
    marginal contribution of every player (``(-1, 1)`` for a 0/1-valued game) --
    ``ci_method`` is ``"hoeffding_union"``: half-width
    ``(b - a) * sqrt(ln(2 n / (1 - confidence)) / (2 * units))``, the Hoeffding bound with
    a union bound over the ``n`` players, so that *all* intervals contain their Shapley
    value simultaneously with probability at least ``confidence`` over the sampling.  The
    guarantee holds only if the range is right; a sampled marginal outside it raises
    ``ValueError`` (the unsampled ones are not checked).  The half-width is computed in
    binary64 and rounded outward.  Without ``marginal_range`` the method is
    ``"normal_approx"``: ``mean +- z * stderr`` per player with no union bound; it is an
    asymptotic approximation with no finite-sample guarantee.

    ``permutations=`` replaces sampling by an explicit iterable of permutations (each a
    reordering of all players); ``n_permutations``/``seed`` must then be omitted,
    ``antithetic`` is ignored, and no interval is reported (``ci_method="none"``), since
    nothing is known about how they were chosen.  Supplying all ``n!`` permutations
    reproduces the exact Shapley vector.
    """
    players, value = _game_parts(game)
    n = len(players)
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) \
            or not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence!r}")
    bounds: tuple[Fraction, Fraction] | None = None
    if marginal_range is not None:
        low, high = marginal_range
        bounds = (_range_number(low, "marginal_range[0]"), _range_number(high, "marginal_range[1]"))
        if not bounds[0] < bounds[1]:
            raise ValueError("marginal_range must satisfy a < b")

    explicit = permutations is not None
    if explicit:
        if n_permutations is not None or seed is not None:
            raise ValueError("pass either permutations= or (n_permutations, seed), not both")
        perms = [tuple(perm) for perm in permutations]
        player_set = frozenset(players)
        for perm in perms:
            if len(perm) != n or frozenset(perm) != player_set:
                raise ValueError(f"not a permutation of the players: {perm!r}")
        if not perms:
            raise ValueError("permutations is empty")
        unit_size = 1
    else:
        if isinstance(n_permutations, bool) or not isinstance(n_permutations, int) \
                or n_permutations < 1:
            raise ValueError(f"n_permutations must be a positive int, got {n_permutations!r}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed is required and must be an int")
        unit_size = 2 if antithetic else 1
        if n_permutations % unit_size:
            raise ValueError("antithetic sampling needs an even n_permutations")
        if n_permutations // unit_size < 2:
            raise ValueError("at least two independent sampling units are required")
        rng = random.Random(seed)
        perms = []
        for _ in range(n_permutations // unit_size):
            order = list(players)
            rng.shuffle(order)
            perms.append(tuple(order))
            if antithetic:
                perms.append(tuple(reversed(order)))

    empty_value = value(frozenset())
    evaluations = 1
    totals = dict.fromkeys(players, Fraction(0))
    squares = dict.fromkeys(players, Fraction(0))
    unit: dict = {}
    for index, perm in enumerate(perms):
        previous = empty_value
        members: set = set()
        for player in perm:
            members.add(player)
            current = value(frozenset(members))
            evaluations += 1
            marginal = current - previous
            if bounds is not None and not bounds[0] <= marginal <= bounds[1]:
                raise ValueError(f"marginal contribution {marginal} of {player!r} lies outside "
                                 f"marginal_range {marginal_range!r}")
            unit[player] = unit.get(player, Fraction(0)) + marginal
            previous = current
        if (index + 1) % unit_size == 0:
            for player in players:
                sample = unit[player] / unit_size
                totals[player] += sample
                squares[player] += sample * sample
            unit = {}
    units = len(perms) // unit_size
    means = {p: totals[p] / units for p in players}
    stderr: dict = {}
    for p in players:
        if units < 2:
            stderr[p] = None
            continue
        variance = (squares[p] - totals[p] * totals[p] / units) / (units - 1)
        stderr[p] = math.sqrt(float(max(variance, Fraction(0)) / units))

    ci: dict = {}
    if explicit:
        method = "none"
    elif bounds is not None:
        method = "hoeffding_union"
        delta = 1.0 - confidence
        half = float(bounds[1] - bounds[0]) * math.sqrt(math.log(2.0 * max(n, 1) / delta) / (2.0 * units))
        half = math.nextafter(math.nextafter(half, math.inf), math.inf)  # round outward
        ci = {p: (means[p] - Fraction(half), means[p] + Fraction(half)) for p in players}
    else:
        method = "normal_approx"
        z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
        ci = {p: (means[p] - Fraction(z * stderr[p]), means[p] + Fraction(z * stderr[p]))
              for p in players}
    return ShapleyEstimate(values=means, stderr=stderr, ci=ci, ci_method=method,
                           confidence=float(confidence), n_permutations=len(perms),
                           n_units=units, evaluations=evaluations,
                           antithetic=bool(antithetic) and not explicit,
                           seed=None if explicit else seed)


# ------------------------------------------------------------- structure helpers


def _check_blocks(game: Game, blocks: Mapping[Hashable, Iterable[Hashable]] | Sequence[Iterable[Hashable]],
                  what: str) -> list[tuple[Hashable, frozenset]]:
    """Validate named blocks: non-empty, pairwise disjoint sets of the game's players."""
    items = list(blocks.items()) if isinstance(blocks, Mapping) else list(enumerate(blocks))
    known = frozenset(game.players)
    seen: set = set()
    out: list[tuple[Hashable, frozenset]] = []
    for name, members in items:
        block = frozenset(members)
        if not block:
            raise ValueError(f"{what} {name!r} is empty")
        if not block <= known:
            raise ValueError(f"{what} {name!r} has non-players {sorted(map(repr, block - known))}")
        if block & seen:
            raise ValueError(f"{what} {name!r} overlaps another one on "
                             f"{sorted(map(repr, block & seen))}")
        seen |= block
        out.append((name, block))
    return out


def group_game(game: Game, groups: Mapping[Hashable, Iterable[Hashable]], *,
               always_present: bool = True, max_players: int = MAX_PLAYERS) -> Game:
    """The game whose players are named *groups* of ``game``'s players.

    A group is present iff all its members are: for a set ``G`` of group names,
    ``v'(G) = game(union of the members of the groups in G, plus the ungrouped players
    if always_present)``.  The groups must be non-empty and pairwise disjoint (they
    partition a subset of the players).  Ungrouped players are in every coalition
    (``always_present=True``, the default) or in none (``False``).

    Note ``v'(empty)`` is ``game(ungrouped players)`` under ``always_present=True``, which
    need not be 0; the grouped Shapley values then sum to ``v'(all) - v'(empty)``.  Values
    come from ``game`` (memoized there), so no new evaluation semantics are introduced.
    """
    blocks = _check_blocks(game, groups, "group")
    members = dict(blocks)
    grouped = frozenset().union(*members.values()) if members else frozenset()
    rest = frozenset(game.players) - grouped if always_present else frozenset()

    def v(coalition: frozenset) -> Fraction:
        present = set(rest)
        for name in coalition:
            present |= members[name]
        return game(present)

    return Game(tuple(members), v, max_players=max_players)


def banzhaf(game: Game) -> dict[Hashable, Fraction]:
    """Exact Banzhaf values ``beta_i = 2^-(n-1) * sum_{S subset N\\{i}} (v(S | {i}) - v(S))``
    by full enumeration (``2^n`` coalition values, players order).  Unlike Shapley values
    they do not in general sum to ``v(N) - v(empty)``."""
    players = game.players
    n = len(players)
    if n == 0:
        return {}
    table = _value_table(players, game)
    scale = Fraction(1, 1 << (n - 1))
    result: dict[Hashable, Fraction] = {}
    for i, player in enumerate(players):
        bit = 1 << i
        total = sum((table[mask | bit] - table[mask] for mask in range(1 << n) if not mask & bit),
                    Fraction(0))
        result[player] = total * scale
    return result


def interaction_index(game: Game, i: Hashable, j: Hashable) -> Fraction:
    """Exact pairwise Shapley interaction index of players ``i != j``:

    ``I_ij = sum_{S subset N\\{i,j}} |S|! (n-|S|-2)! / (n-1)! *
    (v(S|{i,j}) - v(S|{i}) - v(S|{j}) + v(S))``

    by full enumeration.  Positive: the two are complements (worth more together);
    negative: substitutes.  Symmetric in ``i`` and ``j``.
    """
    players = game.players
    if i == j:
        raise ValueError("interaction_index needs two different players")
    for player in (i, j):
        if player not in players:
            raise ValueError(f"not a player of this game: {player!r}")
    n = len(players)
    table = _value_table(players, game)
    bit_i, bit_j = 1 << players.index(i), 1 << players.index(j)
    weights = [Fraction(factorial(size) * factorial(n - size - 2), factorial(n - 1))
               for size in range(n - 1)]
    total = Fraction(0)
    for mask in range(1 << n):
        if mask & bit_i or mask & bit_j:
            continue
        delta = table[mask | bit_i | bit_j] - table[mask | bit_i] - table[mask | bit_j] + table[mask]
        total += weights[bin(mask).count("1")] * delta
    return total


def owen(game: Game, unions: Sequence[Iterable[Hashable]]) -> dict[Hashable, Fraction]:
    """Exact Owen (coalition-structure) values for a priori ``unions``.

    ``unions`` are non-empty, pairwise disjoint sets of players; every player not listed
    forms a union of its own.  The Owen value of a player is its expected marginal
    contribution over the permutations in which the members of every union are adjacent
    (unions in uniformly random order, members in uniformly random order inside each).
    It is efficient, and the totals per union are the Shapley values of the game played
    between unions.  Computed by enumeration: for a player in a union of size ``u`` among
    ``m`` unions, ``2^(m-1) * 2^(u-1)`` marginals.  Returned in ``game.players`` order.
    """
    blocks = [block for _, block in _check_blocks(game, list(unions), "union")]
    listed = frozenset().union(*blocks) if blocks else frozenset()
    blocks += [frozenset([p]) for p in game.players if p not in listed]
    m = len(blocks)
    outer = [Fraction(factorial(size) * factorial(m - size - 1), factorial(m)) for size in range(m)]
    result: dict[Hashable, Fraction] = {}
    for player in game.players:
        k = next(index for index, block in enumerate(blocks) if player in block)
        mates = [p for p in game.players if p in blocks[k] and p != player]
        u = len(mates) + 1
        inner = [Fraction(factorial(size) * factorial(u - size - 1), factorial(u)) for size in range(u)]
        others = [block for index, block in enumerate(blocks) if index != k]
        total = Fraction(0)
        for chosen in _subsets(range(len(others))):
            base = frozenset().union(*(others[index] for index in chosen)) if chosen else frozenset()
            for inside in _subsets(mates):
                gain = game(base | inside | {player}) - game(base | inside)
                total += outer[len(chosen)] * inner[len(inside)] * gain
        result[player] = total
    return result


# ------------------------------------------------------------ help/hurt ledger


@dataclass(frozen=True)
class HelpHurt:
    """Help/hurt ledger entry for one merged run.

    ``outcome`` is ``"help"`` (merge correct though not every branch was), ``"hurt"``
    (merge wrong though some branch was correct -- a dilution) or ``"neutral"``.
    ``net = 1[merge correct] - branch_accuracy`` (exact), the run's net effect of merging
    over the expected single-pass score.
    """

    outcome: str
    net: Fraction
    branch_accuracy: Fraction
    merge_correct: bool
    k: int
    n_correct_branches: int


def _bool_flag(value: Any, what: str) -> bool:
    """Accept bool or int 0/1 as a correctness flag."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise TypeError(f"{what} must be a bool (or 0/1), got {value!r}")


def help_hurt(merge_correct: bool, branch_correct: Sequence[bool]) -> HelpHurt:
    """Classify one run on the exact help/hurt ledger (see :class:`HelpHurt`).

    ``branch_correct`` lists, per merged branch, whether that branch alone was correct
    (re-judged offline against gold).  Requires at least one branch.
    """
    merged = _bool_flag(merge_correct, "merge_correct")
    flags = [_bool_flag(b, f"branch_correct[{i}]") for i, b in enumerate(branch_correct)]
    if not flags:
        raise ValueError("help_hurt needs at least one branch")
    n_correct = sum(flags)
    accuracy = Fraction(n_correct, len(flags))
    if merged and n_correct < len(flags):
        outcome = "help"
    elif not merged and n_correct > 0:
        outcome = "hurt"
    else:
        outcome = "neutral"
    return HelpHurt(outcome, Fraction(int(merged)) - accuracy, accuracy, merged, len(flags),
                    n_correct)


def net_identity_check(runs: Iterable[Any]) -> dict[str, Any]:
    """Verify the exact ledger identity over runs.

    Each run is a ``(merge_correct, branch_correct)`` pair (per-branch flags are needed,
    so a bare :class:`HelpHurt` is refused).  With
    ``n`` runs, the direct net effect ``mean_r 1[m_r] - mean_r acc_r`` must equal the
    ledger form ``(1/n) sum_r (1/K_r) sum_i (1[m_r and not b_ri] - 1[not m_r and b_ri])``
    (for constant ``K`` this is the ``/(nK)`` formula).  Returns ``{"n_runs", "help",
    "hurt", "neutral", "merge_accuracy", "branch_accuracy", "net", "net_from_ledger",
    "ok"}`` with exact Fractions.  Requires at least one run.
    """
    entries: list[tuple[bool, list[bool]]] = []
    outcomes = {"help": 0, "hurt": 0, "neutral": 0}
    for index, run in enumerate(runs):
        if isinstance(run, HelpHurt):
            raise TypeError("net_identity_check needs per-branch flags; pass "
                            "(merge_correct, branch_correct) pairs, not HelpHurt")
        try:
            merged_raw, branches_raw = run
        except (TypeError, ValueError):
            raise TypeError(f"run {index} must be a (merge_correct, branch_correct) pair") from None
        entry = help_hurt(merged_raw, branches_raw)
        outcomes[entry.outcome] += 1
        entries.append((entry.merge_correct,
                        [_bool_flag(b, "branch flag") for b in branches_raw]))
    if not entries:
        raise ValueError("net_identity_check needs at least one run")
    n = len(entries)
    merge_accuracy = Fraction(sum(m for m, _ in entries), n)
    branch_accuracy = sum((Fraction(sum(b), len(b)) for _, b in entries), Fraction(0)) / n
    ledger = Fraction(0)
    for merged, branches in entries:
        per_run = sum(int(merged and not b) - int((not merged) and b) for b in branches)
        ledger += Fraction(per_run, len(branches))
    ledger /= n
    net = merge_accuracy - branch_accuracy
    return {"n_runs": n, **outcomes, "merge_accuracy": merge_accuracy,
            "branch_accuracy": branch_accuracy, "net": net, "net_from_ledger": ledger,
            "ok": net == ledger}

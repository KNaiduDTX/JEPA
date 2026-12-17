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
* the closed form of Shapley under an argmin merge (:func:`argmin_closed_form`);
* the help/hurt ledger of a merge (:func:`help_hurt`, :func:`net_identity_check`).

Leave-one-out sign convention (as in the paper's certificate):
``loo(players, v)[i] = v(N \\ {i}) - v(N)``, i.e. the change in value when ``i`` is
removed (+1: removing ``i`` would make the merge correct).  The verifier ledger
``delta_v = v(N) - v(N \\ {V})`` is the opposite-signed quantity for the verifier.

Standard-library only; imports nothing from jepadag but :mod:`jepadag.selectors`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import factorial
from typing import Any, Callable, Hashable, Iterable, Mapping, Sequence

from .selectors import Candidate, Selection, Selector, order_candidates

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

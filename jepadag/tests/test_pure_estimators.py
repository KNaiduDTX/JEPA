"""Pure-layer attribution extensions: closed forms for recorded selections, the seeded
permutation-sampling estimator, grouped players, Owen / Banzhaf values and the pairwise
interaction index.  Every closed form and index is checked against brute force."""

from __future__ import annotations

import random
import time
from fractions import Fraction as F
from itertools import combinations, permutations

import pytest

from jepadag.adapters.intact import GuardedSelect
from jepadag.attribution import (
    Game,
    ShapleyEstimate,
    argmin_closed_form,
    banzhaf,
    game_from_selector,
    group_game,
    interaction_index,
    owen,
    selection_closed_form,
    selection_value_game,
    shapley_estimate,
)
from jepadag.selectors import (
    ArgminEnergy,
    Candidate,
    EnergyAnchored,
    EnergyWeightedVote,
    FirstAccept,
    GreedyAnchored,
    MajorityVote,
    MalformedCandidate,
    ThresholdAccept,
)

ENERGY_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.9 - 0.5]  # few levels: energy ties are common


def random_pool(rng, k, anchored):
    flag = rng.randrange(k) if anchored else None
    return [Candidate(f"c{i}", {"final_answer": str(rng.randrange(3)),
                                "energy": rng.choice(ENERGY_LEVELS),
                                **({"anchor": True} if i == flag else {})}) for i in range(k)]


SUPPORTED = [
    lambda: ArgminEnergy(),
    lambda: ArgminEnergy(tie_break="highest_order"),
    lambda: EnergyAnchored(),
    lambda: GuardedSelect(key="final_answer"),
    lambda: EnergyAnchored(on_missing_anchor="fail"),
    lambda: EnergyAnchored(on_missing_anchor="fail", tie_break="highest_order"),
    lambda: ThresholdAccept(tau=0.25),
    lambda: ThresholdAccept(tau=0.25, tie_break="highest_order"),
    lambda: ThresholdAccept(tau=0.25, fallback="abstain"),
    lambda: ThresholdAccept(tau=0.3, fallback="abstain", tie_break="highest_order"),
    lambda: FirstAccept(tau=0.3),
    lambda: FirstAccept(tau=0.3, tie_break="highest_order"),
    lambda: FirstAccept(tau=0.25, fallback="abstain"),
]
UNSUPPORTED = [
    lambda: EnergyAnchored(margin=0.15),
    lambda: EnergyAnchored(margin=0.15, on_missing_anchor="fail"),
    lambda: EnergyAnchored(tie_break="highest_order"),
    lambda: EnergyAnchored(anchor_by="content"),
    lambda: EnergyAnchored(anchor_by="content", on_missing_anchor="fail"),
    lambda: ThresholdAccept(tau=0.3, fallback="anchor"),
    lambda: FirstAccept(tau=0.3, fallback="anchor"),
    lambda: MajorityVote(),
    lambda: EnergyWeightedVote(tau=0.3),
    lambda: GreedyAnchored(),
]


# ------------------------------------------------------------------- closed forms


def test_selection_closed_form_equals_brute_force_on_random_pools():
    rng = random.Random(20260)
    seen: dict[int, int] = {}
    for trial in range(300):
        index = trial % len(SUPPORTED)
        selector = SUPPORTED[index]()
        k = rng.randint(1, 9) if trial % 10 else 9
        pool = random_pool(rng, k, anchored=rng.random() < 0.75)
        binary = rng.random() < 0.5
        values = {c.id: (rng.randint(0, 1) if binary else F(rng.randint(-3, 3), rng.randint(1, 4)))
                  for c in pool}
        null = F(rng.randint(-2, 2), 2)
        closed = selection_closed_form(selector, pool, values, abstain_value=null,
                                       missing_anchor_value=null)
        assert closed is not None, selector
        game = selection_value_game(selector, pool, values, abstain_value=null,
                                    missing_anchor_value=null)
        assert closed == game.shapley(), (selector, pool, values)
        assert all(isinstance(x, F) for x in closed.values())
        assert list(closed) == [c.id for c in pool]
        assert sum(closed.values()) == game(game.grand)  # efficiency, exactly (v(empty) = 0)
        seen[index] = seen.get(index, 0) + 1
    assert len(seen) == len(SUPPORTED) and min(seen.values()) >= 20


def test_selection_closed_form_default_null_values_are_zero_and_match_corr_game():
    rng = random.Random(5)
    for _ in range(60):
        pool = random_pool(rng, rng.randint(1, 7), anchored=True)
        gold = "1"
        values = {c.id: int(c.output["final_answer"] == gold) for c in pool}
        for selector in (ArgminEnergy(), EnergyAnchored(), ArgminEnergy(tie_break="highest_order")):
            closed = selection_closed_form(selector, pool, values)
            # the selection game with 1[correct] values is the existing 'corr' merge game
            assert closed == game_from_selector(pool, selector, gold).shapley()
        required = EnergyAnchored(on_missing_anchor="fail")
        closed = selection_closed_form(required, pool, values)
        assert closed == selection_value_game(required, pool, values).shapley()
        anchor = next(c.id for c in pool if c.output.get("anchor"))
        energy = {c.id: c.output["energy"] for c in pool}
        for cid, credit in closed.items():  # candidates that can never beat the anchor: null
            if cid != anchor and energy[cid] >= energy[anchor]:
                assert credit == 0


@pytest.mark.parametrize("build", UNSUPPORTED)
def test_selection_closed_form_returns_none_where_no_closed_form_is_proven(build):
    rng = random.Random(9)
    pool = random_pool(rng, 5, anchored=True)
    for c in pool:
        c.output["score"] = 1.0
    assert selection_closed_form(build(), pool, {c.id: 1 for c in pool}) is None


def test_unsupported_configurations_really_differ_from_the_rank_game():
    """Why None and not the argmin formula: a counterexample for margin > 0 and for
    highest_order with the first-candidate fallback."""
    pool = [Candidate("c0", {"final_answer": "a", "energy": 0.4, "anchor": True}),
            Candidate("c1", {"final_answer": "b", "energy": 0.3}),
            Candidate("c2", {"final_answer": "c", "energy": 0.1})]
    values = {"c0": 0, "c1": 1, "c2": 0}
    rank_formula = selection_closed_form(EnergyAnchored(), pool, values)
    assert rank_formula == selection_value_game(EnergyAnchored(), pool, values).shapley()
    margin = selection_value_game(EnergyAnchored(margin=0.15), pool, values).shapley()
    assert margin != rank_formula
    # highest_order with the first-candidate fallback: c2 beats c1 in the triple (tie among
    # alternatives -> highest order) but c1 beats c2 in the pair (c1 is the anchor there),
    # so the winner is not the best member under any fixed ranking
    tied = [Candidate("c0", {"final_answer": "a", "energy": 0.2}),
            Candidate("c1", {"final_answer": "b", "energy": 0.1}),
            Candidate("c2", {"final_answer": "c", "energy": 0.1})]
    hi = EnergyAnchored(tie_break="highest_order")
    assert hi.select(tied).chosen_id == "c2" and hi.select(tied[1:]).chosen_id == "c1"
    tied_values = {"c0": 0, "c1": 1, "c2": 0}
    brute = selection_value_game(hi, tied, tied_values).shapley()
    for order in permutations(["c0", "c1", "c2"]):
        assert dict(zip(order, argmin_closed_form([tied_values[c] for c in order]))) != brute


def test_selection_closed_form_validation_and_subclass_safety():
    pool = random_pool(random.Random(1), 4, anchored=True)
    values = {c.id: 1 for c in pool}
    with pytest.raises(ValueError, match="lacks candidate ids"):
        selection_closed_form(ArgminEnergy(), pool, {"c0": 1})
    with pytest.raises(TypeError):
        selection_closed_form(ArgminEnergy(), pool, {**values, "c1": 0.5})  # floats refused
    broken = pool + [Candidate("c9", {"final_answer": "x"})]
    with pytest.raises(MalformedCandidate):
        selection_closed_form(ArgminEnergy(), broken, {**values, "c9": 1})
    two_flags = [Candidate("a", {"final_answer": "x", "energy": 0.1, "anchor": True}),
                 Candidate("b", {"final_answer": "y", "energy": 0.2, "anchor": True})]
    with pytest.raises(MalformedCandidate):
        selection_closed_form(EnergyAnchored(), two_flags, {"a": 1, "b": 0})

    class Reversed(ArgminEnergy):  # a subclass that overrides the policy gets no closed form
        name = "wp3_reversed_argmin"

        def _decide(self, ordered, decision_order, answers):
            return super()._decide(ordered, decision_order[::-1], answers)

    assert selection_closed_form(Reversed(), pool, values) is None

    class Renamed(ArgminEnergy):  # same policy under another name: still the closed form
        name = "wp3_renamed_argmin"

    assert selection_closed_form(Renamed(), pool, values) == \
        selection_value_game(Renamed(), pool, values).shapley()
    # no flagged anchor anywhere under 'fail': every coalition is worth the missing value
    bare = [Candidate(f"c{i}", {"final_answer": "x", "energy": 0.1 * i}) for i in range(4)]
    required = EnergyAnchored(on_missing_anchor="fail")
    got = selection_closed_form(required, bare, dict.fromkeys("c0 c1 c2 c3".split(), 1),
                                missing_anchor_value=F(1, 2))
    assert got == selection_value_game(required, bare, dict.fromkeys("c0 c1 c2 c3".split(), 1),
                                       missing_anchor_value=F(1, 2)).shapley()
    assert set(got.values()) == {F(1, 8)}


@pytest.mark.parametrize("build", [
    lambda: ArgminEnergy(),
    lambda: GuardedSelect(key="final_answer"),
    lambda: EnergyAnchored(on_missing_anchor="fail", tie_break="highest_order"),
    lambda: ThresholdAccept(tau=0.2, fallback="abstain"),
    lambda: FirstAccept(tau=0.2),
])
def test_selection_closed_form_handles_a_guarded_a_sized_pool_in_under_a_second(build):
    rng = random.Random(385)
    k = 385
    pool = [Candidate(f"v{i // 128}_s{i}", {"final_answer": f"plan{rng.randrange(40)}",
                                            "energy": rng.choice([0.05 * j for j in range(1, 30)]),
                                            **({"anchor": True} if i == 0 else {})})
            for i in range(k)]
    values = {c.id: rng.randint(0, 1) for c in pool}
    selector = build()
    start = time.perf_counter()
    closed = selection_closed_form(selector, pool, values)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, elapsed
    assert closed is not None and len(closed) == k
    full = selector.select_or_abstain(pool)
    assert sum(closed.values()) == values[full.chosen_id]  # efficiency at K = 385, exactly
    with pytest.raises(ValueError, match="exceed max_players"):
        selection_value_game(selector, pool, values)  # enumeration is refused, as before


# ---------------------------------------------------------------------- sampling


def majority_game(correct_flags):
    """Planted majority game: v(S) = 1 iff strictly more correct than wrong members."""
    flags = dict(enumerate(correct_flags))

    def v(coalition):
        right = sum(flags[p] for p in coalition)
        return int(right > len(coalition) - right)

    return Game(tuple(flags), v)


def test_shapley_estimate_is_deterministic_for_a_fixed_seed():
    game = majority_game([1, 1, 0, 1, 0])
    a = shapley_estimate(game, 40, seed=3, marginal_range=(-1, 1))
    b = shapley_estimate(majority_game([1, 1, 0, 1, 0]), 40, seed=3, marginal_range=(-1, 1))
    assert a == b and isinstance(a, ShapleyEstimate)
    assert shapley_estimate(game, 40, seed=4, marginal_range=(-1, 1)).values != a.values
    assert shapley_estimate(game, 40, seed=3, antithetic=False).values != a.values
    assert a.n_permutations == 40 and a.n_units == 20 and a.evaluations == 1 + 5 * 40
    assert a.antithetic is True and a.seed == 3 and a.confidence == 0.95
    assert all(isinstance(x, F) for x in a.values.values())
    assert sum(a.values.values()) == game(game.grand) - game(())  # every permutation telescopes
    plain = shapley_estimate(game, 40, seed=3, antithetic=False)
    assert plain.n_units == 40 and plain.antithetic is False and plain.ci_method == "normal_approx"


def test_shapley_estimate_equals_exact_shapley_when_all_permutations_are_forced():
    rng = random.Random(2)
    table = {frozenset(s): F(rng.randint(-4, 4), rng.randint(1, 3))
             for size in range(5) for s in combinations(range(4), size)}
    game = Game(range(4), table.__getitem__)
    est = shapley_estimate(game, permutations=permutations(range(4)))
    assert est.values == game.shapley()
    assert est.n_permutations == 24 and est.ci_method == "none" and est.ci == {}
    assert est.seed is None and est.evaluations == 1 + 4 * 24
    with pytest.raises(ValueError, match="not a permutation"):
        shapley_estimate(game, permutations=[(0, 1, 2)])
    with pytest.raises(ValueError, match="not both"):
        shapley_estimate(game, 10, seed=1, permutations=permutations(range(4)))


def test_hoeffding_interval_covers_the_exact_value_on_a_planted_majority_game():
    flags = [1, 1, 1, 0, 0, 1, 0]
    exact = majority_game(flags).shapley()
    covered = 0
    for seed in range(300):
        est = shapley_estimate(majority_game(flags), 60, seed=seed, marginal_range=(-1, 1))
        assert est.ci_method == "hoeffding_union"
        covered += all(est.ci[p][0] <= exact[p] <= est.ci[p][1] for p in exact)
    assert covered >= 0.95 * 300, covered
    est = shapley_estimate(majority_game(flags), 60, seed=0, marginal_range=(-1, 1))
    lo, hi = est.ci[0]
    # half-width = (b - a) * sqrt(ln(2 n / delta) / (2 * units)), n = 7 players, 30 pairs
    import math
    want = 2 * math.sqrt(math.log(2 * 7 / 0.05) / (2 * 30))
    assert float(hi - lo) / 2 == pytest.approx(want, rel=1e-12) and float(hi - lo) / 2 >= want
    assert (lo + hi) / 2 == est.values[0]
    narrower = shapley_estimate(majority_game(flags), 600, seed=0, marginal_range=(-1, 1))
    assert narrower.ci[0][1] - narrower.ci[0][0] < hi - lo
    looser = shapley_estimate(majority_game(flags), 60, seed=0, marginal_range=(-1, 1), confidence=0.5)
    assert looser.ci[0][1] - looser.ci[0][0] < hi - lo and looser.values == est.values


def test_normal_approximation_is_labelled_and_stderr_is_the_unit_standard_error():
    game = majority_game([1, 0, 1, 1, 0])
    est = shapley_estimate(game, 400, seed=1)
    assert est.ci_method == "normal_approx" and set(est.ci) == set(game.players)
    exact = game.shapley()
    for p in game.players:
        lo, hi = est.ci[p]
        assert lo <= est.values[p] <= hi and est.stderr[p] >= 0
        assert float(hi - lo) / 2 == pytest.approx(1.959963984540054 * est.stderr[p], rel=1e-9)
        assert abs(float(est.values[p] - exact[p])) < 6 * est.stderr[p] + 1e-12
    # recompute one standard error by hand from the same permutations
    rng = random.Random(1)
    samples = []
    for _ in range(200):
        order = list(game.players)
        rng.shuffle(order)
        pair = []
        for perm in (order, order[::-1]):
            before = set(perm[:perm.index(0)])
            pair.append(game(before | {0}) - game(before))
        samples.append(sum(pair) / 2)
    mean = sum(samples) / 200
    var = sum((x - mean) ** 2 for x in samples) / 199
    assert est.values[0] == mean
    assert est.stderr[0] == pytest.approx(float(var / 200) ** 0.5, rel=1e-12)


def test_shapley_estimate_runs_on_a_100_player_argmin_game():
    rng = random.Random(100)
    c = [rng.randint(0, 1) for _ in range(100)]
    c[0], c[1], c[2] = 0, 1, 1
    exact = dict(zip(range(1, 101), argmin_closed_form(c)))
    game = Game(range(1, 101), lambda s: c[min(s) - 1] if s else 0, max_players=100)
    est = shapley_estimate(game, 600, seed=17, marginal_range=(-1, 1))
    assert est.evaluations == 1 + 100 * 600 and len(est.values) == 100
    for player, value in exact.items():
        lo, hi = est.ci[player]
        assert lo <= value <= hi
    assert sum(est.values.values()) == c[0]
    assert not game._memo  # sampling does not fill the game's coalition memo
    with pytest.raises(ValueError, match="exceed max_players"):
        Game(range(1, 101), lambda s: 0)  # exact enumeration still refuses 100 players


def test_shapley_estimate_validation():
    game = majority_game([1, 0, 1])
    with pytest.raises(TypeError, match="seed"):
        shapley_estimate(game, 10)
    with pytest.raises(ValueError, match="even"):
        shapley_estimate(game, 11, seed=0)
    with pytest.raises(ValueError, match="two independent"):
        shapley_estimate(game, 2, seed=0)
    with pytest.raises(ValueError, match="positive int"):
        shapley_estimate(game, 0, seed=0)
    with pytest.raises(ValueError, match="confidence"):
        shapley_estimate(game, 10, seed=0, confidence=1.0)
    with pytest.raises(ValueError, match="a < b"):
        shapley_estimate(game, 10, seed=0, marginal_range=(1, 1))
    with pytest.raises(ValueError, match="outside marginal_range"):
        shapley_estimate(game, 50, seed=0, marginal_range=(0, 1))  # majority has -1 marginals
    with pytest.raises(TypeError):
        shapley_estimate(lambda s: 0, 10, seed=0)
    floaty = Game(range(3), lambda s: 0.5)
    with pytest.raises(TypeError, match="exact"):
        shapley_estimate(floaty, 10, seed=0)

    class Duck:  # any callable with .players works
        players = ("a", "b", "c")

        def __call__(self, coalition):
            return len(coalition) ** 2

    est = shapley_estimate(Duck(), 10, seed=0)
    assert est.values == {"a": 3, "b": 3, "c": 3}


# ------------------------------------------------------------- structure helpers


def random_game(rng, n):
    table = {frozenset(s): F(rng.randint(-5, 5), rng.randint(1, 4))
             for size in range(n + 1) for s in combinations(range(n), size)}
    return Game(range(n), table.__getitem__)


def test_group_game_reproduces_the_hand_computed_content_vector():
    # a wrong plan W with the lowest energy and two recorded copies of the correct plan P
    pool = [Candidate("w", {"final_answer": "W", "energy": 0.1}, order_key=0),
            Candidate("p1", {"final_answer": "P", "energy": 0.2}, order_key=1),
            Candidate("p2", {"final_answer": "P", "energy": 0.3}, order_key=2)]
    slots = game_from_selector(pool, ArgminEnergy(), "P")
    assert slots.shapley() == {"w": F(-2, 3), "p1": F(1, 3), "p2": F(1, 3)}
    content = group_game(slots, {"W": ["w"], "P": ["p1", "p2"]})
    assert content.players == ("W", "P")
    assert [content(s) for s in ((), ("W",), ("P",), ("W", "P"))] == [0, 0, 1, 0]
    assert content.shapley() == {"W": F(-1, 2), "P": F(1, 2)}  # not the slot sums (-2/3, 2/3)
    # ungrouped players: always present (default) or always absent
    only_p = group_game(slots, {"P": ["p1", "p2"]})
    assert only_p(()) == slots(["w"]) == 0 and only_p(("P",)) == slots(["w", "p1", "p2"]) == 0
    absent = group_game(slots, {"P": ["p1", "p2"]}, always_present=False)
    assert absent(()) == 0 and absent(("P",)) == 1 and absent.shapley() == {"P": F(1)}
    with pytest.raises(ValueError, match="overlaps"):
        group_game(slots, {"A": ["w", "p1"], "B": ["p1"]})
    with pytest.raises(ValueError, match="non-players"):
        group_game(slots, {"A": ["zzz"]})
    with pytest.raises(ValueError, match="empty"):
        group_game(slots, {"A": []})


def test_group_game_matches_brute_force_on_random_games():
    rng = random.Random(8)
    for _ in range(40):
        game = random_game(rng, 5)
        groups = {"x": [0, 3], "y": [1]}
        for always in (True, False):
            grouped = group_game(game, groups, always_present=always)
            rest = {2, 4} if always else set()
            for names in ((), ("x",), ("y",), ("x", "y")):
                members = set(rest)
                for name in names:
                    members |= set(groups[name])
                assert grouped(names) == game(members)
            phi = grouped.shapley()
            assert sum(phi.values()) == grouped(("x", "y")) - grouped(())


def test_banzhaf_and_interaction_index_match_brute_force():
    rng = random.Random(55)
    for _ in range(30):
        game = random_game(rng, 5)
        n = 5
        beta = banzhaf(game)
        for i in range(n):
            rest = [p for p in range(n) if p != i]
            total = sum((game(set(s) | {i}) - game(s) for size in range(n) for s in combinations(rest, size)),
                        F(0))
            assert beta[i] == total / 2 ** (n - 1)
        # interaction index, by definition as the expected second difference over orderings
        from math import factorial
        for i, j in combinations(range(n), 2):
            rest = [p for p in range(n) if p not in (i, j)]
            total = F(0)
            for size in range(n - 1):
                weight = F(factorial(size) * factorial(n - size - 2), factorial(n - 1))
                for s in combinations(rest, size):
                    s = set(s)
                    total += weight * (game(s | {i, j}) - game(s | {i}) - game(s | {j}) + game(s))
            assert interaction_index(game, i, j) == total == interaction_index(game, j, i)
    # known values: unanimity game on {0, 1} (pure complements), and pure substitutes
    both = Game(range(3), lambda s: int({0, 1} <= s))
    assert interaction_index(both, 0, 1) == 1 and interaction_index(both, 0, 2) == 0
    assert banzhaf(both) == {0: F(1, 2), 1: F(1, 2), 2: F(0)}
    either = Game(range(2), lambda s: int(bool(s)))
    assert interaction_index(either, 0, 1) == -1
    additive = Game(range(3), lambda s: sum(s))
    assert interaction_index(additive, 1, 2) == 0 and banzhaf(additive) == additive.shapley()
    with pytest.raises(ValueError):
        interaction_index(both, 0, 0)
    with pytest.raises(ValueError):
        interaction_index(both, 0, 9)
    assert banzhaf(Game((), lambda s: 0)) == {}


def test_owen_value_matches_union_respecting_permutations():
    rng = random.Random(77)
    for _ in range(15):
        game = random_game(rng, 5)
        unions = [[0, 1], [2, 3, 4]] if rng.random() < 0.5 else [[1, 4]]
        blocks = [list(u) for u in unions]
        blocks += [[p] for p in range(5) if not any(p in u for u in unions)]
        totals = dict.fromkeys(range(5), F(0))
        count = 0
        for block_order in permutations(range(len(blocks))):
            inner_orders = [list(permutations(blocks[b])) for b in block_order]

            def expand(index, prefix):
                nonlocal count
                if index == len(inner_orders):
                    count += 1
                    seen: set = set()
                    for player in prefix:
                        totals[player] += game(seen | {player}) - game(seen)
                        seen.add(player)
                    return
                for inner in inner_orders[index]:
                    expand(index + 1, prefix + list(inner))

            expand(0, [])
        want = {p: totals[p] / count for p in range(5)}
        got = owen(game, unions)
        assert got == want
        assert sum(got.values()) == game(range(5)) - game(())
        quotient = group_game(game, {i: b for i, b in enumerate(blocks)}, always_present=False).shapley()
        for i, block in enumerate(blocks):  # union totals = Shapley of the game between unions
            assert sum(got[p] for p in block) == quotient[i]
    game = random_game(rng, 4)
    assert owen(game, []) == game.shapley() == owen(game, [[0, 1, 2, 3]])
    with pytest.raises(ValueError, match="overlaps"):
        owen(game, [[0, 1], [1, 2]])

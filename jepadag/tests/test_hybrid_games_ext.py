"""Stored-phi games beyond 20 binary players: closed-form dispatch and sampling (G1-13,
AT-03), exact custom values (AT-02 / G1-06), declared removal policies (AT-04), abstention
as an outcome (CR-01), keyed sampling (G1-04) and budget prefixes of one run (CR-03)."""

from __future__ import annotations

import json
import random
import time
from fractions import Fraction as F

import pytest

from jepadag.attribution import MAX_PLAYERS, Game, ShapleyEstimate, shapley
from jepadag.canonical import canonical_dumps
from jepadag.hybrid import (
    SAMPLING_MODES,
    PhiError,
    PhiExecutor,
    PhiGame,
    PhiView,
    ProposerExecutor,
    TooManyPlayers,
    VerifierExecutor,
    budget_curve,
    build_s1s2,
    phi_game,
    reevaluate_phi,
    value_field,
)
from jepadag.log import MemoryLog
from jepadag.runner import Runner, verify_run
from jepadag.selectors import (
    Abstained,
    Abstention,
    ArgminEnergy,
    EnergyAnchored,
    FirstAccept,
    MajorityVote,
    ThresholdAccept,
)
from jepadag.variance import node_flip_rate, terminal_outcome

from ._hybrid_fixtures import EnergyTable, PlantedProposer, events_of, ids, run_s1s2, standard_validity


def indexed(plans, energies, selector, **kw):
    return run_s1s2(plans, EnergyTable(dict(enumerate(energies)), by="index"), selector,
                    validity=standard_validity(), **kw)


def game_of(run, gold=13, value="corr", **kw):
    return phi_game(run.log, run.run_id, run.phi_id, gold, value, **kw)


# =============================================================== scale: closed form, sampling


@pytest.mark.parametrize("selector", [ArgminEnergy(), EnergyAnchored(margin=0.0)], ids=["argmin", "anchored0"])
def test_385_candidate_pool_has_exact_closed_form_shapley_in_under_a_second(selector):
    rng = random.Random(385)
    k = 385
    plans = [rng.choice([5, 13, 7]) for _ in range(k)]
    energies = [rng.choice([0.125, 0.25, 0.5, 0.75]) + rng.random() / 8 for _ in range(k)]
    run = indexed(plans, energies, selector)
    game = game_of(run)  # construction no longer refuses n > MAX_PLAYERS
    assert len(game.players) == k > MAX_PLAYERS
    calls = (run.proposer.total, run.verifier.total)
    start = time.perf_counter()
    phi = game.shapley()
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0, elapsed
    assert all(isinstance(x, F) for x in phi.values()) and list(phi) == list(game.players)
    assert sum(phi.values()) == game(game.grand)  # exact efficiency
    assert game.shapley(method="closed_form") == phi
    with pytest.raises(TooManyPlayers):
        game.shapley(method="enumerate")
    with pytest.raises(TooManyPlayers):
        game.axioms()
    report = game.report()
    assert report["method"] == "closed_form" and report["efficiency"] is True
    assert report["symmetry"] is None and report["null_player"] is None
    assert report["symmetric_pairs"] is None and report["null_players"] is None
    assert report["shapley"] == phi and len(report["loo"]) == k
    assert (run.proposer.total, run.verifier.total) == calls


def _random_pool(rng):
    k = rng.randint(1, 9)
    plans = [rng.choice([5, 13, 7]) for _ in range(k)]
    energies = [rng.choice([0.1, 0.2, 0.3, 0.4, 0.5]) for _ in range(k)]  # tie-heavy
    return plans, energies


CLOSED_FORM_SELECTORS = [
    ArgminEnergy(),
    ArgminEnergy(tie_break="highest_order"),
    EnergyAnchored(margin=0.0),
    EnergyAnchored(margin=0.0, on_missing_anchor="fail"),
    ThresholdAccept(tau=0.3),
    FirstAccept(tau=0.3),
    ThresholdAccept(tau=0.25, fallback="abstain"),
    FirstAccept(tau=0.25, fallback="abstain", tie_break="highest_order"),
]


@pytest.mark.parametrize("case", range(200))
def test_closed_form_equals_enumeration_on_random_pools(case):
    rng = random.Random(7000 + case)
    plans, energies = _random_pool(rng)
    selector = CLOSED_FORM_SELECTORS[case % len(CLOSED_FORM_SELECTORS)]
    run = indexed(plans, energies, selector)
    abstains = selector.params.get("fallback") == "abstain"
    variants = [
        ("corr", {"utility": {"correct": 1, "wrong": -1, "abstained": F(1, 3)}} if abstains else {}),
        ("ans", {}),
        (value_field("energy"), {"utility": {"abstained": -2}} if abstains else {}),
    ]
    value, kwargs = variants[(case // len(CLOSED_FORM_SELECTORS)) % len(variants)]
    game = game_of(run, 13, value, **kwargs)
    closed = game.closed_form()
    assert closed is not None, selector
    enumerated = game.shapley(method="enumerate")
    assert closed == enumerated and game.shapley() == closed
    assert sum(closed.values()) == game(game.grand)


def test_no_closed_form_cases_enumerate_as_before():
    run = indexed([5, 5, 13, 13, 7], [0.9, 0.9, 0.2, 0.2, 0.8], MajorityVote())
    game = game_of(run)
    assert game.closed_form() is None
    with pytest.raises(ValueError, match="no closed form"):
        game.shapley(method="closed_form")
    expected = shapley(game.players, game)
    assert game.shapley() == expected == game.shapley(method="enumerate")
    report = game.report()
    assert report["method"] == "enumerate" and report["symmetry"] is True and report["efficiency"] is True
    # a closed-form-capable selector loses its closed form under a quorum > 1 or a removal policy
    anchored = indexed([5, 13, 7], [0.5, 0.2, 0.9], EnergyAnchored(margin=0.0), min_valid=2)
    assert game_of(anchored).closed_form() is None
    plain = indexed([5, 13, 7], [0.5, 0.2, 0.9], EnergyAnchored(margin=0.0))
    assert game_of(plain).closed_form() is not None
    assert game_of(plain, required=("wm_00.g1",)).closed_form() is None
    assert game_of(plain, value=lambda selection: 1).closed_form() is None  # may read the basis
    # default report on a small closed-form-capable pool is still the full enumerative report
    small = game_of(plain).report()
    assert small["method"] == "enumerate" and small["null_players"] == ["wm_00.g1", "wm_02.g1"]
    assert game_of(plain).report(method="closed_form")["null_players"] is None
    with pytest.raises(ValueError):
        game.shapley(method="exact")


def test_thirty_player_majority_vote_is_refused_and_estimated_with_an_interval():
    rng = random.Random(30)
    run = run_s1s2([rng.choice([5, 13]) for _ in range(30)], None, MajorityVote())
    game = game_of(run)
    with pytest.raises(TooManyPlayers, match="estimate"):
        game.shapley()
    with pytest.raises(TooManyPlayers):
        game.report()
    estimate = game.estimate(40, seed=3, marginal_range=(-1, 1))
    assert isinstance(estimate, ShapleyEstimate) and estimate.ci_method == "hoeffding_union"
    assert set(estimate.ci) == set(game.players)
    for player in game.players:
        low, high = estimate.ci[player]
        assert low < estimate.values[player] < high
    assert game.estimate(40, seed=3, marginal_range=(-1, 1)).values == estimate.values  # deterministic
    report = game.report(method="estimate", estimate={"n_permutations": 40, "seed": 3})
    assert report["method"] == "estimate" and report["shapley"] == estimate.values
    assert report["efficiency"] is True and report["symmetry"] is None
    assert report["estimate"]["n_permutations"] == 40 and report["estimate"]["seed"] == 3
    with pytest.raises(ValueError):
        game.report(method="estimate")
    assert run.proposer.total == 30


# ======================================================================== custom values


def test_callable_values_are_exact_and_float_conversion_is_recorded():
    run = indexed([5, 13, 7, 13], [0.5, 0.1, 0.3, 0.7], ArgminEnergy())

    def negative_energy(selection):
        return -selection.output["energy"]

    game = game_of(run, None, negative_energy)
    phi = game.shapley()
    assert all(isinstance(x, F) for x in phi.values())
    assert sum(phi.values()) == game(game.grand) == F(-0.1)  # the binary64 value, exactly
    report = game.report()
    assert report["value"].startswith("custom:") and report["value"].endswith("negative_energy")
    assert report["float_converted"] is True and report["efficiency"] is True
    # hand-written exact game over the same recorded energies
    energy = {w: F(e) for w, e in zip(ids("wm", 4, 1), [0.5, 0.1, 0.3, 0.7])}
    by_hand = Game(list(energy), lambda s: -min(energy[w] for w in s) if s else 0)
    assert phi == by_hand.shapley()

    fielded = game_of(run, None, value_field("energy"))
    assert fielded.report()["value"] == "custom:value_field(energy)"
    assert fielded.shapley() == {w: -x for w, x in phi.items()}
    assert fielded.shapley(method="closed_form") == fielded.shapley(method="enumerate")

    exact = game_of(run, None, lambda selection: F(1, 3))
    assert exact.report()["float_converted"] is False and exact(exact.grand) == F(1, 3)
    with pytest.raises(ValueError, match="not finite"):
        game_of(run, None, lambda selection: float("inf")).shapley()
    with pytest.raises(TypeError):
        game_of(run, None, lambda selection: "high").shapley()
    with pytest.raises(ValueError, match="not a number"):
        game_of(run, None, value_field("rationale")).shapley()
    with pytest.raises(ValueError):
        game_of(run, None, "energy")


# ====================================================================== removal policies


def test_required_anchor_reproduces_the_hand_computed_anchor_required_vector():
    # anchor wm_00 (wrong, E=.5); wm_01 right with lower energy; wm_02 right but worse than the anchor
    run = indexed([5, 13, 13], [0.5, 0.2, 0.9], EnergyAnchored(margin=0.0))
    w0, w1, w2 = ids("wm", 3, 1)
    removable = game_of(run)
    # anchor removable: wm_02 earns credit although it can never win while the anchor exists
    assert removable.shapley() == {w0: F(-1, 6), w1: F(5, 6), w2: F(1, 3)}
    required = game_of(run, required=(w0,))
    # v = 1 iff {anchor, wm_01} is present: the unanimity game on that pair
    assert required.shapley() == {w0: F(1, 2), w1: F(1, 2), w2: F(0)}
    assert required({w1, w2}) == 0 and required({w0, w1}) == 1 and required({w0, w2}) == 0
    # the same vector from an anchor-required selector logged in the phi itself
    logged = indexed([5, 13, 13], [0.5, 0.2, 0.9], EnergyAnchored(margin=0.0, on_missing_anchor="fail"))
    by_selector = game_of(logged)
    assert by_selector({w1, w2}) == 0  # MissingAnchor is value 0, not an error
    assert by_selector.shapley(method="enumerate") == required.shapley() == by_selector.shapley()
    report = required.report()
    assert report["removal_policy"] == {
        "required": [w0], "fixed": [], "quorum_value": 0, "missing_anchor_value": 0,
    }
    assert json.loads(canonical_dumps(report["removal_policy"])) == report["removal_policy"]


def test_fixed_anchor_is_not_a_player_and_credit_is_improvement_over_it():
    run = indexed([5, 13, 13], [0.5, 0.2, 0.9], EnergyAnchored(margin=0.0))
    w0, w1, w2 = ids("wm", 3, 1)
    fixed = game_of(run, fixed=(w0,))
    assert fixed.players == (w1, w2) and fixed.n_valid == 3
    assert fixed(()) == 0 and fixed({w2}) == 0 and fixed({w1}) == 1  # v(empty) = the anchor alone
    assert fixed.shapley() == {w1: F(1), w2: F(0)}
    report = fixed.report()
    assert report["removal_policy"]["fixed"] == [w0] and report["v_empty"] == 0 and report["efficiency"] is True
    # a correct anchor overridden by a wrong lower-energy alternative: v(empty) = 1, v(N) = 0
    harmful = indexed([13, 5], [0.5, 0.2], EnergyAnchored(margin=0.0))
    game = game_of(harmful, fixed=("wm_00.g1",))
    assert game(()) == 1 and game.shapley() == {"wm_01.g1": F(-1)}
    assert game.report()["efficiency"] is True  # sum == v(N) - v(empty)
    for bad in ({"required": ("wm_09.g1",)}, {"fixed": ("nope",)}, {"required": (w0,), "fixed": (w0,)},
                {"required": w0}):
        with pytest.raises((ValueError, TypeError)):
            game_of(run, **bad)


# =========================================================================== abstention

UTILITY = {"correct": 1, "wrong": -1, "abstained": 0}


def test_abstaining_phi_completes_replays_and_is_reproduced_by_phi_view():
    selector = ThresholdAccept(tau=0.05, fallback="abstain")
    run = indexed([5, 13, 7], [0.5, 0.2, 0.9], selector)
    assert run.result.status == "completed"
    out = run.result.terminal_output
    assert out["final_answer"] is None and out["selected_from"] is None and out["selected_output"] is None
    assert set(out["phi"]) == {"selector", "outcome", "abstention", "validity"}
    assert out["phi"]["outcome"] == "abstained"
    assert out["phi"]["abstention"]["reason"] == "no_acceptable_candidate"
    assert out["phi"]["abstention"]["abstained"] is True and out["phi"]["validity"]["n_valid"] == 3
    assert terminal_outcome(out) == out  # no winner: the whole output is the outcome
    verify_run(run.log, run.run_id, strict=True)
    view = PhiView.load(run.log, run.run_id, run.phi_id)  # byte-for-byte reproduction or refusal
    assert view.full is not None and view.full.abstained is True and view.full.selection is None
    assert canonical_dumps(view.full.output) == canonical_dumps(out)
    with pytest.raises(Abstained) as err:
        reevaluate_phi(run.log, run.run_id, run.phi_id, None)
    assert err.value.reason == "no_acceptable_candidate"
    replay = run.runner.counterfactual(run.run_id)
    assert canonical_dumps(replay.terminal_output) == canonical_dumps(out)
    # an ordinary selection carries no "outcome" key (existing logs are unchanged)
    normal = indexed([5, 13, 7], [0.5, 0.2, 0.9], ThresholdAccept(tau=0.3, fallback="abstain"))
    assert "outcome" not in normal.result.terminal_output["phi"]
    assert PhiView.load(normal.log, normal.run_id, normal.phi_id).full.abstained is False


def test_below_quorum_still_fails_closed_rather_than_abstaining():
    run = indexed([5, 13], [0.5, float("nan")], ThresholdAccept(tau=0.05, fallback="abstain"), min_valid=2)
    assert run.result.terminal_output is None
    assert run.result.graph.nodes["phi.g2"].error["reason"] == "quorum_not_met"


def _brute_force(run, selector, utility, gold="13"):
    """Shapley of the abstention game computed without PhiView: straight from the outputs."""
    outputs = {w: run.result.graph.nodes[w].output for w in ids("wm", len(run.proposer.plans), 1)}
    from jepadag.selectors import Candidate

    def v(coalition):
        if not coalition:
            return 0
        outcome = selector.select_or_abstain(Candidate(w, outputs[w]) for w in coalition)
        if isinstance(outcome, Abstention):
            return utility["abstained"]
        return utility["correct"] if outcome.winner == gold else utility["wrong"]

    return shapley(list(outputs), v)


@pytest.mark.parametrize("energies, full_abstains", [
    ([0.5, 0.2, 0.9, 0.6], True),     # nothing acceptable anywhere
    ([0.5, 0.04, 0.9, 0.01], False),  # some coalitions abstain, the full pool does not
])
def test_abstention_game_with_a_declared_utility_is_exact(energies, full_abstains):
    selector = ThresholdAccept(tau=0.05, fallback="abstain")
    run = indexed([5, 13, 7, 5], energies, selector)
    assert (run.result.terminal_output["phi"].get("outcome") == "abstained") is full_abstains
    for utility in (UTILITY, {"correct": 1, "wrong": -1, "abstained": F(1, 4)}):
        game = game_of(run, utility=utility)
        phi = game.shapley()
        assert all(isinstance(x, F) for x in phi.values())
        assert sum(phi.values()) == game(game.grand)
        assert phi == _brute_force(run, selector, utility) == game.shapley(method="enumerate")
        assert game(()) == 0 and game.report()["utility"] == {k: F(x) for k, x in utility.items()}
    # without a declared utility an abstaining coalition has no value: typed refusal, both routes
    bare = game_of(run)
    for method in ("auto", "enumerate"):
        with pytest.raises(Abstained):
            bare.shapley(method=method)
    # "ans": an abstaining coalition agrees with the full merge iff the full merge abstained
    ans = game_of(run, None, "ans")
    assert ans({"wm_00.g1"}) == int(full_abstains) and ans(ans.grand) == 1
    assert ans.shapley() == ans.shapley(method="enumerate")


def test_utility_argument_contract():
    run = indexed([5, 13], [0.5, 0.2], ArgminEnergy())
    assert game_of(run, utility={"correct": 2, "wrong": -3, "abstained": 0})(["wm_00.g1"]) == -3
    for bad in ({"correct": 1}, {"correct": 1, "wrong": 0, "abstained": 0.5}, {"correct": True, "wrong": 0,
                "abstained": 0}, [1, 0, 0]):
        with pytest.raises((ValueError, TypeError)):
            game_of(run, utility=bad)
    with pytest.raises(ValueError):
        game_of(run, None, "ans", utility=UTILITY)
    with pytest.raises(ValueError):
        game_of(run, None, value_field("energy"), utility=UTILITY)


# ======================================================================== keyed sampling


def _sampler_run(sampling, run_seed=0, **kw):
    seen = []

    def sampler(request):
        seen.append(request)
        return request["seed"] % 3 if "seed" in request else 1

    phi = PhiExecutor(MajorityVote())
    runner = Runner(MemoryLog(), {"prop": ProposerExecutor(sampler, sampling=sampling, **kw), "phi": phi},
                    run_seed=run_seed)
    result = runner.run(build_s1s2(1, proposer_kind="prop", verifier_kind=None, selector=phi))
    return runner, result, seen


def _activity(runner, run_id):
    (event,) = events_of(runner.log, run_id, "ACTIVITY_RECORDED")
    return event.payload


def test_keyed_sampling_exposes_real_variance_to_node_flip_rate():
    runner, result, seen = _sampler_run("keyed")
    assert set(seen[0]) == {"key", "params", "seed"} and 0 <= seen[0]["seed"] < 2 ** 63
    flips = node_flip_rate(runner, result.run_id, "prop_00.g0", 6, seeds=[11, 12, 13, 14, 15, 16])
    assert flips.rate > 0 and flips.fresh_calls == 6
    keys = {_activity(runner, o.run_id)["key"] for o in flips.outcomes} | {_activity(runner, result.run_id)["key"]}
    assert len(keys) == 7  # one content address per run seed
    same = node_flip_rate(runner, result.run_id, "prop_00.g0", 6)  # the source seed
    assert same.rate == 0 and same.fresh_calls == 6
    assert {_activity(runner, o.run_id)["key"] for o in same.outcomes} == {_activity(runner, result.run_id)["key"]}
    # seed_material separates streams; the seed is a pure function of (run seed, node, material)
    _, _, other = _sampler_run("keyed", seed_material="draft-2")
    _, _, again = _sampler_run("keyed")
    assert other[0]["seed"] != seen[0]["seed"] and again[0]["seed"] == seen[0]["seed"]
    assert _sampler_run("keyed", run_seed=5)[2][0]["seed"] != seen[0]["seed"]


def test_deterministic_default_is_unchanged_and_unseeded_is_declared_stochastic():
    default_runner, default_result, default_seen = _sampler_run("deterministic")
    assert default_seen == [{"key": "prop_00", "params": {"anchor": True, "index": 0}}]
    payload = _activity(default_runner, default_result.run_id)
    assert "effect" not in payload and "seed" not in payload["request"]
    # byte-identical to an executor built without the new arguments
    phi = PhiExecutor(MajorityVote())
    legacy = Runner(MemoryLog(), {"prop": ProposerExecutor(lambda request: 1), "phi": phi}, run_seed=0)
    legacy_result = legacy.run(build_s1s2(1, proposer_kind="prop", verifier_kind=None, selector=phi))
    assert canonical_dumps(_activity(legacy, legacy_result.run_id)) == canonical_dumps(payload)
    flat = node_flip_rate(default_runner, default_result.run_id, "prop_00.g0", 4, seeds=[1, 2, 3, 4])
    assert flat.rate == 0  # no seed reaches the callable: the measured variance is zero

    unseeded_runner, unseeded_result, unseeded_seen = _sampler_run("unseeded")
    stochastic = _activity(unseeded_runner, unseeded_result.run_id)
    assert stochastic["effect"] == "stochastic" and unseeded_seen == default_seen[:1]
    assert stochastic["key"] == payload["key"]  # the effect is not part of the content address
    verify_run(unseeded_runner.log, unseeded_result.run_id, strict=True)
    assert SAMPLING_MODES == ("deterministic", "keyed", "unseeded")
    with pytest.raises(ValueError):
        ProposerExecutor(lambda request: 1, sampling="seeded")
    with pytest.raises(ValueError):
        VerifierExecutor(lambda request: 0.0, checkpoint="c", sampling="random")


def test_verifier_executor_sampling_modes():
    requests = {}

    def run(sampling, run_seed=0):
        def energy(request):
            requests.setdefault((sampling, run_seed), []).append(request)
            return (request.get("seed", 0) % 7) / 10

        phi = PhiExecutor(ArgminEnergy())
        registry = {
            "prop": ProposerExecutor(PlantedProposer([13, 5])),
            "wm": VerifierExecutor(energy, checkpoint="ckpt", sampling=sampling),
            "phi": phi,
        }
        runner = Runner(MemoryLog(), registry, run_seed=run_seed)
        return runner, runner.run(build_s1s2(2, proposer_kind="prop", verifier_kind="wm", selector=phi))

    runner, result = run("keyed")
    first = requests[("keyed", 0)]
    assert all(set(r) == {"plan", "params", "seed"} for r in first) and first[0]["seed"] != first[1]["seed"]
    run("keyed", run_seed=1)
    assert [r["seed"] for r in requests[("keyed", 1)]] != [r["seed"] for r in first]
    verify_run(runner.log, result.run_id, strict=True)
    run("deterministic")
    assert all(set(r) == {"plan", "params"} for r in requests[("deterministic", 0)])
    unseeded_runner, unseeded_result = run("unseeded")
    effects = [e.payload.get("effect") for e in events_of(unseeded_runner.log, unseeded_result.run_id,
                                                          "ACTIVITY_RECORDED")]
    assert effects.count("stochastic") == 2 and effects.count(None) == 2  # verifiers only


# ======================================================================= budget prefixes


def _budget_run(k, key_width=3, selector=None, energies=None):
    plans = [5, 13, 7, 5, 13, 13, 7, 5][:k]
    energies = (energies or [0.5, 0.6, 0.3, 0.9, 0.2, 0.25, 0.1, 0.8])[:k]
    proposer = PlantedProposer(plans)
    verifier = EnergyTable(dict(enumerate(energies)), by="index")
    phi = PhiExecutor(selector or EnergyAnchored(margin=0.0), standard_validity())
    registry = {"prop": ProposerExecutor(proposer), "wm": VerifierExecutor(verifier, checkpoint="c"), "phi": phi}
    runner = Runner(MemoryLog(), registry)
    result = runner.run(build_s1s2(k, proposer_kind="prop", verifier_kind="wm", selector=phi, key_width=key_width))
    return runner, result, proposer, verifier


def test_prefix_of_a_k8_run_equals_a_fresh_k4_run_with_the_same_key_width():
    runner, result, proposer, verifier = _budget_run(8)
    assert "prop_000.g0" in result.graph.nodes and "wm_007.g1" in result.graph.nodes
    view = PhiView.load(runner.log, result.run_id, result.terminal_id)
    calls = (proposer.total, verifier.total)
    for n in range(1, 9):
        fresh_runner, fresh, _, _ = _budget_run(n)
        prefix = view.prefix(n)
        assert canonical_dumps(prefix.output) == canonical_dumps(fresh.terminal_output), n
        assert canonical_dumps(prefix.selection.basis) == canonical_dumps(fresh.terminal_output["phi"]["basis"])
    assert (proposer.total, verifier.total) == calls
    assert canonical_dumps(view.prefix(8).output) == canonical_dumps(result.terminal_output)
    for bad in (0, 9, 2.0, True):
        with pytest.raises(ValueError):
            view.prefix(bad)
    with pytest.raises(ValueError):
        view.prefix(2, over="valid")


def test_budget_curve_is_exact_and_calls_no_executor():
    runner, result, proposer, verifier = _budget_run(8)
    view = PhiView.load(runner.log, result.run_id, result.terminal_id)
    calls = (proposer.total, verifier.total)
    curve = budget_curve(view, "corr", gold=13)
    fresh = [int(_budget_run(n)[1].terminal_output["phi"]["basis"]["winner"] == "13") for n in range(1, 9)]
    assert curve == fresh == [0, 0, 0, 0, 1, 1, 0, 0] and all(isinstance(x, F) for x in curve)
    assert budget_curve(view, value_field("energy")) == [F(0.5), F(0.5), F(0.3), F(0.3), F(0.2), F(0.2), F(0.1), F(0.1)]
    assert budget_curve(view, "ans") == [0, 0, 1, 1, 0, 0, 1, 1]
    assert (proposer.total, verifier.total) == calls
    with pytest.raises(ValueError):
        budget_curve(view, "corr")  # corr needs gold
    with pytest.raises(ValueError):
        budget_curve(view, "ans", over="all")


def test_budget_curve_with_invalid_inputs_quorum_and_abstention():
    nan = float("nan")
    runner, result, _, _ = _budget_run(4, energies=[nan, 0.6, 0.3, 0.9], selector=ArgminEnergy())
    view = PhiView.load(runner.log, result.run_id, result.terminal_id)
    assert view.players == ("wm_001.g1", "wm_002.g1", "wm_003.g1")
    assert budget_curve(view, "corr", gold=13) == [0, 1, 0, 0]  # n = 1: below quorum, value 0
    with pytest.raises(PhiError):
        view.prefix(1)
    assert view.prefix(1, over="players").selection.chosen_id == "wm_001.g1"
    assert budget_curve(view, "corr", gold=13, over="players") == [1, 0, 0]
    selective = ThresholdAccept(tau=0.25, fallback="abstain")
    runner, result, _, _ = _budget_run(4, energies=[0.5, 0.6, 0.2, 0.9], selector=selective)
    view = PhiView.load(runner.log, result.run_id, result.terminal_id)
    assert budget_curve(view, "corr", gold=7, utility={"correct": 1, "wrong": -1, "abstained": 0}) == [0, 0, 1, 1]
    with pytest.raises(Abstained):
        budget_curve(view, "corr", gold=7)


def test_key_width_contract_and_default():
    def specs(k, **kw):
        return build_s1s2(k, proposer_kind="p", verifier_kind="v", selector=MajorityVote(), **kw)

    assert specs(5)[0].key == "prop_00" and specs(101)[0].key == "prop_000"  # default unchanged
    assert specs(5, key_width=4)[0].key == "prop_0000" and specs(5, key_width=4)[5].key == "wm_0000"
    assert specs(101, key_width=3)[100].key == "prop_100" and specs(5, key_width=1)[4].key == "prop_4"
    assert specs(5, key_width=4)[5].params["proposal"] == "prop_0000"
    for bad in (2, 0, 3.0, True):
        with pytest.raises(ValueError):
            specs(1001, key_width=bad)

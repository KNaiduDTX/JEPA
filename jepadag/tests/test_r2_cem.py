"""A multi-round CEM as explicit nodes (backlog P-36, P-10, P-40: G4-02, AT-12, G1-12).

Rounds of sample -> score -> elite -> refit -> resample with address-keyed draws and a
declared, checked layout.  The standard-library tests use a toy two-basin energy; the
INTACT tests at the end need torch and are skipped without it.
"""

from __future__ import annotations

import random
import statistics
from fractions import Fraction as F

import pytest

from jepadag.attribution import shapley_estimate
from jepadag.canonical import canonical_dumps
from jepadag.cem import (
    DRAW_SCHEME,
    CemLayoutError,
    CemRefitExecutor,
    CemSampleExecutor,
    ListSpace,
    build_cem,
    check_layout,
    far_seed_probe,
    reevaluate_refit,
    refit_game,
    require_null_player_layout,
    seed_game,
    standard_normals,
)
from jepadag.games import Absent, CounterfactualGame
from jepadag.determinism import rng_for_address
from jepadag.graph import NodeSpec
from jepadag.log import EventType, MemoryLog
from jepadag.merges import EliteRefit, MergeError, MergeView, TopK
from jepadag.runner import Runner, Target, verify_run
from jepadag.selectors import Candidate

G1, G2 = (2.0, 1.0), (-1.5, 2.0)
SEEDS = {"s0": (0.5, 0.5), "s1": (0.5, 0.6), "s2": (-1.0, 1.5), "s3": (1.5, 0.0), "s4": (40.0, -40.0)}
ROUNDS, POP, ELITES = 3, 8, 4


def two_basins(x):
    """The toy S2 energy: two basins, the second one 0.3 worse."""
    return min((x[0] - G1[0]) ** 2 + (x[1] - G1[1]) ** 2, (x[0] - G2[0]) ** 2 + (x[1] - G2[1]) ** 2 + 0.3)


def emit(ctx):
    return dict(ctx.params)


class Toy:
    """One recorded toy CEM run: the plan, the runner, the result and the S2 call counter."""

    def __init__(self, *, layout="drop", scoring="per_sample", run_seed=3, seeds=SEEDS, **options):
        self.calls = 0
        self.batch_calls = 0
        options.setdefault("init_mean", [0.0, 0.0])
        options.setdefault("init_std", 2.0)
        self.plan = build_cem(rounds=ROUNDS, population=POP, elites=ELITES, seeds=list(seeds),
                              layout=layout, scoring=scoring, **options)
        registry = {"emit": emit}
        if scoring == "batched":
            registry.update(self.plan.executors(energy_batch=self.energy_batch, effect="pure"))
        else:
            registry.update(self.plan.executors(energy=self.energy, effect="pure"))
        self.runner = Runner(MemoryLog(), registry, run_seed=run_seed)
        self.specs = [NodeSpec(k, "emit", params={"x": list(v)}) for k, v in seeds.items()] + list(self.plan.specs)
        self.result = self.runner.run(self.specs, terminal=self.plan.terminal)
        self.log = self.runner.log

    def energy(self, x):
        self.calls += 1
        return two_basins(x)

    def energy_batch(self, entries):
        self.batch_calls += 1
        self.calls += len(entries)
        return [two_basins(e["x"]) for e in entries]

    def nid(self, key):
        return self.plan.node_id(self.result.graph, key)

    def out(self, key, result=None):
        return (result or self.result).output(self.nid(key))


@pytest.fixture(scope="module")
def toy():
    return Toy()


# ---------------------------------------------------------------------------- draws


def test_standard_normals_are_platform_independent_and_look_normal():
    # golden values: no libm call is involved, so these floats are the same everywhere
    assert standard_normals(random.Random(12345), 5) == [
        -0.026567053806316708, -0.15607270495122935, 0.8801000118848064,
        -0.5449370193684858, -0.5025010356914033]
    assert standard_normals(random.Random(1), 0) == []
    z = standard_normals(random.Random(1), 4000)
    assert abs(statistics.mean(z)) < 0.05 and abs(statistics.pstdev(z) - 1) < 0.05
    assert 0.93 < sum(abs(v) < 1.96 for v in z) / len(z) < 0.97
    # a prefix of a longer request is the shorter request (draws are generated in order)
    assert standard_normals(random.Random(9), 7)[:4] == standard_normals(random.Random(9), 4)


# ------------------------------------------------------------------ the recorded run


def test_the_cem_run_replays_verifies_and_makes_one_s2_call_per_member(toy):
    result, plan = toy.result, toy.plan
    assert result.status == "completed" and result.replay.ok
    assert verify_run(toy.log, result.run_id, strict=True).ok
    expected = len(SEEDS) + ROUNDS * POP + 1  # seeds, three rounds, the final mean
    assert toy.calls == expected
    kinds = [e.payload["kind"] for e in toy.log.read(result.run_id) if e.type == EventType.ACTIVITY_RECORDED]
    assert kinds == ["cem.energy"] * expected
    # every round is explicit: samples, scores, an elite node and a refit node
    assert [len(r) for r in plan.samples] == [POP] * ROUNDS
    assert [len(r) for r in plan.members] == [len(SEEDS) + POP, POP, POP]
    for r in range(ROUNDS):
        elite, dist = toy.out(plan.elites[r]), toy.out(plan.dists[r + 1])
        assert dist["elites"] == elite["selected"] and dist["n_elites"] == ELITES
        assert len(elite["merge"]["basis"]["ranking"]) == len(plan.members[r])
        assert dist["refit"]["update"] == {"alpha": 1.0, "std_floor": None, "std_cap": None}
    # the search made progress and the guard returns the best scored member of any round
    guard = result.terminal_output
    energies = [toy.out(s)["energy"] for row in plan.scores for s in row] + [toy.out(plan.final_score)["energy"]]
    assert guard["selected_output"]["energy"] == min(energies) < two_basins([0.0, 0.0])
    assert toy.out(plan.final_sample)["source"] == "mean"
    assert toy.out(plan.final_sample)["x"] == toy.out(plan.dists[ROUNDS])["mean"]
    # a second, identical run has the same digest: nothing depends on time or process state
    again = Toy()
    assert again.result.digest == result.digest


def test_every_draw_is_keyed_by_its_logical_address(toy):
    plan = toy.plan
    dist0 = toy.out(plan.dists[0])
    for r, row in enumerate(plan.samples):
        dist = toy.out(plan.dists[r])
        for j, key in enumerate(row):
            node = toy.out(key)
            address = ["cem", "sample", r, j]
            assert toy.result.graph.address_of(toy.nid(key)) == address
            assert node["draw"] == {"scheme": DRAW_SCHEME, "address": address} and node["source"] == "draw"
            # the sample is mean + std * z of the address-keyed stream, to the last bit
            z = standard_normals(rng_for_address(3, address, ["cem.draw", DRAW_SCHEME]), 2)
            want = [float(F(m) + F(s) * F(zi)) for m, s, zi in zip(dist["mean"], dist["std"], z)]
            assert node["x"] == want
    assert dist0 == {"mean": [0.0, 0.0], "std": [2.0, 2.0], "cem": {"tag": "cem", "role": "dist", "round": 0, "index": None}}
    # round-0 draws do not depend on which seeds exist: a run without seeds draws the same
    bare = Toy(seeds={})
    assert [bare.out(k)["x"] for k in bare.plan.samples[0]] == [toy.out(k)["x"] for k in plan.samples[0]]


def test_the_declared_layout_is_recorded_in_every_node_and_checked_from_the_log(toy):
    layout = check_layout(toy.log, toy.result.run_id)
    assert layout == toy.plan.layout
    assert layout["layout"] == "drop" and layout["n_fresh"] == POP and layout["far_seed_null"] is True
    assert layout["draws"] == DRAW_SCHEME and layout["seeds"] == list(SEEDS)
    tagged = [rec for rec in toy.result.graph.nodes.values() if "cem" in rec.params]
    assert len(tagged) == len(toy.plan.specs)
    assert all(rec.params["cem"]["layout"] == layout for rec in tagged)
    with pytest.raises(CemLayoutError):
        check_layout(toy.log, toy.result.run_id, tag="other")


def test_a_run_that_does_not_have_its_declared_layout_is_refused():
    plan = build_cem(rounds=1, population=4, elites=2, init_mean=[0.0], init_std=1.0, guard=None)
    specs = list(plan.specs)
    index = next(i for i, s in enumerate(specs) if s.key == "cem_r0_x1")
    wrong = specs[index]
    specs[index] = NodeSpec(wrong.key, wrong.kind, inputs=wrong.inputs, params=wrong.params,
                            address=["cem", "sample", 0, 99])
    runner = Runner(MemoryLog(), plan.executors(energy=lambda x: x[0] ** 2))
    result = runner.run(specs, terminal=plan.terminal)
    assert result.status == "completed"
    with pytest.raises(CemLayoutError, match="address"):
        check_layout(runner.log, result.run_id)
    # one sample fewer than the record says
    plan = build_cem(rounds=1, population=4, elites=2, init_mean=[0.0], init_std=1.0, guard=None, final_mean=False)
    dropped = {"cem_r0_x3", "cem_score_r0_x3"}
    specs = [s for s in plan.specs if s.key not in dropped]
    specs = [NodeSpec(s.key, s.kind, inputs=tuple(i for i in s.inputs if i not in dropped), params=s.params,
                      address=s.address, allow_failed_inputs=s.allow_failed_inputs) for s in specs]
    runner = Runner(MemoryLog(), plan.executors(energy=lambda x: x[0] ** 2))
    result = runner.run(specs, terminal=plan.terminal)
    with pytest.raises(CemLayoutError, match="round 0"):
        check_layout(runner.log, result.run_id)


# ------------------------------------------------------------------ counterfactuals


def _round1(toy):
    plan = toy.plan
    refit_id = toy.nid(plan.dists[2])
    elites = toy.result.output(refit_id)["elites"]
    scores = [toy.nid(k) for k in plan.scores[1]]
    non_elite = next(s for s in scores if s not in elites)
    member = lambda score: toy.result.output(score)["member"]  # noqa: E731
    return refit_id, elites, member(non_elite), member(elites[0])


def test_removing_a_non_elite_sample_of_round_1_leaves_the_refit_byte_identical(toy):
    refit_id, _, non_elite, _ = _round1(toy)
    before = toy.calls
    cf = toy.runner.counterfactual(toy.result.run_id, remove=[non_elite], reuse_unchanged=True)
    assert cf.replay.ok and verify_run(toy.log, cf.run_id, strict=True, sources=True).ok
    assert canonical_dumps(cf.output(refit_id)) == canonical_dumps(toy.result.output(refit_id))
    # the elite node logged the changed population; the refit read the unchanged elite set
    elite_id = toy.nid(toy.plan.elites[1])
    assert cf.output(elite_id)["merge"]["validity"]["n_excluded"] == 1
    assert cf.output(elite_id)["selected"] == toy.result.output(elite_id)["selected"]
    # nothing downstream was recomputed: round 2 and the final mean come from their pins
    round2 = {toy.nid(k) for k in toy.plan.samples[2] + toy.plan.scores[2]}
    assert round2 <= cf.reused and toy.nid(toy.plan.final_score) in cf.reused
    assert toy.calls == before and cf.calls.total_fresh == 0
    assert cf.terminal_output["selected_from"] == toy.result.terminal_output["selected_from"]


def test_removing_an_elite_of_round_1_changes_the_refit_and_re_executes_only_its_cone(toy):
    refit_id, elites, _, elite_member = _round1(toy)
    before = toy.calls
    cf = toy.runner.counterfactual(toy.result.run_id, remove=[elite_member], reuse_unchanged=True)
    assert cf.replay.ok
    changed = cf.output(refit_id)
    assert canonical_dumps(changed) != canonical_dumps(toy.result.output(refit_id))
    assert elites[0] not in changed["elites"] and changed["n_elites"] == ELITES
    # the cone: round 2 (8 members) and the final mean are scored again, nothing else
    assert toy.calls - before == POP + 1
    assert set(cf.calls.fresh) == {toy.nid(k) for k in toy.plan.scores[2]} | {toy.nid(toy.plan.final_score)}
    # rounds 0 and 1 were not in the cone at all
    assert not ({toy.nid(k) for k in toy.plan.scores[0]} & cf.cone)
    assert toy.out(toy.plan.dists[1], cf) == toy.out(toy.plan.dists[1])
    # the changed refit is exactly what offline re-evaluation over the remaining members gives
    remaining = [s for s in (toy.nid(k) for k in toy.plan.scores[1]) if toy.result.output(s)["member"] != elite_member]
    offline = reevaluate_refit(toy.log, toy.result.run_id, 1, remaining)
    assert offline["mean"] == changed["mean"] and offline["std"] == changed["std"]


def test_a_counterfactual_on_one_draw_or_on_one_round_re_executes_only_its_cone(toy):
    plan = toy.plan
    sample = toy.nid(plan.samples[0][5])
    before = toy.calls
    cf = toy.runner.counterfactual(toy.result.run_id, resample_seeds={Target.address(["cem", "sample", 0, 5]): 99},
                                   reuse_unchanged=True)
    assert cf.output(sample)["x"] != toy.result.output(sample)["x"]
    assert cf.output(sample)["draw"]["address"] == ["cem", "sample", 0, 5]
    others = [toy.nid(k) for k in plan.samples[0] if toy.nid(k) != sample]
    assert all(cf.output(o) == toy.result.output(o) for o in others)  # every other draw is untouched
    assert toy.calls - before >= 1 and toy.nid(plan.scores[0][0]) not in cf.cone
    # one whole round: resample round 2 under a new run seed; rounds 0 and 1 are outside the cone
    before = toy.calls
    targets = [toy.nid(k) for k in plan.samples[2]]
    cf = toy.runner.counterfactual(toy.result.run_id, resample=targets, run_seed=4)
    assert all(cf.output(t)["x"] != toy.result.output(t)["x"] for t in targets)
    assert toy.out(plan.dists[2], cf) == toy.out(plan.dists[2])
    assert toy.calls - before == POP + 1
    assert cf.cone == set(targets) | {toy.nid(k) for k in plan.scores[2]} | {
        toy.nid(k) for k in (plan.elites[2], plan.dists[3], plan.final_sample, plan.final_score, plan.guard)}


# ------------------------------------------------------- offline refit and its game


def test_the_refit_is_recomputed_offline_with_zero_calls_and_has_a_coalition_game(toy):
    before = toy.calls
    for r in range(ROUNDS):
        fields = reevaluate_refit(toy.log, toy.result.run_id, r)
        logged = toy.out(toy.plan.dists[r + 1])
        assert fields["mean"] == logged["mean"] and fields["std"] == logged["std"]
    view = MergeView.load(toy.log, toy.result.run_id, toy.nid(toy.plan.elites[1]))
    assert isinstance(view.merge, TopK) and view.merge == toy.plan.topk
    game = refit_game(toy.log, toy.result.run_id, 1, lambda fields: -two_basins(fields["mean"]), on_failure=0)
    assert len(game.players) == POP and game.semantics == "pin"
    phi = game.shapley()
    assert sum(phi.values()) == game(game.players) - game([]) and all(isinstance(v, F) for v in phi.values())
    elites = toy.out(toy.plan.dists[2])["elites"]
    assert all(phi[p] != 0 for p in elites)
    with pytest.raises(MergeError):
        refit_game(toy.log, toy.result.run_id, 1, lambda fields: 0)([])  # the empty coalition must be declared
    # round 0 has 13 members: still enumerable; an estimate is available for larger rounds
    game0 = refit_game(toy.log, toy.result.run_id, 0, lambda fields: fields["n_elites"], on_failure=0)
    estimate = shapley_estimate(game0, 4, seed=1)
    assert sum(estimate.values.values()) == ELITES
    assert toy.calls == before
    with pytest.raises(ValueError):
        reevaluate_refit(toy.log, toy.result.run_id, 7)


# ---------------------------------------------------------------- the layout probe


def _guard_value(result):
    return -result.terminal_output["selected_output"]["energy"]


def test_a_far_dummy_seed_gets_exactly_zero_credit_under_the_drop_layout(toy):
    before = toy.calls
    game = seed_game(toy.runner, toy.result.run_id, _guard_value)
    assert game.layout == toy.plan.layout and set(game.players) == set(SEEDS)
    probe = far_seed_probe(game, "s4")  # v({dummy}) == v(empty), not the grand-coalition probe
    assert probe["passes"] and probe["v_dummy"] == probe["v_empty"]
    phi = game.shapley()
    assert phi["s4"] == 0 and isinstance(phi["s4"], F)
    assert any(v != 0 for p, v in phi.items() if p != "s4")
    assert sum(phi.values()) == game(game.players) - game([])
    # the dummy is a null player of every coalition, not only of the two the probe compares
    others = [p for p in game.players if p != "s4"]
    for mask in range(1 << len(others)):
        coalition = [p for i, p in enumerate(others) if mask >> i & 1]
        assert game(coalition + ["s4"]) == game(coalition)
    report = game.report()
    assert report["regime"] == "exact" and report["runs"] == 2 ** len(SEEDS) - 1  # the full one is the source
    # round 0's fresh draws are never re-scored (no seed is their ancestor), and removing the
    # dummy alone re-scores nothing at all
    assert toy.calls - before == report["fresh_calls"] <= report["runs"] * ((ROUNDS - 1) * POP + 1)
    before = toy.calls
    cf = toy.runner.counterfactual(toy.result.run_id, remove=[toy.nid("s4")], reuse_unchanged=True)
    assert toy.calls == before and cf.calls.total_fresh == 0
    assert toy.out(toy.plan.dists[1], cf) == toy.out(toy.plan.dists[1])


def test_the_refit_value_also_gives_the_far_dummy_zero_under_the_drop_layout(toy):
    final = toy.nid(toy.plan.final_score)
    game = seed_game(toy.runner, toy.result.run_id, lambda r: -r.output(final)["energy"])
    assert far_seed_probe(game, "s4")["passes"] and game.shapley()["s4"] == 0


def test_the_slot_layout_does_not_support_the_null_player_claim_and_says_so():
    nonzero = 0
    for run_seed in range(6):
        slot = Toy(layout="slot", run_seed=run_seed)
        layout = check_layout(slot.log, slot.result.run_id)
        assert layout["layout"] == "slot" and layout["far_seed_null"] is False
        assert layout["n_fresh"] == POP - len(SEEDS)
        final = slot.nid(slot.plan.final_score)
        game = seed_game(slot.runner, slot.result.run_id, lambda r: -r.output(final)["energy"])
        with pytest.raises(CemLayoutError, match="null player"):
            far_seed_probe(game, "s4")
        with pytest.raises(CemLayoutError):
            require_null_player_layout(layout)
        nonzero += game.shapley()["s4"] != 0
    # the counterexample of the scoping: removing the far seed puts a fresh draw in its slot
    assert nonzero >= 1


def test_slot_samples_pass_their_seed_through_and_draw_when_it_is_absent():
    slot = Toy(layout="slot")
    plan = slot.plan
    assert [slot.out(k)["source"] for k in plan.samples[0]] == ["seed"] * len(SEEDS) + ["draw"] * 3
    assert slot.out(plan.samples[0][4])["x"] == list(SEEDS["s4"])
    cf = slot.runner.counterfactual(slot.result.run_id, remove=[slot.nid("s4")], reuse_unchanged=True)
    node = slot.out(plan.samples[0][4], cf)
    assert node["source"] == "draw" and node["draw"]["address"] == ["cem", "sample", 0, 4]


def test_a_drop_layout_with_too_few_fresh_draws_is_built_but_labelled():
    plan = build_cem(rounds=1, population=4, elites=3, n_fresh=2, seeds=["a", "b"], init_mean=[0.0], init_std=1.0)
    assert plan.layout["far_seed_null"] is False
    with pytest.raises(CemLayoutError):
        require_null_player_layout(plan.layout)
    for bad in ({"layout": "fill"}, {"layout": "slot", "n_fresh": 1}, {"elites": 9}, {"rounds": 0},
                {"init_mean": None}, {"init_from": "a"}, {"scoring": "vector"}, {"init_std": None}):
        options = {"rounds": 1, "population": 4, "elites": 2, "init_mean": [0.0], "init_std": 1.0, **bad}
        with pytest.raises(ValueError):
            build_cem(**options)


# ------------------------------------------------------------- update policy, spaces


def test_smoothing_and_clamps_are_exact_and_declared():
    refit = CemRefitExecutor(EliteRefit(k=2, value_field="x"), alpha=0.5, std_floor=0.25, std_cap=1.0)
    elite = {"selected": ["a", "b"], "selected_outputs": {"a": {"x": [1.0, 0.0], "energy": 0},
                                                         "b": {"x": [3.0, 0.0], "energy": 1}}}
    out = refit.evaluate(elite, {"mean": [0.0, 10.0], "std": [4.0, 0.0]})
    assert out["mean"] == [1.0, 5.0]         # 0.5 * previous + 0.5 * elite mean
    assert out["std"] == [1.0, 0.25]         # 0.5*4 + 0.5*1 = 2.5 capped; 0 floored
    assert out["refit"]["update"] == {"alpha": 0.5, "std_floor": 0.25, "std_cap": 1.0}
    smooth = Toy(alpha=0.5, std_floor=0.05, std_cap=2.0)
    assert smooth.result.status == "completed"
    d1, d0, e0 = smooth.out(smooth.plan.dists[1]), smooth.out(smooth.plan.dists[0]), smooth.out(smooth.plan.elites[0])
    plain = EliteRefit(k=ELITES, value_field="x", number_format="fraction").merge(
        [Candidate(i, o) for i, o in e0["selected_outputs"].items()])
    assert d1["mean"] == [float((F(p) + m) / 2) for p, m in zip(d0["mean"], plain.output["mean"])]
    assert all(0.05 <= s <= 2.0 for s in d1["std"])
    # with smoothing the refit also reads the previous distribution
    assert smooth.result.graph.nodes[smooth.nid(smooth.plan.dists[1])].inputs == (
        smooth.nid(smooth.plan.elites[0]), smooth.nid(smooth.plan.dists[0]))
    assert reevaluate_refit(smooth.log, smooth.result.run_id, 1)["mean"] == smooth.out(smooth.plan.dists[2])["mean"]
    for bad in ({"alpha": 0}, {"alpha": 1.5}, {"std_floor": -1}, {"std_floor": 2, "std_cap": 1}):
        with pytest.raises(ValueError):
            CemRefitExecutor(EliteRefit(k=2, value_field="x"), **bad)


def test_the_initial_mean_can_come_from_a_reference_node_and_executors_declare_identity():
    plan = build_cem(rounds=1, population=4, elites=2, seeds=["ref"], init_from="ref", init_std=[0.5, 0.25])
    runner = Runner(MemoryLog(), {"emit": emit, **plan.executors(energy=two_basins)})
    result = runner.run([NodeSpec("ref", "emit", params={"x": [1.0, 1.0]})] + list(plan.specs), terminal=plan.terminal)
    assert result.status == "completed"
    assert result.output(plan.node_id(result.graph, plan.dists[0]))["mean"] == [1.0, 1.0]
    assert result.output(plan.node_id(result.graph, plan.dists[0]))["std"] == [0.5, 0.25]
    assert check_layout(runner.log, result.run_id)["init_from"] == "ref"
    with pytest.raises(CemLayoutError):  # the only seed is the reference: not a removable player
        seed_game(runner, result.run_id, _guard_value)
    started = next(e for e in runner.log.read(result.run_id) if e.type == EventType.RUN_STARTED)
    declared = started.payload["executors"]
    assert declared["cem.sample"]["draws"] == DRAW_SCHEME and declared["cem.elite"]["merge"]["name"] == "top_k"
    assert declared["cem.refit"]["refit"]["name"] == "elite_refit"
    assert ListSpace().describe() == CemSampleExecutor().describe()["space"]
    with pytest.raises(TypeError):
        plan.executors()
    with pytest.raises(TypeError):
        plan.executors(energy=two_basins, score=lambda ctx: {})


# ------------------------------------------------- one batched S2 call, entry players


def test_one_batched_s2_call_per_round_whose_entries_are_separate_players():
    batched = Toy(scoring="batched")
    plan, result = batched.plan, batched.result
    assert result.status == "completed" and verify_run(batched.log, result.run_id, strict=True).ok
    kinds = [e.payload["kind"] for e in batched.log.read(result.run_id) if e.type == EventType.ACTIVITY_RECORDED]
    assert kinds == ["cem.energy_batch"] * (ROUNDS + 1) and batched.batch_calls == ROUNDS + 1
    assert batched.out(plan.batches[0])["n"] == len(SEEDS) + POP
    # the same search as with one call per member: same energies, same refits, same answer
    single = Toy()
    for r in range(ROUNDS + 1):
        assert batched.out(plan.dists[r])["mean"] == single.out(plan.dists[r])["mean"]
    assert batched.result.terminal_output["selected_output"]["energy"] == \
        single.result.terminal_output["selected_output"]["energy"]
    # each entry is a node: it can be a player, and removing it does not re-run the batch
    entries = [batched.nid(k) for k in plan.scores[1]]
    final = batched.nid(plan.final_score)
    value = lambda fields: -two_basins(fields["mean"])  # noqa: E731
    pin = refit_game(batched.log, result.run_id, 1, value, on_failure=0)
    assert list(pin.players) == entries
    refit_id = batched.nid(plan.dists[2])
    before = batched.batch_calls
    players = {e: Absent.remove(e) for e in entries[:4]}
    reexec = CounterfactualGame(
        batched.runner, result.run_id, players,
        value=lambda r: -two_basins(r.output(refit_id)["mean"]))
    fixed = frozenset(entries[4:])
    for mask in range(16):
        coalition = [e for i, e in enumerate(entries[:4]) if mask >> i & 1]
        assert reexec(coalition) == pin(fixed | set(coalition))
    # the batch of round 1 was never called again; only later rounds were re-scored when a
    # removed entry was an elite
    cf = batched.runner.counterfactual(result.run_id, remove=[entries[0]], reuse_unchanged=True)
    assert batched.nid(plan.batches[1]) not in cf.calls.fresh and batched.nid(plan.batches[0]) not in cf.cone
    assert cf.output(batched.nid(plan.elites[1]))["merge"]["validity"]["excluded"] == {entries[0]: "removed"}
    assert batched.batch_calls - before <= 16 * 2
    # removing a *member* instead re-executes the batched call with another request
    member = batched.out(plan.scores[1][0])["member"]
    cf = batched.runner.counterfactual(result.run_id, remove=[member], reuse_unchanged=True)
    assert cf.calls.fresh[batched.nid(plan.batches[1])] == 1
    assert cf.output(batched.nid(plan.elites[1]))["merge"]["validity"]["excluded"] == {entries[0]: "entry_missing"}
    assert final in cf.cone


# ------------------------------------------------------------------- INTACT (torch)


@pytest.fixture(scope="module")
def intact():
    pytest.importorskip("torch")
    from jepadag.adapters import intact as adapter

    return adapter


H, A = 3, 4


def _intact_run(adapter, *, scoring="per_sample", rounds=2, population=5, elites=2):
    import torch

    from jepadag.cem import TorchPlanSpace

    model = adapter.tiny_intact(11)
    handle = adapter.ModelHandle(model)
    info = adapter.tiny_info(111, batch=1)
    actor = adapter.IntactProposerExecutor(handle, horizon=H, info=info)
    scorer = adapter.IntactVerifierExecutor(handle, info=info)
    space = TorchPlanSpace([1, H, A])
    plan = build_cem(rounds=rounds, population=population, elites=elites, seeds=["act"], init_from="act",
                     init_std=0.5, scoring=scoring,
                     # entry nodes carry x and energy only, so the batched plan uses the default guard
                     guard=True if scoring == "batched" else adapter.GuardedSelect())
    state = {"batch_calls": 0}

    def energy_batch(entries):
        state["batch_calls"] += 1
        plans = torch.tensor([e["x"] for e in entries], dtype=torch.float32).reshape(1, len(entries), H, A)
        with adapter.sdpa_context("math"):
            return [float(v) for v in adapter.per_env_energy(model, info, plans, batched=True)[0].tolist()]

    if scoring == "batched":
        executors = plan.executors(
            energy_batch=energy_batch, space=space, request_extra={"info": info},
            fingerprint=adapter.intact_fingerprint(handle, info, sdpa_backend="math"))
    else:
        executors = plan.executors(score=scorer, space=space)
    runner = Runner(MemoryLog(), {"act": actor, **executors}, run_seed=5)
    specs = [NodeSpec("act", "act", params={"anchor": True})] + list(plan.specs)
    result = runner.run(specs, terminal=plan.terminal)
    return model, info, actor, scorer, plan, runner, result, state


def test_intact_cem_replays_and_scores_every_member_with_the_adapter_energy(intact):
    import torch

    model, info, actor, scorer, plan, runner, result, _ = _intact_run(intact)
    assert result.status == "completed" and result.replay.ok
    assert verify_run(runner.log, result.run_id, strict=True).ok
    kinds = [e.payload["kind"] for e in runner.log.read(result.run_id) if e.type == EventType.ACTIVITY_RECORDED]
    members = 1 + 2 * 5 + 1  # the reference, two rounds of five, the final mean
    assert kinds.count("intact.direct_plan") == 1 and kinds.count("intact.energy") == members
    assert actor.model_calls == 1 and scorer.model_calls == members
    assert check_layout(runner.log, result.run_id)["init_from"] == "act"
    nid = lambda key: plan.node_id(result.graph, key)  # noqa: E731
    reference = result.output(nid("act"))["plan"]
    assert result.output(nid(plan.dists[0]))["mean"] == [float(v) for v in reference.reshape(-1).tolist()]
    # a sample's plan is the float32 tensor of its recorded point, and its energy is the model's
    sample = result.output(nid(plan.samples[1][2]))
    assert sample["plan"].shape == (1, H, A) and sample["plan"].dtype == torch.float32
    assert sample["x"] == [float(v) for v in sample["plan"].reshape(-1).tolist()]
    score = result.output(nid(plan.scores[1][2]))
    with intact.sdpa_context("math"):
        assert score["energy"] == float(intact.per_env_energy(model, info, sample["plan"])[0])
    assert score["x"] == sample["x"] and score["final_answer"] == score["plan_sha256"]
    # the final guard never returns anything worse than the reference
    guard = result.terminal_output
    ref_energy = result.output(nid(plan.scores[0][0]))["energy"]
    assert guard["phi"]["basis"]["anchor"] == nid(plan.scores[0][0])
    assert guard["selected_output"]["energy"] <= ref_energy
    for r in range(2):
        assert reevaluate_refit(runner.log, result.run_id, r)["mean"] == result.output(nid(plan.dists[r + 1]))["mean"]


def test_intact_cem_counterfactuals_follow_the_elite_set(intact):
    _, _, actor, scorer, plan, runner, result, _ = _intact_run(intact)
    nid = lambda key: plan.node_id(result.graph, key)  # noqa: E731
    refit_id = nid(plan.dists[2])
    elites = result.output(refit_id)["elites"]
    scores = [nid(k) for k in plan.scores[1]]
    non_elite = next(s for s in scores if s not in elites)
    calls = scorer.model_calls
    cf = runner.counterfactual(result.run_id, remove=[result.output(non_elite)["member"]], reuse_unchanged=True)
    assert cf.replay.ok
    assert canonical_dumps(cf.output(refit_id)) == canonical_dumps(result.output(refit_id))
    assert scorer.model_calls == calls and actor.model_calls == 1  # the final mean was reused from its pin
    cf = runner.counterfactual(result.run_id, remove=[result.output(elites[0])["member"]], reuse_unchanged=True)
    assert canonical_dumps(cf.output(refit_id)) != canonical_dumps(result.output(refit_id))
    assert scorer.model_calls == calls + 1  # only the new final mean is scored


def test_intact_batched_round_is_one_model_call_and_its_entries_are_players(intact):
    _, _, _, _, plan, runner, result, state = _intact_run(intact, scoring="batched")
    assert result.status == "completed" and verify_run(runner.log, result.run_id, strict=True).ok
    kinds = [e.payload["kind"] for e in runner.log.read(result.run_id) if e.type == EventType.ACTIVITY_RECORDED]
    assert kinds.count("cem.energy_batch") == 3 == state["batch_calls"]  # two rounds and the final mean
    nid = lambda key: plan.node_id(result.graph, key)  # noqa: E731
    assert result.output(nid(plan.batches[0]))["n"] == 6
    entries = [nid(k) for k in plan.scores[0]]
    game = refit_game(runner.log, result.run_id, 0, lambda fields: fields["mean"][0], on_failure=0)
    assert list(game.players) == entries
    phi = game.shapley()
    assert sum(phi.values()) == game(game.players) and state["batch_calls"] == 3
    # removing one entry node re-runs no batch of its own round
    cf = runner.counterfactual(result.run_id, remove=[entries[-1]], reuse_unchanged=True)
    assert nid(plan.batches[0]) not in cf.cone
    offline = reevaluate_refit(runner.log, result.run_id, 0, entries[:-1])
    assert cf.output(nid(plan.dists[1]))["mean"] == offline["mean"]

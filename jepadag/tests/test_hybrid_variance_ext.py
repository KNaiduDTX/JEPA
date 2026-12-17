"""Variance localization, extended: joint resamples, per-node resample seeds (a
deterministic node upstream of a stochastic descendant has rate exactly 0), effect
opt-ins forwarded to the runner, Clopper-Pearson intervals and :func:`node_variance`."""

from __future__ import annotations

import random
from fractions import Fraction as F

import pytest

from jepadag.graph import NodeSpec
from jepadag.hybrid import PhiExecutor, ProposerExecutor, VerifierExecutor, build_s1s2
from jepadag.log import EventType, MemoryLog
from jepadag.runner import CounterfactualViolation, Runner, Target
from jepadag.selectors import ArgminEnergy, EnergyAnchored
from jepadag.variance import (
    FlipRate,
    VarianceReport,
    flip_rate_interval,
    node_flip_rate,
    node_variance,
    terminal_outcome,
)

from ._hybrid_fixtures import run_s1s2, standard_validity

PLANS = [5, 7, 13, 7, 5]
BASE = {5: 0.9, 7: 0.8, 13: 0.35}


# ------------------------------------------------------------------ flip_rate_interval


def test_clopper_pearson_reference_values():
    lo, hi = flip_rate_interval(0, 8)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** (1 / 8), abs=1e-9) and hi == pytest.approx(0.369417, abs=1e-6)
    lo, hi = flip_rate_interval(8, 8)
    assert hi == 1.0 and lo == pytest.approx(0.025 ** (1 / 8), abs=1e-9) and lo == pytest.approx(0.630583, abs=1e-6)
    # textbook values (two-sided 95%)
    assert flip_rate_interval(4, 8) == pytest.approx((0.157013, 0.842987), abs=1e-6)
    assert flip_rate_interval(3, 10) == pytest.approx((0.066740, 0.652453), abs=1e-6)
    assert flip_rate_interval(1, 1) == pytest.approx((0.025, 1.0), abs=1e-9)
    assert flip_rate_interval(0, 1) == pytest.approx((0.0, 0.975), abs=1e-9)
    # symmetry: the interval of S - k is the mirror image of the interval of k
    for flips, n in ((1, 12), (3, 10), (5, 17), (20, 200)):
        lo, hi = flip_rate_interval(flips, n)
        mlo, mhi = flip_rate_interval(n - flips, n)
        assert (1 - mhi, 1 - mlo) == pytest.approx((lo, hi), abs=1e-9)
        assert lo < flips / n < hi
    # one-sided closed forms at other confidence levels, and monotonicity in the level
    assert flip_rate_interval(0, 72, 0.95)[1] == pytest.approx(1 - 0.025 ** (1 / 72), abs=1e-9)
    assert flip_rate_interval(0, 10, 0.9)[1] == pytest.approx(1 - 0.05 ** (1 / 10), abs=1e-9)
    narrow, wide = flip_rate_interval(3, 10, 0.8), flip_rate_interval(3, 10, 0.99)
    assert wide[0] < narrow[0] < narrow[1] < wide[1]
    assert flip_rate_interval(1500, 3000)[0] == pytest.approx(0.481947, abs=2e-4)  # large S does not overflow


def test_clopper_pearson_covers_by_construction():
    """The defining tail equations hold at the returned bounds."""
    from math import comb

    def tail(n, lo, hi, p):
        return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(lo, hi + 1))

    for flips, n, conf in ((2, 9, 0.95), (7, 20, 0.9), (1, 30, 0.99)):
        lo, hi = flip_rate_interval(flips, n, conf)
        alpha = 1 - conf
        assert tail(n, flips, n, lo) == pytest.approx(alpha / 2, rel=1e-9)
        assert tail(n, 0, flips, hi) == pytest.approx(alpha / 2, rel=1e-9)


def test_interval_validation():
    for bad in ((-1, 8), (9, 8), (1, 0), (True, 8), (1.0, 8)):
        with pytest.raises(ValueError):
            flip_rate_interval(*bad)
    for conf in (0, 1, 1.5, True, "0.95"):
        with pytest.raises(ValueError):
            flip_rate_interval(1, 8, conf)


# ------------------------------------------------------------------ joint resamples


def drifting_run():
    gen = random.Random(2026)
    return run_s1s2(PLANS, lambda request: BASE[request["plan"]] + 0.6 * gen.random(),
                    EnergyAnchored(margin=0.5), validity=standard_validity())


def test_a_list_of_nodes_is_one_joint_resample_per_draw_equal_to_the_hand_loop():
    nodes = ["wm_02.g1", "wm_04.g1"]
    run = drifting_run()
    result = node_flip_rate(run.runner, run.run_id, nodes, 6)
    hand = drifting_run()  # the same world, resampled by hand
    assert hand.result.outputs == run.result.outputs
    baseline = terminal_outcome(hand.result.terminal_output)
    outcomes = []
    for _ in range(6):
        cf = hand.runner.counterfactual(hand.run_id, resample=tuple(nodes), reuse_unchanged=True)
        assert cf.calls.total_fresh == 2
        outcomes.append(terminal_outcome(cf.terminal_output))
    assert isinstance(result, FlipRate)
    assert [o.outcome for o in result.outcomes] == outcomes
    assert result.rate == F(sum(o != baseline for o in outcomes), 6) and result.fresh_calls == 12
    spec = run.log.read(result.outcomes[0].run_id)[0].payload["counterfactual"]
    assert spec["resample"] == nodes and spec["affected"] == nodes
    # a Target names the same joint resample
    by_kind = node_variance(run.runner, run.run_id, Target.kind("wm"), 2)
    assert by_kind.nodes == tuple(f"wm_{i:02d}.g1" for i in range(5)) and by_kind.fresh_calls == 10
    mixed = node_variance(run.runner, run.run_id, [Target.key("wm_02"), "wm_04.g1", "wm_04.g1"], 1)
    assert mixed.nodes == ("wm_02.g1", "wm_04.g1")


# ------------------------------------------------------------------ per-node resample seeds


KEYED = {5: 0.5, 7: 0.45, 13: 0.4}


def keyed_energy(request):
    return KEYED[request["plan"]] + 0.6 * random.Random(request["seed"]).random()


def keyed_chain_run(proposer_sampling="deterministic"):
    answers = [5, 7, 13]

    def propose(request):
        if "seed" not in request:
            return PLANS[request["params"]["index"]]
        return random.Random(request["seed"]).choice(answers)

    phi = PhiExecutor(ArgminEnergy(), standard_validity())
    log = MemoryLog()
    runner = Runner(log, {
        "prop": ProposerExecutor(propose, sampling=proposer_sampling),
        "wm": VerifierExecutor(keyed_energy, checkpoint="keyed", sampling="keyed"),
        "phi": phi,
    }, run_seed=7)
    result = runner.run(build_s1s2(5, proposer_kind="prop", verifier_kind="wm", selector=phi, anchor_index=None))
    return runner, result


def test_a_deterministic_node_upstream_of_a_stochastic_descendant_has_rate_exactly_zero():
    runner, result = keyed_chain_run()
    seeds = list(range(200, 212))
    report = node_variance(runner, result.run_id, "prop_02.g0", 12, resample_seeds=seeds)
    assert isinstance(report, VarianceReport)
    assert report.rate == F(0) and report.own_changed == 0 and report.flips_without_own_change == 0
    assert report.mode == "localized" and report.nodes == ("prop_02.g0",)
    assert report.fresh_calls == 12 and report.reexecuted == ("prop_02.g0",)  # only the proposer ran fresh
    assert report.interval == flip_rate_interval(0, 12) and report.confidence == 0.95
    for outcome, seed in zip(report.outcomes, seeds):
        events = runner.log.read(outcome.run_id)
        assert events[0].payload["counterfactual"]["resample_seeds"] == {"prop_02.g0": seed}
        started = {e.node_id: e.payload for e in events if e.type == EventType.NODE_STARTED}
        assert started["prop_02.g0"]["seed"] == seed and started["wm_02.g1"]["seed"] == 7
        assert started["wm_02.g1"]["origin"] == "pinned_replay"  # the stochastic verifier kept its draw
    # the same holds when the run seed is varied, as long as descendants are localized ...
    by_run_seed = node_variance(runner, result.run_id, "prop_02.g0", 12, seeds=seeds)
    assert by_run_seed.rate == 0 and by_run_seed.own_changed == 0
    # ... and the old confound is what mode="cone" measures: the descendants' redraws
    cone = node_variance(runner, result.run_id, "prop_02.g0", 12, seeds=seeds, localize=False)
    assert cone.mode == "cone" and cone.own_changed == 0
    assert cone.rate > 0 and cone.flips_without_own_change == cone.rate * 12
    assert cone.reexecuted == ("phi.g2", "prop_02.g0", "wm_02.g1")
    assert cone.interval == flip_rate_interval(int(cone.rate * 12), 12)
    # node_flip_rate returns the same rate and outcomes, and still unpacks as a 3-tuple
    rate, fresh, outcomes = node_flip_rate(runner, result.run_id, "prop_02.g0", 12, resample_seeds=seeds)
    assert (rate, fresh) == (F(0), 12) and [o.outcome for o in outcomes] == [o.outcome for o in report.outcomes]


def test_a_keyed_stochastic_node_changes_while_its_descendants_keep_their_source_draws():
    runner, result = keyed_chain_run(proposer_sampling="keyed")
    source = {e.node_id: e.payload for e in runner.log.read(result.run_id) if e.type == EventType.ACTIVITY_RECORDED}
    source_plan = result.outputs["prop_02.g0"]["final_answer"]
    seeds = list(range(300, 316))
    report = node_variance(runner, result.run_id, "prop_02.g0", 16, resample_seeds=seeds)
    assert 0 < report.own_changed < 16 and report.flips_without_own_change == 0
    assert report.rate <= F(report.own_changed, 16)
    changed = 0
    for outcome in report.outcomes:
        events = runner.log.read(outcome.run_id)
        started = {e.node_id: e.payload for e in events if e.type == EventType.NODE_STARTED}
        recorded = {e.node_id: e.payload for e in events if e.type == EventType.ACTIVITY_RECORDED}
        assert started["wm_02.g1"]["seed"] == 7  # the descendant never gets the resample seed
        plan = recorded["prop_02.g0"]["result"]
        if plan == source_plan:
            assert started["wm_02.g1"]["origin"] == "pinned_replay" and "wm_02.g1" not in recorded
        else:
            changed += 1
            # it re-executed on the new plan, drawing from the stream it drew from in the source
            assert started["wm_02.g1"]["origin"] == "executed"
            assert recorded["wm_02.g1"]["request"]["seed"] == source["wm_02.g1"]["request"]["seed"]
            assert recorded["wm_02.g1"]["request"]["plan"] == plan
    assert changed == report.own_changed
    # under the source seed the keyed proposer reproduces exactly
    assert node_variance(runner, result.run_id, "prop_02.g0", 4).own_changed == 0
    # varying the run seed instead also re-keys the descendant that re-executes
    other = node_variance(runner, result.run_id, "prop_02.g0", 16, seeds=seeds)
    rekeyed = [
        e.payload["request"]["seed"]
        for o in other.outcomes for e in runner.log.read(o.run_id)
        if e.type == EventType.ACTIVITY_RECORDED and e.node_id == "wm_02.g1"
    ]
    assert rekeyed and all(seed != source["wm_02.g1"]["request"]["seed"] for seed in rekeyed)


# ------------------------------------------------------------------ forwarded opt-ins, validation


def stateful_run():
    memory = {"reads": 0}

    def reader(ctx):
        def read():
            memory["reads"] += 1
            return 13

        return {"final_answer": ctx.record("memory_read", {"slot": "plan"}, read, effect="stateful")}

    def decide(ctx):
        return {"final_answer": next(iter(ctx.inputs.values()))["final_answer"]}

    runner = Runner(MemoryLog(), {"reader": reader, "decide": decide})
    result = runner.run([NodeSpec("r", "reader"), NodeSpec("d", "decide", inputs=("r",))])
    return runner, result, memory


def test_effect_refusals_propagate_and_opt_ins_are_forwarded():
    runner, result, memory = stateful_run()
    with pytest.raises(CounterfactualViolation, match="stateful"):
        node_flip_rate(runner, result.run_id, "r.g0", 3)
    with pytest.raises(CounterfactualViolation, match="stateful"):
        node_variance(runner, result.run_id, "r.g0", 3)
    assert memory["reads"] == 1  # refused before the store was read again
    allowed = node_flip_rate(runner, result.run_id, "r.g0", 3, allow_effects=("stateful",))
    assert allowed.rate == 0 and allowed.fresh_calls == 3 and memory["reads"] == 4
    handled = node_variance(runner, result.run_id, "r.g0", 2, effect_handlers={"memory_read": lambda request: 5})
    assert handled.rate == 1 and handled.own_changed == 2 and memory["reads"] == 4
    assert handled.interval == flip_rate_interval(2, 2)
    spec = runner.log.read(handled.outcomes[0].run_id)[0].payload["counterfactual"]
    assert "memory_read" in spec["effect_handlers"]


def test_argument_validation():
    runner, result = keyed_chain_run()
    rid = result.run_id
    with pytest.raises(ValueError, match="resample_seeds has 2"):
        node_flip_rate(runner, rid, "prop_02.g0", 3, resample_seeds=[1, 2])
    with pytest.raises(TypeError):
        node_flip_rate(runner, rid, "prop_02.g0", 3, resample_seeds=5)
    with pytest.raises(ValueError, match="cannot be combined"):
        node_flip_rate(runner, rid, "prop_02.g0", 1, resample_seeds=[1], executor=lambda ctx: {"final_answer": 1})
    for reserved in ("resample", "run_seed", "reuse_unchanged", "replace_executors", "run_id"):
        with pytest.raises(TypeError, match="controls"):
            node_flip_rate(runner, rid, "prop_02.g0", 1, **{reserved: None})
    with pytest.raises(ValueError, match="not a node"):
        node_flip_rate(runner, rid, ["prop_02.g0", "nope.g0"], 1)
    with pytest.raises(ValueError, match="not a node"):
        node_flip_rate(runner, rid, Target.kind("nokind"), 1)
    with pytest.raises(ValueError, match="at least one"):
        node_flip_rate(runner, rid, [], 1)
    with pytest.raises(TypeError):
        node_flip_rate(runner, rid, [3], 1)
    with pytest.raises(ValueError, match="confidence"):
        node_variance(runner, rid, "prop_02.g0", 1, confidence=1.0)
    assert len(runner.log.runs()) == 1  # nothing above made a run


def test_joint_replacement_executor_applies_to_every_listed_node():
    runner, result = keyed_chain_run()
    planted = lambda ctx: {"final_answer": 5}  # noqa: E731
    report = node_variance(runner, result.run_id, ["prop_00.g0", "prop_01.g0"], 2, executor=planted)
    cf = runner.log.read(report.outcomes[0].run_id)
    done = {e.node_id: e.payload["output"] for e in cf if e.type == EventType.NODE_COMPLETED}
    assert done["prop_00.g0"] == {"final_answer": 5} and done["prop_01.g0"] == {"final_answer": 5}
    assert report.fresh_calls == sum(o.fresh_calls for o in report.outcomes)

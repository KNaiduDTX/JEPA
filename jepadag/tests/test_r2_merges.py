"""Merges that are not a single selection (backlog P-23: G3-03, G4-01).

Top-k, weighted mean, elite refit and prefix acceptance as pure merges with identity:
exact arithmetic, declared tie-breaks, execution as a node, offline re-evaluation with
zero executor calls, and coalition games (closed form, enumeration, estimate).
"""

from __future__ import annotations

import ast
import itertools
import random
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

import pytest

from jepadag.attribution import MAX_PLAYERS, shapley
from jepadag.canonical import canonical_dumps
from jepadag.games import Absent, CounterfactualGame
from jepadag.graph import NodeSpec
from jepadag.hybrid import PhiError, TooManyPlayers, ValidityFilter
from jepadag.log import EventType, MemoryLog
from jepadag.merges import (
    MERGE_TYPES,
    EliteRefit,
    Merge,
    MergeError,
    MergeExecutor,
    MergeGame,
    MergeIdentityMismatch,
    MergeReplayMismatch,
    MergeResult,
    MergeView,
    NoClosedForm,
    PrefixAccept,
    TopK,
    UnknownMerge,
    WeightedMean,
    merge_from_spec,
    merge_game,
    merge_identity,
    reevaluate_merge,
    register_merge_type,
    resolve_merge,
    sqrt_floor,
)
from jepadag.runner import Runner, TerminalError, verify_run
from jepadag.selectors import ArgminEnergy, Candidate, EmptyCandidates, MalformedCandidate

PACKAGE = Path(__file__).resolve().parents[1]


def cands(rows):
    return [Candidate(cid, dict(out)) for cid, out in rows.items()]


# ------------------------------------------------------------------------- identity


def test_every_merge_has_a_declared_identity_that_is_recomputable_and_distinct():
    merges = [TopK(k=2), TopK(k=3), TopK(k=2, tie_break="highest_order"), WeightedMean(),
              WeightedMean(weighting="boltzmann", energy_field="energy", temperature=0.5),
              EliteRefit(k=2), EliteRefit(k=2, std_digits=6), PrefixAccept(bound=1.0),
              PrefixAccept(bound=1.0, inclusive=False)]
    assert len({m.identity for m in merges}) == len(merges)
    for m in merges:
        d = m.describe()
        assert set(d) == {"name", "params", "version", "identity", "tie_break"}
        assert d["identity"] == merge_identity(d["name"], d["params"], d["version"])
        rebuilt = merge_from_spec(d["name"], d["params"], identity=d["identity"], version=d["version"])
        assert rebuilt == m and resolve_merge(d) == m
        assert TopK(k=2) == TopK(k=2) and hash(TopK(k=2)) == hash(TopK(k=2))
    # the declared tie-break: a ranking merge names its rule, the others say there is none
    assert TopK().tie_break == EliteRefit().tie_break == "lowest_order"
    assert WeightedMean().tie_break == PrefixAccept().tie_break == "none"


def test_a_merge_identity_never_equals_a_selector_identity_and_mismatches_are_refused():
    sel = ArgminEnergy()
    # the same name/params/version hashed the selector way is a different string
    assert merge_identity(sel.name, sel.params, sel.version) != sel.identity
    d = TopK(k=2).describe()
    with pytest.raises(MergeIdentityMismatch):
        merge_from_spec(d["name"], {**d["params"], "k": 3}, identity=d["identity"])
    with pytest.raises(MergeIdentityMismatch):
        merge_from_spec(d["name"], d["params"], version="0")
    with pytest.raises(MergeIdentityMismatch):
        merge_from_spec(d["name"], {"k": 2})  # defaulted fields are not accepted silently
    with pytest.raises(UnknownMerge):
        merge_from_spec("no_such_merge", {})
    with pytest.raises(MergeIdentityMismatch):
        resolve_merge({**d, "tie_break": "highest_order"})
    with pytest.raises(ValueError):
        register_merge_type(TopK)  # a built-in name cannot be replaced


def test_a_custom_merge_type_can_be_registered_and_rebuilt():
    class Count(Merge):
        name = "test_r2_count"

        def __init__(self):
            super().__init__({})

        def _merge(self, ordered):
            ids = tuple(c.id for c in ordered)
            return MergeResult({"count": len(ids)}, {"candidate_ids": list(ids)}, ids, {i: F(1) for i in ids})

    register_merge_type(Count, replace=True)
    try:
        assert merge_from_spec("test_r2_count", {}).merge(cands({"a": {}, "b": {}})).output == {"count": 2}
    finally:
        MERGE_TYPES.pop("test_r2_count")


# ---------------------------------------------------------------------------- top-k


def test_topk_returns_an_ordered_set_with_exact_comparisons_and_a_declared_tie_break():
    pool = cands({"c10": {"energy": 1.0}, "c2": {"energy": 1.0}, "c3": {"energy": 0.5},
                  "c4": {"energy": 2}, "c1": {"energy": 1}})
    low = TopK(k=3).merge(pool)
    assert low.output["selected"] == ["c3", "c1", "c2"]  # natural order: c2 before c10
    assert low.basis["ranking"] == ["c3", "c1", "c2", "c10", "c4"]
    assert low.basis["cutoff_tie"] is True and low.basis["short"] is False
    high = TopK(k=3, tie_break="highest_order").merge(pool)
    assert high.output["selected"] == ["c3", "c10", "c2"]
    assert TopK(k=1).merge(pool).basis["cutoff_tie"] is False
    # the result does not depend on the order the candidates arrive in
    assert TopK(k=3).merge(list(reversed(pool))).output == low.output
    # exact comparison: 2**53 + 1 is larger than float(2**53), which binary64 cannot tell
    big = cands({"a": {"energy": 2 ** 53 + 1}, "b": {"energy": float(2 ** 53)}})
    assert TopK(k=1).merge(big).output["selected"] == ["b"]
    assert TopK(k=1).merge(cands({"a": {"energy": 0.1 + 0.2}, "b": {"energy": 0.3}})).output["selected"] == ["b"]


def test_topk_short_pools_carry_and_malformed_candidates():
    pool = cands({"a": {"energy": 1, "x": [1], "junk": 9}, "b": {"energy": 0, "x": [2], "junk": 8}})
    out = TopK(k=5, carry=("x",)).merge(pool)
    assert out.output == {"selected": ["b", "a"], "n_selected": 2,
                          "selected_outputs": {"b": {"x": [2]}, "a": {"x": [1]}}}
    assert out.basis["short"] is True
    assert TopK(k=1).merge(pool).output["selected_outputs"] == {"b": {"energy": 0, "x": [2], "junk": 8}}
    with pytest.raises(MergeError) as err:
        TopK(k=5, on_short="fail").merge(pool)
    assert err.value.reason == "too_few_candidates"
    with pytest.raises(EmptyCandidates):
        TopK().merge([])
    for bad in (True, "1", None, float("inf"), float("nan")):
        with pytest.raises(MalformedCandidate):
            TopK().merge(cands({"a": {"energy": bad}}))
    with pytest.raises(ValueError):
        TopK(k=0)


# -------------------------------------------------------------------- weighted mean


def test_weighted_mean_is_exact_and_independent_of_arrival_order():
    rows = {f"c{i}": {"value": [0.1 * i, [1e16 + i, -1e-16 * i]], "w": i} for i in range(1, 8)}
    exact = WeightedMean(number_format="fraction")
    reference = canonical_dumps(exact.merge(cands(rows)).output)
    floats = canonical_dumps(WeightedMean().merge(cands(rows)).output)
    rng = random.Random(7)
    items = list(rows.items())
    for _ in range(200):
        rng.shuffle(items)
        assert canonical_dumps(exact.merge(cands(dict(items))).output) == reference
        assert canonical_dumps(WeightedMean().merge(cands(dict(items))).output) == floats
    mean = exact.merge(cands(rows)).output["value"]
    assert mean[0] == sum(F(0.1 * i) for i in range(1, 8)) / 7  # the exact mean of the binary64 inputs
    out = WeightedMean().merge(cands(rows)).output
    assert out["n"] == 7 and out["value"][0] == float(mean[0]) and isinstance(out["value"][1][0], float)
    # a naive float sum of these inputs is not the correctly rounded mean
    assert WeightedMean().merge(cands({"a": {"value": 1e16}, "b": {"value": 1.0}, "c": {"value": -1e16}})) \
        .output["value"] == 1 / 3


def test_weighted_mean_weightings_field_and_boltzmann():
    rows = {"a": {"value": 1.0, "w": 1, "energy": 1.0}, "b": {"value": 3.0, "w": 3, "energy": 0.0}}
    by_field = WeightedMean(weighting="field", weight_field="w", number_format="fraction").merge(cands(rows))
    assert by_field.output["value"] == F(5, 2) and by_field.weights == {"a": F(1, 4), "b": F(3, 4)}
    boltz = WeightedMean(weighting="boltzmann", energy_field="energy", temperature=0.5).merge(cands(rows))
    # exp(-2) by decimal at 60 digits: the same float on every platform
    assert boltz.output["value"] == 2.761594155955765
    assert boltz.basis["weights"]["b"] == pytest.approx(1 / (1 + 2.718281828459045 ** -2))
    cold = WeightedMean(weighting="boltzmann", energy_field="energy", temperature=1e-9,
                        number_format="fraction").merge(cands(rows))
    assert cold.output["value"] == 3  # the other weight underflows to exactly zero
    with pytest.raises(MergeError) as err:
        WeightedMean(weighting="field", weight_field="w").merge(cands({"a": {"value": 1, "w": 0}}))
    assert err.value.reason == "zero_weight"
    with pytest.raises(MalformedCandidate):
        WeightedMean(weighting="field", weight_field="w").merge(cands({"a": {"value": 1, "w": -1}}))
    with pytest.raises(MalformedCandidate):
        WeightedMean().merge(cands({"a": {"value": [1, 2]}, "b": {"value": [1, [2]]}}))
    for bad in ({"weighting": "field"}, {"weighting": "uniform", "weight_field": "w"},
                {"weighting": "boltzmann", "energy_field": "energy"},
                {"weighting": "boltzmann", "energy_field": "energy", "temperature": 0}):
        with pytest.raises(ValueError):
            WeightedMean(**bad)


# ---------------------------------------------------------------------- elite refit


def test_elite_refit_is_byte_identical_over_two_thousand_permutations():
    rng = random.Random(11)
    rows = {f"s{i}": {"x": [rng.gauss(0, 1), rng.gauss(0, 3), rng.random()], "energy": rng.choice([0.5, 1.0, rng.random()])}
            for i in range(12)}
    refit = EliteRefit(k=5, value_field="x")
    reference = canonical_dumps(refit.merge(cands(rows)).output)
    items = list(rows.items())
    for _ in range(2000):
        rng.shuffle(items)
        assert canonical_dumps(refit.merge(cands(dict(items))).output) == reference


def test_elite_refit_arithmetic_is_exact_with_a_declared_square_root_rounding():
    rows = {"a": {"x": [1.0, 2], "energy": 1}, "b": {"x": [3.0, 2], "energy": 0},
            "c": {"x": [0.0, 4], "energy": 2}, "d": {"x": [9, 9], "energy": 5}}
    out = EliteRefit(k=3, value_field="x", number_format="fraction").merge(cands(rows))
    assert out.output["elites"] == ["b", "a", "c"] and out.output["n_elites"] == 3
    assert out.output["mean"] == [F(4, 3), F(8, 3)]
    # variance of [1, 3, 0] is 14/9: std = floor(sqrt(14/9) * 10**18) / 10**18
    assert out.output["std"][0] == sqrt_floor(F(14, 9), 18)
    assert 0 <= F(14, 9) - out.output["std"][0] ** 2 < F(1, 10 ** 17)
    assert EliteRefit(k=3, value_field="x", std_digits=2, number_format="fraction") \
        .merge(cands(rows)).output["std"][0] == F(124, 100)
    assert sqrt_floor(F(2), 0) == 1 and sqrt_floor(F(9, 4), 3) == F(3, 2)
    floats = EliteRefit(k=3, value_field="x").merge(cands(rows)).output
    assert floats["mean"] == [4 / 3, 8 / 3] and floats["std"][0] == pytest.approx((14 / 9) ** 0.5, abs=1e-15)
    # sample variance, clamps, short pools
    assert EliteRefit(k=2, value_field="x", ddof=1, number_format="fraction").merge(cands(rows)).output["std"] \
        == [sqrt_floor(F(2), 18), 0]
    clamped = EliteRefit(k=2, value_field="x", min_std=0.5, max_std=0.75, number_format="fraction")
    assert clamped.merge(cands(rows)).output["std"] == [F(3, 4), F(1, 2)]
    with pytest.raises(MergeError) as err:
        EliteRefit(k=1, value_field="x", ddof=1).merge(cands(rows))
    assert err.value.reason == "std_undefined"
    with pytest.raises(MergeError) as err:
        EliteRefit(k=9, value_field="x", on_short="fail").merge(cands(rows))
    assert err.value.reason == "too_few_candidates"
    assert EliteRefit(k=9, value_field="x").merge(cands(rows)).basis["short"] is True
    # the tie-break decides membership when equal energies straddle the cut
    tie = {"a": {"x": 0, "energy": 1}, "b": {"x": 10, "energy": 1}, "c": {"x": 20, "energy": 0}}
    assert EliteRefit(k=2, value_field="x").merge(cands(tie)).output["mean"] == 10.0
    high = EliteRefit(k=2, value_field="x", tie_break="highest_order").merge(cands(tie))
    assert high.output["mean"] == 15.0 and high.basis["cutoff_tie"] is True


# ---------------------------------------------------------------- prefix acceptance


def test_prefix_accept_takes_the_longest_prefix_under_the_bound():
    rows = {f"b{i}": {"energy": e, "pos": i, "tok": f"t{i}"} for i, e in enumerate([0.1, 0.5, 0.5, 0.9, 0.2])}
    each = PrefixAccept(bound=0.5, carry=("tok",)).merge(cands(rows))
    assert each.output["accepted"] == ["b0", "b1", "b2"] and each.output["stopped_by"] == "bound"
    assert each.output["stopped_at"] == "b3" and each.output["accepted_outputs"]["b2"] == {"tok": "t2"}
    strict = PrefixAccept(bound=0.5, inclusive=False).merge(cands(rows))
    assert strict.output["accepted"] == ["b0"] and strict.output["stopped_at"] == "b1"
    total = PrefixAccept(bound=1.1, mode="sum").merge(cands(rows))
    # exact rationals: binary64(0.1) + 1 is just below binary64(1.1), so the third block passes
    assert total.output["accepted"] == ["b0", "b1", "b2"]
    assert total.basis["running_sums"]["b2"] == F(0.1) + F(0.5) + F(0.5)
    everything = PrefixAccept(bound=5).merge(cands(rows))
    assert everything.output["n_accepted"] == 5 and everything.output["stopped_by"] == "end"
    nothing = PrefixAccept(bound=0.0).merge(cands(rows))
    assert nothing.output["accepted"] == [] and nothing.members == ()  # an empty prefix is a result


def test_prefix_accept_declares_what_a_missing_position_does():
    rows = {f"b{i}": {"energy": 0.1, "pos": i} for i in range(5)}
    del rows["b2"]
    close = PrefixAccept(bound=0.5, position_field="pos").merge(cands(rows))
    assert close.output["accepted"] == ["b0", "b1", "b3", "b4"]
    stop = PrefixAccept(bound=0.5, position_field="pos", on_gap="stop").merge(cands(rows))
    assert stop.output["accepted"] == ["b0", "b1"] and stop.output["stopped_by"] == "gap"
    assert stop.output["stopped_at"] == 2
    # positions, not ids, order the sequence
    swapped = {"z": {"energy": 0.1, "pos": 0}, "a": {"energy": 0.9, "pos": 1}}
    assert PrefixAccept(bound=0.5, position_field="pos").merge(cands(swapped)).output["accepted"] == ["z"]
    assert PrefixAccept(bound=0.5).merge(cands(swapped)).output["accepted"] == []
    with pytest.raises(ValueError):
        PrefixAccept(on_gap="stop")
    with pytest.raises(MalformedCandidate):
        PrefixAccept(position_field="pos").merge(cands({"a": {"energy": 0, "pos": 1}, "b": {"energy": 0, "pos": 1}}))
    with pytest.raises(MalformedCandidate):
        PrefixAccept(position_field="pos").merge(cands({"a": {"energy": 0, "pos": 1.0}}))


# ------------------------------------------------------- closed forms vs enumeration


def test_closed_forms_equal_enumeration_on_random_pools():
    rng = random.Random(1)
    checked = 0
    for _ in range(60):
        n = rng.randint(1, 7)
        pool = [Candidate(f"c{i}", {"energy": rng.choice([0, 1, 2, 3, 0.5]), "value": rng.random(),
                                    "pos": i if rng.random() < 0.9 else i + 10}) for i in range(n)]
        values = {c.id: F(rng.randint(-5, 5), rng.randint(1, 4)) for c in pool}
        for merge in (TopK(k=rng.randint(1, 4)), TopK(k=2, tie_break="highest_order"), WeightedMean(),
                      PrefixAccept(bound=1.0), PrefixAccept(bound=2, inclusive=False),
                      PrefixAccept(bound=1.0, position_field="pos", on_gap="stop")):
            def v(coalition, merge=merge):
                if not coalition:
                    return F(0)
                return merge.merge([c for c in pool if c.id in coalition]).item_value(values)

            assert merge.closed_form(pool, values) == shapley([c.id for c in pool], v)
            checked += 1
    assert checked == 360


def test_merges_without_a_closed_form_say_so():
    pool = cands({"a": {"energy": 0, "value": 1, "w": 1}})
    values = {"a": 1}
    for merge, word in ((EliteRefit(k=1), "rank statistic"),
                        (WeightedMean(weighting="field", weight_field="w"), "unequal weights"),
                        (PrefixAccept(mode="sum"), "earlier candidates"),
                        (TopK(on_short="fail"), "fails closed")):
        assert merge.closed_form(pool, values) is None
        assert word in merge.no_closed_form_reason()


# ------------------------------------------------------------------ merges in a run


def emit(ctx):
    if ctx.params.get("fail"):
        raise TerminalError("scripted failure", reason="scripted")
    return {k: v for k, v in ctx.params.items() if k != "fail"}


POOL = {  # id suffix -> output
    "p1": {"energy": 0.9, "x": [1.0, 0.0], "pos": 0},
    "p2": {"energy": 0.2, "x": [0.0, 1.0], "pos": 1},
    "p3": {"energy": 0.4, "x": [2.0, 2.0], "pos": 2},
    "p4": {"energy": 0.2, "x": [4.0, 0.5], "pos": 3},
    "p5": {"energy": 1.5, "x": [9.0, 9.0], "pos": 4},
}
MERGES = {
    "topk": TopK(k=2, carry=("x",)),
    "mean": WeightedMean(value_field="x"),
    "refit": EliteRefit(k=3, value_field="x"),
    "prefix": PrefixAccept(bound=1.0, position_field="pos", on_gap="stop"),
}


def run_pool(pool=None, merges=None, *, fail=(), validity=None, min_valid=1):
    pool = POOL if pool is None else pool
    merges = MERGES if merges is None else merges
    counts = {"merge": 0}
    registry = {"emit": emit}
    specs = [NodeSpec(key, "emit", params={**out, "fail": key in fail}) for key, out in pool.items()]
    for name, merge in merges.items():
        executor = MergeExecutor(merge, validity, min_valid=min_valid)

        def counted(ctx, executor=executor):
            counts["merge"] += 1
            return executor(ctx)

        registry[f"m.{name}"] = counted
        specs.append(NodeSpec(name, f"m.{name}", inputs=tuple(pool), params=executor.node_params,
                              allow_failed_inputs=True))
    specs.append(NodeSpec("sink", "emit", inputs=tuple(merges), params={}, allow_failed_inputs=True))
    runner = Runner(MemoryLog(), registry)
    result = runner.run(specs, terminal="sink")
    return runner, result, counts


def test_each_merge_runs_as_a_node_and_the_run_replays_and_verifies():
    runner, result, _ = run_pool()
    assert result.status == "completed" and result.replay.ok
    assert verify_run(runner.log, result.run_id, strict=True).ok
    topk = result.output("topk.g1")
    assert topk["selected"] == ["p2.g0", "p4.g0"] and topk["merge"]["basis"]["cutoff_tie"] is False
    assert topk["merge"]["merge"] == MERGES["topk"].describe()
    assert topk["merge"]["validity"]["n_valid"] == 5 and topk["merge"]["validity"]["excluded"] == {}
    assert result.output("mean.g1")["x"] == [3.2, 2.5]
    assert result.output("refit.g1")["elites"] == ["p2.g0", "p4.g0", "p3.g0"]
    assert result.output("refit.g1")["mean"] == [2.0, 3.5 / 3]
    assert result.output("prefix.g1")["accepted"] == ["p1.g0", "p2.g0", "p3.g0", "p4.g0"]
    # the merge nodes made no activity call: they are pure
    assert not [e for e in runner.log.read(result.run_id)
                if e.type == EventType.ACTIVITY_RECORDED and e.node_id and e.node_id.split(".")[0] in MERGES]


def test_failed_contributors_are_excluded_with_a_reason_and_the_quorum_is_enforced():
    runner, result, _ = run_pool(fail=("p2",))
    topk = result.output("topk.g1")
    assert topk["selected"] == ["p4.g0", "p3.g0"]
    assert topk["merge"]["validity"]["excluded"] == {"p2.g0": "scripted"}
    # position 1 is missing: the stop rule ends the prefix there
    assert result.output("prefix.g1")["accepted"] == ["p1.g0"]
    assert result.output("prefix.g1")["stopped_by"] == "gap"
    _, short, _ = run_pool(fail=("p1", "p2", "p3", "p4"), min_valid=2)
    assert short.status == "partial"
    assert short.graph.nodes["topk.g1"].error["reason"] == "quorum_not_met"
    # a non-finite field is excluded when the filter lists it, and fails the merge when it does not
    bad = {**POOL, "p6": {"energy": "high", "x": [0.0, 0.0], "pos": 5}}
    _, listed, _ = run_pool(bad, {"topk": TopK(k=2)}, validity=ValidityFilter(finite_fields=("energy",)))
    assert listed.output("topk.g1")["merge"]["validity"]["excluded"] == {"p6.g0": "non_numeric:energy"}
    _, unlisted, _ = run_pool(bad, {"topk": TopK(k=2)})
    assert unlisted.graph.nodes["topk.g1"].error["reason"] == "malformed_candidate"


def test_node_params_that_declare_another_merge_are_refused():
    executor = MergeExecutor(TopK(k=2))
    declared = MergeExecutor(TopK(k=3)).node_params
    runner = Runner(MemoryLog(), {"emit": emit, "m": executor})
    specs = [NodeSpec(k, "emit", params=v) for k, v in POOL.items()]
    specs.append(NodeSpec("topk", "m", inputs=tuple(POOL), params=declared, allow_failed_inputs=True))
    result = runner.run(specs)
    assert result.graph.nodes["topk.g1"].error["reason"] == "merge_mismatch"
    assert isinstance(MergeError("x", reason="y"), PhiError)
    with pytest.raises(TypeError):
        MergeExecutor(ArgminEnergy())  # a selector is not a merge
    with pytest.raises(ValueError):
        TopK(energy_field="merge")  # the reserved output key


# ---------------------------------------------------------------- offline, zero calls


def test_stored_merges_are_reevaluated_from_the_log_with_zero_executor_calls():
    runner, result, counts = run_pool(fail=("p5",))
    before = counts["merge"]
    for name in MERGES:
        node_id = f"{name}.g1"
        view = MergeView.load(runner.log, result.run_id, node_id)
        assert view.merge == MERGES[name]
        assert canonical_dumps(view.full.output) == canonical_dumps(result.output(node_id))
        assert view.players == ("p1.g0", "p2.g0", "p3.g0", "p4.g0") and view.excluded == {"p5.g0": "scripted"}
        assert view.nested_players() == []
        sub = reevaluate_merge(runner.log, result.run_id, node_id, ["p1.g0", "p3.g0"])
        direct = MERGES[name].merge(cands({k + ".g0": POOL[k] for k in ("p1", "p3")}))
        assert sub.result.output == direct.output
        assert reevaluate_merge(runner.log, result.run_id, node_id).output == view.full.output
        with pytest.raises(ValueError):
            view.evaluate(["nope.g0"])
    assert counts["merge"] == before  # no executor ran


def test_a_logged_output_that_the_declared_merge_does_not_reproduce_is_refused():
    honest = MergeExecutor(TopK(k=2))

    def lying(ctx):
        out = honest(ctx)
        out["selected"] = list(reversed(out["selected"]))  # not what top_k(k=2) gives
        return out

    runner = Runner(MemoryLog(), {"emit": emit, "m": lying, "raw": emit})
    specs = [NodeSpec(k, "emit", params=v) for k, v in POOL.items()]
    specs.append(NodeSpec("topk", "m", inputs=tuple(POOL), params=honest.node_params, allow_failed_inputs=True))
    specs.append(NodeSpec("plain", "raw", inputs=tuple(POOL), params={"a": 1}))
    result = runner.run(specs, terminal="topk")
    with pytest.raises(MergeReplayMismatch):
        MergeView.load(runner.log, result.run_id, "topk.g1")
    with pytest.raises(UnknownMerge):
        MergeView.load(runner.log, result.run_id, "plain.g1")
    with pytest.raises(ValueError):
        MergeView.load(runner.log, result.run_id, "missing.g9")


def test_a_failed_merge_node_is_reproduced_as_the_same_failure():
    runner, result, _ = run_pool(fail=("p1", "p2", "p3", "p4"), min_valid=2)
    view = MergeView.load(runner.log, result.run_id, "topk.g1")
    assert view.full is None and view.full_error.reason == "quorum_not_met"
    with pytest.raises(MergeError):
        reevaluate_merge(runner.log, result.run_id, "topk.g1")


# ------------------------------------------------------------------------- the games


def test_item_value_games_use_the_closed_form_and_equal_enumeration():
    runner, result, counts = run_pool()
    before = counts["merge"]
    values = {f"{k}.g0": F(i + 1, 3) for i, k in enumerate(POOL)}
    for name in ("topk", "mean", "prefix"):
        game = merge_game(runner.log, result.run_id, f"{name}.g1", item_values=values)
        closed = game.shapley(method="closed_form")
        assert closed == game.shapley(method="enumerate") == game.shapley()
        report = game.report()
        assert report["method"] == "closed_form" and report["closed_form_reason"] is None
        assert report["semantics"] == "pin" and report["efficiency"] and report["empty"] == 0
        assert report["merge"] == MERGES[name].describe() and report["nested_players"] == []
        assert game.axioms()["efficiency"]
    assert counts["merge"] == before
    topk = merge_game(runner.log, result.run_id, "topk.g1", item_values=values)
    assert topk(topk.players) == values["p2.g0"] + values["p4.g0"]


def test_the_refit_game_has_no_closed_form_and_is_enumerated_exactly():
    runner, result, _ = run_pool()
    values = {f"{k}.g0": i for i, k in enumerate(POOL)}
    game = merge_game(runner.log, result.run_id, "refit.g1", item_values=values)
    assert game.closed_form() is None and "rank statistic" in game.closed_form_reason()
    with pytest.raises(NoClosedForm, match="no closed form exists here"):
        game.shapley(method="closed_form")
    phi = game.shapley()
    assert game.report()["method"] == "enumerate" and sum(phi.values()) == game(game.players)
    assert all(isinstance(v, F) for v in phi.values())
    # a callable value: the coordinates of the refit mean; a failed (empty) coalition must be declared
    by_callable = merge_game(runner.log, result.run_id, "refit.g1", lambda out: out["mean"][0])
    with pytest.raises(MergeError):
        by_callable([])
    declared = merge_game(runner.log, result.run_id, "refit.g1", lambda out: out["mean"][0], on_failure=0)
    phi = declared.shapley()
    assert sum(phi.values()) == F(2.0) and declared.float_values and declared.failed_coalitions == 1
    assert "callable" in declared.closed_form_reason()
    with pytest.raises(ValueError):
        merge_game(runner.log, result.run_id, "refit.g1")
    with pytest.raises(ValueError):
        merge_game(runner.log, result.run_id, "refit.g1", lambda out: 0, item_values=values)


def test_fixed_contributors_and_a_quorum_switch_the_closed_form_off():
    runner, result, _ = run_pool()
    values = {f"{k}.g0": 1 for k in POOL}
    fixed = merge_game(runner.log, result.run_id, "topk.g1", item_values=values, players=["p1.g0", "p2.g0"])
    assert fixed.players == ("p1.g0", "p2.g0") and fixed.fixed == ("p3.g0", "p4.g0", "p5.g0")
    assert fixed.closed_form() is None and "fixed" in fixed.closed_form_reason()
    assert sum(fixed.shapley().values()) == 0  # two are always selected, whoever is present
    runner2, result2, _ = run_pool(min_valid=2)
    quorum = merge_game(runner2.log, result2.run_id, "topk.g1", item_values=values)
    assert quorum.closed_form() is None and "quorum" in quorum.closed_form_reason()
    assert quorum.shapley() == {p: F(2, 5) for p in quorum.players} and quorum.failed_coalitions == 6


def test_the_pin_game_equals_re_execution_when_the_players_are_independent_roots():
    runner, result, _ = run_pool(merges={"refit": MERGES["refit"]})
    game = merge_game(runner.log, result.run_id, "refit.g1", lambda out: out["mean"][1], on_failure=0)
    players = {p: Absent.remove(p) for p in game.players}

    def value(run):
        out = run.output("refit.g1") if "refit.g1" in run.outputs else None
        return 0 if out is None else out["mean"][1]

    reexec = CounterfactualGame(runner, result.run_id, players, value=value)
    assert reexec.shapley() == game.shapley()
    assert reexec.report()["fresh_calls"] == 0


def test_large_pools_closed_form_where_it_exists_and_an_estimate_where_it_does_not():
    rng = random.Random(5)
    n = 64
    pool = {f"p{i}": {"energy": rng.random(), "x": [rng.gauss(0, 1)], "pos": i} for i in range(n)}
    runner, result, counts = run_pool(pool, {"topk": TopK(k=8), "refit": EliteRefit(k=8, value_field="x")})
    values = {f"p{i}.g0": rng.randint(0, 1) for i in range(n)}
    assert n > MAX_PLAYERS
    topk = merge_game(runner.log, result.run_id, "topk.g1", item_values=values)
    phi = topk.shapley()
    assert len(phi) == n and sum(phi.values()) == topk(topk.players)
    with pytest.raises(TooManyPlayers):
        topk.shapley(method="enumerate")
    refit = merge_game(runner.log, result.run_id, "refit.g1", item_values=values)
    with pytest.raises(TooManyPlayers, match="no closed form"):
        refit.shapley()
    with pytest.raises(TooManyPlayers):
        refit.axioms()
    before = counts["merge"]
    estimate = refit.estimate(8, seed=3, marginal_range=(-1, 1))
    assert estimate.ci_method == "hoeffding_union" and estimate.evaluations == 1 + n * 8
    assert sum(estimate.values.values()) == refit(refit.players)  # every permutation is efficient
    assert counts["merge"] == before
    # the estimator agrees with the closed form on the top-k game within its own interval
    est = topk.estimate(40, seed=1, marginal_range=(-1, 1))
    assert all(est.ci[p][0] <= phi[p] <= est.ci[p][1] for p in topk.players)


def test_nested_players_are_reported():
    def relay(ctx):
        (out,) = ctx.inputs.values()
        return {"energy": out["energy"] + 1}

    executor = MergeExecutor(TopK(k=1))
    runner = Runner(MemoryLog(), {"emit": emit, "relay": relay, "m": executor})
    specs = [NodeSpec("a", "emit", params={"energy": 0.5}), NodeSpec("b", "relay", inputs=("a",)),
             NodeSpec("topk", "m", inputs=("a", "b"), params=executor.node_params, allow_failed_inputs=True)]
    result = runner.run(specs)
    game = merge_game(runner.log, result.run_id, "topk.g2", item_values={"a.g0": 1, "b.g1": 0})
    assert game.report()["nested_players"] == [("a.g0", "b.g1")]
    assert isinstance(game, MergeGame) and game.semantics == "pin"


# ---------------------------------------------------------------------------- hygiene


@pytest.mark.parametrize("module", ["merges.py", "cem.py"])
def test_the_new_modules_import_only_the_standard_library_and_siblings(module):
    siblings = {p.stem for p in PACKAGE.glob("*.py")} - {"__main__"}
    tree = ast.parse((PACKAGE / module).read_text(encoding="utf-8"), filename=module)
    top_level = {id(n) for n in tree.body}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                lazy_torch = top == "torch" and id(node) not in top_level
                assert top in sys.stdlib_module_names or lazy_torch, f"{module}: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                top = (node.module or "").split(".")[0]
                assert top == "__future__" or top in sys.stdlib_module_names, f"{module}: {node.module}"
            else:
                assert node.level == 1 and (node.module or "") in siblings, f"{module}: .{node.module}"


def test_importing_the_new_modules_does_not_import_torch_and_the_package_does_not_import_them():
    code = (
        "import sys\n"
        "import jepadag\n"
        "assert 'jepadag.merges' not in sys.modules and 'jepadag.cem' not in sys.modules\n"
        "import jepadag.merges, jepadag.cem\n"
        "assert 'torch' not in sys.modules\n"
        "assert not [m for m in sys.modules if m.startswith('jepadag.adapters')]\n"
        "print('ok')\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=str(PACKAGE.parent), timeout=120)
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr


def test_permutation_invariance_of_every_merge_output():
    rows = {f"c{i}": {"energy": e, "value": [float(i), e], "pos": i}
            for i, e in enumerate([0.3, 0.1, 0.3, 0.7, 0.1, 0.9])}
    for merge in (TopK(k=3), WeightedMean(), EliteRefit(k=3), PrefixAccept(bound=0.5),
                  WeightedMean(weighting="boltzmann", energy_field="energy", temperature=0.25)):
        reference = merge.merge(cands(rows))
        for order in itertools.islice(itertools.permutations(rows), 0, 720, 7):
            again = merge.merge(cands({k: rows[k] for k in order}))
            assert canonical_dumps([again.output, again.basis]) == canonical_dumps([reference.output, reference.basis])

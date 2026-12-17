"""Counterfactual (re-execution) games (:mod:`jepadag.games`): exact Shapley over stored,
verified coalition runs; total effect vs the pin game; grouped and kind-level players;
expected-value mode with common random numbers; failure and budget policies; manifest."""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from fractions import Fraction as F
from itertools import combinations

import pytest

from jepadag.attribution import shapley, shapley_estimate
from jepadag.canonical import decode
from jepadag.determinism import rng_for
from jepadag.games import (
    MANIFEST_EVENT,
    Absent,
    CoalitionFailed,
    CounterfactualGame,
    GameBudgetExceeded,
    ManifestError,
    stored_result,
    verify_manifest,
)
from jepadag.graph import NodeSpec
from jepadag.hybrid import PhiExecutor, ProposerExecutor, build_s1s2, phi_game, verifier_ledger
from jepadag.log import MemoryLog
from jepadag.runner import ExecutionResult, Runner, Target, TerminalError, verify_run
from jepadag.selectors import ArgminEnergy, EnergyAnchored, MajorityVote

from ._hybrid_fixtures import ids, run_s1s2, standard_validity

PROPS = ids("prop", 5, 0)
WM = ids("wm", 5, 1)


def correct(gold):
    return lambda result: int(result.terminal_output["final_answer"] == gold)


def t25_run():
    return run_s1s2([5, 5, 13, 13, 7], {5: 0.9, 13: 0.2, 7: 0.8}, EnergyAnchored(margin=0.5),
                    validity=standard_validity())


def subsets(players):
    for size in range(len(players) + 1):
        for combo in combinations(players, size):
            yield frozenset(combo)


# ------------------------------------------------------------------ pure cone == phi_game


def test_pure_cone_game_equals_phi_game_with_zero_fresh_calls_and_verified_runs():
    run = t25_run()
    calls = (run.proposer.total, run.verifier.total)
    pin = phi_game(run.log, run.run_id, run.phi_id, 13).shapley()
    game = CounterfactualGame(
        run.runner, run.run_id, {p: Absent.remove(p) for p in PROPS}, value=correct(13), empty_value=0,
    )
    phi = game.shapley()
    assert [phi[p] for p in PROPS] == [pin[w] for w in WM] == [F(0), F(0), F(1, 2), F(1, 2), F(0)]
    assert all(isinstance(v, F) for v in phi.values())
    report = game.report()
    assert report["regime"] == "exact" and report["fresh_calls"] == 0 and report["billed_cost"] == 0.0
    assert report["runs"] == 30 and game.runs == 30  # 2^5 minus the source and the declared empty value
    assert report["efficiency"] and report["v_full"] == 1 and report["v_empty"] == 0
    assert report["imputed"] == [] and report["undeclared_fresh_kinds"] == [] and not report["float_values"]
    assert (run.proposer.total, run.verifier.total) == calls  # no model was called
    manifest = game.manifest()
    assert len(manifest["entries"]) == 31
    for entry in manifest["entries"]:
        assert verify_run(run.log, entry["run_id"], strict=True, sources=True).digest == entry["digest"]
        assert entry["fresh_calls"] == 0 and entry["seed"] is None
    grand = manifest["entries"][-1]
    assert grand["coalition"] == PROPS and grand["run_id"] == run.run_id and grand["source"] is True
    # memoized: asking again makes no run
    assert game(PROPS[:2]) == 0 and game.shapley() == phi and game.runs == 30


def test_manifest_is_chained_and_verifies_until_a_coalition_run_is_altered():
    run = t25_run()
    game = CounterfactualGame(
        run.runner, run.run_id, {p: Absent.remove(p) for p in PROPS[:3]}, value=correct(13), on_failure=0,
    )
    game.evaluate_all()
    manifest = game.manifest()
    manifest_id = game.write_manifest()
    assert manifest_id == "manifest-" + manifest["manifest_digest"][:16]
    events = run.log.read(manifest_id)
    assert [e.type for e in events] == [MANIFEST_EVENT] and run.log.verify_chain(manifest_id) == events[0].hash
    assert game.write_manifest() == manifest_id and len(run.log.read(manifest_id)) == 1  # idempotent
    ok = verify_manifest(run.log, manifest_id)
    assert ok["ok"] and ok["runs"] == 8 and ok["manifest_digest"] == manifest["manifest_digest"]
    assert verify_manifest(run.log, manifest)["ok"]
    assert verify_manifest(run.log, manifest_id, value=correct(13))["ok"]
    with pytest.raises(ManifestError, match="recomputed value differs"):
        verify_manifest(run.log, manifest_id, value=correct(5))

    # an edited entry no longer matches manifest_digest
    forged = dict(manifest, entries=[dict(manifest["entries"][0], value=7)] + manifest["entries"][1:])
    with pytest.raises(ManifestError, match="manifest_digest"):
        verify_manifest(run.log, forged)

    # alter one coalition run's log: one payload byte of one event
    victim = next(e["run_id"] for e in manifest["entries"] if e["coalition"] == [PROPS[0], PROPS[2]])
    rows = run.log._rows[victim]
    index = next(i for i, row in enumerate(rows) if row[1] == "NODE_COMPLETED")
    seq, typ, nid, text, prev, digest = rows[index]
    original = rows[index]
    rows[index] = (seq, typ, nid, text.replace("final_answer", "final_answeR", 1), prev, digest)
    with pytest.raises(ManifestError) as info:
        verify_manifest(run.log, manifest_id)
    assert any(victim in p and "does not verify" in p for p in info.value.problems)
    loose = verify_manifest(run.log, manifest_id, strict=False)
    assert not loose["ok"] and len(loose["problems"]) == 1
    rows[index] = original
    assert verify_manifest(run.log, manifest_id)["ok"]
    # ... or drop its tail: the chain still verifies, the run does not
    tail = rows.pop()
    with pytest.raises(ManifestError):
        verify_manifest(run.log, manifest_id)
    rows.append(tail)
    # altering the source breaks every entry (source digests are checked)
    source_rows = run.log._rows[run.run_id]
    kept = source_rows[-1]
    source_rows[-1] = kept[:3] + (kept[3].replace("completed", "Completed", 1),) + kept[4:]
    assert len(verify_manifest(run.log, manifest_id, strict=False)["problems"]) >= 8
    source_rows[-1] = kept
    with pytest.raises(ManifestError, match="unknown manifest run"):
        verify_manifest(run.log, "manifest-0000000000000000")
    with pytest.raises(ManifestError):
        verify_manifest(run.log, {"kind": "something else", "entries": []})


# ------------------------------------------------------------------ total effect vs pin game


class ListwiseVerifier:
    """Energy of a plan = base energy minus a consensus bonus for every other *present*
    proposal with the same plan: it depends on the whole pool."""

    BASE = {5: 0.5, 13: 0.4}

    def __init__(self, effect=None):
        self.effect = effect
        self.calls = 0

    def energy(self, request):
        self.calls += 1
        plan = request["plan"]
        return self.BASE[plan] - 0.3 * (sum(1 for p in request["pool"] if p == plan) - 1)

    def __call__(self, ctx):
        present = {k: v for k, v in ctx.inputs.items() if "final_answer" in v}
        mine = [v for k, v in present.items() if k.split(".")[0] == ctx.params["proposal"]]
        if not mine:
            raise TerminalError("own proposal is absent", reason="no_proposal")
        request = {"plan": mine[0]["final_answer"], "pool": [v["final_answer"] for v in present.values()]}
        declared = {} if self.effect is None else {"effect": self.effect}
        energy = ctx.record("wm_energy", request, lambda: self.energy(request), **declared)
        return {**mine[0], "energy": energy}


def listwise_run(effect=None):
    plans = [5, 5, 13]
    verifier = ListwiseVerifier(effect)
    phi = PhiExecutor(ArgminEnergy())
    specs = [
        dataclasses.replace(spec, allow_failed_inputs=True) if spec.kind == "wm" else spec
        for spec in build_s1s2(3, proposer_kind="prop", verifier_kind="wm", selector=phi,
                               anchor_index=None, per_lineage=False)
    ]
    runner = Runner(MemoryLog(), {
        "prop": ProposerExecutor(lambda request: plans[request["params"]["index"]]), "wm": verifier, "phi": phi,
    })
    return runner, runner.run(specs), verifier


def listwise_reference(coalition):
    """Hand model of the re-executed pipeline for a coalition of proposal indices."""
    plans = {0: 5, 1: 5, 2: 13}
    pool = [plans[i] for i in sorted(coalition)]
    if not pool:
        return F(0)
    energies = {i: ListwiseVerifier.BASE[plans[i]] - 0.3 * (pool.count(plans[i]) - 1) for i in coalition}
    winner = min(sorted(coalition), key=lambda i: energies[i])
    return F(int(plans[winner] == 13))


def test_total_effect_differs_from_the_pin_game_on_a_listwise_verifier():
    runner, result, verifier = listwise_run()
    assert result.terminal_output["final_answer"] == 5  # consensus on 5 beats the lone 13
    props, wms = ids("prop", 3, 0), ids("wm", 3, 1)
    pin = phi_game(runner.log, result.run_id, result.terminal_id, 13, semantics="pin").shapley()
    assert [pin[w] for w in wms] == [F(-1, 6), F(-1, 6), F(1, 3)]
    game = CounterfactualGame(
        runner, result.run_id, {p: Absent.remove(p) for p in props}, value=correct(13), empty_value=0,
    )
    phi = game.shapley()
    reference = shapley((0, 1, 2), listwise_reference)
    assert [phi[p] for p in props] == [reference[i] for i in (0, 1, 2)] == [F(-1, 3), F(-1, 3), F(2, 3)]
    assert [phi[p] for p in props] != [pin[w] for w in wms]
    for coalition in subsets((0, 1, 2)):
        assert game([props[i] for i in coalition]) == listwise_reference(coalition)
    # removing prop_01 lets the remaining verifiers see a pool in which 13 wins
    assert game([props[0], props[2]]) == 1
    report = game.report()
    # the verifiers that saw a changed pool called out; their activity declares no effect
    assert report["fresh_calls"] == 9 and report["regime"] == "single_draw"
    assert report["undeclared_fresh_kinds"] == ["wm_energy"]
    assert report["fresh_effects"] == {"wm_energy": ["undeclared"]}


def test_declared_deterministic_fresh_calls_keep_the_exact_regime():
    runner, result, _ = listwise_run(effect="deterministic")
    game = CounterfactualGame(
        runner, result.run_id, {p: Absent.remove(p) for p in ids("prop", 3, 0)}, value=correct(13),
        empty_value=0,
    )
    report = game.report()
    assert report["regime"] == "exact" and report["fresh_calls"] == 9
    assert report["fresh_effects"] == {"wm_energy": ["deterministic"]} and report["undeclared_fresh_kinds"] == []
    assert game.regime == "exact"


# ------------------------------------------------------------------ grouped / kind-level players

ROUND1 = {"A": 13, "B": 5, "C": 5}


def revise(name, own, peers):
    """Round-2 policy: A never moves; B adopts 13 when a peer says 13; C follows the
    majority of what it sees (its own answer on a tie)."""
    if name == "A":
        return own
    if name == "B":
        return 13 if 13 in peers else own
    votes = Counter([own, *peers])
    best = max(votes.values())
    top = [a for a, n in votes.items() if n == best]
    return own if own in top else min(top)


def judge_majority(answers):
    votes = Counter(answers)
    best = max(votes.values())
    return min(a for a, n in votes.items() if n == best)


class Debate:
    """Two debate rounds and a judge.  Agents are lineages: key ``A`` has a round-1 node
    (``A.g0``) and a round-2 node added by ``sync`` (``A.g2``)."""

    def __init__(self):
        self.calls = Counter()

    def agent(self, ctx):
        name, round_ = ctx.key, ctx.params["round"]
        if round_ == 1:
            request = {"name": name, "round": 1}
            fn = lambda: ROUND1[name]  # noqa: E731
        else:
            answers = next(iter(ctx.inputs.values()))["answers"]
            request = {"name": name, "round": 2, "own": answers[name],
                       "peers": [answers[k] for k in sorted(answers) if k != name]}
            fn = lambda: revise(name, request["own"], request["peers"])  # noqa: E731

        def counted():
            self.calls["agent"] += 1
            return fn()

        return {"answer": ctx.record("agent", request, counted, effect="deterministic")}

    def sync(self, ctx):
        answers = {k.split(".")[0]: v["answer"] for k, v in ctx.completed_inputs().items()}
        nodes = [NodeSpec(name, "agent", inputs=("sync",), params={"round": 2}) for name in "ABC"]
        nodes.append(NodeSpec("judge", "judge", inputs=("A", "B", "C"), allow_failed_inputs=True))
        return ExecutionResult({"answers": answers}, tuple(nodes))

    def judge(self, ctx):
        answers = [v["answer"] for _, v in sorted(ctx.completed_inputs().items())]
        if not answers:
            raise TerminalError("nothing to judge", reason="no_answers")

        def counted():
            self.calls["judge"] += 1
            return judge_majority(answers)

        return {"final_answer": ctx.record("judge", {"answers": answers}, counted, effect="deterministic")}

    @staticmethod
    def fallback_judge(ctx):
        """Judge-absent baseline: the first present answer in agent order, no model call."""
        answers = [v["answer"] for _, v in sorted(ctx.completed_inputs().items())]
        if not answers:
            raise TerminalError("nothing to judge", reason="no_answers")
        return {"final_answer": answers[0]}

    def run(self):
        runner = Runner(MemoryLog(), {"agent": self.agent, "sync": self.sync, "judge": self.judge})
        specs = [NodeSpec(name, "agent", params={"round": 1}) for name in "ABC"]
        specs.append(NodeSpec("sync", "sync", inputs=("A", "B", "C"), allow_failed_inputs=True))
        return runner, runner.run(specs, terminal="judge")


def debate_reference(coalition):
    """Hand model: value and fresh calls of the debate re-executed for a coalition."""
    present = sorted(set(coalition) & set("ABC"))
    if not present:
        return F(0), 0
    round2 = [revise(n, ROUND1[n], [ROUND1[m] for m in present if m != n]) for n in present]
    final = judge_majority(round2) if "J" in coalition else round2[0]
    calls = 0
    if len(present) < 3:  # sync's output changed: every present round-2 agent and the judge re-run
        calls = len(present) + (1 if "J" in coalition else 0)
    return F(int(final == 13)), calls


def debate_players():
    players = {name: Absent.remove(Target.key(name)) for name in "ABC"}
    players["J"] = Absent.replace_executor(Target.key("judge"), Debate.fallback_judge)
    return players


def test_grouped_agents_and_a_judge_reproduce_the_hand_computed_vector_within_budget():
    debate = Debate()
    runner, result = debate.run()
    assert set(result.graph.nodes) == {"A.g0", "B.g0", "C.g0", "sync.g1", "A.g2", "B.g2", "C.g2", "judge.g3"}
    assert result.terminal_output == {"final_answer": 13}  # A persuades B, the judge sees 13,13,5
    source_calls = dict(debate.calls)
    assert source_calls == {"agent": 6, "judge": 1}
    names = ("A", "B", "C", "J")
    expected_calls = sum(debate_reference(s)[1] for s in subsets(names))
    assert expected_calls == 24
    game = CounterfactualGame(
        runner, result.run_id, debate_players(), value=correct(13), on_failure=0,
        max_fresh_calls=expected_calls,
    )
    phi = game.shapley()
    reference = shapley(names, lambda s: debate_reference(s)[0])
    assert phi == reference == {"A": F(11, 12), "B": F(1, 4), "C": F(-1, 12), "J": F(-1, 12)}
    for coalition in subsets(names):
        assert game(coalition) == debate_reference(coalition)[0]
    report = game.report()
    assert report["fresh_calls"] == expected_calls and report["regime"] == "exact"
    assert report["runs"] == 15 and report["efficiency"]
    assert debate.calls["agent"] - source_calls["agent"] == 18 and debate.calls["judge"] - source_calls["judge"] == 6
    # the agent-absent runs removed both generations of the lineage
    entry = next(e for e in game.manifest()["entries"] if e["coalition"] == ["B", "C", "J"])
    cf = stored_result(runner.log, entry["run_id"])
    assert cf.graph.state_of("A.g0") == "removed" and cf.graph.state_of("A.g2") == "removed"
    assert [r["status"] for r in cf.interventions] == ["applied"] and cf.interventions[0]["bound_ids"] == ["A.g0", "A.g2"]
    # the empty-agent coalitions failed and took the declared value
    assert {tuple(i["coalition"]) for i in report["imputed"]} == {(), ("J",)}
    assert verify_manifest(runner.log, game.write_manifest())["ok"]


def test_budget_one_call_lower_raises_and_starts_no_further_run():
    debate = Debate()
    runner, result = debate.run()
    game = CounterfactualGame(
        runner, result.run_id, debate_players(), value=correct(13), on_failure=0, max_fresh_calls=23,
    )
    with pytest.raises(GameBudgetExceeded) as info:
        game.shapley()
    assert info.value.budget == 23 and info.value.spent == 24 and game.fresh_calls == 24
    runs = game.runs
    with pytest.raises(GameBudgetExceeded):  # sticky: nothing new is started
        game.shapley()
    assert game.runs == runs
    tight = CounterfactualGame(runner, result.run_id, debate_players(), value=correct(13), on_failure=0,
                               max_fresh_calls=0)
    assert tight(["A", "B", "C"]) == 1  # judge-absent run: fallback judge, no fresh call
    with pytest.raises(GameBudgetExceeded):
        tight(["B", "C", "J"])
    assert tight.runs == 2
    with pytest.raises(GameBudgetExceeded):
        tight(["A", "C", "J"])
    assert tight.runs == 2


def test_verifier_as_a_kind_level_player_matches_the_verifier_ledger():
    run = t25_run()
    ledger = verifier_ledger(run.log, run.run_id, run.phi_id, 13, MajorityVote())
    fallback = PhiExecutor(MajorityVote())

    def passthrough(ctx):  # the verifier-absent world: proposals reach the merge unscored
        return dict(next(iter(ctx.inputs.values())))

    def fallback_phi(ctx):
        return fallback.merge(ctx.inputs)

    players = {p: Absent.remove(p) for p in PROPS}
    players["V"] = (
        Absent.replace_executor(Target.kind("wm"), passthrough),
        Absent.replace_executor(run.phi_id, fallback_phi),
    )
    calls = (run.proposer.total, run.verifier.total)
    game = CounterfactualGame(run.runner, run.run_id, players, value=correct(13), on_failure=0)
    phi = game.shapley()
    assert phi["V"] == ledger["phi_v"] == F(13, 30)
    assert [phi[p] for p in PROPS] == [ledger["shapley"][w] for w in WM]
    assert game(PROPS + ["V"]) - game(PROPS) == ledger["delta_v"] == 1
    report = game.report()
    assert report["regime"] == "exact" and report["fresh_calls"] == 0
    assert (run.proposer.total, run.verifier.total) == calls
    described = report["players"]["V"]
    assert [d["op"] for d in described] == ["replace_executors", "replace_executors"]
    assert described[0]["target"] == {"by": "kind", "value": "wm"} and "passthrough" in described[0]["executor"]


def test_replace_params_and_replace_output_players():
    def scale(ctx):
        return {"x": ctx.params["x"]}

    def total(ctx):
        return {"final_answer": sum(v["x"] for v in ctx.inputs.values())}

    runner = Runner(MemoryLog(), {"leaf": scale, "sum": total})
    result = runner.run([
        NodeSpec("a", "leaf", params={"x": 3}), NodeSpec("b", "leaf", params={"x": 4}),
        NodeSpec("t", "sum", inputs=("a", "b")),
    ])
    game = CounterfactualGame(
        runner, result.run_id,
        {"a": Absent.replace_params("a.g0", {"x": 0}), "b": Absent.replace_output(Target.key("b"), {"x": 1})},
        value=lambda r: r.terminal_output["final_answer"],
    )
    assert (game([]), game(["a"]), game(["b"]), game(["a", "b"])) == (1, 4, 4, 7)
    assert game.shapley() == {"a": F(3), "b": F(3)} and game.report()["v_empty"] == 1


# ------------------------------------------------------------------ expected-value mode


QUALITY = {5: 0.45, 13: 0.5, 7: 0.1}
PLANS3 = [5, 13, 7]


def noisy_pick(answers, seed):
    """The stochastic judge: quality plus seed- and answer-keyed noise, highest wins."""
    scores = {a: QUALITY[a] + 0.4 * rng_for(seed, "noise", a).random() for a in answers}
    return max(sorted(scores), key=lambda a: scores[a])


class NoisyJudge:
    def __init__(self):
        self.calls = 0

    def __call__(self, ctx):
        answers = sorted(v["final_answer"] for v in ctx.completed_inputs().values())
        if not answers:
            raise TerminalError("nothing to judge", reason="no_answers")
        request = {"answers": answers, "seed": ctx.rng("judge").getrandbits(63)}

        def draw():
            self.calls += 1
            return noisy_pick(request["answers"], request["seed"])

        return {"final_answer": ctx.record("judge", request, draw, effect="stochastic")}


def noisy_run():
    judge = NoisyJudge()
    runner = Runner(MemoryLog(), {
        "prop": ProposerExecutor(lambda request: PLANS3[request["params"]["index"]]), "judge": judge,
    }, run_seed=7)
    specs = [NodeSpec(f"prop_{i:02d}", "prop", params={"index": i}) for i in range(3)]
    specs.append(NodeSpec("judge", "judge", inputs=tuple(s.key for s in specs), allow_failed_inputs=True))
    return runner, runner.run(specs), judge


def noisy_reference(seed):
    """Per-seed value function of the hand model (the judge's stream under ``seed``)."""
    judge_seed = rng_for(seed, "judge.g1", "judge").getrandbits(63)

    def v(coalition):
        answers = sorted(PLANS3[i] for i in coalition)
        return F(int(noisy_pick(answers, judge_seed) == 13)) if answers else F(0)

    return v


def noisy_game(runner, result, seeds, **kw):
    props = ids("prop", 3, 0)
    return CounterfactualGame(
        runner, result.run_id, {p: Absent.remove(p) for p in props}, value=correct(13),
        resample=["judge.g1"], seeds=seeds, empty_value=0, **kw,
    )


def test_expected_value_mode_is_the_exact_mean_over_a_common_seed_list():
    runner, result, judge = noisy_run()
    props = ids("prop", 3, 0)
    seeds = [101, 102, 103, 104]
    game = noisy_game(runner, result, seeds)
    for coalition in subsets((0, 1, 2)):
        mean = sum((noisy_reference(s)(coalition) for s in seeds), F(0)) / len(seeds)
        assert game([props[i] for i in coalition]) == mean
    per_seed = game.shapley_per_seed()
    assert len(per_seed) == 4
    for seed, vector in zip(seeds, per_seed):
        reference = shapley((0, 1, 2), noisy_reference(seed))
        assert [vector[p] for p in props] == [reference[i] for i in (0, 1, 2)]
    phi = game.shapley()
    assert phi == {p: sum((v[p] for v in per_seed), F(0)) / 4 for p in props}
    assert len({tuple(v.values()) for v in per_seed}) > 1  # the draws do differ across seeds
    report = game.report()
    assert report["regime"] == "expected" and report["mean"] == phi and report["per_seed"] == per_seed
    assert report["seeds"] == seeds and report["efficiency"]
    for p in props:
        values = [float(v[p]) for v in per_seed]
        mean = sum(values) / 4
        sd = math.sqrt(sum((x - mean) ** 2 for x in values) / 3)
        assert report["stderr"][p] == pytest.approx(sd / 2)
        sign = (phi[p] > 0) - (phi[p] < 0)
        assert report["sign_stability"][p] == F(sum(1 for v in per_seed if (v[p] > 0) - (v[p] < 0) == sign), 4)
    # common random numbers, read from the manifest: every coalition used the same seed list
    by_coalition = {}
    for entry in game.manifest()["entries"]:
        by_coalition.setdefault(tuple(entry["coalition"]), []).append(entry["seed"])
    assert len(by_coalition) == 7 and all(used == seeds for used in by_coalition.values())
    # ... and each run logged that seed for the judge and kept the source run seed
    for entry in game.manifest()["entries"]:
        spec = runner.log.read(entry["run_id"])[0].payload
        assert spec["run_seed"] == 7 and spec["counterfactual"]["resample_seeds"] == {"judge.g1": entry["seed"]}
    assert report["runs"] == 28 and report["fresh_effects"] == {"judge": ["stochastic"]}
    assert verify_manifest(runner.log, game.write_manifest(), value=correct(13))["ok"]


def test_without_seeds_a_stochastic_cone_is_reported_as_a_single_draw():
    runner, result, _ = noisy_run()
    game = CounterfactualGame(
        runner, result.run_id, {p: Absent.remove(p) for p in ids("prop", 3, 0)}, value=correct(13),
        empty_value=0,
    )
    report = game.report()
    assert report["regime"] == "single_draw" and "stderr" not in report and "per_seed" not in report
    assert report["fresh_effects"] == {"judge": ["stochastic"]} and report["undeclared_fresh_kinds"] == []
    # this realization: the judge re-drew under the source seed's keyed stream
    reference = shapley((0, 1, 2), noisy_reference(7))
    assert [report["shapley"][p] for p in ids("prop", 3, 0)] == [reference[i] for i in (0, 1, 2)]
    with pytest.raises(ValueError, match="needs seeds"):
        game.shapley_per_seed()


def test_standard_error_shrinks_roughly_as_one_over_sqrt_r():
    runner, result, _ = noisy_run()
    small = noisy_game(runner, result, list(range(1000, 1004))).report()
    large = noisy_game(runner, result, list(range(1000, 1064))).report()
    assert large["runs"] == 7 * 64
    noisy = [p for p in ids("prop", 3, 0) if small["stderr"][p] > 0 and large["stderr"][p] > 0]
    assert noisy
    for p in noisy:
        ratio = small["stderr"][p] / large["stderr"][p]
        assert 2.0 < ratio < 8.0, (p, ratio)  # sqrt(64 / 4) = 4
        sd4 = small["stderr"][p] * math.sqrt(4)
        sd64 = large["stderr"][p] * math.sqrt(64)
        assert 0.5 < sd4 / sd64 < 2.0


def test_a_resample_target_hit_by_an_absent_player_is_not_seeded_and_shares_one_run():
    runner, result, _ = noisy_run()
    props = ids("prop", 3, 0)
    players = {p: Absent.remove(p) for p in props[:2]}
    players["J"] = Absent.replace_output("judge.g1", {"final_answer": 5})
    game = CounterfactualGame(runner, result.run_id, players, value=correct(13),
                              resample=[Target.kind("judge")], seeds=[1, 2, 3])
    assert game([props[0]]) == 0  # judge absent: its output is the baseline whatever the seed
    assert game.runs == 1
    entries = [e for e in game.manifest()["entries"] if e["coalition"] == [props[0]]]
    assert [e["seed"] for e in entries] == [1, 2, 3] and len({e["run_id"] for e in entries}) == 1
    assert [e.get("shared_run", False) for e in entries] == [False, True, True]
    assert "resample_seeds" not in runner.log.read(entries[0]["run_id"])[0].payload["counterfactual"]
    game(props[:2] + ["J"])
    assert game.runs == 4  # the grand coalition is run once per seed
    assert verify_manifest(runner.log, game.manifest())["ok"]


# ------------------------------------------------------------------ failure policy, values


def diverging_run():
    """A 'training' pipeline whose evaluation fails for some coalitions of data shards."""

    def shard(ctx):
        return {"n": ctx.params["n"]}

    def train(ctx):
        return {"size": sum(v["n"] for v in ctx.completed_inputs().values())}

    def evaluate(ctx):
        size = next(iter(ctx.inputs.values()))["size"]
        if size in (1, 3):  # planted: these trainings diverge
            raise TerminalError(f"diverged at size {size}", reason="diverged")
        return {"metric": 0.1 * size}

    runner = Runner(MemoryLog(), {"shard": shard, "train": train, "eval": evaluate})
    specs = [NodeSpec(f"d{i}", "shard", params={"n": n}) for i, n in enumerate((1, 2, 4))]
    specs.append(NodeSpec("train", "train", inputs=("d0", "d1", "d2"), allow_failed_inputs=True))
    specs.append(NodeSpec("eval", "eval", inputs=("train",)))
    return runner, runner.run(specs)


def test_on_failure_refuse_lists_exactly_the_failing_coalitions():
    runner, result = diverging_run()
    players = {f"d{i}": Absent.remove(f"d{i}.g0") for i in range(3)}
    game = CounterfactualGame(runner, result.run_id, players, value=lambda r: r.terminal_output["metric"])
    with pytest.raises(CoalitionFailed) as info:
        game.shapley()
    failing = {tuple(f["coalition"]) for f in info.value.failures}
    assert failing == {("d0",), ("d0", "d1")}  # sizes 1 and 3
    assert all("diverged" in f["reason"] and f["seed"] is None for f in info.value.failures)
    assert game.runs == 7  # every coalition was run before refusing
    with pytest.raises(CoalitionFailed) as single:
        game(["d0"])
    assert [f["coalition"] for f in single.value.failures] == [["d0"]]
    assert game(["d1"]) == F(0.2) and game([]) == 0  # size 0 evaluates fine: 0.1 * 0
    assert game.runs == 7
    entry = next(e for e in game.manifest()["entries"] if e["coalition"] == ["d0"])
    assert entry["value"] is None and "diverged" in entry["failure"] and "imputed" not in entry


def test_on_failure_value_imputes_and_reports_and_floats_convert_exactly():
    runner, result = diverging_run()
    players = {f"d{i}": Absent.remove(f"d{i}.g0") for i in range(3)}
    game = CounterfactualGame(runner, result.run_id, players, value=lambda r: r.terminal_output["metric"],
                              on_failure=F(-1))
    report = game.report()
    assert report["n_imputed"] == 2
    assert [(i["coalition"], i["value"]) for i in report["imputed"]] == [(["d0"], F(-1)), (["d0", "d1"], F(-1))]
    assert report["float_values"] is True and report["regime"] == "exact"
    assert game(["d1"]) == F(0.2) != F(1, 5)  # the binary64 value, exactly
    assert game(["d0", "d1", "d2"]) == F(0.1 * 7) and game(["d0"]) == -1
    values = {s: (F(-1) if sum((1, 2, 4)[i] for i in s) in (1, 3) else F(0.1 * sum((1, 2, 4)[i] for i in s)))
              for s in subsets((0, 1, 2))}
    reference = shapley((0, 1, 2), lambda s: values[frozenset(s)])
    assert [report["shapley"][f"d{i}"] for i in range(3)] == [reference[i] for i in range(3)]
    imputed = next(e for e in game.manifest()["entries"] if e["coalition"] == ["d0"])
    assert imputed["imputed"] is True and decode(imputed["value"]) == -1
    assert verify_manifest(runner.log, game.manifest())["ok"]


def test_non_finite_values_are_failures_never_a_silent_number():
    runner, result = diverging_run()
    players = {"d0": Absent.remove("d0.g0")}
    game = CounterfactualGame(runner, result.run_id, players,
                              value=lambda r: float("nan") if r.run_id != result.run_id else 1.0)
    with pytest.raises(CoalitionFailed, match="not finite"):
        game.shapley()
    with pytest.raises(TypeError):
        CounterfactualGame(runner, result.run_id, players, value=lambda r: "0.5").shapley()


# ------------------------------------------------------------------ scale and validation


def test_more_players_than_the_cap_use_the_sampling_estimator():
    run = t25_run()
    game = CounterfactualGame(run.runner, run.run_id, {p: Absent.remove(p) for p in PROPS}, value=correct(13),
                              on_failure=0, max_players=3)
    with pytest.raises(ValueError, match="shapley_estimate"):
        game.shapley()
    with pytest.raises(ValueError, match="shapley_estimate"):
        game.report()
    estimate = shapley_estimate(game, 8, seed=3, marginal_range=(-1, 1))
    assert set(estimate.values) == set(PROPS) and estimate.ci_method == "hoeffding_union"
    assert game.runs <= 31  # coalitions are still run at most once each
    exact = CounterfactualGame(run.runner, run.run_id, {p: Absent.remove(p) for p in PROPS},
                               value=correct(13), on_failure=0).shapley()
    for p in PROPS:
        lo, hi = estimate.ci[p]
        assert lo <= exact[p] <= hi
    assert sum(estimate.values.values()) == 1  # every permutation telescopes to v(N) - v(empty)


def test_construction_is_fail_closed():
    run = t25_run()
    runner, rid = run.runner, run.run_id
    value = correct(13)
    with pytest.raises(ValueError, match="not a node"):
        CounterfactualGame(runner, rid, {"x": Absent.remove("nope.g0")}, value=value)
    with pytest.raises(ValueError, match="one kind of intervention"):
        CounterfactualGame(runner, rid, {
            "x": Absent.remove(PROPS[0]), "y": Absent.replace_output(Target.kind("prop"), {"final_answer": 1}),
        }, value=value)
    with pytest.raises(ValueError, match="given twice"):
        CounterfactualGame(runner, rid, {
            "x": Absent.replace_params(PROPS[0], {}), "y": Absent.replace_params(PROPS[0], {"index": 0}),
        }, value=value)
    with pytest.raises(ValueError, match="need resample"):
        CounterfactualGame(runner, rid, {"x": Absent.remove(PROPS[0])}, value=value, seeds=[1])
    with pytest.raises(ValueError, match="need seeds"):
        CounterfactualGame(runner, rid, {"x": Absent.remove(PROPS[0])}, value=value, resample=[WM[0]])
    with pytest.raises(ValueError, match="distinct"):
        CounterfactualGame(runner, rid, {"x": Absent.remove(PROPS[0])}, value=value, resample=[WM[1]],
                           seeds=[1, 1])
    with pytest.raises(ValueError, match="on_failure"):
        CounterfactualGame(runner, rid, {"x": Absent.remove(PROPS[0])}, value=value, on_failure="zero")
    with pytest.raises(ValueError, match="controls them"):
        CounterfactualGame(runner, rid, {"x": Absent.remove(PROPS[0])}, value=value,
                           counterfactual_kwargs={"run_seed": 3})
    with pytest.raises(TypeError):
        CounterfactualGame(runner, rid, {"x": "prop_00.g0"}, value=value)
    with pytest.raises(TypeError):
        CounterfactualGame(runner, rid, {3: Absent.remove(PROPS[0])}, value=value)
    with pytest.raises(ValueError):
        CounterfactualGame(runner, rid, {}, value=value)
    with pytest.raises(ValueError, match="unknown run"):
        CounterfactualGame(runner, "nope", {"x": Absent.remove(PROPS[0])}, value=value)
    with pytest.raises(ValueError):
        Absent("resample", PROPS[0])
    with pytest.raises(TypeError):
        Absent.replace_executor(PROPS[0], "not callable")
    with pytest.raises(ValueError, match="not players"):
        CounterfactualGame(runner, rid, {"x": Absent.remove(PROPS[0])}, value=value)(["y"])
    assert len(runner.log.runs()) == 1  # nothing above made a run


def test_counterfactual_errors_are_not_coalition_failures():
    """A violated contract propagates; it is never converted into an imputed value."""
    from jepadag.runner import CounterfactualViolation

    state = {"n": 0}

    def drifting(ctx):  # hidden state: a pinned replay cannot reproduce it
        state["n"] += 1
        return {"x": state["n"]}

    def total(ctx):
        return {"final_answer": sum(v["x"] for v in ctx.completed_inputs().values())}

    runner = Runner(MemoryLog(), {"leaf": drifting, "sum": total})
    result = runner.run([NodeSpec("a", "leaf"), NodeSpec("b", "leaf"),
                         NodeSpec("t", "sum", inputs=("a", "b"), allow_failed_inputs=True)])
    game = CounterfactualGame(runner, result.run_id, {"a": Absent.remove("a.g0")},
                              value=lambda r: r.terminal_output["final_answer"], on_failure=0)
    with pytest.raises(CounterfactualViolation):
        game([])
    copy = CounterfactualGame(runner, result.run_id, {"a": Absent.remove("a.g0")},
                              value=lambda r: r.terminal_output["final_answer"], pinned_mode="copy")
    assert copy.shapley() == {"a": F(1)}


def test_a_raising_value_callable_does_not_repeat_the_run():
    run = t25_run()
    state = {"fail": True}

    def value(result):
        if state["fail"] and result.run_id != run.run_id:
            raise RuntimeError("metric service down")
        return int(result.terminal_output["final_answer"] == 13)

    game = CounterfactualGame(run.runner, run.run_id, {PROPS[2]: Absent.remove(PROPS[2])}, value=value)
    with pytest.raises(RuntimeError, match="metric service"):
        game([])
    assert game.runs == 1 and game.manifest()["entries"] == []
    state["fail"] = False
    assert game([]) == 1 and game.runs == 1  # the stored run is valued, not re-made
    assert len(game.manifest()["entries"]) == 1

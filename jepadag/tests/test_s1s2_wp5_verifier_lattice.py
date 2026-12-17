"""Several System-2 verifiers as separate kind-level players of a re-execution game.

Two verifiers score every proposal in sequence (a reward model, then a world-model
energy).  Each verifier is one player whose absence replaces *every* node of its kind by
a pass-through; the phi applies a declared policy per set of present S2 fields (a pure
function of its inputs, so no intervention on the phi is needed).  The game reproduces a
hand-built lattice game exactly."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction as F
from itertools import combinations

from jepadag.attribution import Game, shapley
from jepadag.games import Absent, CounterfactualGame, verify_manifest
from jepadag.graph import NodeSpec
from jepadag.log import MemoryLog
from jepadag.runner import Runner, Target, TerminalError

PLANS = [5, 5, 13, 7]
REWARD = {5: 0.6, 13: 0.5, 7: 0.9}   # the reward model likes 7
ENERGY = {5: 0.5, 13: 0.2, 7: 0.9}   # the world model likes 13
GOLD = 13


def policy(candidates):
    """The declared merge policy for each set of S2 fields present on the candidates:
    both -> lowest (energy - reward); energy only -> lowest energy; reward only -> highest
    reward; neither -> majority vote (lowest answer on a tie).  Ties go to the first id."""
    has_e = all("energy" in c for c in candidates)
    has_r = all("rm" in c for c in candidates)
    if has_e and has_r:
        return min(candidates, key=lambda c: c["energy"] - c["rm"])["final_answer"]
    if has_e:
        return min(candidates, key=lambda c: c["energy"])["final_answer"]
    if has_r:
        return max(candidates, key=lambda c: c["rm"])["final_answer"]
    votes = Counter(c["final_answer"] for c in candidates)
    best = max(votes.values())
    return min(a for a, n in votes.items() if n == best)


class Pipeline:
    def __init__(self):
        self.calls = Counter()

    def prop(self, ctx):
        return {"final_answer": ctx.record("proposal", {"i": ctx.params["i"]}, lambda: PLANS[ctx.params["i"]])}

    def _score(self, ctx, kind, field, table):
        (proposal,) = ctx.inputs.values()
        plan = proposal["final_answer"]

        def fn():
            self.calls[kind] += 1
            return table[plan]

        return {**proposal, field: ctx.record(kind, {"plan": plan}, fn, effect="deterministic")}

    def rm(self, ctx):
        return self._score(ctx, "rm_score", "rm", REWARD)

    def wm(self, ctx):
        return self._score(ctx, "wm_energy", "energy", ENERGY)

    @staticmethod
    def phi(ctx):
        candidates = [v for _, v in sorted(ctx.completed_inputs().items())]
        if not candidates:
            raise TerminalError("no candidates", reason="quorum_not_met")
        return {"final_answer": policy(candidates)}

    def run(self):
        runner = Runner(MemoryLog(), {"prop": self.prop, "rm": self.rm, "wm": self.wm, "phi": self.phi})
        specs = []
        for i in range(len(PLANS)):
            specs.append(NodeSpec(f"prop_{i}", "prop", params={"i": i}))
            specs.append(NodeSpec(f"rm_{i}", "rm", inputs=(f"prop_{i}",)))
            specs.append(NodeSpec(f"wm_{i}", "wm", inputs=(f"rm_{i}",)))
        specs.append(NodeSpec("phi", "phi", inputs=tuple(f"wm_{i}" for i in range(len(PLANS))),
                              allow_failed_inputs=True))
        return runner, runner.run(specs)


def passthrough(ctx):
    (proposal,) = ctx.inputs.values()
    return dict(proposal)


def lattice_value(coalition):
    """Hand model: the answer of the pipeline for a coalition of proposals and verifiers."""
    present = [i for i in range(len(PLANS)) if f"p{i}" in coalition]
    if not present:
        return F(0)
    candidates = []
    for i in present:
        c = {"final_answer": PLANS[i]}
        if "V_rm" in coalition:
            c["rm"] = REWARD[PLANS[i]]
        if "V_e" in coalition:
            c["energy"] = ENERGY[PLANS[i]]
        candidates.append(c)
    return F(int(policy(candidates) == GOLD))


def test_two_verifiers_as_kind_level_players_reproduce_the_hand_lattice():
    pipeline = Pipeline()
    runner, result = pipeline.run()
    assert result.terminal_output == {"final_answer": 13}
    source_calls = dict(pipeline.calls)
    players = {f"p{i}": Absent.remove(f"prop_{i}.g0") for i in range(len(PLANS))}
    players["V_rm"] = Absent.replace_executor(Target.kind("rm"), passthrough)
    players["V_e"] = Absent.replace_executor(Target.kind("wm"), passthrough)
    names = tuple(players)
    game = CounterfactualGame(runner, result.run_id, players,
                              value=lambda r: int(r.terminal_output["final_answer"] == GOLD), on_failure=0)
    phi = game.shapley()
    reference = shapley(names, lattice_value)
    assert phi == reference
    for size in range(len(names) + 1):
        for combo in combinations(names, size):
            assert game(combo) == lattice_value(frozenset(combo)), combo
    # the verifiers are distinct players with their own credit and their own ledger entries
    grand = frozenset(names)
    assert game(grand) == 1
    assert game(grand - {"V_e"}) == 0       # the reward model alone prefers 7
    assert game(grand - {"V_rm"}) == 1      # the energy alone already finds 13
    assert game(grand - {"V_rm", "V_e"}) == 0  # majority vote says 5
    assert phi == {"p0": F(-1, 20), "p1": F(-1, 20), "p2": F(7, 10), "p3": F(-1, 20),
                   "V_rm": F(0), "V_e": F(9, 20)}
    assert sum(phi.values()) == 1
    report = game.report()
    assert report["regime"] == "exact" and report["efficiency"] and report["runs"] == 63
    # with the reward model absent, the energy nodes saw changed inputs and re-scored (declared
    # deterministic); with only the energy absent nothing called out
    assert report["fresh_effects"] == {"wm_energy": ["deterministic"]}
    assert pipeline.calls["rm_score"] == source_calls["rm_score"]
    rm_absent = [e for e in game.manifest()["entries"] if "V_rm" not in e["coalition"] and "V_e" in e["coalition"]]
    assert all(e["fresh_calls"] == sum(1 for p in e["coalition"] if p.startswith("p")) for e in rm_absent)
    e_absent = [e for e in game.manifest()["entries"] if "V_e" not in e["coalition"] and "V_rm" in e["coalition"]]
    assert e_absent and all(e["fresh_calls"] == 0 for e in e_absent)
    assert verify_manifest(runner.log, game.write_manifest())["ok"]
    # with one verifier the same construction is the single-verifier game
    single = Game(tuple(n for n in names if n != "V_rm"), lambda s: lattice_value(frozenset(s) | {"V_rm"}))
    one = CounterfactualGame(runner, result.run_id, {n: players[n] for n in names if n != "V_rm"},
                             value=lambda r: int(r.terminal_output["final_answer"] == GOLD), on_failure=0)
    assert one.shapley() == single.shapley()

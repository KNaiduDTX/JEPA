"""Regression tests for S1/S2 hybrids found by adversarial review.

* J4/J5: a verifier that succeeded on its retry is reproduced exactly when it is pinned;
* Thesis B: a deterministic proposer has flip rate exactly 0 even with a stochastic
  verifier downstream (``localize=True``); ``localize=False`` measures the whole cone;
* J7: the phi's default validity filter excludes timed-out proposals instead of failing
  the merge, every filter requires the selector's answer key, and blocked contributors
  carry their root cause's reason (``"removed"``, ``"timed_out"``).
"""

from __future__ import annotations

from fractions import Fraction as F

from jepadag.activities import Context
from jepadag.hybrid import (
    PhiExecutor,
    ProposerExecutor,
    ValidityFilter,
    VerifierExecutor,
    build_s1s2,
    phi_game,
    reevaluate_phi,
)
from jepadag.log import MemoryLog
from jepadag.runner import Runner
from jepadag.selectors import ArgminEnergy, EnergyAnchored, MajorityVote
from jepadag.variance import node_flip_rate

from ._hybrid_fixtures import CHECKPOINT, EnergyTable, ids, run_s1s2, standard_validity

HERO = [5, 5, 13, 13, 7]
HERO_E = {5: 0.9, 13: 0.2, 7: 0.8}


def test_retried_verifier_is_reproduced_from_its_pins_in_a_counterfactual():
    energy = EnergyTable(HERO_E)
    inner = VerifierExecutor(energy, checkpoint=CHECKPOINT)

    def flaky(ctx: Context) -> dict:
        out = inner(ctx)
        if ctx.key == "wm_02" and ctx.attempt == 1:
            raise RuntimeError("transient failure after the energy was recorded")
        return out

    run = run_s1s2(HERO, energy, EnergyAnchored(margin=0.5), validity=standard_validity(),
                   overrides={"wm": flaky}, max_retries=1)
    assert run.result.graph.nodes["wm_02.g1"].attempts == 2
    calls = energy.total
    cf = run.runner.counterfactual(run.run_id, resample=("prop_00.g0",))
    assert cf.replay.ok and cf.outputs["wm_02.g1"] == run.result.outputs["wm_02.g1"]
    assert cf.graph.nodes["wm_02.g1"].pinned_executions == 1 and cf.graph.nodes["wm_02.g1"].last_attempt == 2
    assert energy.total == calls + 1  # only the resampled lineage's verifier re-scored


def _deterministic_proposer_stochastic_verifier():
    plans = ["A", "B", "C"]
    state = {"t": 0}

    def energy(request):  # history dependent: alternate calls add 0.1
        state["t"] += 1
        return {"A": 0.30, "B": 0.31, "C": 0.9}[request["plan"]] + (0.1 if state["t"] % 2 == 1 else 0.0)

    phi = PhiExecutor(ArgminEnergy())
    runner = Runner(MemoryLog(), {"prop": ProposerExecutor(lambda r: plans[r["params"]["index"]]),
                                  "wm": VerifierExecutor(energy, checkpoint="c"), "phi": phi})
    src = runner.run(build_s1s2(3, proposer_kind="prop", verifier_kind="wm", selector=phi))
    return runner, src, state


def test_deterministic_node_has_zero_flip_rate_despite_a_stochastic_descendant():
    runner, src, state = _deterministic_proposer_stochastic_verifier()
    assert src.terminal_output["final_answer"] == "B"
    t = state["t"]
    local = node_flip_rate(runner, src.run_id, "prop_00.g0", 6)
    assert local.rate == 0 and [o.outcome for o in local.outcomes] == ["B"] * 6
    assert local.fresh_calls == 6 and state["t"] == t  # only the proposer is re-called
    cone = node_flip_rate(runner, src.run_id, "prop_00.g0", 6, localize=False)
    assert cone.rate == F(1, 2)  # the verifier's own drift, inherited when it re-executes
    assert cone.fresh_calls == 12


def test_stochastic_node_flips_are_still_measured_with_localization():
    runner, src, _ = _deterministic_proposer_stochastic_verifier()
    answers = iter(["C", "A", "B"] * 2)
    swap = ProposerExecutor(lambda r: next(answers))
    rate, fresh, outcomes = node_flip_rate(runner, src.run_id, "prop_01.g0", 6, executor=swap)
    # B -> C or A changes wm_01's input, so wm_01 and phi re-execute; B -> B reuses both
    assert [o.flipped for o in outcomes][2] is False and outcomes[2].fresh_calls == 1
    assert rate > 0 and fresh > 6


def test_default_phi_filter_excludes_timed_out_proposals():
    def propose(request):
        index = request["params"]["index"]
        return {"timed_out": True} if index == 2 else ["A", "G", "X"][index]

    phi = PhiExecutor(MajorityVote())  # default validity filter
    assert phi.validity == ValidityFilter(required_fields=("final_answer",), timeout_field="timed_out")
    log = MemoryLog()
    runner = Runner(log, {"prop": ProposerExecutor(propose), "phi": phi})
    res = runner.run(build_s1s2(3, proposer_kind="prop", verifier_kind=None, selector=phi))
    assert res.status == "completed"
    validity = res.terminal_output["phi"]["validity"]
    assert validity["excluded"] == {"prop_02.g0": "timed_out"} and validity["n_valid"] == 2
    assert validity["filter"] == phi.validity.to_dict()
    assert reevaluate_phi(log, res.run_id, "phi.g1", None).chosen_id == "prop_00.g0"


def test_every_phi_filter_requires_the_selector_answer_key():
    phi = PhiExecutor(MajorityVote(), ValidityFilter(finite_fields=("energy",)))
    assert phi.validity.required_fields == ("final_answer",)
    assert phi.node_params["validity"]["required_fields"] == ["final_answer"]
    out = phi.merge({"a.g0": {"final_answer": 1, "energy": 0.1},
                     "b.g0": {"energy": 0.2},                       # no answer
                     "c.g0": {"timed_out": True, "energy": 0.3}})   # a timed-out proposal
    assert out["phi"]["validity"]["excluded"] == {"b.g0": "missing:final_answer",
                                                  "c.g0": "missing:final_answer"}
    explicit = ValidityFilter(required_fields=("final_answer",), timeout_field="timed_out")
    assert PhiExecutor(MajorityVote(), explicit).validity is explicit  # already required: unchanged


def test_removed_proposer_reaches_the_phi_with_reason_removed():
    run = run_s1s2(HERO, HERO_E, EnergyAnchored(margin=0.5), validity=standard_validity())
    cf = run.runner.counterfactual(run.run_id, remove=("prop_01.g0",))
    assert cf.terminal_output["phi"]["validity"]["excluded"] == {"wm_01.g1": "removed"}
    game = phi_game(run.log, cf.run_id, "phi.g2", 13)
    assert game.excluded == {"wm_01.g1": "removed"} and game.n_excluded == 1


def test_three_of_five_with_timed_out_lineages_reports_timed_out():
    run = run_s1s2(["A", "G", "X", "G", "G"], {"A": 0.5, "G": 0.1, "X": 0.7}, MajorityVote(),
                   validity=standard_validity(), timeouts=(3, 4), max_retries=3)
    validity = run.result.terminal_output["phi"]["validity"]
    assert validity["excluded"] == {"wm_03.g1": "timed_out", "wm_04.g1": "timed_out"}
    game = phi_game(run.log, run.run_id, "phi.g2", "G")
    assert game.players == tuple(ids("wm", 3, 1))
    assert [game.shapley()[p] for p in game.players] == [F(-1, 2), F(1, 2), F(0)]

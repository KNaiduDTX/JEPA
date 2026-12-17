"""The separability gate of stored-phi games (gaps G1-02, AT-06, G2-01): the pin game is
exact for removing merge inputs, and is refused by default wherever that differs from
removing the proposals behind them."""

from __future__ import annotations

from fractions import Fraction as F
from itertools import combinations

import pytest

from jepadag.canonical import canonical_dumps
from jepadag.graph import NodeSpec
from jepadag.hybrid import (
    NonSeparableGame,
    PhiExecutor,
    PhiGame,
    PhiView,
    SeparabilityReport,
    phi_game,
    verifier_ledger,
)
from jepadag.log import MemoryLog
from jepadag.runner import Runner
from jepadag.selectors import ArgminEnergy, EnergyAnchored, MajorityVote

from ._hybrid_fixtures import ids, run_s1s2, standard_validity

PLANS, ENERGY, GOLD = [5, 5, 13, 7], {5: 0.9, 13: 0.2, 7: 0.5}, 13
WM = ids("wm", 4, 1)


def batched():
    return run_s1s2(PLANS, ENERGY, EnergyAnchored(margin=0.5), validity=standard_validity(), per_lineage=False)


def per_lineage():
    return run_s1s2(PLANS, ENERGY, EnergyAnchored(margin=0.5), validity=standard_validity())


# ----------------------------------------------------------------------- per-lineage runs


def test_per_lineage_runs_are_separable_and_labelled():
    run = per_lineage()
    view = PhiView.load(run.log, run.run_id, run.phi_id)
    assert view.lineage() == {f"wm_{i:02d}.g1": f"prop_{i:02d}.g0" for i in range(4)}
    before = view.evaluations
    sep = view.separability()
    assert isinstance(sep, SeparabilityReport) and sep.separable is True
    assert sep.nested == () and sep.crossed == () and sep.shared_nonroot == {}
    assert sep.players == tuple(WM) and view.evaluations == before  # graph traversal only
    report = phi_game(run.log, run.run_id, run.phi_id, GOLD).report()
    assert report["semantics"] == "pin" and report["separable"] is True
    assert report["separability"] == {
        "separable": True, "players": WM, "nested": [], "crossed": [], "shared_nonroot": {},
    }
    canonical_dumps({k: v for k, v in report.items() if k not in ("shapley", "loo", "v_full", "v_empty")})
    # the default and the explicit pin game are the same game on a separable phi
    assert phi_game(run.log, run.run_id, run.phi_id, GOLD, semantics="pin").shapley() == \
        phi_game(run.log, run.run_id, run.phi_id, GOLD).shapley()


def test_on_a_separable_run_the_pin_game_is_the_proposal_removal_counterfactual():
    run = per_lineage()
    game = phi_game(run.log, run.run_id, run.phi_id, GOLD)
    verifier_calls = run.verifier.total
    for size in range(len(WM) + 1):
        for coalition in combinations(range(4), size):
            removed = [f"prop_{i:02d}.g0" for i in range(4) if i not in coalition]
            cf = run.runner.counterfactual(run.run_id, remove=removed) if removed else run.result
            out = cf.terminal_output
            total = int(out is not None and out["phi"]["basis"]["winner"] == "13")
            assert game([WM[i] for i in coalition]) == total, coalition
    assert run.verifier.total == verifier_calls  # the surviving verifiers replayed their pins


def test_self_consistency_phi_is_separable_with_null_origins():
    run = run_s1s2([13, 13, 5], None, MajorityVote())
    view = PhiView.load(run.log, run.run_id, run.phi_id)
    assert set(view.lineage().values()) == {None} and view.separability().separable


# ----------------------------------------------------------------- batched / listwise S2


def test_batched_wiring_is_refused_by_default_naming_proposal_to_verifier_pairs():
    run = batched()
    with pytest.raises(NonSeparableGame) as err:
        phi_game(run.log, run.run_id, run.phi_id, GOLD)
    assert "prop_00.g0 -> wm_01.g1" in str(err.value) and "semantics='pin'" in str(err.value)
    sep = err.value.report
    assert sep.separable is False and sep.nested == ()
    assert set(sep.crossed) == {
        (f"prop_{i:02d}.g0", f"wm_{j:02d}.g1") for i in range(4) for j in range(4) if i != j
    }
    with pytest.raises(NonSeparableGame):
        verifier_ledger(run.log, run.run_id, run.phi_id, GOLD, MajorityVote())
    with pytest.raises(ValueError):
        phi_game(run.log, run.run_id, run.phi_id, GOLD, semantics="total")


def test_pin_game_on_batched_wiring_equals_counterfactual_removal_of_merge_inputs():
    run = batched()
    game = phi_game(run.log, run.run_id, run.phi_id, GOLD, semantics="pin")
    report = game.report()
    assert report["semantics"] == "pin" and report["separable"] is False
    assert len(report["separability"]["crossed"]) == 12
    calls = (run.proposer.total, run.verifier.total)
    for size in range(len(WM) + 1):
        for coalition in combinations(WM, size):
            removed = [w for w in WM if w not in coalition]
            cf = run.runner.counterfactual(run.run_id, remove=removed) if removed else run.result
            out = cf.terminal_output
            direct = int(out is not None and out["phi"]["basis"]["winner"] == "13")
            assert game(coalition) == direct, coalition
    assert (run.proposer.total, run.verifier.total) == calls  # removing merge inputs re-runs no model
    # and it is NOT the proposal-removal game: removing prop_02 takes every verifier down
    total = run.runner.counterfactual(run.run_id, remove=["prop_02.g0"])
    assert total.terminal_output is None and game(set(WM) - {"wm_02.g1"}) == 0
    led = verifier_ledger(run.log, run.run_id, run.phi_id, GOLD, MajorityVote(), semantics="pin")
    assert led["semantics"] == "pin" and led["separable"] is False and led["verdict"] == "rescued"


def test_two_verifiers_scoring_one_proposal_are_crossed():
    phi = PhiExecutor(ArgminEnergy(), standard_validity())
    registry = {
        "prop": lambda ctx: {"final_answer": 13},
        "wm": lambda ctx: {"final_answer": 13, "energy": ctx.params["e"]},
        "phi": phi,
    }
    runner = Runner(MemoryLog(), registry)
    result = runner.run([
        NodeSpec("p", "prop"),
        NodeSpec("va", "wm", inputs=("p",), params={"e": 0.1}),
        NodeSpec("vb", "wm", inputs=("p",), params={"e": 0.2}),
        NodeSpec("phi", "phi", inputs=("va", "vb"), params=phi.node_params, allow_failed_inputs=True),
    ])
    sep = PhiView.load(runner.log, result.run_id, result.terminal_id).separability()
    assert not sep.separable and set(sep.crossed) == {("p.g0", "va.g1"), ("p.g0", "vb.g1")}


# ------------------------------------------------------------------- refinement loops


def _refinement_run():
    """round 0 -> round 1 (computed from round 0) -> best-so-far phi over both rounds."""
    def step(ctx):
        previous = [o["energy"] for o in ctx.inputs.values()]
        energy = (previous[0] - 0.25) if previous else 0.75
        return {"final_answer": 13 if previous else 5, "energy": energy}

    phi = PhiExecutor(ArgminEnergy(), standard_validity())
    runner = Runner(MemoryLog(), {"step": step, "phi": phi})
    result = runner.run([
        NodeSpec("r0", "step"),
        NodeSpec("r1", "step", inputs=("r0",)),
        NodeSpec("phi", "phi", inputs=("r0", "r1"), params=phi.node_params, allow_failed_inputs=True),
    ])
    return runner, result


def test_refinement_rounds_merged_together_are_reported_as_nested():
    runner, result = _refinement_run()
    phi_id = result.terminal_id
    view = PhiView.load(runner.log, result.run_id, phi_id)
    sep = view.separability()
    assert sep.separable is False and sep.nested == (("r0.g0", "r1.g1"),)
    with pytest.raises(NonSeparableGame, match="nested: r0.g0 -> r1.g1"):
        PhiGame(view, 13)
    pin = PhiGame(view, 13, semantics="pin")
    assert pin.shapley() == {"r0.g0": F(0), "r1.g1": F(1)}  # which recorded row was picked ...
    total = runner.counterfactual(result.run_id, remove=["r0.g0"])
    assert total.terminal_output is None  # ... while removing round 0 removes round 1 as well


# ---------------------------------------------------------- shared upstream (informational)


def test_shared_non_root_ancestors_are_reported_but_do_not_block():
    phi = PhiExecutor(ArgminEnergy(), standard_validity())
    registry = {
        "obs": lambda ctx: {"x": 1},
        "enc": lambda ctx: {"z": 2},
        "prop": lambda ctx: {"final_answer": ctx.params["a"]},
        "wm": lambda ctx: {**next(iter(ctx.inputs.values())), "energy": ctx.params["e"]},
        "phi": phi,
    }
    runner = Runner(MemoryLog(), registry)
    result = runner.run([
        NodeSpec("obs", "obs"), NodeSpec("enc", "enc", inputs=("obs",)),
        NodeSpec("p0", "prop", inputs=("enc",), params={"a": 5}),
        NodeSpec("p1", "prop", inputs=("enc",), params={"a": 13}),
        NodeSpec("w0", "wm", inputs=("p0",), params={"e": 0.5}),
        NodeSpec("w1", "wm", inputs=("p1",), params={"e": 0.1}),
        NodeSpec("phi", "phi", inputs=("w0", "w1"), params=phi.node_params, allow_failed_inputs=True),
    ])
    view = PhiView.load(runner.log, result.run_id, result.terminal_id)
    sep = view.separability()
    w0, w1 = view.players
    assert sep.separable is True  # the root "obs" and the encoder are shared, the proposals are not
    assert dict(sep.shared_by_ancestor) == {"enc.g1": (w0, w1)}
    assert sep.shared_nonroot == {(w0, w1): ["enc.g1"]}
    assert sep.to_dict()["shared_nonroot"] == {"enc.g1": [w0, w1]}
    assert PhiGame(view, 13).shapley() == {w0: F(0), w1: F(1)}


def test_separability_argument_contract():
    run = per_lineage()
    view = PhiView.load(run.log, run.run_id, run.phi_id)
    assert view.separability(WM[:2]).players == tuple(WM[:2])
    assert view.separability(WM[:2]) is view.separability(reversed(WM[:2]))  # cached per player set
    with pytest.raises(ValueError):
        view.separability(["nope"])
    with pytest.raises(TypeError):
        view.separability("wm_00.g1")

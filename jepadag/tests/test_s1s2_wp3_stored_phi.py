"""The pure-layer extensions through real logged runs (no runner or log code changed):
new selectors are logged, rebuilt from the log and attributed; closed forms agree with
the enumerated stored-phi game; an opted-in custom selector whose code changed after
logging is refused when the phi is loaded."""

from __future__ import annotations

import importlib.util
import sys

import pytest

from jepadag.attribution import selection_closed_form
from jepadag.audit import classify_s2_failure
from jepadag.hybrid import PhiView, phi_game
from jepadag.selectors import (
    SELECTOR_TYPES,
    EnergyAnchored,
    FirstAccept,
    SelectorIdentityMismatch,
    ThresholdAccept,
    register_selector_type,
)

from ._hybrid_fixtures import run_s1s2, standard_validity

PLANS = [13, 5, 13, 7, 5]
ENERGY = {13: 0.6, 5: 0.3, 7: 0.1}


@pytest.mark.parametrize("selector", [
    ThresholdAccept(tau=0.2),
    ThresholdAccept(tau=0.05, tie_break="highest_order"),
    FirstAccept(tau=0.3),
    EnergyAnchored(on_missing_anchor="fail"),
    EnergyAnchored(anchor_by="content"),
], ids=lambda s: f"{s.name}-{s.identity[:8]}")
def test_new_policies_are_logged_rebuilt_and_attributed_from_the_log(selector):
    run = run_s1s2(PLANS, ENERGY, selector, validity=standard_validity())
    assert run.result.status == "completed"
    logged = run.result.graph.nodes[run.phi_id].output["phi"]
    assert logged["selector"] == selector.describe()
    view = PhiView.load(run.log, run.run_id, run.phi_id)  # rebuilt by name/params/identity
    assert view.selector == selector and type(view.selector) is type(selector)
    assert view.selection().basis == logged["basis"]
    if selector.name == "energy_anchored":
        assert logged["basis"]["anchor_source"] in ("flag", "content")
        if selector.anchor_by == "content":  # both recorded copies of plan 13 are the anchor
            assert logged["basis"]["anchor_ids"] == ["wm_00.g1", "wm_02.g1"]
    else:
        assert logged["basis"]["tau"] == selector.tau and "acceptable_ids" in logged["basis"]
    # the taxonomy and the closed form read the same recorded candidates
    candidates = view.candidates()
    if selector.name != "first_accept":
        report = classify_s2_failure(candidates, view.selector, 13)
        assert report["selected_id"] == logged["basis"]["selected_from"]
        assert report["kind"] in ("mis_rank", "none", "anchor_retained_wrong", "margin_blocked")
    values = {c.id: int(c.output["final_answer"] == 13) for c in candidates}
    closed = selection_closed_form(view.selector, candidates, values)
    if selector.name == "energy_anchored" and selector.on_missing_anchor == "fail":
        # anchor-free coalitions raise in the stored-phi game today (mapping them to a
        # value is the hybrid layer's job); the closed form is for the required-anchor game
        assert closed is not None and sum(closed.values()) == values[logged["basis"]["selected_from"]]
    elif closed is None:
        assert selector.params.get("anchor_by") == "content"
        assert sum(phi_game(run.log, run.run_id, run.phi_id, 13).shapley().values()) in (0, 1)
    else:
        assert closed == phi_game(run.log, run.run_id, run.phi_id, 13).shapley()


MODULE = '''
from jepadag.selectors import Selector, _Decision

class LowestEnergy(Selector):
    name = "wp3_logged_custom"
    code_identity = True

    def __init__(self, key="final_answer", norm=None, tie_break="lowest_order"):
        super().__init__(key=key, norm=norm, tie_break=tie_break, extra={})

    def _decide(self, ordered, decision_order, answers):
        best = min(decision_order, key=lambda c: c.output["energy"])
        return _Decision(best, (), {})
'''


def _load(tmp_path, filename, text):
    path = tmp_path / filename
    path.write_text(text)
    modname = f"_wp3_logged_{filename[:-3]}"
    spec = importlib.util.spec_from_file_location(modname, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[modname] = module
    spec.loader.exec_module(module)
    return modname, module.LowestEnergy


def test_phi_view_refuses_a_custom_selector_whose_code_changed_after_logging(tmp_path):
    loaded = []
    try:
        modname, v1 = _load(tmp_path, "custom_v1.py", MODULE)
        loaded.append(modname)
        register_selector_type(v1)
        run = run_s1s2(PLANS, ENERGY, v1(), validity=standard_validity())
        assert run.result.status == "completed"
        logged = run.result.graph.nodes[run.phi_id].output["phi"]["selector"]
        assert logged["code_digest"] == v1().code_digest
        before = phi_game(run.log, run.run_id, run.phi_id, 13).shapley()  # same code: loads
        assert sum(before.values()) == 0

        # a later process imports an edited module: sub-coalition values would change
        modname, v2 = _load(tmp_path, "custom_v2.py", MODULE.replace("min(", "max("))
        loaded.append(modname)
        register_selector_type(v2, replace=True)
        with pytest.raises(SelectorIdentityMismatch):
            PhiView.load(run.log, run.run_id, run.phi_id)
        with pytest.raises(SelectorIdentityMismatch):
            phi_game(run.log, run.run_id, run.phi_id, 13)
        # putting the logged code back makes the log attributable again
        register_selector_type(v1, replace=True)
        assert phi_game(run.log, run.run_id, run.phi_id, 13).shapley() == before
    finally:
        SELECTOR_TYPES.pop("wp3_logged_custom", None)
        for name in loaded:
            sys.modules.pop(name, None)

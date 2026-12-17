"""Tests for jepadag.selectors: pure phi-merge selectors with identity (J6)."""

from __future__ import annotations

import hashlib
import json
import random
from itertools import combinations

import pytest

from jepadag.selectors import (
    TIE_BREAKS,
    VERSION,
    ArgminEnergy,
    Candidate,
    EmptyCandidates,
    EnergyAnchored,
    EnergyTieBreakMajority,
    EnergyWeightedVote,
    GreedyAnchored,
    MajorityVote,
    MalformedCandidate,
    SELECTOR_TYPES,
    Selection,
    SelectorIdentityMismatch,
    SelectorRegistry,
    UnknownSelector,
    candidates_from_outputs,
    canonical_json,
    get_normalizer,
    natural_key,
    order_candidates,
    register_normalizer,
    selector_from_spec,
    selector_identity,
)


def cands(answers, extra=None, prefix="b"):
    """Candidates ``b0..`` with ``final_answer`` plus per-candidate extra fields."""
    return [Candidate(f"{prefix}{i}", {"final_answer": a, **(extra(i, a) if extra else {})})
            for i, a in enumerate(answers)]


def all_selectors():
    return [
        MajorityVote(),
        MajorityVote(tie_break="highest_order"),
        MajorityVote(score_field="score"),
        EnergyTieBreakMajority(),
        ArgminEnergy(),
        ArgminEnergy(tie_break="highest_order"),
        EnergyAnchored(margin=0.5),
        EnergyAnchored(margin=0.0),
        EnergyWeightedVote(tau=0.3),
        GreedyAnchored(margin=1.0),
    ]


POOL = cands(["5", "13", "5", "13", "7"],
             lambda i, a: {"energy": [0.9, 0.2, 0.9, 0.2, 0.8][i], "score": [0.1, 0.7, 0.4, 0.2, 0.9][i],
                           **({"anchor": True} if i == 0 else {})})


# ------------------------------------------------------------------ natural order


def test_natural_key_orders_digit_runs_numerically():
    ids = ["solver_10.g2", "solver_2.g2", "solver_1.g2", "solver_2.g10", "b9", "b10"]
    assert sorted(ids, key=natural_key) == [
        "b9", "b10", "solver_1.g2", "solver_2.g2", "solver_2.g10", "solver_10.g2"]
    assert sorted(["solver_10", "solver_2"]) == ["solver_10", "solver_2"]  # lexicographic hazard
    assert natural_key("solver_2") < natural_key("solver_10")
    # total order: equal numeric parts still compare deterministically
    assert natural_key("x02") != natural_key("x2")
    assert sorted(["x2", "x02"], key=natural_key) == sorted(["x02", "x2"], key=natural_key)
    with pytest.raises(TypeError):
        natural_key(3)  # type: ignore[arg-type]


def test_natural_sort_tie_break_solver_2_before_solver_10():
    pair = [Candidate("solver_10.g2", {"final_answer": "13"}),
            Candidate("solver_2.g2", {"final_answer": "5"})]
    sel = MajorityVote().select(pair)
    assert sel.basis["candidate_ids"] == ["solver_2.g2", "solver_10.g2"]
    assert sel.winner == "5" and sel.chosen_id == "solver_2.g2"
    assert sel.decided_by_tie is True and sel.basis["tied"] == ["5", "13"]
    assert MajorityVote().select(pair[::-1]).chosen_id == "solver_2.g2"  # input-order free
    high = MajorityVote(tie_break="highest_order").select(pair)
    assert high.winner == "13" and high.chosen_id == "solver_10.g2"
    first_pair = [Candidate("solver_0.g2", {"final_answer": "5"}),
                  Candidate("solver_1.g2", {"final_answer": "13"})]
    assert MajorityVote().select(first_pair).winner == "5"


def test_explicit_order_key_overrides_natural_order():
    pool = [Candidate("z", {"final_answer": "1"}, order_key=0),
            Candidate("a", {"final_answer": "2"}, order_key=1)]
    assert MajorityVote().select(pool).chosen_id == "z"
    with pytest.raises(MalformedCandidate):
        order_candidates([Candidate("a", {"final_answer": 1}, order_key=0),
                          Candidate("b", {"final_answer": 2})])


# ------------------------------------------------------------------ majority


def test_majority_first_seen_semantics_and_relabel():
    hero = MajorityVote().select(cands([5, 5, 13, 13, 7]))
    assert hero.winner == "5" and hero.chosen_id == "b0" and hero.decided_by_tie
    assert hero.basis["votes"] == {"5": 2, "13": 2, "7": 1}
    assert hero.basis["count_tie"] is True
    relabelled = MajorityVote().select(cands([13, 13, 5, 5, 7]))
    assert relabelled.winner == "13" and relabelled.chosen_id == "b0"
    strict = MajorityVote().select(cands([17, 17, 17, 42, 42]))
    assert strict.winner == "17" and not strict.decided_by_tie and strict.basis["tied"] == []
    # highest_order: same rule on the reversed order -> latest last occurrence, latest rep
    high = MajorityVote(tie_break="highest_order").select(cands([5, 5, 13, 13, 7]))
    assert high.winner == "13" and high.chosen_id == "b3"


def test_majority_score_field_none_never_reads_scores():
    pool = cands([5, 5, 13, 13, 7], lambda i, a: {"score": 100.0 if a == 13 else -100.0})
    assert MajorityVote().select(pool).winner == "5"
    scored = MajorityVote(score_field="score").select(pool)
    assert scored.winner == "13" and not scored.decided_by_tie
    assert scored.basis["score_sums"] == {"5": -200.0, "13": 200.0, "7": -100.0}
    assert "score_sums" not in MajorityVote().select(pool).basis
    # missing scores count as 0, exactly as DYNDAG's majority_vote (c[2] or 0.0)
    partial = cands([5, 13], lambda i, a: {"score": -1.0} if a == 5 else {})
    assert MajorityVote(score_field="score").select(partial).winner == "13"


def test_majority_score_sums_are_exact():
    # 0.1 + 0.2 != 0.3 in floats; exact Fraction sums compare the true binary64 values
    pool = cands(["a", "a", "b"], lambda i, a: {"score": [0.1, 0.2, 0.3][i]})
    assert MajorityVote(score_field="score").select(pool).winner == "a"
    tie = cands(["a", "b"], lambda i, a: {"score": 0.5})
    sel = MajorityVote(score_field="score").select(tie)
    assert sel.winner == "a" and sel.decided_by_tie


def test_energy_tiebreak_majority_equals_majority_on_negated_energy():
    pool = cands([5, 5, 13, 13, 7], lambda i, a: {"energy": {5: 0.9, 13: 0.2, 7: 0.8}[a]})
    assert EnergyTieBreakMajority().select(pool).winner == "13"
    mirror = [Candidate(c.id, {**c.output, "score": -c.output["energy"]}) for c in pool]
    rng = random.Random(7)
    big = cands([rng.choice("abc") for _ in range(6)], lambda i, a: {"energy": rng.random()})
    big_mirror = [Candidate(c.id, {**c.output, "score": -c.output["energy"]}) for c in big]
    for src, dst in ((pool, mirror), (big, big_mirror)):
        ids = [c.id for c in src]
        for k in range(1, len(ids) + 1):
            for subset in combinations(range(len(ids)), k):
                a = EnergyTieBreakMajority().select(src[i] for i in subset)
                b = MajorityVote(score_field="score").select(dst[i] for i in subset)
                assert (a.chosen_id, a.winner) == (b.chosen_id, b.winner)


# ------------------------------------------------------------------ energy selectors


def test_argmin_energy_and_tie_semantics():
    pool = cands(["5", "13", "7"], lambda i, a: {"energy": [0.5, 0.1, 0.3][i]})
    sel = ArgminEnergy().select(pool)
    assert sel.chosen_id == "b1" and sel.winner == "13" and not sel.decided_by_tie
    assert sel.basis["energies"] == {"b0": 0.5, "b1": 0.1, "b2": 0.3}
    tied = cands(["5", "13"], lambda i, a: {"energy": 0.2})
    t = ArgminEnergy().select(tied)
    assert t.chosen_id == "b0" and t.decided_by_tie and t.basis["tied"] == ["5", "13"]
    assert t.basis["tied_ids"] == ["b0", "b1"]
    assert ArgminEnergy(tie_break="highest_order").select(tied).chosen_id == "b1"
    same = cands(["13", "13"], lambda i, a: {"energy": 0.2})
    s = ArgminEnergy().select(same)
    assert s.chosen_id == "b0" and s.decided_by_tie is False  # same answer: not answer-decisive


def test_energy_anchored_margin_boundary_is_strict_and_exact():
    sel = EnergyAnchored(margin=0.5)

    def pool(anchor_e, alt_e):
        return [Candidate("a", {"final_answer": "5", "energy": anchor_e, "anchor": True}),
                Candidate("b", {"final_answer": "13", "energy": alt_e})]

    keep = sel.select(pool(0.9, 0.4))  # 0.4 < 0.9 - 0.5 is False -> keep the anchor
    assert keep.winner == "5" and keep.basis["overridden"] is False
    assert keep.basis["anchor"] == "a" and keep.basis["anchor_flagged"] is True
    assert keep.basis["best_alternative"] == "b"
    override = sel.select(pool(0.9, 0.39))
    assert override.winner == "13" and override.basis["overridden"] is True
    # T2.6 control: 0.1 < 0.3 - 0.5 is False -> anchor survives
    assert sel.select(pool(0.3, 0.1)).winner == "5"
    assert sel.select(pool(0.8, 0.1)).winner == "13"
    # Guarded A at margin 0: strictly lower only
    assert EnergyAnchored().select(pool(0.4, 0.4)).winner == "5"
    assert EnergyAnchored().select(pool(0.4, 0.3999999)).winner == "13"


def test_energy_anchored_ties_anchor_fallback_and_ambiguity():
    sel = EnergyAnchored(margin=0.5)
    pool = [Candidate("a", {"final_answer": "5", "energy": 0.9, "anchor": True}),
            Candidate("b", {"final_answer": "13", "energy": 0.2}),
            Candidate("c", {"final_answer": "7", "energy": 0.2})]
    s = sel.select(pool)
    assert s.chosen_id == "b" and s.decided_by_tie and s.basis["tied"] == ["13", "7"]
    assert EnergyAnchored(margin=0.5, tie_break="highest_order").select(pool).chosen_id == "c"
    # no anchor flag: the first candidate in ascending order is the anchor (not a tie-break)
    unflagged = [Candidate("b1", {"final_answer": "5", "energy": 0.9}),
                 Candidate("b0", {"final_answer": "13", "energy": 0.85})]
    u = sel.select(unflagged)
    assert u.basis["anchor"] == "b0" and u.basis["anchor_flagged"] is False and u.winner == "13"
    assert EnergyAnchored(margin=0.5, tie_break="highest_order").select(unflagged).basis["anchor"] == "b0"
    single = sel.select([Candidate("x", {"final_answer": "1", "energy": 3.0})])
    assert single.chosen_id == "x" and single.basis["best_alternative"] is None
    with pytest.raises(MalformedCandidate, match="ambiguous anchors"):
        sel.select([Candidate("a", {"final_answer": 1, "energy": 0.1, "anchor": True}),
                    Candidate("b", {"final_answer": 2, "energy": 0.2, "anchor": True})])
    # anchor flag must be exactly True
    truthy = [Candidate("a", {"final_answer": "5", "energy": 0.1}),
              Candidate("b", {"final_answer": "6", "energy": 0.9, "anchor": 1})]
    assert sel.select(truthy).basis["anchor"] == "a"
    with pytest.raises(ValueError):
        EnergyAnchored(margin=-0.1)
    with pytest.raises(ValueError):
        EnergyAnchored(margin=float("inf"))


def test_energy_anchored_never_worse_than_anchor():
    rng = random.Random(0)
    for margin in (0.0, 0.5):
        sel = EnergyAnchored(margin=margin)
        for _ in range(1000):
            pool = [Candidate(f"c{i}", {"final_answer": str(i), "energy": rng.random(),
                                        **({"anchor": True} if i == 0 else {})}) for i in range(5)]
            chosen = sel.select(pool)
            assert chosen.output["energy"] <= pool[0].output["energy"]


def test_energy_weighted_vote_limits_and_no_underflow():
    pool = cands(["5", "5", "13"], lambda i, a: {"energy": [0.9, 0.8, 0.1][i]})
    assert EnergyWeightedVote(tau=1e9).select(pool).winner == "5"  # -> majority
    assert EnergyWeightedVote(tau=1e-9).select(pool).winner == "13"  # -> argmin
    spread = cands(["x", "y"], lambda i, a: {"energy": [1e6, 0.0][i]})
    s = EnergyWeightedVote(tau=1e-3).select(spread)
    assert s.winner == "y" and s.basis["weights"]["b1"] == 1.0 and s.basis["weights"]["b0"] == 0.0
    shifted = cands(["x", "y"], lambda i, a: {"energy": [1e6 + 1.0, 1e6][i]})
    w = EnergyWeightedVote(tau=1.0).select(shifted)
    assert w.winner == "y" and w.basis["weights"]["b1"] == 1.0  # shifted: never all-zero
    assert 0.36 < w.basis["weights"]["b0"] < 0.37
    tie = cands(["a", "b"], lambda i, a: {"energy": 0.5})
    t = EnergyWeightedVote(tau=1.0).select(tie)
    assert t.winner == "a" and t.decided_by_tie
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            EnergyWeightedVote(tau=bad)


def test_greedy_anchored_margin_boundary_dyndag_compatible():
    sel = GreedyAnchored(margin=1.0)
    pool = [Candidate("a", {"final_answer": "5", "score": 1.0, "anchor": True}),
            Candidate("b", {"final_answer": "13", "score": 1.0}),
            Candidate("c", {"final_answer": "13", "score": 1.0})]
    keep = sel.select(pool)  # corroboration 2.0 > 1.0 + 1.0 is False -> keep the anchor
    assert keep.winner == "5" and keep.basis["overridden"] is False
    assert keep.basis["corroboration"] == {"5": 1.0, "13": 2.0}
    stronger = pool + [Candidate("d", {"final_answer": "13", "score": 0.5})]
    over = sel.select(stronger)
    assert over.winner == "13" and over.chosen_id == "b" and over.basis["overridden"]
    unscored = [Candidate("a", {"final_answer": "5", "anchor": True}),
                Candidate("b", {"final_answer": "13"}), Candidate("c", {"final_answer": "13"}),
                Candidate("d", {"final_answer": "13"})]
    assert GreedyAnchored(margin=1.0).select(unscored).winner == "13"  # 3.0 > 1.0 + 1.0


# ------------------------------------------------------------------ fail-closed


@pytest.mark.parametrize("energy", [float("nan"), float("inf"), -float("inf"), True, "0.1", None])
def test_non_finite_or_non_numeric_energy_is_malformed(energy):
    pool = [Candidate("a", {"final_answer": "1", "energy": 0.1}),
            Candidate("b", {"final_answer": "2", "energy": energy})]
    for sel in (ArgminEnergy(), EnergyAnchored(), EnergyWeightedVote(), EnergyTieBreakMajority()):
        with pytest.raises(MalformedCandidate):
            sel.select(pool)


def test_malformed_and_empty_inputs_fail_closed():
    with pytest.raises(MalformedCandidate, match="missing energy"):
        ArgminEnergy().select([Candidate("a", {"final_answer": "1"})])
    with pytest.raises(MalformedCandidate, match="answer field"):
        MajorityVote().select([Candidate("a", {"answer": "1"})])
    with pytest.raises(MalformedCandidate):
        MajorityVote().select([Candidate("a", {"final_answer": None})])
    with pytest.raises(MalformedCandidate, match="duplicate"):
        MajorityVote().select([Candidate("a", {"final_answer": 1}), Candidate("a", {"final_answer": 2})])
    with pytest.raises(EmptyCandidates):
        MajorityVote().select([])
    with pytest.raises(MalformedCandidate):
        MajorityVote().select([("a", {"final_answer": 1})])  # type: ignore[list-item]
    with pytest.raises(MalformedCandidate):
        Candidate("", {"final_answer": 1})
    with pytest.raises(MalformedCandidate):
        Candidate("a", [1, 2])  # type: ignore[arg-type]
    with pytest.raises(MalformedCandidate):
        MajorityVote(score_field="score").select([Candidate("a", {"final_answer": 1, "score": "hi"})])
    with pytest.raises(MalformedCandidate):
        MajorityVote().select([Candidate("a", {"final_answer": float("nan")})])
    with pytest.raises(ValueError):
        MajorityVote(tie_break="random")


# ------------------------------------------------------------------ purity


def _round_trip(candidates):
    return [Candidate(c.id, json.loads(json.dumps(c.output)), c.order_key) for c in candidates]


@pytest.mark.parametrize("selector", all_selectors(), ids=lambda s: f"{s.name}-{s.identity[:8]}")
def test_selectors_are_pure_on_every_subset(selector):
    ids = [c.id for c in POOL]
    for k in range(1, len(ids) + 1):
        for subset in combinations(range(len(ids)), k):
            chosen = [POOL[i] for i in subset]
            base = selector.select(chosen)
            again = selector.select(chosen)
            reverse = selector.select(chosen[::-1])
            shuffled = list(chosen)
            random.Random(k * 31 + len(subset)).shuffle(shuffled)
            trip = selector.select(_round_trip(chosen))
            for other in (again, reverse, selector.select(shuffled), trip):
                assert other.chosen_id == base.chosen_id
                assert canonical_json(other.basis) == canonical_json(base.basis)
                assert canonical_json(other.output) == canonical_json(base.output)
            assert base.chosen_id in {c.id for c in chosen}


@pytest.mark.parametrize("selector", all_selectors(), ids=lambda s: f"{s.name}-{s.identity[:8]}")
def test_basis_carries_identity_order_and_tie_information(selector):
    sel = selector.select(POOL)
    basis = sel.basis
    for key in ("selector", "identity", "params", "version", "tie_break", "candidate_ids",
                "answers", "winner", "selected_from", "decided_by_tie", "tied"):
        assert key in basis, key
    assert basis["identity"] == selector.identity and basis["selector"] == selector.name
    assert basis["params"] == selector.params and basis["version"] == VERSION
    assert basis["tie_break"] == selector.tie_break in TIE_BREAKS
    assert basis["candidate_ids"] == ["b0", "b1", "b2", "b3", "b4"]
    assert basis["selected_from"] == sel.chosen_id
    assert isinstance(basis["decided_by_tie"], bool)
    assert "votes" in basis or "energies" in basis
    canonical_json(basis)  # JSON-safe
    assert isinstance(sel, Selection) and sel.output == POOL[int(sel.chosen_id[1:])].output


def test_candidate_output_is_copied():
    source = {"final_answer": "5"}
    cand = Candidate("a", source)
    source["final_answer"] = "6"
    assert cand.output["final_answer"] == "5"
    sel = MajorityVote().select([cand])
    sel.output["final_answer"] = "7"
    assert cand.output["final_answer"] == "5"
    assert [c.id for c in candidates_from_outputs({"b10": {"final_answer": 1},
                                                   "b2": {"final_answer": 2}})] == ["b2", "b10"]


# ------------------------------------------------------------------ normalizers


def test_numeric_normalizer_and_norm_by_name():
    numeric = get_normalizer("numeric")
    assert numeric("18.90") == "18.9" and numeric("0.50") == "0.5" and numeric(" 1,024 ") == "1024"
    assert numeric("-0.0") == "0" and numeric("1e3") == "1000" and numeric("100") == "100"
    assert numeric("1,2") == "1,2" and numeric("\\frac{1}{2}") == "\\frac{1}{2}"
    assert numeric("1.0000000000000000000000000000001") == "1.0000000000000000000000000000001"
    pool = cands(["18.9", "18.90", "7", "7", "x"])
    assert MajorityVote().select(pool).winner == "7"
    normed = MajorityVote(norm="numeric").select(pool)
    assert normed.winner == "18.9" and normed.basis["votes"]["18.9"] == 2
    assert get_normalizer("strip")("  a ") == "a" and get_normalizer("casefold")(" AbC") == "abc"
    with pytest.raises(TypeError):
        MajorityVote(norm=str.strip)  # type: ignore[arg-type]
    with pytest.raises(UnknownSelector):
        MajorityVote(norm="no-such-normalizer")
    with pytest.raises(ValueError):
        register_normalizer("numeric", lambda s: s)
    register_normalizer("test_pure.upper.v1", str.upper, replace=True)
    assert MajorityVote(norm="test_pure.upper.v1").select(cands(["a", "A", "b"])).winner == "A"
    with pytest.raises(ValueError):
        register_normalizer("test_pure.upper.v1", str.lower)
    with pytest.raises(ValueError):
        register_normalizer("bad name", str.lower)


# ------------------------------------------------------------------ identity & registry


def test_identity_formula_and_sensitivity():
    sel = EnergyAnchored(margin=0.5)
    expected = hashlib.sha256(json.dumps(
        {"name": "energy_anchored", "params": sel.params, "version": VERSION},
        sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
    ).encode("utf-8")).hexdigest()
    assert sel.identity == expected == selector_identity("energy_anchored", sel.params)
    assert sel.params == {"key": "final_answer", "norm": None, "tie_break": "lowest_order",
                          "energy_field": "energy", "margin": 0.5, "anchor_field": "anchor"}
    assert EnergyAnchored(margin=0).identity == EnergyAnchored(margin=0.0).identity
    distinct = {EnergyAnchored(margin=0.5).identity, EnergyAnchored(margin=0.25).identity,
                EnergyAnchored(margin=0.5, tie_break="highest_order").identity,
                EnergyAnchored(margin=0.5, norm="strip").identity,
                MajorityVote().identity, MajorityVote(score_field="score").identity}
    assert len(distinct) == 6
    assert EnergyAnchored(margin=0.5) == EnergyAnchored(margin=0.5)
    assert hash(EnergyAnchored(margin=0.5)) == hash(EnergyAnchored(margin=0.5))
    assert sel.describe()["identity"] == sel.identity


def test_identity_agrees_with_core_canonical_when_available():
    canonical = pytest.importorskip("jepadag.canonical")
    for sel in all_selectors():
        payload = {"name": sel.name, "params": sel.params, "version": VERSION}
        assert canonical.sha256_hex(payload) == sel.identity


def test_registry_resolves_by_identity_and_refuses_mismatch():
    reg = SelectorRegistry()
    sel = EnergyAnchored(margin=0.5)
    ident = reg.register(sel)
    assert ident == sel.identity and ident in reg and len(reg) == 1
    assert reg.register(EnergyAnchored(margin=0.5)) == ident  # idempotent
    assert reg.resolve(ident, name="energy_anchored", params=sel.params, version=VERSION) is sel
    basis = sel.select(POOL).basis
    assert reg.resolve_basis(basis) is sel
    with pytest.raises(UnknownSelector):
        reg.resolve(EnergyAnchored(margin=0.25).identity)
    with pytest.raises(SelectorIdentityMismatch):
        reg.resolve(ident, params={**sel.params, "margin": 0.25})
    with pytest.raises(SelectorIdentityMismatch):
        reg.resolve(ident, name="argmin_energy")
    with pytest.raises(SelectorIdentityMismatch):
        reg.resolve(ident, version="0")
    with pytest.raises(SelectorIdentityMismatch):
        reg.resolve_basis({**basis, "params": {**basis["params"], "margin": 0.0}})
    with pytest.raises(SelectorIdentityMismatch):
        reg.resolve_basis({k: v for k, v in basis.items() if k != "identity"})
    assert list(reg) == [ident] and reg.identities() == (ident,)


def test_selector_from_spec_round_trip_and_refusals():
    for sel in all_selectors():
        rebuilt = selector_from_spec(sel.name, sel.params, identity=sel.identity, version=VERSION)
        assert rebuilt == sel and type(rebuilt) is type(sel)
        assert rebuilt.select(POOL).chosen_id == sel.select(POOL).chosen_id
    sel = EnergyAnchored(margin=0.5)
    with pytest.raises(SelectorIdentityMismatch):
        selector_from_spec(sel.name, sel.params, identity="0" * 64)
    with pytest.raises(SelectorIdentityMismatch):
        selector_from_spec(sel.name, {**sel.params, "unexpected": 1})
    with pytest.raises(SelectorIdentityMismatch):
        selector_from_spec(sel.name, {k: v for k, v in sel.params.items() if k != "margin"})
    with pytest.raises(SelectorIdentityMismatch):
        selector_from_spec(sel.name, {**sel.params, "margin": 1})  # int vs logged float
    with pytest.raises(SelectorIdentityMismatch):
        selector_from_spec(sel.name, sel.params, version="999")
    with pytest.raises(UnknownSelector):
        selector_from_spec("no_such_policy", {})
    assert set(SELECTOR_TYPES) >= {"majority_vote", "energy_tiebreak_majority", "argmin_energy",
                                   "energy_anchored", "energy_weighted_vote", "greedy_anchored"}

"""Pure-layer selector extensions (J6): opt-in code identity, threshold / first-accept
selectors, abstention as a declared outcome, and anchor policies.

The first tests pin the compatibility rule: every selector that existed before these
extensions, constructed with its existing arguments, keeps a byte-identical descriptor,
identity and selection basis (the values below were produced by the pre-extension code).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
from fractions import Fraction
from itertools import combinations

import pytest

from jepadag.adapters.intact import GuardedSelect
from jepadag.runner import load_run
from jepadag.selectors import (
    ANCHOR_BY,
    FALLBACKS,
    ON_MISSING_ANCHOR,
    SELECTOR_TYPES,
    VERSION,
    Abstained,
    Abstention,
    ArgminEnergy,
    Candidate,
    EnergyAnchored,
    EnergyTieBreakMajority,
    EnergyWeightedVote,
    FirstAccept,
    GreedyAnchored,
    MajorityVote,
    MalformedCandidate,
    MissingAnchor,
    Selection,
    Selector,
    SelectorError,
    SelectorIdentityMismatch,
    SelectorRegistry,
    ThresholdAccept,
    register_selector_type,
    selector_code_digest,
    selector_from_spec,
    selector_identity,
)

from ._golden import golden_log

# ------------------------------------------------------------- compatibility goldens

#: (constructor, canonical describe() JSON, first 16 hex of sha256(basis JSON on POOL))
#: recorded from the code before any of the extensions in this file existed.
GOLDEN = [
    (lambda: MajorityVote(),
     '{"identity":"0d696e90c906e344a317d0fe471732132bded8f94ae7ac5c723a075c1ac102e8","name":"majority_vote","params":{"key":"final_answer","norm":null,"score_field":null,"tie_break":"lowest_order"},"tie_break":"lowest_order","version":"1"}',
     "51828bd2c25f7c24"),
    (lambda: MajorityVote(tie_break="highest_order"),
     '{"identity":"9b05a90ddfe24a0a5c747ed6162518751a195979c63eecf3450eee3a9d85bbaa","name":"majority_vote","params":{"key":"final_answer","norm":null,"score_field":null,"tie_break":"highest_order"},"tie_break":"highest_order","version":"1"}',
     "57345a6948170b74"),
    (lambda: MajorityVote(score_field="score", norm="numeric"),
     '{"identity":"c9c0b1d6dc6386d9e32ef487671e3a3b3296f221df507e20c31cd4ea1ddf88ef","name":"majority_vote","params":{"key":"final_answer","norm":"numeric","score_field":"score","tie_break":"lowest_order"},"tie_break":"lowest_order","version":"1"}',
     "6920054e70530e15"),
    (lambda: EnergyTieBreakMajority(),
     '{"identity":"06e3b1cf43b7fda997d45a9cf7acf7f27a9b43b173045c37624453d6290aa071","name":"energy_tiebreak_majority","params":{"energy_field":"energy","key":"final_answer","norm":null,"tie_break":"lowest_order"},"tie_break":"lowest_order","version":"1"}',
     "bb3e3eafd2405fcc"),
    (lambda: ArgminEnergy(),
     '{"identity":"8ff65b7b89016ec78d50f7c818bccabbeae7b8473281dd5a7c2583478d973ada","name":"argmin_energy","params":{"energy_field":"energy","key":"final_answer","norm":null,"tie_break":"lowest_order"},"tie_break":"lowest_order","version":"1"}',
     "c004de21870b5bc2"),
    (lambda: ArgminEnergy(tie_break="highest_order", key="answer"),
     '{"identity":"e08ea2ab01286a30695c505e1f2b7df4338f5579c39eb1bec595f76568efef0c","name":"argmin_energy","params":{"energy_field":"energy","key":"answer","norm":null,"tie_break":"highest_order"},"tie_break":"highest_order","version":"1"}',
     None),
    (lambda: EnergyAnchored(margin=0.5),
     '{"identity":"958e796a3a02bb36965229b43971b626e297e0d82908ac23af77991ea7e84883","name":"energy_anchored","params":{"anchor_field":"anchor","energy_field":"energy","key":"final_answer","margin":0.5,"norm":null,"tie_break":"lowest_order"},"tie_break":"lowest_order","version":"1"}',
     "4b51f52cdad73a51"),
    (lambda: EnergyAnchored(margin=0.0),
     '{"identity":"d07ce43b2b1c7afa74bc8f877f25e1edc7067f74448a90fd24109c231e621e62","name":"energy_anchored","params":{"anchor_field":"anchor","energy_field":"energy","key":"final_answer","margin":0.0,"norm":null,"tie_break":"lowest_order"},"tie_break":"lowest_order","version":"1"}',
     "1ed89637d73407b0"),
    (lambda: EnergyAnchored(margin=0.25, anchor_field="ref", energy_field="e", norm="strip",
                            tie_break="highest_order"),
     '{"identity":"71976c70695c39d179b58a5b346f03762a3cb8e2170ce9e6bf0f0b60e7fdc570","name":"energy_anchored","params":{"anchor_field":"ref","energy_field":"e","key":"final_answer","margin":0.25,"norm":"strip","tie_break":"highest_order"},"tie_break":"highest_order","version":"1"}',
     None),
    (lambda: EnergyWeightedVote(tau=0.3),
     '{"identity":"10c2f021e262851383fbfe40370ef87b25db3f6fe0b10507d4b9930e30d34373","name":"energy_weighted_vote","params":{"energy_field":"energy","key":"final_answer","norm":null,"tau":0.3,"tie_break":"lowest_order"},"tie_break":"lowest_order","version":"1"}',
     "5d29b4ec227d93ce"),
    (lambda: EnergyWeightedVote(),
     '{"identity":"ee023a11332c5ab9a37377bcbdcbe0c10fefb223d15fb2f31f2a8a2ba991cefa","name":"energy_weighted_vote","params":{"energy_field":"energy","key":"final_answer","norm":null,"tau":1.0,"tie_break":"lowest_order"},"tie_break":"lowest_order","version":"1"}',
     "4d044f37d4043d18"),
    (lambda: GreedyAnchored(margin=1.0),
     '{"identity":"5c1ad1fef60befb52d2f4747ab5c9d68e1b649f8c0edcd0f3c9797aa2f012c28","name":"greedy_anchored","params":{"anchor_field":"anchor","key":"final_answer","margin":1.0,"norm":null,"score_field":"score","tie_break":"lowest_order"},"tie_break":"lowest_order","version":"1"}',
     "9d83e24d0a04ea20"),
    (lambda: GuardedSelect(),
     '{"identity":"a638e004290f9c0e9a466e0c15407a79af92f1f5eae18520d9daa9c09bd4b3bc","name":"intact_guarded_select","params":{"anchor_field":"anchor","energy_field":"energy","key":"plan_sha256","margin":0.0,"norm":null,"tie_break":"lowest_order"},"tie_break":"lowest_order","version":"1"}',
     None),
]

POOL = [Candidate(f"b{i}", {"final_answer": a, "energy": [0.9, 0.2, 0.9, 0.2, 0.8][i],
                            "score": [0.1, 0.7, 0.4, 0.2, 0.9][i],
                            **({"anchor": True} if i == 0 else {})})
        for i, a in enumerate(["5", "13", "5", "13", "7"])]


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


@pytest.mark.parametrize("index", range(len(GOLDEN)))
def test_existing_builtins_keep_byte_identical_descriptor_identity_and_basis(index):
    build, descriptor, basis_digest = GOLDEN[index]
    sel = build()
    assert _canon(sel.describe()) == descriptor
    logged = json.loads(descriptor)
    assert sel.identity == logged["identity"] == selector_identity(sel.name, sel.params)
    assert sel.params == logged["params"] and sel.code_digest is None
    assert set(sel.describe()) == {"name", "params", "version", "identity", "tie_break"}
    rebuilt = selector_from_spec(logged["name"], logged["params"], identity=logged["identity"],
                                 version=logged["version"])
    assert rebuilt == sel and _canon(rebuilt.describe()) == descriptor
    if basis_digest is not None:
        basis = sel.select(POOL).basis
        assert hashlib.sha256(json.dumps(basis, sort_keys=True).encode()).hexdigest()[:16] == basis_digest
        assert "anchor_ids" not in basis and "anchor_source" not in basis
        assert "type_version" not in basis and "code_digest" not in basis


def test_explicit_default_anchor_arguments_do_not_enter_params():
    plain = EnergyAnchored(margin=0.5)
    explicit = EnergyAnchored(margin=0.5, anchor_by="flag", on_missing_anchor="first")
    assert explicit.params == plain.params and explicit.identity == plain.identity
    assert GuardedSelect(anchor_by="flag").identity == GuardedSelect().identity
    assert set(SELECTOR_TYPES) >= {"threshold_accept", "first_accept"}
    assert ANCHOR_BY == ("flag", "content") and ON_MISSING_ANCHOR == ("first", "fail")
    assert FALLBACKS == ("argmin", "anchor", "abstain")


def test_golden_phi_descriptor_still_rebuilds_and_reproduces_its_basis():
    log, run_ids = golden_log()
    phi = load_run(log, run_ids["hybrid"]).nodes["phi.g2"].output["phi"]
    desc = phi["selector"]
    sel = selector_from_spec(desc["name"], desc["params"], identity=desc["identity"],
                             version=desc["version"])
    assert _canon(sel.describe()) == _canon(desc)
    basis = phi["basis"]
    cands = [Candidate(cid, {"final_answer": int(basis["answers"][cid]),
                             "energy": basis["energies"][cid],
                             **({"anchor": True} if cid == basis["anchor"] else {})})
             for cid in basis["candidate_ids"]]
    assert _canon(sel.select(cands).basis) == _canon(basis)
    assert SelectorRegistry([sel]).resolve_basis(basis) is sel


# -------------------------------------------------------------------- code identity

MODULE_V1 = '''
from jepadag.selectors import Selector, _Decision

class Picky(Selector):
    name = "{name}"
    {opt}

    def __init__(self, key="final_answer", norm=None, tie_break="lowest_order"):
        super().__init__(key=key, norm=norm, tie_break=tie_break, extra={{}})

    def _decide(self, ordered, decision_order, answers):
        return _Decision(decision_order[0], (), {{"rule": "first"}})
'''
MODULE_V2 = MODULE_V1.replace("decision_order[0]", "decision_order[-1]").replace('"first"', '"last"')


_LOADED: list[str] = []


def _load(tmp_path, filename, text):
    path = tmp_path / filename
    path.write_text(text)
    modname = f"_wp3_custom_{filename[:-3]}"
    spec = importlib.util.spec_from_file_location(modname, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[modname] = module  # inspect.getsource finds a class through its module
    _LOADED.append(modname)
    spec.loader.exec_module(module)
    return module.Picky


@pytest.fixture
def custom_names():
    names: list[str] = []
    yield names
    for name in names:
        SELECTOR_TYPES.pop(name, None)
    while _LOADED:
        sys.modules.pop(_LOADED.pop(), None)


def test_code_identity_refuses_an_edited_class_under_the_same_name(tmp_path, custom_names):
    name = "wp3_picky_code"
    custom_names.append(name)
    v1 = _load(tmp_path, "picky_v1.py", MODULE_V1.format(name=name, opt="code_identity = True"))
    register_selector_type(v1)
    old = v1()
    desc = old.describe()
    assert desc["code_digest"] == selector_code_digest(v1) == old.code_digest
    assert set(desc) == {"name", "params", "version", "identity", "tie_break", "code_digest"}
    assert old.identity == selector_identity(name, old.params, code_digest=desc["code_digest"])
    assert old.identity != selector_identity(name, old.params)
    basis = old.select(POOL).basis
    assert basis["code_digest"] == desc["code_digest"] and basis["rule"] == "first"
    assert selector_from_spec(name, old.params, identity=old.identity) == old
    registry = SelectorRegistry([old])
    assert registry.resolve_basis(basis) is old

    # the "new process imports the edited module" case: same name, same params, new body
    v2 = _load(tmp_path, "picky_v2.py", MODULE_V2.format(name=name, opt="code_identity = True"))
    with pytest.raises(ValueError, match="already registered"):
        register_selector_type(v2)
    register_selector_type(v2, replace=True)
    assert v2().params == old.params and v2().select(POOL).chosen_id != old.select(POOL).chosen_id
    with pytest.raises(SelectorIdentityMismatch, match="logged identity"):
        selector_from_spec(name, old.params, identity=old.identity)
    with pytest.raises(SelectorIdentityMismatch):
        selector_from_spec(desc["name"], desc["params"], identity=desc["identity"],
                           version=desc["version"])
    assert v2().identity != old.identity and v2().describe()["code_digest"] != desc["code_digest"]


def test_without_opting_in_an_edited_class_is_not_detected(tmp_path, custom_names):
    """The documented limit: identity covers code only for opted-in types."""
    name = "wp3_picky_plain"
    custom_names.append(name)
    v1 = _load(tmp_path, "plain_v1.py", MODULE_V1.format(name=name, opt="pass"))
    register_selector_type(v1)
    old = v1()
    assert old.identity == selector_identity(name, old.params)
    assert set(old.describe()) == {"name", "params", "version", "identity", "tie_break"}
    assert "code_digest" not in old.select(POOL).basis
    v2 = _load(tmp_path, "plain_v2.py", MODULE_V2.format(name=name, opt="pass"))
    register_selector_type(v2, replace=True)
    rebuilt = selector_from_spec(name, old.params, identity=old.identity)  # no error
    assert type(rebuilt) is v2 and rebuilt.select(POOL).chosen_id != old.select(POOL).chosen_id


def test_declared_type_version_enters_descriptor_and_identity(tmp_path, custom_names):
    name = "wp3_picky_versioned"
    custom_names.append(name)
    v1 = _load(tmp_path, "ver_v1.py", MODULE_V1.format(name=name, opt='type_version = "1.0"'))
    register_selector_type(v1)
    old = v1()
    assert old.describe()["type_version"] == "1.0" and "code_digest" not in old.describe()
    assert old.identity == selector_identity(name, old.params, type_version="1.0")
    assert old.select(POOL).basis["type_version"] == "1.0"
    # same body, bumped declared version: refused
    bumped = _load(tmp_path, "ver_v2.py", MODULE_V1.format(name=name, opt='type_version = "1.1"'))
    register_selector_type(bumped, replace=True)
    with pytest.raises(SelectorIdentityMismatch):
        selector_from_spec(name, old.params, identity=old.identity)
    # a changed body under an unchanged declared version is NOT detected (no digest)
    same_version = _load(tmp_path, "ver_v3.py", MODULE_V2.format(name=name, opt='type_version = "1.0"'))
    register_selector_type(same_version, replace=True)
    assert selector_from_spec(name, old.params, identity=old.identity).identity == old.identity
    both = _load(tmp_path, "ver_v4.py", MODULE_V1.format(
        name=name, opt='type_version = "2"; code_identity = True'))
    assert set(both().describe()) >= {"type_version", "code_digest"}
    assert both().identity == selector_identity(name, both().params, type_version="2",
                                                code_digest=selector_code_digest(both))


def test_registry_recheck_and_unavailable_source(tmp_path, custom_names):
    name = "wp3_picky_registry"
    custom_names.append(name)
    cls = _load(tmp_path, "reg_v1.py", MODULE_V1.format(name=name, opt='type_version = "a"'))
    sel = cls()
    registry = SelectorRegistry([sel])
    assert registry.resolve(sel.identity, name=name, params=sel.params, version=VERSION) is sel
    cls.type_version = "b"  # the registered type's declared semantics changed in place
    try:
        with pytest.raises(SelectorIdentityMismatch, match="now hashes to"):
            registry.resolve(sel.identity)
    finally:
        cls.type_version = "a"
    cls.type_version = 3
    try:
        with pytest.raises(TypeError, match="type_version"):
            cls()
    finally:
        cls.type_version = "a"

    namespace: dict = {}
    exec(MODULE_V1.format(name="wp3_picky_exec", opt="code_identity = True"), namespace)
    with pytest.raises(TypeError, match="source of Picky is unavailable"):
        namespace["Picky"]()
    with pytest.raises(TypeError):
        selector_code_digest("not a class")  # type: ignore[arg-type]
    assert selector_code_digest(ArgminEnergy) == selector_code_digest(ArgminEnergy)
    assert len(selector_code_digest(ArgminEnergy)) == 64


# ------------------------------------------------- threshold / first-accept / abstain


def epool(energies, answers=None, anchor=None, prefix="c"):
    answers = answers or [str(i) for i in range(len(energies))]
    return [Candidate(f"{prefix}{i}", {"final_answer": answers[i], "energy": e,
                                       **({"anchor": True} if i == anchor else {})})
            for i, e in enumerate(energies)]


def threshold_selectors():
    return [
        ThresholdAccept(tau=0.3),
        ThresholdAccept(tau=0.3, tie_break="highest_order"),
        ThresholdAccept(tau=0.3, fallback="anchor"),
        ThresholdAccept(tau=0.3, fallback="abstain"),
        FirstAccept(tau=0.3),
        FirstAccept(tau=0.3, tie_break="highest_order"),
        FirstAccept(tau=0.3, fallback="anchor", norm="strip"),
        FirstAccept(tau=0.3, fallback="abstain"),
    ]


def test_threshold_selectors_round_trip_and_have_distinct_identities():
    sels = threshold_selectors()
    assert len({s.identity for s in sels}) == len(sels)
    for sel in sels:
        rebuilt = selector_from_spec(sel.name, sel.params, identity=sel.identity, version=VERSION)
        assert rebuilt == sel and type(rebuilt) is type(sel)
        assert _canon(rebuilt.describe()) == _canon(sel.describe())
        assert sel.identity == selector_identity(sel.name, sel.params)
        assert set(sel.params) == {"key", "norm", "tie_break", "energy_field", "tau", "fallback",
                                   "anchor_field"}
    assert ThresholdAccept(tau=1).identity == ThresholdAccept(tau=1.0).identity
    assert ThresholdAccept(tau=0.3).identity != FirstAccept(tau=0.3).identity
    with pytest.raises(ValueError):
        ThresholdAccept(tau=0.3, fallback="fail")
    with pytest.raises(ValueError):
        FirstAccept(tau=float("inf"))
    with pytest.raises(SelectorIdentityMismatch):
        selector_from_spec("threshold_accept", {**sels[0].params, "fallback": "nope"})


def test_threshold_accept_semantics_and_basis():
    pool = epool([0.5, 0.2, 0.2, 0.4], answers=["a", "b", "c", "d"], anchor=3)
    sel = ThresholdAccept(tau=0.3)
    got = sel.select(pool)
    assert got.chosen_id == "c1" and got.winner == "b"
    assert got.basis["accepted"] is True and got.basis["fallback_used"] is False
    assert got.basis["acceptable_ids"] == ["c1", "c2"] and got.basis["tied_ids"] == ["c1", "c2"]
    assert got.basis["tau"] == 0.3 and got.basis["fallback"] == "argmin"
    assert got.basis["energies"] == {"c0": 0.5, "c1": 0.2, "c2": 0.2, "c3": 0.4}
    assert got.decided_by_tie and got.basis["tied"] == ["b", "c"]
    assert ThresholdAccept(tau=0.3, tie_break="highest_order").select(pool).chosen_id == "c2"
    # nothing acceptable: each declared fallback
    strict = 0.1
    fb = ThresholdAccept(tau=strict).select(pool)
    assert fb.chosen_id == "c1" and fb.basis["accepted"] is False and fb.basis["fallback_used"] is True
    assert fb.basis["acceptable_ids"] == []
    anchored = ThresholdAccept(tau=strict, fallback="anchor").select(pool)
    assert anchored.chosen_id == "c3" and anchored.basis["anchor"] == "c3"
    assert anchored.basis["fallback_used"] is True and not anchored.decided_by_tie
    # the anchor fallback is not used when something is acceptable
    assert ThresholdAccept(tau=0.3, fallback="anchor").select(pool).chosen_id == "c1"
    with pytest.raises(MissingAnchor):
        ThresholdAccept(tau=strict, fallback="anchor").select(epool([0.5, 0.2]))
    # ... but a missing anchor does not matter while a candidate is acceptable
    assert ThresholdAccept(tau=0.3, fallback="anchor").select(epool([0.5, 0.2])).chosen_id == "c1"
    two_flags = [Candidate("x", {"final_answer": "a", "energy": 0.1, "anchor": True}),
                 Candidate("y", {"final_answer": "b", "energy": 0.2, "anchor": True})]
    with pytest.raises(MalformedCandidate, match="ambiguous anchors"):
        ThresholdAccept(tau=0.3, fallback="anchor").select(two_flags)
    assert ThresholdAccept(tau=0.3).select(two_flags).chosen_id == "x"  # flag unread otherwise


def test_first_accept_semantics_and_basis():
    pool = epool([0.5, 0.3, 0.1, 0.25], answers=["a", "b", "c", "b"])
    got = FirstAccept(tau=0.3).select(pool)
    assert got.chosen_id == "c1"  # first acceptable, not the lowest energy (c2)
    assert got.basis["acceptable_ids"] == ["c1", "c2", "c3"] and got.basis["accepted"] is True
    assert got.decided_by_tie and got.basis["tied"] == ["b", "c"]
    assert FirstAccept(tau=0.3, tie_break="highest_order").select(pool).chosen_id == "c3"
    same_answer = epool([0.5, 0.3, 0.1], answers=["a", "b", "b"])
    assert not FirstAccept(tau=0.3).select(same_answer).decided_by_tie
    assert FirstAccept(tau=0.05).select(pool).chosen_id == "c2"  # argmin fallback
    assert FirstAccept(tau=0.05).select(pool).basis["fallback_used"] is True
    ordered = [Candidate("late", {"final_answer": "x", "energy": 0.1}, order_key=2),
               Candidate("early", {"final_answer": "y", "energy": 0.2}, order_key=1)]
    assert FirstAccept(tau=0.3).select(ordered).chosen_id == "early"


@pytest.mark.parametrize("cls", [ThresholdAccept, FirstAccept])
def test_tau_boundary_is_compared_exactly(cls):
    # 0.9 - 0.5 is exactly the binary64 0.4: acceptable at tau = 0.4 (<=, not <)
    assert Fraction(0.9 - 0.5) == Fraction(0.4)
    sel = cls(tau=0.4, fallback="abstain")
    assert sel.select(epool([0.9 - 0.5])).chosen_id == "c0"
    # 0.1 + 0.2 is one ulp above 0.3: not acceptable at tau = 0.3
    assert Fraction(0.1 + 0.2) > Fraction(0.3)
    with pytest.raises(Abstained):
        cls(tau=0.3, fallback="abstain").select(epool([0.1 + 0.2]))
    assert cls(tau=0.1 + 0.2, fallback="abstain").select(epool([0.3])).chosen_id == "c0"
    # a threshold that is not representable is the binary64 it rounds to, nothing else
    assert cls(tau=0.3).params["tau"] == 0.3 and cls(tau=Fraction(3, 10)).params["tau"] == 0.3
    tiny = 5e-324
    assert cls(tau=0.0, fallback="abstain").select(epool([0.0, tiny])).chosen_id == "c0"
    assert cls(tau=-tiny, fallback="abstain").select_or_abstain(epool([0.0])).reason \
        == "no_acceptable_candidate"


def test_abstention_is_a_declared_outcome_with_a_full_basis():
    pool = epool([0.9, 0.7, 0.8], answers=["a", "b", "a"])
    for sel in (ThresholdAccept(tau=0.5, fallback="abstain"), FirstAccept(tau=0.5, fallback="abstain")):
        with pytest.raises(Abstained) as info:
            sel.select(pool)
        assert isinstance(info.value, SelectorError) and info.value.reason == "no_acceptable_candidate"
        out = sel.select_or_abstain(pool)
        assert isinstance(out, Abstention) and out.reason == "no_acceptable_candidate"
        assert out.basis == info.value.basis
        basis = out.basis
        assert basis["abstained"] is True and basis["reason"] == out.reason
        assert basis["winner"] is None and basis["selected_from"] is None
        assert basis["identity"] == sel.identity and basis["params"] == sel.params
        assert basis["candidate_ids"] == ["c0", "c1", "c2"]
        assert basis["answers"] == {"c0": "a", "c1": "b", "c2": "a"}
        assert basis["energies"] == {"c0": 0.9, "c1": 0.7, "c2": 0.8} and basis["tau"] == 0.5
        assert basis["accepted"] is False and basis["fallback"] == "abstain"
        assert basis["fallback_used"] is True and basis["acceptable_ids"] == []
        json.dumps(basis, allow_nan=False)
        assert SelectorRegistry([sel]).resolve_basis(basis) is sel
        # with an acceptable candidate both entry points return the same Selection
        ok = epool([0.9, 0.4, 0.8])
        assert isinstance(sel.select_or_abstain(ok), Selection)
        assert sel.select_or_abstain(ok) == sel.select(ok) and "abstained" not in sel.select(ok).basis
    # selectors that cannot abstain never return an Abstention; other errors still raise
    assert isinstance(ArgminEnergy().select_or_abstain(pool), Selection)
    assert ArgminEnergy().select_or_abstain(pool) == ArgminEnergy().select(pool)
    with pytest.raises(SelectorError):
        ThresholdAccept(tau=0.5, fallback="abstain").select_or_abstain([])
    with pytest.raises(MalformedCandidate):
        ThresholdAccept(tau=0.5, fallback="abstain").select_or_abstain(
            [Candidate("x", {"final_answer": "a"})])


@pytest.mark.parametrize("selector", threshold_selectors(), ids=lambda s: repr(s))
def test_threshold_selectors_are_pure_on_every_subset(selector):
    pool = epool([0.5, 0.2, 0.2, 0.35, 0.1, 0.6], answers=["a", "b", "c", "a", "d", "b"], anchor=0)
    rng = random.Random(7)
    for size in range(1, len(pool) + 1):
        for subset in combinations(pool, size):
            def run(items):
                try:
                    out = selector.select_or_abstain(items)
                except MissingAnchor:
                    return ("missing_anchor",)
                if isinstance(out, Abstention):
                    return ("abstained", _canon(out.basis))
                return (out.chosen_id, _canon(out.basis))
            reference = run(list(subset))
            shuffled = list(subset)
            rng.shuffle(shuffled)
            assert run(shuffled) == reference == run(iter(reversed(subset)))
            if reference[0] not in ("missing_anchor", "abstained"):
                assert reference[0] in {c.id for c in subset}


# --------------------------------------------------------------------- anchor policies


def guarded_pool(copies_flagged):
    """A Guarded-A-like pool: three re-scored copies of the reference plan R (ids
    ref0/ref1/ref2), two worse samples and one better one."""
    rows = [("ref0", "R", 0.40), ("s0", "P", 0.55), ("ref1", "R", 0.40), ("s1", "Q", 0.31),
            ("ref2", "R", 0.40), ("s2", "W", 0.47)]
    return [Candidate(cid, {"final_answer": ans, "energy": e,
                            **({"anchor": True} if cid in copies_flagged else {})}, order_key=i)
            for i, (cid, ans, e) in enumerate(rows)]


def test_content_anchor_treats_flagged_copies_as_one_anchor():
    every_copy = guarded_pool({"ref0", "ref1", "ref2"})
    single = guarded_pool({"ref0"})
    with pytest.raises(MalformedCandidate, match="ambiguous anchors"):
        EnergyAnchored().select(every_copy)  # today's behaviour: the flag mode fails closed
    for margin in (0.0, 0.05, 0.2):
        for tie_break in ("lowest_order", "highest_order"):
            content = EnergyAnchored(margin=margin, anchor_by="content", tie_break=tie_break)
            flag = EnergyAnchored(margin=margin, tie_break=tie_break)
            got = content.select(every_copy)
            assert got.chosen_id == flag.select(single).chosen_id
            assert got.chosen_id == content.select(single).chosen_id
            assert got.basis["anchor_ids"] == ["ref0", "ref1", "ref2"]
            assert got.basis["anchor_source"] == "content" and got.basis["anchor_flagged"] is True
            assert got.basis["anchor"] == "ref0" and got.basis["anchor_energy"] == 0.40
    won = EnergyAnchored(anchor_by="content").select(every_copy)
    assert won.chosen_id == "s1" and won.basis["overridden"] and won.basis["best_alternative"] == "s1"
    kept = EnergyAnchored(margin=0.2, anchor_by="content").select(every_copy)
    assert kept.chosen_id == "ref0" and not kept.basis["overridden"]
    assert GuardedSelect(key="final_answer", anchor_by="content").select(every_copy).chosen_id == "s1"


def test_content_anchor_uses_the_minimum_energy_over_copies_and_never_does_worse():
    rng = random.Random(11)
    for _ in range(300):
        k = rng.randint(2, 7)
        answers = [rng.choice("RRPQ") for _ in range(k)]
        if "R" not in answers:
            answers[rng.randrange(k)] = "R"
        energies = [rng.choice([0.1, 0.2, 0.3, 0.4]) for _ in range(k)]
        flagged = {i for i, a in enumerate(answers) if a == "R" and rng.random() < 0.6}
        if not flagged:
            flagged = {answers.index("R")}
        pool = [Candidate(f"c{i}", {"final_answer": answers[i], "energy": energies[i],
                                    **({"anchor": True} if i in flagged else {})}) for i in range(k)]
        margin = rng.choice([0.0, 0.1])
        sel = EnergyAnchored(margin=margin, anchor_by="content",
                             tie_break=rng.choice(["lowest_order", "highest_order"]))
        got = sel.select(pool)
        copies = [i for i in range(k) if answers[i] == "R"]
        e_anchor = min(energies[i] for i in copies)
        assert got.basis["anchor_ids"] == [f"c{i}" for i in copies]
        assert got.basis["anchor_energy"] == e_anchor
        chosen = int(got.chosen_id[1:])
        if answers[chosen] == "R":
            assert energies[chosen] == e_anchor and not got.basis["overridden"]
        else:  # an alternative is returned only when strictly better than every copy
            assert Fraction(energies[chosen]) < Fraction(e_anchor) - Fraction(margin)
            assert energies[chosen] < e_anchor
        # copies never compete: unflagging all but one copy changes nothing
        one = [Candidate(c.id, {k_: v for k_, v in c.output.items() if k_ != "anchor"}
                         | ({"anchor": True} if c.id == f"c{min(flagged)}" else {})) for c in pool]
        again = sel.select(one)
        assert again.basis["winner"] == got.basis["winner"]
        assert again.basis["overridden"] == got.basis["overridden"]
    # equal-energy copies: a flagged copy represents the anchor before an unflagged one
    pool = [Candidate("c0", {"final_answer": "R", "energy": 0.2}),
            Candidate("c1", {"final_answer": "R", "energy": 0.2, "anchor": True}),
            Candidate("c2", {"final_answer": "R", "energy": 0.1})]
    assert EnergyAnchored(anchor_by="content").select(pool).chosen_id == "c2"
    assert EnergyAnchored(anchor_by="content").select(pool[:2]).chosen_id == "c1"
    conflicting = [Candidate("c0", {"final_answer": "R", "energy": 0.2, "anchor": True}),
                   Candidate("c1", {"final_answer": "P", "energy": 0.2, "anchor": True})]
    with pytest.raises(MalformedCandidate, match="different answers"):
        EnergyAnchored(anchor_by="content").select(conflicting)
    # normalization decides what a copy is
    spaced = [Candidate("c0", {"final_answer": " R", "energy": 0.3, "anchor": True}),
              Candidate("c1", {"final_answer": "R ", "energy": 0.3, "anchor": True}),
              Candidate("c2", {"final_answer": "P", "energy": 0.3})]
    assert EnergyAnchored(anchor_by="content", norm="strip").select(spaced).basis["anchor_ids"] == ["c0", "c1"]
    with pytest.raises(MalformedCandidate):
        EnergyAnchored(anchor_by="content").select(spaced)


def test_on_missing_anchor_fail_refuses_to_promote_the_first_candidate():
    pool = guarded_pool({"ref0"})
    without = [c for c in pool if c.id != "ref0"]
    default = EnergyAnchored().select(without)
    assert default.basis["anchor"] == "s0" and default.basis["anchor_flagged"] is False  # today
    for sel in (EnergyAnchored(on_missing_anchor="fail"),
                EnergyAnchored(on_missing_anchor="fail", anchor_by="content"),
                GuardedSelect(key="final_answer", on_missing_anchor="fail")):
        with pytest.raises(MissingAnchor, match="no candidate is flagged"):
            sel.select(without)
        with pytest.raises(MissingAnchor):
            sel.select_or_abstain(without)  # a missing anchor is an error, not an abstention
        assert isinstance(MissingAnchor("x"), SelectorError)
        got = sel.select(pool)
        assert got.chosen_id == "s1" and got.basis["anchor_source"] in ("flag", "content")
        assert got.basis["anchor_ids"][0] == "ref0"
    first = EnergyAnchored(anchor_by="content").select(without)  # explicit 'first' fallback
    assert first.basis["anchor_source"] == "first" and first.basis["anchor_ids"] == ["s0"]
    assert first.basis["anchor_flagged"] is False
    with pytest.raises(ValueError):
        EnergyAnchored(anchor_by="lineage")
    with pytest.raises(ValueError):
        EnergyAnchored(on_missing_anchor="baseline")


def test_anchor_policies_enter_params_identity_and_round_trip():
    base = EnergyAnchored()
    variants = [EnergyAnchored(anchor_by="content"), EnergyAnchored(on_missing_anchor="fail"),
                EnergyAnchored(anchor_by="content", on_missing_anchor="fail"),
                GuardedSelect(anchor_by="content", on_missing_anchor="fail")]
    assert len({base.identity, *(v.identity for v in variants)}) == 5
    assert variants[0].params == {**base.params, "anchor_by": "content"}
    assert variants[1].params == {**base.params, "on_missing_anchor": "fail"}
    assert variants[0].anchor_by == "content" and variants[0].on_missing_anchor == "first"
    assert base.anchor_by == "flag" and variants[1].on_missing_anchor == "fail"
    for sel in variants:
        rebuilt = selector_from_spec(sel.name, sel.params, identity=sel.identity, version=VERSION)
        assert rebuilt == sel and type(rebuilt) is type(sel)
    # an explicitly logged default would not be what the constructor produces: refused
    with pytest.raises(SelectorIdentityMismatch):
        selector_from_spec("energy_anchored", {**base.params, "anchor_by": "flag"})


def test_defaults_reproduce_the_flag_semantics_on_random_pools():
    """EnergyAnchored() must decide exactly as the pre-extension rule (re-implemented here)."""
    rng = random.Random(3)

    def reference(pool, margin, tie_break):
        ordered = sorted(pool, key=lambda c: int(c.id[1:]))
        flagged = [c for c in ordered if c.output.get("anchor") is True]
        anchor = flagged[0] if flagged else ordered[0]
        decision = ordered if tie_break == "lowest_order" else ordered[::-1]
        alts = [c for c in decision if c.id != anchor.id]
        if alts:
            low = min(c.output["energy"] for c in alts)
            best = next(c for c in alts if c.output["energy"] == low)
            if Fraction(low) < Fraction(anchor.output["energy"]) - Fraction(margin):
                return best.id
        return anchor.id

    for _ in range(400):
        k = rng.randint(1, 6)
        flag = rng.choice([None, rng.randrange(k)])
        pool = [Candidate(f"c{i}", {"final_answer": rng.choice("ab"),
                                    "energy": rng.choice([0.1, 0.4, 0.9, 0.9 - 0.5]),
                                    **({"anchor": True} if i == flag else {})}) for i in range(k)]
        margin = rng.choice([0.0, 0.5])
        tie_break = rng.choice(["lowest_order", "highest_order"])
        got = EnergyAnchored(margin=margin, tie_break=tie_break).select(pool)
        assert got.chosen_id == reference(pool, margin, tie_break)
        assert set(got.basis) == {"selector", "identity", "params", "version", "tie_break",
                                  "candidate_ids", "answers", "winner", "selected_from",
                                  "decided_by_tie", "tied", "energies", "anchor", "anchor_flagged",
                                  "anchor_energy", "margin", "best_alternative", "overridden"}


def test_selector_base_contract_is_unchanged_for_custom_subclasses():
    class Last(Selector):
        name = "wp3_last_local"

        def __init__(self, key="final_answer", norm=None, tie_break="lowest_order"):
            super().__init__(key=key, norm=norm, tie_break=tie_break, extra={})

        def _decide(self, ordered, decision_order, answers):
            from jepadag.selectors import _Decision
            return _Decision(ordered[-1], (), {"why": "last"})

    sel = Last()
    assert sel.identity == selector_identity("wp3_last_local", sel.params)
    assert sel.select(POOL).chosen_id == "b4" and sel.select(POOL).basis["why"] == "last"
    assert sel.select_or_abstain(POOL) == sel.select(POOL)
    assert Selector.type_version is None and Selector.code_identity is False

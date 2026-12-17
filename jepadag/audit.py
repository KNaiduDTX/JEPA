"""Dilution audit of recorded merges (operational answer to open question 4).

A *dilution* is a merged run whose merge is wrong although the gold answer was present
among the valid branches.  :func:`classify_dilution` decides, exactly and from the
recorded answers alone (zero model calls), which kind of dilution a run is:

* ``"none"``                  -- not a dilution (gold absent, or the merge is correct);
* ``"normalization_artifact"`` -- grouping the answers judge-consistently (with
  ``judge_equiv``) and re-merging with the same selector would have made the merge
  correct; the dilution is an artifact of the merge's answer partition (checked first);
* ``"tie_break"``             -- gold's vote count equals the largest wrong vote count:
  the declared order tie-break, not the votes, decided against gold;
* ``"strict_plurality"``      -- a wrong answer strictly out-voted gold;
* ``"policy_override"``       -- gold strictly out-voted every wrong answer, yet the merge
  chose a wrong one: the selector's own rule (energies, an anchor, a score margin), not
  the votes, decided.  Plain majority vote never produces it; ``ArgminEnergy``,
  ``EnergyAnchored``, ``GreedyAnchored`` and the like can.

It also reports ``p_correct_under_relabel``: the exact fraction of the distinct
orderings of the valid answers (multiset permutations; equivalently of all ``K!``
orderings, since each distinct ordering stands for the same number of them) under which
the merge picks a correct answer.  It is computed by enumeration, not by formula.

Conventions shared with :mod:`jepadag.selectors`: answers are compared as text
(``Selector.answer_text``: a str itself, otherwise canonical JSON, so ``13`` and
``"13"`` agree); ``norm`` names a registered normalizer; ``judge_equiv(a, b)`` receives
the two answer *texts* (unnormalized) and returns whether they are equivalent.

:func:`classify_s2_failure` is the counterpart for energy-ranking merges (the LLM-S1 /
JEPA-S2 configuration), where a wrong merge is a verifier *ranking* failure rather than a
vote dilution: it reports, exactly from the recorded energies, whether no candidate was
correct, the verifier mis-ranked a correct one, a margin blocked a correct rescue, a
wrong anchor was retained, or the policy abstained.

Standard-library only; imports nothing from jepadag but :mod:`jepadag.selectors`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import factorial
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from .selectors import (
    Abstention,
    ArgminEnergy,
    Candidate,
    EnergyAnchored,
    MajorityVote,
    Selection,
    Selector,
    ThresholdAccept,
    canonical_json,
    get_normalizer,
    order_candidates,
)

__all__ = [
    "DILUTION_KINDS",
    "DilutionClass",
    "classify_dilution",
    "audit_runs",
    "distinct_orderings",
    "count_distinct_orderings",
    "numeric_judge",
    "S2_FAILURE_KINDS",
    "classify_s2_failure",
]

#: Every value :attr:`DilutionClass.kind` can take.
DILUTION_KINDS = ("none", "strict_plurality", "tie_break", "normalization_artifact", "policy_override")

#: Every value the ``kind`` of :func:`classify_s2_failure` can take.
S2_FAILURE_KINDS = ("none", "no_correct", "mis_rank", "margin_blocked", "anchor_retained_wrong",
                    "abstained")

#: Default cap on the number of distinct orderings enumerated per run.
MAX_ORDERINGS = 1_000_000

Judge = Callable[[str, str], bool]


# --------------------------------------------------------------- judge helper


def numeric_judge(a: str, b: str) -> bool:
    """A strict reference judge: equal after stripping whitespace, or both plain decimal
    numbers with exactly equal value (``"18.9" == "18.90"``, ``"1,024" == "1024"``).

    Implemented as equality under the built-in ``"numeric"`` normalizer of
    :mod:`jepadag.selectors`.  No tolerance and no symbolic algebra; supply your
    benchmark's own judge (e.g. a MATH ``is_equiv``) for real audits.
    """
    numeric = get_normalizer("numeric")
    return numeric(a) == numeric(b)


# ------------------------------------------------------- multiset permutations


def count_distinct_orderings(items: Sequence[Any]) -> int:
    """Number of distinct orderings of ``items`` (``K! / prod m_i!``), where items are
    identified by canonical JSON."""
    multiplicities: dict[str, int] = {}
    for item in items:
        key = canonical_json(item)
        multiplicities[key] = multiplicities.get(key, 0) + 1
    count = factorial(len(items))
    for m in multiplicities.values():
        count //= factorial(m)
    return count


def distinct_orderings(classes: Sequence[int]) -> Iterator[tuple[int, ...]]:
    """Yield every distinct permutation of a multiset of integer class labels exactly
    once, in lexicographic order (classic next-permutation on the sorted multiset)."""
    current = sorted(classes)
    n = len(current)
    while True:
        yield tuple(current)
        pivot = n - 2
        while pivot >= 0 and current[pivot] >= current[pivot + 1]:
            pivot -= 1
        if pivot < 0:
            return
        successor = n - 1
        while current[successor] <= current[pivot]:
            successor -= 1
        current[pivot], current[successor] = current[successor], current[pivot]
        current[pivot + 1:] = reversed(current[pivot + 1:])


# ----------------------------------------------------------------- the result


@dataclass(frozen=True)
class DilutionClass:
    """Exact classification of one merged run (see the module docstring for ``kind``).

    Fields:
      ``kind``                    one of :data:`DILUTION_KINDS`;
      ``merged_id`` / ``merged_answer``  chosen branch id and normalized answer (None if
                                  no valid branch);
      ``merge_correct``           whether the merged answer is correct;
      ``gold_present``            whether some valid branch is correct;
      ``gold_count``              largest vote count of an answer group (merge partition)
                                  containing a correct branch (0 if none);
      ``max_wrong_count``         largest vote count of a group with no correct branch;
      ``votes``                   ``(answer, count)`` pairs in first-seen order;
      ``branch_ids`` / ``branch_correct``  valid branch ids and per-branch correctness;
      ``n_valid`` / ``n_excluded`` valid vs excluded (``None``) branches;
      ``p_correct_under_relabel`` exact fraction of distinct orderings whose merge is
                                  correct; ``n_orderings`` how many were enumerated;
      ``decided_by_tie``          the recorded merge's basis flag;
      ``judge_merged_answer`` / ``judge_merge_correct``  the judge-consistent re-merge
                                  (None when no judge was given);
      ``selector_identity``       identity of the selector used.
    """

    kind: str
    merged_id: str | None
    merged_answer: str | None
    merge_correct: bool
    gold_present: bool
    gold_count: int
    max_wrong_count: int
    votes: tuple[tuple[str, int], ...]
    branch_ids: tuple[str, ...]
    branch_correct: tuple[bool, ...]
    n_valid: int
    n_excluded: int
    p_correct_under_relabel: Fraction
    n_orderings: int
    decided_by_tie: bool
    judge_merged_answer: str | None
    judge_merge_correct: bool | None
    selector_identity: str

    @property
    def is_dilution(self) -> bool:
        """True iff ``kind != "none"``."""
        return self.kind != "none"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict (the Fraction rendered as ``"p/q"``)."""
        return {
            "kind": self.kind,
            "merged_id": self.merged_id,
            "merged_answer": self.merged_answer,
            "merge_correct": self.merge_correct,
            "gold_present": self.gold_present,
            "gold_count": self.gold_count,
            "max_wrong_count": self.max_wrong_count,
            "votes": [[answer, count] for answer, count in self.votes],
            "branch_ids": list(self.branch_ids),
            "branch_correct": list(self.branch_correct),
            "n_valid": self.n_valid,
            "n_excluded": self.n_excluded,
            "p_correct_under_relabel": str(self.p_correct_under_relabel),
            "n_orderings": self.n_orderings,
            "decided_by_tie": self.decided_by_tie,
            "judge_merged_answer": self.judge_merged_answer,
            "judge_merge_correct": self.judge_merge_correct,
            "selector_identity": self.selector_identity,
        }


# ------------------------------------------------------------- classification


def _correct_text(selector: Selector, text: str, gold: Any, judge: Judge | None) -> bool:
    """Correctness of one answer text: the judge on texts, else normalized equality."""
    if judge is not None:
        return bool(judge(text, selector.answer_text(gold)))
    return selector.normalize_value(text) == selector.normalize_value(gold)


def _judge_groups(texts: Sequence[str], judge: Judge) -> list[int]:
    """Greedy judge-consistent grouping in branch order: each answer joins the first
    existing group whose representative (first member) it is judge-equivalent to,
    else founds a new group.  Returns the group index of every answer."""
    representatives: list[str] = []
    membership: list[int] = []
    for text in texts:
        for index, rep in enumerate(representatives):
            if judge(rep, text):
                membership.append(index)
                break
        else:
            representatives.append(text)
            membership.append(len(representatives) - 1)
    return membership


def classify_dilution(answers_in_order: Sequence[Any], gold: Any, *, norm: str | None = None,
                      judge_equiv: Judge | None = None, selector: Selector | None = None,
                      max_orderings: int = MAX_ORDERINGS) -> DilutionClass:
    """Classify one merged run exactly.

    ``answers_in_order`` lists the branches in declared order.  Each entry is a plain
    answer value, a full candidate output mapping (which must contain the selector's
    ``key``), or ``None`` for an excluded branch (timed out / invalid; excluded from the
    merge, counted in ``n_excluded``).  Branch ids are ``b0, b1, ...`` by position.

    The merge is ``selector`` (default ``MajorityVote(key="answer", norm=norm)``, i.e.
    lowest-order tie-break); pass ``norm`` *or* a selector, not both.  Correctness of an
    answer is ``judge_equiv(answer_text, gold_text)`` when a judge is given, otherwise
    normalized equality under the selector.  ``gold`` must not be ``None``.  The rule,
    applied in this order:

    1. not (gold present among valid branches and merge wrong)  -> ``"none"``;
    2. a judge is given and re-merging with every answer replaced by its judge-consistent
       group representative (greedy grouping in branch order) is correct
       -> ``"normalization_artifact"``;
    3. gold's count == largest wrong count (over the selector's answer groups)
       -> ``"tie_break"``;
    4. largest wrong count > gold's count -> ``"strict_plurality"``;
    5. otherwise (gold's count > every wrong count) -> ``"policy_override"``.

    Steps 3-5 compare vote counts of the selector's answer groups.  Under majority vote
    only steps 3-4 can occur; for a non-voting selector (e.g. argmin, an anchored rule)
    ``"tie_break"``/``"strict_plurality"`` describe the vote pattern of the diluted run,
    and ``"policy_override"`` marks the dilutions the votes alone would have avoided.

    ``p_correct_under_relabel`` enumerates every distinct ordering of the valid entries
    (raises ``ValueError`` if there are more than ``max_orderings``).
    """
    if selector is not None and norm is not None:
        raise ValueError("pass norm or selector, not both (the selector carries its own norm)")
    if gold is None:
        raise ValueError("gold must not be None")
    merge = selector if selector is not None else MajorityVote(key="answer", norm=norm)
    key = merge.key

    valid: list[Candidate] = []
    n_excluded = 0
    for position, entry in enumerate(answers_in_order):
        if entry is None:
            n_excluded += 1
            continue
        output = dict(entry) if isinstance(entry, Mapping) else {key: entry}
        valid.append(Candidate(f"b{position}", output))

    branch_ids = tuple(c.id for c in valid)
    texts = [merge.answer_text(merge.raw_answer(c.output, c.id)) for c in valid]
    branch_correct = tuple(_correct_text(merge, t, gold, judge_equiv) for t in texts)
    gold_present = any(branch_correct)

    if not valid:
        return DilutionClass("none", None, None, False, False, 0, 0, (), (), (), 0, n_excluded,
                             Fraction(0), 0, False, None, None, merge.identity)

    selection: Selection = merge.select(valid)
    position_of = {c.id: i for i, c in enumerate(valid)}
    merge_correct = branch_correct[position_of[selection.chosen_id]]

    # vote groups of the merge's own partition (normalized answers)
    normalized = [merge.normalize_value(t) for t in texts]
    group_counts: dict[str, int] = {}
    group_correct: dict[str, bool] = {}
    for value, correct in zip(normalized, branch_correct):
        group_counts[value] = group_counts.get(value, 0) + 1
        group_correct[value] = group_correct.get(value, False) or correct
    gold_count = max((n for v, n in group_counts.items() if group_correct[v]), default=0)
    max_wrong = max((n for v, n in group_counts.items() if not group_correct[v]), default=0)

    # judge-consistent re-merge (same selector, answers replaced by group representatives)
    judge_answer: str | None = None
    judge_correct: bool | None = None
    if judge_equiv is not None:
        membership = _judge_groups(texts, judge_equiv)
        representative: dict[int, Any] = {}
        for cand, group in zip(valid, membership):
            representative.setdefault(group, merge.raw_answer(cand.output, cand.id))
        regrouped = [Candidate(c.id, {**c.output, key: representative[g]})
                     for c, g in zip(valid, membership)]
        rejudged = merge.select(regrouped)
        judge_answer = rejudged.basis["winner"]
        rep_text = merge.answer_text(merge.raw_answer(rejudged.output, rejudged.chosen_id))
        judge_correct = _correct_text(merge, rep_text, gold, judge_equiv)

    dilution = gold_present and not merge_correct
    if not dilution:
        kind = "none"
    elif judge_correct:
        kind = "normalization_artifact"
    elif gold_count == max_wrong:
        kind = "tie_break"
    elif max_wrong > gold_count:
        kind = "strict_plurality"
    else:
        kind = "policy_override"

    p_correct, n_orderings = _relabel_probability(merge, valid, branch_correct, max_orderings)
    return DilutionClass(
        kind=kind,
        merged_id=selection.chosen_id,
        merged_answer=selection.basis["winner"],
        merge_correct=merge_correct,
        gold_present=gold_present,
        gold_count=gold_count,
        max_wrong_count=max_wrong,
        votes=tuple(group_counts.items()),
        branch_ids=branch_ids,
        branch_correct=branch_correct,
        n_valid=len(valid),
        n_excluded=n_excluded,
        p_correct_under_relabel=p_correct,
        n_orderings=n_orderings,
        decided_by_tie=selection.decided_by_tie,
        judge_merged_answer=judge_answer,
        judge_merge_correct=judge_correct,
        selector_identity=merge.identity,
    )


def _relabel_probability(merge: Selector, valid: Sequence[Candidate],
                         branch_correct: Sequence[bool], max_orderings: int) -> tuple[Fraction, int]:
    """Exact fraction of distinct orderings of the valid outputs whose merge is correct.

    Outputs are identified by canonical JSON; each distinct ordering assigns them to
    positions ``r0, r1, ...`` (declared order = position) and is merged once.
    """
    class_of: dict[str, int] = {}
    class_output: list[dict[str, Any]] = []
    class_correct: list[bool] = []
    labels: list[int] = []
    for cand, correct in zip(valid, branch_correct):
        ident = canonical_json(cand.output)
        if ident not in class_of:
            class_of[ident] = len(class_output)
            class_output.append(cand.output)
            class_correct.append(correct)
        labels.append(class_of[ident])
    total = count_distinct_orderings([class_output[label] for label in labels])
    if total > max_orderings:
        raise ValueError(f"{total} distinct orderings exceed max_orderings={max_orderings}")
    position_ids = [f"r{position}" for position in range(len(labels))]
    position_of = {cid: position for position, cid in enumerate(position_ids)}
    correct_count = 0
    enumerated = 0
    for ordering in distinct_orderings(labels):
        candidates = [Candidate(position_ids[position], class_output[label])
                      for position, label in enumerate(ordering)]
        chosen = merge.select(candidates).chosen_id
        correct_count += class_correct[ordering[position_of[chosen]]]
        enumerated += 1
    if enumerated != total:
        raise RuntimeError(f"enumerated {enumerated} orderings, expected {total}")
    return Fraction(correct_count, enumerated), enumerated


# ------------------------------------------------------------------- batch audit


def audit_runs(runs: Iterable[Any], *, norm: str | None = None, judge_equiv: Judge | None = None,
               selector: Selector | None = None,
               max_orderings: int = MAX_ORDERINGS) -> dict[str, Any]:
    """Summarize many runs.

    Each run is a :class:`DilutionClass` (used as is), a mapping with ``"answers"`` and
    ``"gold"``, or an ``(answers, gold)`` pair; raw runs are classified with
    :func:`classify_dilution` using the given ``norm``/``judge_equiv``/``selector``.

    Returns exact counts: ``runs``, one count per kind in :data:`DILUTION_KINDS`,
    ``dilutions`` (all non-``none``), ``gold_present``, ``merge_correct``,
    ``decided_by_tie``, ``tie_share`` (``tie_break / dilutions`` as a Fraction, ``None``
    when there are no dilutions) and ``expected_rescued_under_relabel`` (sum of
    ``p_correct_under_relabel`` over dilutions: the expected number of dilutions a
    uniformly random relabelling of branch positions would have turned correct).
    """
    counts = {kind: 0 for kind in DILUTION_KINDS}
    summary: dict[str, Any] = {"runs": 0, "gold_present": 0, "merge_correct": 0,
                               "decided_by_tie": 0}
    rescued = Fraction(0)
    for index, run in enumerate(runs):
        if isinstance(run, DilutionClass):
            result = run
        else:
            if isinstance(run, Mapping):
                try:
                    answers, gold = run["answers"], run["gold"]
                except KeyError:
                    raise ValueError(f"run {index} mapping needs 'answers' and 'gold'") from None
            else:
                try:
                    answers, gold = run
                except (TypeError, ValueError):
                    raise TypeError(f"run {index} must be a DilutionClass, a mapping or an "
                                    f"(answers, gold) pair") from None
            result = classify_dilution(answers, gold, norm=norm, judge_equiv=judge_equiv,
                                       selector=selector, max_orderings=max_orderings)
        summary["runs"] += 1
        counts[result.kind] += 1
        summary["gold_present"] += int(result.gold_present)
        summary["merge_correct"] += int(result.merge_correct)
        summary["decided_by_tie"] += int(result.decided_by_tie)
        if result.is_dilution:
            rescued += result.p_correct_under_relabel
    dilutions = sum(n for kind, n in counts.items() if kind != "none")
    summary.update(counts)
    summary["dilutions"] = dilutions
    summary["tie_share"] = Fraction(counts["tie_break"], dilutions) if dilutions else None
    summary["expected_rescued_under_relabel"] = rescued
    return summary


# ------------------------------------------------------------- S2 failure taxonomy


def classify_s2_failure(candidates: Iterable[Candidate], selector: Selector, gold: Any, *,
                        judge: Judge | None = None) -> dict[str, Any]:
    """Classify one energy-ranked merge exactly, from the recorded candidates alone.

    Supported selectors: :class:`~jepadag.selectors.ArgminEnergy`,
    :class:`~jepadag.selectors.EnergyAnchored` (and subclasses) and
    :class:`~jepadag.selectors.ThresholdAccept`; any other selector raises ``ValueError``.
    A candidate is *correct* iff ``judge(answer_text, gold_text)`` when a judge is given,
    else iff its normalized answer equals normalized ``gold`` under ``selector``.
    ``gold`` must not be ``None``.  The selector is re-evaluated on the pool (zero model
    calls); malformed pools raise as they would in the merge.

    ``kind`` (one of :data:`S2_FAILURE_KINDS`), decided in this order:

    1. ``"abstained"``  -- the selector abstained (``gold_present`` says whether a correct
       candidate was available);
    2. ``"none"``       -- the selected candidate is correct;
    3. ``"no_correct"`` -- no candidate is correct (the proposers failed, not the verifier);
    4. for an anchored selector that kept its anchor (the anchor is wrong here):
       ``"margin_blocked"`` if the best alternative is correct and has strictly lower
       energy than the anchor, i.e. the same pool with ``margin = 0`` would have selected
       a correct candidate and only the margin test ``E_alt < E_anchor - margin`` (exact
       rational arithmetic) stopped it; otherwise ``"anchor_retained_wrong"``;
       for :class:`ThresholdAccept` whose ``"anchor"`` fallback chose a wrong anchor:
       ``"anchor_retained_wrong"``;
    5. ``"mis_rank"``   -- otherwise: a wrong candidate was selected on its energy although
       a correct one was in the pool (the verifier ranked a wrong candidate first, or an
       anchored override replaced the anchor by a wrong alternative; ``anchor_correct``
       tells whether that anchor was correct).

    The returned dict is JSON-safe: ``kind``, ``selector`` (name), ``selector_identity``,
    ``n_candidates``, ``selected_id`` (None when abstained), ``selected_correct``,
    ``gold_present``, ``correct_ids`` (declared order), ``energies``,
    ``ranking`` (all ids by (energy, decision order): the order the selector's energy
    comparisons induce), ``best_correct_id`` / ``best_correct_rank`` (1-based position in
    ``ranking`` of the best-ranked correct candidate) / ``best_correct_energy`` (all None
    when no candidate is correct), ``selected_rank``, and -- for anchored selectors --
    ``anchor``, ``anchor_correct``, ``anchor_energy``, ``margin``, ``overridden``,
    ``best_alternative``, ``margin_test`` (``{"lhs": E_alt, "threshold": "p/q"}`` with the
    exact threshold ``E_anchor - margin``, or None without alternatives); for
    :class:`ThresholdAccept` -- ``tau``, ``accepted``, ``fallback``, ``fallback_used``.
    """
    if not isinstance(selector, (ArgminEnergy, EnergyAnchored, ThresholdAccept)):
        raise ValueError(f"classify_s2_failure supports ArgminEnergy, EnergyAnchored and "
                         f"ThresholdAccept, not {type(selector).__name__}")
    if gold is None:
        raise ValueError("gold must not be None")
    ordered = order_candidates(candidates)
    outcome = selector.select_or_abstain(ordered)
    basis = outcome.basis
    energies: dict[str, float] = dict(basis["energies"])
    correct = {c.id: _correct_text(selector, selector.answer_text(
        selector.raw_answer(c.output, c.id)), gold, judge) for c in ordered}
    correct_ids = [c.id for c in ordered if correct[c.id]]
    decision = [c.id for c in (ordered if selector.tie_break == "lowest_order" else ordered[::-1])]
    place = {cid: index for index, cid in enumerate(decision)}
    ranking = sorted(decision, key=lambda cid: (energies[cid], place[cid]))
    rank_of = {cid: index + 1 for index, cid in enumerate(ranking)}
    best_correct = min(correct_ids, key=rank_of.__getitem__) if correct_ids else None

    abstained = isinstance(outcome, Abstention)
    selected = None if abstained else outcome.chosen_id
    report: dict[str, Any] = {
        "kind": "none",
        "selector": selector.name,
        "selector_identity": selector.identity,
        "n_candidates": len(ordered),
        "selected_id": selected,
        "selected_correct": bool(selected is not None and correct[selected]),
        "selected_rank": None if selected is None else rank_of[selected],
        "gold_present": bool(correct_ids),
        "correct_ids": correct_ids,
        "energies": energies,
        "ranking": ranking,
        "best_correct_id": best_correct,
        "best_correct_rank": None if best_correct is None else rank_of[best_correct],
        "best_correct_energy": None if best_correct is None else energies[best_correct],
    }
    anchored = isinstance(selector, EnergyAnchored)
    kept_anchor = False
    margin_free_rescue = False
    if anchored:
        anchor, best_alt = basis["anchor"], basis["best_alternative"]
        threshold = Fraction(basis["anchor_energy"]) - Fraction(basis["margin"])
        report.update({
            "anchor": anchor,
            "anchor_correct": correct[anchor],
            "anchor_energy": basis["anchor_energy"],
            "margin": basis["margin"],
            "overridden": basis["overridden"],
            "best_alternative": best_alt,
            "margin_test": None if best_alt is None else
            {"lhs": energies[best_alt], "threshold": str(threshold)},
        })
        kept_anchor = not basis["overridden"]
        margin_free_rescue = (best_alt is not None and correct[best_alt]
                              and Fraction(energies[best_alt]) < Fraction(basis["anchor_energy"]))
    elif isinstance(selector, ThresholdAccept):
        report.update({"tau": basis["tau"], "accepted": basis["accepted"],
                       "fallback": basis["fallback"], "fallback_used": basis["fallback_used"]})
        kept_anchor = (not abstained and basis["fallback"] == "anchor" and basis["fallback_used"])

    if abstained:
        report["kind"] = "abstained"
        report["reason"] = outcome.reason
    elif report["selected_correct"]:
        report["kind"] = "none"
    elif not correct_ids:
        report["kind"] = "no_correct"
    elif kept_anchor:
        report["kind"] = "margin_blocked" if margin_free_rescue else "anchor_retained_wrong"
    else:
        report["kind"] = "mis_rank"
    return report

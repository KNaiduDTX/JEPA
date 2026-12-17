"""LLM-System-1 / JEPA-System-2 hybrids on the jepadag substrate (invariants J6, J7).

A hybrid run is an ordinary jepadag graph::

    prop_00 .. prop_{K-1}   (System 1: proposers, e.g. an LLM; one recorded activity each)
    wm_00   .. wm_{K-1}     (System 2: verifiers, e.g. a JEPA energy; one recorded activity each)
    phi                     (a pure merge: validity filter, then a selector with identity)

:func:`build_s1s2` writes that graph.  With ``per_lineage=True`` (the default) verifier
``wm_i`` reads only proposal ``i``, so ``desc(prop_i) = {wm_i, phi}`` and removing or
resampling one proposal re-executes only its own verifier: Shapley over proposals stays a
zero-model-call computation.  ``per_lineage=False`` wires every verifier to *every*
proposal -- the dependency structure of a batched verifier -- so every verifier is a
descendant of every proposal and counterfactuals re-execute all of them.

The phi node (J7 then J6)
  :class:`PhiExecutor` first applies an explicit, logged :class:`ValidityFilter` to its
  inputs: a contributor is valid iff it completed (no failed-input record: not failed,
  timed out, removed or blocked -- a blocked input carries its root cause's reason, e.g.
  ``"removed"`` or ``"timed_out"``), its output is canonical (J1), its required fields
  (always including the selector's answer key) are present and not ``None``, its finite
  fields are finite numbers, and it is not flagged as timed out (by default the
  ``"timed_out": True`` flag :class:`ProposerExecutor` passes through).  Excluded ids and their reasons go into the phi's output, so attribution
  can report ``n_valid`` / ``n_excluded`` (the selection effect).  A quorum ``min_valid``
  (default 1, may be < K) is enforced fail-closed.  Then the selector (J6) chooses among
  the valid candidates.  The phi output records the selector descriptor (name, canonical
  params, version, identity, declared tie-break) and the full selection basis (ordered
  candidate ids, votes or energies, ``decided_by_tie``).  Every failure of the merge is a
  :class:`PhiError` (a :class:`~jepadag.runner.TerminalError`, never retried: a pure
  function cannot succeed on retry).

Re-evaluation and attribution (zero executor calls)
  :class:`PhiView` folds a stored run (hash chain and strict replay verified), resolves
  the selector *by identity* (from a :class:`~jepadag.selectors.SelectorRegistry`, or by
  rebuilding it from its logged name/params and checking the identity), rebuilds the
  logged validity filter, and re-evaluates the phi over any coalition of its inputs
  without calling any executor.  Loading refuses (:class:`PhiReplayMismatch`) when the
  full-coalition re-evaluation does not reproduce the logged phi settlement byte for
  byte.  :func:`reevaluate_phi`, :func:`phi_game` (the exact merge game over the valid
  contributors) and :func:`verifier_ledger` (the verifier as a Shapley player, its help/
  hurt ``delta_V`` and LOO) are built on it.

Executors
  :class:`ProposerExecutor` and :class:`VerifierExecutor` wrap plain callables into
  jepadag executors whose only nondeterministic step is one content-addressed activity
  (``ctx.record``).  The callable receives exactly the activity request, so a pinned
  result is always valid for the request it answers.  The verifier carries a checkpoint
  fingerprint (a changed checkpoint under a counterfactual pin refuses instead of silently
  re-scoring) and fails closed on a non-finite energy without recording anything.

Standard library only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Iterable, Mapping, Sequence

from .activities import Context, is_failed_input
from .attribution import Game, check_axioms, verifier_player_game
from .canonical import SerializationError, canonical_dumps, decode, to_canonical
from .graph import Graph, NodeSpec, NodeState, split_id
from .log import EventLog
from .runner import TerminalError, load_run, verify_run
from .selectors import (
    Candidate,
    EmptyCandidates,
    Selection,
    Selector,
    SelectorError,
    SelectorIdentityMismatch,
    SelectorRegistry,
    UnknownSelector,
    natural_key,
    selector_from_spec,
)

__all__ = [
    "PHI_RESERVED_KEYS",
    "PhiError",
    "PhiReplayMismatch",
    "ValidityFilter",
    "ValidityReport",
    "PhiEvaluation",
    "PhiExecutor",
    "ProposerExecutor",
    "VerifierExecutor",
    "NonFiniteEnergy",
    "build_s1s2",
    "PhiView",
    "PhiGame",
    "reevaluate_phi",
    "phi_game",
    "verifier_ledger",
]

#: Top-level keys of a :class:`PhiExecutor` output besides the selector's answer key.
PHI_RESERVED_KEYS = ("selected_from", "selected_output", "phi")


# =============================================================================== errors


class PhiError(TerminalError):
    """A phi merge failed closed.  ``reason`` is one of ``"quorum_not_met"``,
    ``"malformed_candidate"``, ``"no_candidates"``, ``"selector_mismatch"``,
    ``"validity_mismatch"`` or ``"min_valid_mismatch"``.  Subclasses
    :class:`~jepadag.runner.TerminalError`, so the runner never retries it."""

    def __init__(self, message: str, *, reason: str) -> None:
        super().__init__(message, reason=reason)


class PhiReplayMismatch(RuntimeError):
    """Re-evaluating a stored phi over its full input set did not reproduce the logged
    settlement (different output bytes, or a different failure).  The selector, validity
    filter or inputs are not what produced the log; re-evaluation is refused."""


class NonFiniteEnergy(ValueError):
    """A verifier energy function returned a non-finite or non-numeric value."""


# ======================================================================== validity (J7)


def _field_tuple(values: Any, what: str) -> tuple[str, ...]:
    if isinstance(values, str):
        raise TypeError(f"{what} must be a sequence of field names, not a str")
    out = tuple(values)
    for name in out:
        if not isinstance(name, str) or not name:
            raise TypeError(f"{what} entries must be non-empty str, got {name!r}")
    if len(set(out)) != len(out):
        raise ValueError(f"duplicate entries in {what}: {out}")
    return out


@dataclass(frozen=True)
class ValidityReport:
    """Which phi inputs are valid contributors, and why the others were excluded.

    ``inputs`` -- the input ids seen, in declared order; ``valid`` -- the valid ids in
    natural order (the candidate order of every selector); ``excluded`` -- ``{id: reason}``
    in declared order.  Reasons are the failed-input reason for unsettled inputs
    (``"failed"``, ``"timed_out"``, ``"removed"`` or an executor's
    :class:`~jepadag.runner.TerminalError` reason code; for a blocked input, the reason of
    the failed or removed node that blocked it) or one of ``"timed_out"``,
    ``"not_an_object"``, ``"not_canonical"``, ``"missing:<field>"``,
    ``"non_numeric:<field>"``, ``"non_finite:<field>"``.
    """

    inputs: tuple[str, ...]
    valid: tuple[str, ...]
    excluded: Mapping[str, str]

    @property
    def n_valid(self) -> int:
        """Number of valid contributors."""
        return len(self.valid)

    @property
    def n_excluded(self) -> int:
        """Number of excluded inputs."""
        return len(self.excluded)

    def to_dict(self) -> dict:
        """Canonical record logged in the phi output (``phi.validity``)."""
        return {
            "inputs": list(self.inputs),
            "valid": list(self.valid),
            "excluded": dict(self.excluded),
            "n_valid": self.n_valid,
            "n_excluded": self.n_excluded,
        }


@dataclass(frozen=True)
class ValidityFilter:
    """The explicit, logged contributor predicate of a phi node (J7).

    A completed input output is valid iff, in this order of checks:

    1. it is a JSON object (``"not_an_object"``);
    2. ``timeout_field`` is ``None`` or ``output[timeout_field] is not True``
       (``"timed_out"``);
    3. every ``required_fields`` entry is present and not ``None``
       (``"missing:<field>"``);
    4. every ``finite_fields`` entry is present (``"missing:<field>"``), an ``int`` or
       ``float`` but not a ``bool`` (``"non_numeric:<field>"``) and finite
       (``"non_finite:<field>"``);
    5. it is canonically serializable (J1, ``"not_canonical"``).

    An unsettled input (a failed-input record: failed, timed out, removed by a
    counterfactual, or blocked) is always excluded with its recorded reason.  The filter
    is pure data: :meth:`to_dict` / :meth:`from_dict` round-trip it through the log.
    :class:`PhiExecutor` extends every filter it applies with the selector's answer key
    (:meth:`requiring`) and, when no filter is given, uses
    ``ValidityFilter(required_fields=(key,), timeout_field="timed_out")``.
    """

    required_fields: tuple[str, ...] = ()
    finite_fields: tuple[str, ...] = ()
    timeout_field: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "required_fields", _field_tuple(self.required_fields, "required_fields"))
        object.__setattr__(self, "finite_fields", _field_tuple(self.finite_fields, "finite_fields"))
        if self.timeout_field is not None and (not isinstance(self.timeout_field, str) or not self.timeout_field):
            raise TypeError("timeout_field must be a non-empty str or None")

    def check(self, output: Any) -> str | None:
        """Return ``None`` if ``output`` (a completed contributor's output) is valid,
        otherwise the exclusion reason (see the class docstring).  Pure."""
        if is_failed_input(output):
            return str(output.get("reason") or output.get("state") or "failed")
        if not isinstance(output, Mapping):
            return "not_an_object"
        if self.timeout_field is not None and output.get(self.timeout_field) is True:
            return "timed_out"
        for name in self.required_fields:
            if output.get(name) is None:
                return f"missing:{name}"
        for name in self.finite_fields:
            if name not in output or output[name] is None:
                return f"missing:{name}"
            value = output[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return f"non_numeric:{name}"
            if not math.isfinite(float(value)):
                return f"non_finite:{name}"
        try:
            to_canonical(dict(output))
        except SerializationError:
            return "not_canonical"
        return None

    def partition(self, inputs: Mapping[str, Any]) -> ValidityReport:
        """Split ``inputs`` (``{input_id: output or failed-input record}`` in declared
        order) into valid ids (natural order) and excluded ids with reasons."""
        valid: list[str] = []
        excluded: dict[str, str] = {}
        for cid, output in inputs.items():
            reason = self.check(output)
            if reason is None:
                valid.append(cid)
            else:
                excluded[cid] = reason
        return ValidityReport(tuple(inputs), tuple(sorted(valid, key=natural_key)), excluded)

    def requiring(self, *fields: str) -> "ValidityFilter":
        """Return this filter with ``fields`` prepended to ``required_fields`` (those not
        already required; order otherwise kept).  Returns ``self`` when nothing is added."""
        extra = tuple(f for f in dict.fromkeys(_field_tuple(fields, "fields")) if f not in self.required_fields)
        if not extra:
            return self
        return ValidityFilter(extra + self.required_fields, self.finite_fields, self.timeout_field)

    def to_dict(self) -> dict:
        """Canonical descriptor (logged in phi params and output)."""
        return {
            "required_fields": list(self.required_fields),
            "finite_fields": list(self.finite_fields),
            "timeout_field": self.timeout_field,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ValidityFilter":
        """Rebuild a filter from :meth:`to_dict`; unknown or missing keys raise ``ValueError``."""
        if not isinstance(data, Mapping):
            raise TypeError("validity descriptor must be a mapping")
        expected = {"required_fields", "finite_fields", "timeout_field"}
        if set(data) != expected:
            raise ValueError(f"validity descriptor keys {sorted(data)} != {sorted(expected)}")
        return cls(
            required_fields=tuple(data["required_fields"]),
            finite_fields=tuple(data["finite_fields"]),
            timeout_field=data["timeout_field"],
        )


# =========================================================================== phi (J6)


@dataclass(frozen=True)
class PhiEvaluation:
    """One phi evaluation: the selector's :class:`~jepadag.selectors.Selection`, the
    :class:`ValidityReport` it was applied after, and the phi node output built from them."""

    selection: Selection
    validity: ValidityReport
    output: dict


class PhiExecutor:
    """A pure phi-merge executor: validity filter (J7), quorum, then a selector (J6).

    ``executor(ctx) -> dict`` with output::

        {<selector.key>: raw answer of the chosen candidate,
         "selected_from": chosen input id,
         "selected_output": the chosen candidate's output,
         "phi": {"selector": selector.describe(),        # name, params, version, identity, tie_break
                 "basis": selection.basis,               # ordered candidate ids, votes/energies, decided_by_tie
                 "validity": {"filter", "min_valid", "inputs", "valid", "excluded",
                              "n_valid", "n_excluded"}}}

    Contract:
      * The validity filter applied (and logged) is ``validity`` extended to require the
        selector's answer key (a contributor without an answer is excluded as
        ``"missing:<key>"``, never failing the whole merge); with ``validity=None`` it is
        ``ValidityFilter(required_fields=(key,), timeout_field="timed_out")``, which also
        excludes the ``{"timed_out": True}`` outputs :class:`ProposerExecutor` accepts.
      * Candidates are the valid inputs in natural id order; the selector's declared
        tie-break decides ties.
      * Fewer than ``min_valid`` (>= 1) valid contributors, a selector error
        (``MalformedCandidate``/``EmptyCandidates``), or node params that declare a
        different selector, validity filter or quorum than this executor raise
        :class:`PhiError` (terminal, never retried).
      * Pure: the output depends only on the inputs, so counterfactual replay and
        offline re-evaluation reproduce it byte for byte.

    Declare the phi node with ``allow_failed_inputs=True`` (as :func:`build_s1s2` does) so
    that failed, timed-out or removed contributors reach the validity filter instead of
    blocking the merge; put :attr:`node_params` into the node's params so the policy is
    logged (and checked) before the merge runs.
    """

    def __init__(self, selector: Selector, validity: ValidityFilter | None = None, *, min_valid: int = 1) -> None:
        if not isinstance(selector, Selector):
            raise TypeError(f"selector must be a Selector, got {type(selector).__name__}")
        if validity is None:
            validity = ValidityFilter(required_fields=(selector.key,), timeout_field="timed_out")
        if not isinstance(validity, ValidityFilter):
            raise TypeError("validity must be a ValidityFilter")
        validity = validity.requiring(selector.key)
        if type(min_valid) is not int or min_valid < 1:
            raise ValueError("min_valid must be an int >= 1")
        if selector.key in PHI_RESERVED_KEYS:
            raise ValueError(f"selector key {selector.key!r} collides with a reserved phi output key")
        self.selector = selector
        self.validity = validity
        self.min_valid = min_valid

    @property
    def node_params(self) -> dict:
        """The canonical policy descriptor to log in the phi node's params:
        ``{"selector": ..., "validity": ..., "min_valid": ...}``."""
        return {
            "selector": self.selector.describe(),
            "validity": self.validity.to_dict(),
            "min_valid": self.min_valid,
        }

    def __repr__(self) -> str:
        return f"PhiExecutor({self.selector!r}, {self.validity!r}, min_valid={self.min_valid})"

    def evaluate(self, inputs: Mapping[str, Any]) -> PhiEvaluation:
        """Apply the validity filter, the quorum and the selector to ``inputs``
        (``{input_id: output or failed-input record}``).  Pure; raises :class:`PhiError`."""
        report = self.validity.partition(inputs)
        if report.n_valid < self.min_valid:
            raise PhiError(
                f"phi has {report.n_valid} valid contributor(s), quorum is {self.min_valid}; "
                f"excluded: {dict(report.excluded)}",
                reason="quorum_not_met",
            )
        candidates = [Candidate(cid, dict(inputs[cid])) for cid in report.valid]
        try:
            selection = self.selector.select(candidates)
            answer = self.selector.raw_answer(selection.output, selection.chosen_id)
        except EmptyCandidates as exc:
            raise PhiError(f"phi has no candidates: {exc}", reason="no_candidates") from exc
        except SelectorError as exc:
            raise PhiError(f"phi candidate rejected by the selector: {exc}", reason="malformed_candidate") from exc
        output = {
            self.selector.key: answer,
            "selected_from": selection.chosen_id,
            "selected_output": dict(selection.output),
            "phi": {
                "selector": self.selector.describe(),
                "basis": selection.basis,
                "validity": {"filter": self.validity.to_dict(), "min_valid": self.min_valid, **report.to_dict()},
            },
        }
        return PhiEvaluation(selection, report, output)

    def merge(self, inputs: Mapping[str, Any]) -> dict:
        """Return the phi output for ``inputs`` (see :meth:`evaluate`)."""
        return self.evaluate(inputs).output

    def check_params(self, params: Mapping[str, Any], node_id: str = "?") -> None:
        """Refuse (``PhiError``) when ``params`` declare a different selector, validity
        filter or quorum than this executor.  Absent declarations are not checked."""
        expected = self.node_params
        for name in ("selector", "validity", "min_valid"):
            if name in params and canonical_dumps(params[name]) != canonical_dumps(expected[name]):
                raise PhiError(
                    f"phi node {node_id} declares {name} {params[name]!r}, but the executor applies "
                    f"{expected[name]!r}",
                    reason=f"{name}_mismatch",
                )

    def __call__(self, ctx: Context) -> dict:
        """Executor entry point: check the declared policy, then :meth:`merge` the inputs."""
        self.check_params(ctx.params, ctx.node_id)
        return self.merge(ctx.inputs)


# ============================================================================ executors


def _check_kind_label(kind: Any, what: str) -> str:
    if not isinstance(kind, str) or not kind:
        raise ValueError(f"{what} must be a non-empty str")
    return kind


def _check_cost(cost: Any) -> float:
    if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(float(cost)) or cost < 0:
        raise ValueError("cost must be a finite number >= 0")
    return float(cost)


class ProposerExecutor:
    """A System-1 proposer executor around ``propose_fn(request) -> answer``.

    The request is ``{"key": ctx.key, "params": ctx.params}`` and is recorded as one
    content-addressed activity of kind ``activity_kind`` with ``fingerprint`` and
    ``cost`` (billed only when fresh).  ``propose_fn`` sees exactly the request, so a replay
    or counterfactual pin is always valid.  If it returns a mapping, that mapping is the
    output and must contain ``answer_field`` or be flagged ``"timed_out": True`` (else
    :class:`~jepadag.runner.TerminalError` with reason ``"malformed_proposal"``); a
    timed-out output is excluded at the phi by the default filter (reason
    ``"timed_out"``) or, under a filter without ``timeout_field``, as
    ``"missing:<answer_field>"``.  Otherwise the output is ``{answer_field: answer}``.  When the node's params carry ``"anchor": True`` the output
    is flagged ``"anchor": True`` (read by anchored selectors).
    """

    def __init__(
        self,
        propose_fn: Callable[[dict], Any],
        *,
        answer_field: str = "final_answer",
        activity_kind: str = "proposal",
        fingerprint: Any = None,
        cost: float = 0.0,
    ) -> None:
        if not callable(propose_fn):
            raise TypeError("propose_fn must be callable")
        self.propose_fn = propose_fn
        self.answer_field = _check_kind_label(answer_field, "answer_field")
        self.activity_kind = _check_kind_label(activity_kind, "activity_kind")
        self.fingerprint = None if fingerprint is None else to_canonical(fingerprint)
        self.cost = _check_cost(cost)

    def request(self, ctx: Context) -> dict:
        """The activity request for one execution (also what ``propose_fn`` receives)."""
        return {"key": ctx.key, "params": ctx.params}

    def __call__(self, ctx: Context) -> dict:
        """Record (or replay) one proposal and return the proposer output."""
        request = self.request(ctx)
        result = ctx.record(
            self.activity_kind, request, lambda: self.propose_fn(request),
            fingerprint=self.fingerprint, cost=self.cost,
        )
        if isinstance(result, Mapping):
            output = dict(result)
            if output.get(self.answer_field) is None and output.get("timed_out") is not True:
                raise TerminalError(
                    f"proposal for {ctx.node_id} has no {self.answer_field!r}", reason="malformed_proposal"
                )
        else:
            output = {self.answer_field: result}
        if ctx.params.get("anchor") is True:
            output["anchor"] = True
        return output


class VerifierExecutor:
    """A System-2 verifier executor around ``energy_fn(request) -> float``.

    The verifier reads one proposal: its only input (per-lineage wiring) or, with several
    inputs, the input whose key equals ``ctx.params["proposal"]``.  The request is
    ``{"plan": proposal[answer_field], "params": ctx.params}`` (never anything else, so a
    pin is valid exactly for what it scored), recorded as one activity of kind
    ``activity_kind`` with fingerprint ``{"checkpoint": checkpoint, **fingerprint}``.  The
    output is the proposal plus ``energy_field`` (and ``score_field = -energy`` when
    ``score_field`` is set -- this *leaks* the verifier into score-reading fallbacks, see
    the verifier-player game).

    Fail-closed: a non-finite, boolean or non-numeric energy raises
    :class:`~jepadag.runner.TerminalError` (reason ``"non_finite_energy"``) before anything
    is recorded, so the node is never retried and no activity is logged.  A changed
    ``checkpoint`` changes the content address: under a counterfactual pin the request is
    unpinned and the counterfactual refuses instead of silently re-scoring.
    """

    def __init__(
        self,
        energy_fn: Callable[[dict], Any],
        *,
        checkpoint: str,
        answer_field: str = "final_answer",
        energy_field: str = "energy",
        score_field: str | None = None,
        activity_kind: str = "wm_energy",
        fingerprint: Mapping[str, Any] | None = None,
        cost: float = 0.0,
    ) -> None:
        if not callable(energy_fn):
            raise TypeError("energy_fn must be callable")
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError("checkpoint must be a non-empty str (e.g. a state_dict sha256)")
        self.energy_fn = energy_fn
        self.checkpoint = checkpoint
        self.answer_field = _check_kind_label(answer_field, "answer_field")
        self.energy_field = _check_kind_label(energy_field, "energy_field")
        if score_field is not None:
            _check_kind_label(score_field, "score_field")
            if score_field == energy_field:
                raise ValueError("score_field must differ from energy_field")
        self.score_field = score_field
        self.activity_kind = _check_kind_label(activity_kind, "activity_kind")
        extra = dict(fingerprint or {})
        if "checkpoint" in extra:
            raise ValueError("pass the checkpoint via checkpoint=, not inside fingerprint")
        self.fingerprint = to_canonical({"checkpoint": checkpoint, **extra})
        self.cost = _check_cost(cost)

    def proposal(self, ctx: Context) -> tuple[str, dict]:
        """Return ``(input_id, proposal_output)`` of the proposal this node scores."""
        inputs = ctx.inputs
        if len(inputs) == 1:
            ((pid, prop),) = inputs.items()
        else:
            wanted = ctx.params.get("proposal")
            matches = [(i, o) for i, o in inputs.items() if split_id(i)[0] == wanted]
            if len(matches) != 1:
                raise TerminalError(
                    f"verifier {ctx.node_id} cannot identify its proposal (params.proposal={wanted!r})",
                    reason="no_proposal",
                )
            ((pid, prop),) = matches
        if not isinstance(prop, dict) or prop.get(self.answer_field) is None:
            raise TerminalError(f"proposal {pid} has no {self.answer_field!r}", reason="malformed_proposal")
        return pid, prop

    def request(self, ctx: Context) -> dict:
        """The activity request for one execution (also what ``energy_fn`` receives)."""
        _, prop = self.proposal(ctx)
        return {"plan": prop[self.answer_field], "params": ctx.params}

    def _energy(self, request: dict) -> float:
        value = self.energy_fn(request)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise NonFiniteEnergy(f"energy must be a number, got {value!r}")
        value = float(value)
        if not math.isfinite(value):
            raise NonFiniteEnergy(f"non-finite energy {value!r}")
        return value

    def __call__(self, ctx: Context) -> dict:
        """Score the proposal (recorded or replayed) and return it with its energy."""
        _, prop = self.proposal(ctx)
        request = {"plan": prop[self.answer_field], "params": ctx.params}
        try:
            energy = ctx.record(
                self.activity_kind, request, lambda: self._energy(request),
                fingerprint=self.fingerprint, cost=self.cost,
            )
        except NonFiniteEnergy as exc:
            raise TerminalError(f"verifier {ctx.node_id}: {exc}", reason="non_finite_energy") from exc
        output = dict(prop)
        output[self.energy_field] = energy
        if self.score_field is not None:
            output[self.score_field] = -energy
        return output


# ========================================================================= graph builder


def build_s1s2(
    k: int,
    *,
    proposer_kind: str,
    verifier_kind: str | None,
    selector: Selector | PhiExecutor,
    anchor_index: int | None = 0,
    per_lineage: bool = True,
    validity: ValidityFilter | None = None,
    min_valid: int = 1,
    params: Mapping[str, Any] | None = None,
    phi_kind: str = "phi",
) -> list[NodeSpec]:
    """Return the node specs of a K-branch System-1 / System-2 run.

    * ``prop_00 .. prop_{K-1}`` (zero-padded to ``max(2, len(str(K-1)))`` digits, so
      lexicographic and natural order agree) of kind ``proposer_kind`` with params
      ``{**params, "index": i, "anchor": i == anchor_index}``;
    * ``wm_00 .. wm_{K-1}`` of kind ``verifier_kind`` with params
      ``{**params, "index": i, "proposal": "prop_i"}``; input = ``prop_i`` when
      ``per_lineage`` (exact regime), every proposal otherwise (batched-verifier
      dependency structure); omitted when ``verifier_kind`` is ``None`` (pure
      self-consistency);
    * ``phi`` of kind ``phi_kind`` over the verifiers (or proposals), with
      ``allow_failed_inputs=True`` and params = the policy descriptor of
      ``PhiExecutor(selector, validity, min_valid=min_valid)``.  ``selector`` may also be a
      :class:`PhiExecutor`, whose descriptor is used (``validity``/``min_valid`` must then
      be left at their defaults).

    Register a :class:`PhiExecutor` with the same selector, filter and quorum under
    ``phi_kind``; any other policy is refused at execution time (J6).
    """
    if type(k) is not int or k < 1:
        raise ValueError("k must be an int >= 1")
    _check_kind_label(proposer_kind, "proposer_kind")
    _check_kind_label(phi_kind, "phi_kind")
    if verifier_kind is not None:
        _check_kind_label(verifier_kind, "verifier_kind")
    if anchor_index is not None and (type(anchor_index) is not int or not 0 <= anchor_index < k):
        raise ValueError(f"anchor_index must be None or an int in [0, {k})")
    if type(per_lineage) is not bool:
        raise TypeError("per_lineage must be a bool")
    if isinstance(selector, PhiExecutor):
        if validity is not None or min_valid != 1:
            raise ValueError("pass validity/min_valid on the PhiExecutor, not to build_s1s2")
        phi = selector
    else:
        phi = PhiExecutor(selector, validity, min_valid=min_valid)
    if phi.min_valid > k:
        raise ValueError(f"min_valid {phi.min_valid} exceeds k={k}")
    base = dict(params or {})
    reserved = {"index", "anchor", "proposal"} & set(base)
    if reserved:
        raise ValueError(f"params may not use the reserved names {sorted(reserved)}")
    width = max(2, len(str(k - 1)))
    prop_keys = [f"prop_{i:0{width}d}" for i in range(k)]
    specs: list[NodeSpec] = [
        NodeSpec(key, proposer_kind, params={**base, "index": i, "anchor": i == anchor_index})
        for i, key in enumerate(prop_keys)
    ]
    merged_keys = prop_keys
    if verifier_kind is not None:
        wm_keys = [f"wm_{i:0{width}d}" for i in range(k)]
        for i, key in enumerate(wm_keys):
            inputs = (prop_keys[i],) if per_lineage else tuple(prop_keys)
            specs.append(
                NodeSpec(key, verifier_kind, inputs=inputs, params={**base, "index": i, "proposal": prop_keys[i]})
            )
        merged_keys = wm_keys
    specs.append(
        NodeSpec("phi", phi_kind, inputs=tuple(merged_keys), params=phi.node_params, allow_failed_inputs=True)
    )
    return specs


# ================================================================== offline re-evaluation


def _as_registry(registry: SelectorRegistry | Iterable[Selector] | None) -> SelectorRegistry | None:
    if registry is None or isinstance(registry, SelectorRegistry):
        return registry
    return SelectorRegistry(registry)


def _resolve_selector(descriptor: Any, registry: SelectorRegistry | None) -> Selector:
    """Resolve a logged selector descriptor by identity (registry) or by rebuilding it
    from name/params with an identity check; refuses on any mismatch."""
    if not isinstance(descriptor, Mapping):
        raise UnknownSelector("phi carries no selector descriptor")
    try:
        identity, name, params, version = (
            descriptor["identity"], descriptor["name"], descriptor["params"], descriptor["version"]
        )
    except KeyError as exc:
        raise SelectorIdentityMismatch(f"selector descriptor lacks {exc}") from None
    if registry is not None:
        selector = registry.resolve(identity, name=name, params=params, version=version)
    else:
        selector = selector_from_spec(name, params, identity=identity, version=version)
    if canonical_dumps(selector.describe()) != canonical_dumps(dict(descriptor)):
        raise SelectorIdentityMismatch("resolved selector does not reproduce the logged descriptor")
    return selector


def _pick(name: str, declared: Any, logged: Any, missing: object) -> Any:
    """Return the declared (params) or logged (output) value; both present must agree."""
    if declared is not missing and logged is not missing:
        if canonical_dumps(declared) != canonical_dumps(logged):
            raise SelectorIdentityMismatch(f"phi params and logged output disagree on {name}")
        return declared
    return declared if declared is not missing else logged


@dataclass
class PhiView:
    """A stored phi node prepared for pure re-evaluation (zero executor calls).

    ``graph`` is the folded run; ``executor`` is a :class:`PhiExecutor` rebuilt from the
    logged policy (selector resolved by identity, validity filter and quorum from the
    log); ``report`` is the validity partition of the full input set (``players`` are its
    valid ids); ``full`` is the full-input evaluation, or ``None`` when the logged phi
    failed closed (``full_error`` then holds the reproduced :class:`PhiError`).
    """

    run_id: str
    phi_id: str
    graph: Graph
    executor: PhiExecutor
    report: ValidityReport
    full: PhiEvaluation | None
    full_error: PhiError | None = None
    evaluations: int = field(default=0)

    @classmethod
    def load(
        cls,
        log: EventLog,
        run_id: str,
        phi_id: str,
        *,
        registry: SelectorRegistry | Iterable[Selector] | None = None,
        verify: bool = True,
    ) -> "PhiView":
        """Fold ``run_id`` and prepare ``phi_id`` for re-evaluation.

        The hash chain is always verified (:class:`~jepadag.log.ChainError`); with
        ``verify`` the run's strict replay check must pass
        (:class:`~jepadag.runner.ReplayMismatch`).  The selector descriptor is read from
        the phi's params and/or its logged output (they must agree) and resolved by
        identity (:class:`~jepadag.selectors.UnknownSelector`,
        :class:`~jepadag.selectors.SelectorIdentityMismatch`).  Every input must be
        settled (``GraphError``).  Raises :class:`PhiReplayMismatch` when re-evaluating the
        full input set does not reproduce the logged settlement byte for byte.
        """
        graph = load_run(log, run_id, verify=True)
        if verify:
            verify_run(log, run_id, strict=True)
        rec = graph.nodes.get(phi_id)
        if rec is None:
            raise ValueError(f"run {run_id!r} has no node {phi_id!r}")
        missing = object()
        params = decode(rec.params)
        logged: dict = {}
        completed = rec.state == NodeState.COMPLETED and isinstance(rec.output, dict)
        if completed and isinstance(rec.output.get("phi"), dict):
            logged = decode(rec.output["phi"])
        logged_validity = logged.get("validity", missing)
        selector_desc = _pick("selector", params.get("selector", missing), logged.get("selector", missing), missing)
        validity_desc = _pick(
            "validity",
            params.get("validity", missing),
            logged_validity.get("filter", missing) if isinstance(logged_validity, dict) else missing,
            missing,
        )
        min_valid = _pick(
            "min_valid",
            params.get("min_valid", missing),
            logged_validity.get("min_valid", missing) if isinstance(logged_validity, dict) else missing,
            missing,
        )
        if selector_desc is missing:
            raise UnknownSelector(f"phi {phi_id} carries no selector descriptor in params or output")
        if validity_desc is missing or min_valid is missing:
            raise ValueError(f"phi {phi_id} carries no validity filter / quorum in params or output")
        executor = PhiExecutor(
            _resolve_selector(selector_desc, _as_registry(registry)),
            ValidityFilter.from_dict(validity_desc),
            min_valid=min_valid,
        )
        inputs = graph.inputs_of(phi_id)
        report = executor.validity.partition(inputs)
        full: PhiEvaluation | None = None
        full_error: PhiError | None = None
        try:
            full = executor.evaluate(inputs)
        except PhiError as exc:
            full_error = exc
        view = cls(run_id, phi_id, graph, executor, report, full, full_error, evaluations=1)
        view._check_against_log(rec)
        return view

    def _check_against_log(self, rec: Any) -> None:
        if rec.state == NodeState.COMPLETED:
            if self.full is None:
                raise PhiReplayMismatch(
                    f"logged phi {self.phi_id} completed but re-evaluation fails: {self.full_error}"
                )
            if canonical_dumps(self.full.output) != canonical_dumps(decode(rec.output)):
                raise PhiReplayMismatch(f"re-evaluated phi {self.phi_id} output differs from the log")
        elif rec.state == NodeState.FAILED:
            logged_reason = (rec.error or {}).get("reason")
            if self.full_error is None or self.full_error.reason != logged_reason:
                raise PhiReplayMismatch(
                    f"logged phi {self.phi_id} failed with {logged_reason!r}; re-evaluation gives "
                    f"{'success' if self.full_error is None else self.full_error.reason!r}"
                )

    # ------------------------------------------------------------------ properties
    @property
    def selector(self) -> Selector:
        """The resolved selector."""
        return self.executor.selector

    @property
    def inputs(self) -> tuple[str, ...]:
        """All phi input ids in declared order."""
        return self.graph.nodes[self.phi_id].inputs

    @property
    def players(self) -> tuple[str, ...]:
        """The valid contributors (natural order): the players of attribution games."""
        return self.report.valid

    @property
    def excluded(self) -> dict[str, str]:
        """``{input_id: reason}`` of the excluded inputs."""
        return dict(self.report.excluded)

    @property
    def n_valid(self) -> int:
        """Number of valid contributors."""
        return self.report.n_valid

    @property
    def n_excluded(self) -> int:
        """Number of excluded inputs."""
        return self.report.n_excluded

    def candidates(self, coalition: Iterable[str] | None = None) -> list[Candidate]:
        """The valid contributors (restricted to ``coalition``) as selector candidates."""
        inputs = self._inputs(coalition)
        return [Candidate(cid, dict(inputs[cid])) for cid in self.executor.validity.partition(inputs).valid]

    # ------------------------------------------------------------------ evaluation
    def _inputs(self, coalition: Iterable[str] | None) -> dict[str, Any]:
        if coalition is None:
            return self.graph.inputs_of(self.phi_id)
        if isinstance(coalition, str):
            raise TypeError("coalition must be a collection of input ids, not a str")
        members = frozenset(coalition)
        unknown = members.difference(self.inputs)
        if unknown:
            raise ValueError(f"not inputs of {self.phi_id}: {sorted(unknown, key=natural_key)}")
        return self.graph.inputs_of(self.phi_id, include=members)

    def evaluate(self, coalition: Iterable[str] | None = None) -> PhiEvaluation:
        """Re-evaluate the phi over ``coalition`` (input ids; ``None`` = all inputs).
        Pure; raises :class:`PhiError` when the merge fails closed (e.g. below quorum)."""
        self.evaluations += 1
        return self.executor.evaluate(self._inputs(coalition))

    def selection(self, coalition: Iterable[str] | None = None) -> Selection:
        """The selector's :class:`~jepadag.selectors.Selection` over ``coalition``."""
        return self.evaluate(coalition).selection


def reevaluate_phi(
    log: EventLog,
    run_id: str,
    phi_id: str,
    coalition: Iterable[str] | None,
    registry: SelectorRegistry | Iterable[Selector] | None = None,
) -> Selection:
    """Re-evaluate a stored phi over ``coalition`` (a subset of its input ids, ``None`` for
    all) with zero executor calls and return the :class:`~jepadag.selectors.Selection`.

    The selector is resolved by identity from ``registry`` (a
    :class:`~jepadag.selectors.SelectorRegistry` or an iterable of selectors); without a
    registry it is rebuilt from the logged name/params and must hash to the logged
    identity.  Invalid contributors in the coalition are excluded by the logged validity
    filter.  Raises :class:`PhiError` when the coalition's merge fails closed, plus the
    loading errors of :meth:`PhiView.load`.
    """
    return PhiView.load(log, run_id, phi_id, registry=registry).selection(coalition)


# ========================================================================== attribution


def _correct(selector: Selector, selection: Selection, gold: Any, judge: Callable[[str, str], bool] | None) -> bool:
    if judge is not None:
        raw = selector.raw_answer(selection.output, selection.chosen_id)
        return bool(judge(selector.answer_text(raw), selector.answer_text(gold)))
    return selection.basis["winner"] == selector.normalize_value(gold)


class PhiGame(Game):
    """The exact merge game of a stored phi: players are its valid contributors.

    ``v(empty) = 0``; for a coalition ``S`` the phi is re-evaluated over ``S`` (zero
    executor calls).  ``value="corr"``: ``v(S) = 1[merge correct against gold]``
    (normalized equality under the selector, or ``judge(answer_text, gold_text)``);
    ``value="ans"``: ``v(S) = 1[winner(S) == winner(all valid contributors)]``.  A
    coalition whose merge fails closed (below the phi's quorum) has value 0.  Excluded
    contributors are not players; :attr:`n_valid` / :attr:`n_excluded` / :attr:`excluded`
    report the selection effect (J7).
    """

    def __init__(
        self,
        view: PhiView,
        gold: Any = None,
        value: str = "corr",
        *,
        judge: Callable[[str, str], bool] | None = None,
    ) -> None:
        if value not in ("corr", "ans"):
            raise ValueError(f"value must be 'corr' or 'ans', got {value!r}")
        if value == "corr" and gold is None:
            raise ValueError("value='corr' requires gold")
        target: str | None = None
        if value == "ans":
            if view.full is None:
                raise ValueError(f"value='ans' needs a phi whose full merge succeeds ({view.full_error})")
            target = view.full.selection.basis["winner"]
        self.view = view
        self.gold = gold
        self.value_kind = value
        self.judge = judge
        selector = view.selector

        def v(coalition: frozenset) -> int:
            if not coalition:
                return 0
            try:
                selection = view.selection(coalition)
            except PhiError as exc:
                if exc.reason == "quorum_not_met":
                    return 0
                raise
            if value == "corr":
                return int(_correct(selector, selection, gold, judge))
            return int(selection.basis["winner"] == target)

        super().__init__(view.players, v)

    @property
    def run_id(self) -> str:
        """The run the phi belongs to."""
        return self.view.run_id

    @property
    def phi_id(self) -> str:
        """The phi node id."""
        return self.view.phi_id

    @property
    def selector(self) -> Selector:
        """The resolved selector."""
        return self.view.selector

    @property
    def n_valid(self) -> int:
        """Number of valid contributors (= number of players)."""
        return self.view.n_valid

    @property
    def n_excluded(self) -> int:
        """Number of excluded inputs."""
        return self.view.n_excluded

    @property
    def excluded(self) -> dict[str, str]:
        """``{input_id: reason}`` of the excluded inputs."""
        return self.view.excluded

    def report(self) -> dict[str, Any]:
        """Exact attribution report: ``players``, ``shapley`` and ``loo`` (Fractions),
        ``v_full``, the axiom checks (``efficiency``, ``symmetry``, ``null_player``,
        ``symmetric_pairs``, ``null_players``), ``n_valid``, ``n_excluded``, ``excluded``,
        ``selector`` (descriptor) and ``value``."""
        phi = self.shapley()
        axioms = check_axioms(self.players, self, phi)
        return {
            "run_id": self.run_id,
            "phi_id": self.phi_id,
            "players": list(self.players),
            "shapley": phi,
            "loo": self.loo(),
            "v_full": self(self.grand),
            "efficiency": axioms["efficiency"],
            "symmetry": axioms["symmetry"],
            "null_player": axioms["null_player"],
            "symmetric_pairs": axioms["symmetric_pairs"],
            "null_players": axioms["null_players"],
            "n_valid": self.n_valid,
            "n_excluded": self.n_excluded,
            "excluded": self.excluded,
            "selector": self.selector.describe(),
            "value": self.value_kind,
        }


def phi_game(
    log: EventLog,
    run_id: str,
    phi_id: str,
    gold: Any = None,
    value: str = "corr",
    *,
    registry: SelectorRegistry | Iterable[Selector] | None = None,
    judge: Callable[[str, str], bool] | None = None,
) -> PhiGame:
    """Return the exact merge game ``v(S)`` of a stored phi (see :class:`PhiGame`).

    ``game(S)`` evaluates one coalition (a Fraction); ``game.shapley()``, ``game.loo()``
    and ``game.report()`` give exact attribution over the valid contributors.  Every
    coalition is a pure re-evaluation: zero executor calls.
    """
    view = PhiView.load(log, run_id, phi_id, registry=registry)
    return PhiGame(view, gold, value, judge=judge)


def verifier_ledger(
    log: EventLog,
    run_id: str,
    phi_id: str,
    gold: Any,
    fallback_selector: Selector,
    *,
    strip_fields: Sequence[str] = ("energy", "score"),
    verifier: str = "V",
    value: str = "corr",
    registry: SelectorRegistry | Iterable[Selector] | None = None,
    judge: Callable[[str, str], bool] | None = None,
) -> dict[str, Any]:
    """The verifier as a Shapley player at a stored phi (zero executor calls).

    Players are the phi's valid contributors plus ``verifier``.  A coalition containing
    the verifier is merged by the logged selector (resolved by identity) over the
    contributors' recorded outputs; a coalition without it by the declared
    ``fallback_selector`` over the outputs *stripped* of ``strip_fields`` (so verifier
    information cannot leak into verifier-absent coalitions; a fallback that needs a
    stripped field fails closed).  Coalitions with fewer contributors than the phi's
    quorum have value 0.  Built on :func:`jepadag.attribution.verifier_player_game`.

    Returns ``{"delta_v"`` (v(N) - v(N \\ {V}) in {-1, 0, 1}), ``"verdict"``
    (``"rescued"``, ``"broke"`` or ``"neutral"``), ``"phi_v"`` (the verifier's Shapley
    value), ``"loo_v"``, ``"shapley"``, ``"loo"`` (all Fractions), ``"v_full"``,
    ``"v_without_verifier"``, ``"players"``, ``"verifier"``, ``"n_valid"``,
    ``"n_excluded"``, ``"excluded"``, ``"selector"`` and ``"fallback"`` (descriptors),
    ``"strip_fields"``, ``"fallback_keys"``, ``"game"}``.
    """
    if not isinstance(fallback_selector, Selector):
        raise TypeError("fallback_selector must be a Selector")
    view = PhiView.load(log, run_id, phi_id, registry=registry)
    candidates = view.candidates()
    if not candidates:
        raise ValueError(f"phi {phi_id} has no valid contributors")
    result = verifier_player_game(
        candidates, view.selector, fallback_selector, gold, tuple(strip_fields),
        verifier=verifier, value=value, judge=judge,
    )
    game: Game = result["game"]
    quorum = view.executor.min_valid
    if quorum > 1:
        base = game

        def v(coalition: frozenset) -> Fraction:
            return Fraction(0) if len(coalition - {verifier}) < quorum else base(coalition)

        game = Game(base.players, v)
    grand = game.grand
    shapley = game.shapley()
    loo = game.loo()
    delta = game(grand) - game(grand - {verifier})
    verdict = "rescued" if delta > 0 else ("broke" if delta < 0 else "neutral")
    return {
        "delta_v": delta,
        "verdict": verdict,
        "phi_v": shapley[verifier],
        "loo_v": loo[verifier],
        "shapley": shapley,
        "loo": loo,
        "v_full": game(grand),
        "v_without_verifier": game(grand - {verifier}),
        "players": list(game.players),
        "verifier": verifier,
        "n_valid": view.n_valid,
        "n_excluded": view.n_excluded,
        "excluded": view.excluded,
        "selector": view.selector.describe(),
        "fallback": fallback_selector.describe(),
        "strip_fields": list(strip_fields),
        "fallback_keys": result["fallback_keys"],
        "game": game,
    }

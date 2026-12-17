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

What the stored-phi games compute, and where they refuse
  :class:`PhiGame` and :func:`verifier_ledger` re-evaluate the merge over *recorded*
  outputs.  That is the controlled direct effect of removing merge inputs with every
  recorded upstream output held fixed (the "pin" game).  It equals the effect of removing
  the proposal an input directly scored only when the players are separable (:meth:`PhiView.separability`):
  no player is an ancestor of another and no player's lineage origin is an ancestor of
  another player.  By default (``semantics="auto"``) a non-separable phi is refused with
  :class:`NonSeparableGame`; ``semantics="pin"`` computes the pin game and labels it.
  :func:`verifier_ledger` builds its verifier-absent world from the *proposer* outputs
  when an S2 call failed for a proposal that S1 did produce (``ledger_mode="lineage"``).
  A selector that abstains completes the phi with ``outcome: "abstained"``; games value
  an abstaining coalition only through a declared ``utility`` and otherwise raise
  :class:`~jepadag.selectors.Abstained`.  Pools above
  :data:`~jepadag.attribution.MAX_PLAYERS` are attributed by a closed form when one
  exists and are otherwise refused with :class:`TooManyPlayers` (see
  :meth:`PhiGame.estimate`).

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
from .attribution import (
    MAX_PLAYERS,
    Game,
    ShapleyEstimate,
    check_axioms,
    selection_closed_form,
    shapley as _enumerate_shapley,
    shapley_estimate,
    verifier_player_game,
)
from .canonical import SerializationError, canonical_dumps, decode, to_canonical
from .graph import Graph, NodeSpec, NodeState, split_id
from .log import EventLog
from .runner import TerminalError, load_run, verify_run
from .selectors import (
    Abstained,
    Candidate,
    EmptyCandidates,
    MissingAnchor,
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
    "SAMPLING_MODES",
    "NonSeparableGame",
    "UnseparableVerifier",
    "TooManyPlayers",
    "FallbackAbstained",
    "SeparabilityReport",
    "value_field",
    "budget_curve",
]

#: Top-level keys of a :class:`PhiExecutor` output besides the selector's answer key.
PHI_RESERVED_KEYS = ("selected_from", "selected_output", "phi")

#: How :class:`ProposerExecutor` / :class:`VerifierExecutor` expose randomness to their
#: callable: ``"deterministic"`` (no seed in the request), ``"keyed"`` (a seed drawn from
#: :meth:`~jepadag.activities.Context.rng` is part of the request) or ``"unseeded"`` (no
#: seed; the activity is declared ``effect="stochastic"``).
SAMPLING_MODES = ("deterministic", "keyed", "unseeded")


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


class NonSeparableGame(ValueError):
    """A stored-phi game was requested with ``semantics="auto"`` but the players are not
    separable: removing a merge input is then not the same intervention as removing the
    proposal it came from.  ``report`` is the :class:`SeparabilityReport` naming the
    offending pairs.  Pass ``semantics="pin"`` for the (labelled) direct-effect game."""

    def __init__(self, message: str, report: "SeparabilityReport") -> None:
        super().__init__(message)
        self.report = report


class UnseparableVerifier(ValueError):
    """:func:`verifier_ledger` cannot build the verifier-absent world from the phi's valid
    inputs alone: an S2 call failed for a proposal S1 did produce (``lineage=False``), or
    an excluded input's proposal cannot be identified.  ``inputs`` lists the phi input
    ids concerned."""

    def __init__(self, message: str, inputs: Iterable[str] = ()) -> None:
        super().__init__(message)
        self.inputs = tuple(inputs)


class TooManyPlayers(ValueError):
    """Exact Shapley by enumeration was needed for more than
    :data:`~jepadag.attribution.MAX_PLAYERS` players and no closed form applies."""


class FallbackAbstained(ValueError):
    """The declared fallback selector of :func:`verifier_ledger` abstained on a
    verifier-absent coalition.  The verifier-absent world needs a fallback that always
    answers."""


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
    :class:`ValidityReport` it was applied after, and the phi node output built from them.

    When the selector abstained, ``abstained`` is True, ``selection`` is ``None`` and the
    basis of the non-decision is ``output["phi"]["abstention"]``."""

    selection: Selection | None
    validity: ValidityReport
    output: dict
    abstained: bool = False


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
        (``MalformedCandidate``/``EmptyCandidates``/``MissingAnchor``), or node params that
        declare a different selector, validity filter or quorum than this executor raise
        :class:`PhiError` (terminal, never retried).
      * A selector that *abstains* (raises :class:`~jepadag.selectors.Abstained`: a
        declared outcome of its policy, e.g. ``ThresholdAccept(fallback="abstain")``) does
        not fail the merge.  The phi completes with::

            {<selector.key>: None, "selected_from": None, "selected_output": None,
             "phi": {"selector": ..., "outcome": "abstained",
                     "abstention": <the selector's basis of the non-decision>,
                     "validity": {...}}}

        There is no ``"basis"`` key in that case (and no ``"outcome"`` key when a
        candidate was selected), so :func:`jepadag.variance.terminal_outcome` returns the
        whole output for an abstention.  The quorum is checked first: below quorum the
        merge fails closed, it does not abstain.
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
        validity = {"filter": self.validity.to_dict(), "min_valid": self.min_valid, **report.to_dict()}
        try:
            selection = self.selector.select(candidates)
            answer = self.selector.raw_answer(selection.output, selection.chosen_id)
        except Abstained as exc:
            abstention = dict(exc.basis)
            abstention.setdefault("reason", exc.reason)
            output = {
                self.selector.key: None,
                "selected_from": None,
                "selected_output": None,
                "phi": {
                    "selector": self.selector.describe(),
                    "outcome": "abstained",
                    "abstention": abstention,
                    "validity": validity,
                },
            }
            return PhiEvaluation(None, report, output, abstained=True)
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
                "validity": validity,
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


def _check_sampling(sampling: Any) -> str:
    if sampling not in SAMPLING_MODES:
        raise ValueError(f"sampling must be one of {SAMPLING_MODES}, got {sampling!r}")
    return sampling


def _sample_seed(ctx: Context, seed_material: Any) -> int:
    """The 63-bit seed of a ``sampling="keyed"`` request: a pure function of
    ``(run_seed, node_id, seed_material)``."""
    return ctx.rng(["sample", seed_material]).getrandbits(63)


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

    ``sampling`` (one of :data:`SAMPLING_MODES`) says how randomness reaches ``propose_fn``:

    * ``"deterministic"`` (default): the request is exactly ``{"key", "params"}``.  A
      callable that is a function of its request draws the same sample under every run
      seed, so :func:`~jepadag.variance.node_flip_rate` reports 0 for it.
    * ``"keyed"``: the request also carries ``"seed"``, a 63-bit int drawn from
      ``ctx.rng(["sample", seed_material])`` -- a pure function of the run seed, the node
      id and ``seed_material``.  The callable can seed its sampler with it; the content
      address differs across run seeds (a resample under another seed is a fresh call)
      and is identical under the same seed.  Whether the callable actually uses the seed
      is not checked.
    * ``"unseeded"``: the request is the deterministic one, and the activity is recorded
      with ``effect="stochastic"`` -- a declaration that two executions of the same
      request may differ.  Nothing is made reproducible by it beyond replay of the log.
    """

    def __init__(
        self,
        propose_fn: Callable[[dict], Any],
        *,
        answer_field: str = "final_answer",
        activity_kind: str = "proposal",
        fingerprint: Any = None,
        cost: float = 0.0,
        sampling: str = "deterministic",
        seed_material: Any = None,
    ) -> None:
        if not callable(propose_fn):
            raise TypeError("propose_fn must be callable")
        self.sampling = _check_sampling(sampling)
        self.seed_material = to_canonical(seed_material)
        self.propose_fn = propose_fn
        self.answer_field = _check_kind_label(answer_field, "answer_field")
        self.activity_kind = _check_kind_label(activity_kind, "activity_kind")
        self.fingerprint = None if fingerprint is None else to_canonical(fingerprint)
        self.cost = _check_cost(cost)

    def request(self, ctx: Context) -> dict:
        """The activity request for one execution (also what ``propose_fn`` receives)."""
        request = {"key": ctx.key, "params": ctx.params}
        if self.sampling == "keyed":
            request["seed"] = _sample_seed(ctx, self.seed_material)
        return request

    def __call__(self, ctx: Context) -> dict:
        """Record (or replay) one proposal and return the proposer output."""
        request = self.request(ctx)
        declared = {"effect": "stochastic"} if self.sampling == "unseeded" else {}
        result = ctx.record(
            self.activity_kind, request, lambda: self.propose_fn(request),
            fingerprint=self.fingerprint, cost=self.cost, **declared,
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

    ``sampling`` / ``seed_material`` are as for :class:`ProposerExecutor`: ``"keyed"``
    adds ``request["seed"]`` (from ``ctx.rng(["sample", seed_material])``), ``"unseeded"``
    records the activity with ``effect="stochastic"``, the default ``"deterministic"``
    leaves the request as described above.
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
        sampling: str = "deterministic",
        seed_material: Any = None,
    ) -> None:
        if not callable(energy_fn):
            raise TypeError("energy_fn must be callable")
        self.sampling = _check_sampling(sampling)
        self.seed_material = to_canonical(seed_material)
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
        return self._request(ctx, prop)

    def _request(self, ctx: Context, prop: Mapping[str, Any]) -> dict:
        request = {"plan": prop[self.answer_field], "params": ctx.params}
        if self.sampling == "keyed":
            request["seed"] = _sample_seed(ctx, self.seed_material)
        return request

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
        request = self._request(ctx, prop)
        declared = {"effect": "stochastic"} if self.sampling == "unseeded" else {}
        try:
            energy = ctx.record(
                self.activity_kind, request, lambda: self._energy(request),
                fingerprint=self.fingerprint, cost=self.cost, **declared,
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
    key_width: int | None = None,
) -> list[NodeSpec]:
    """Return the node specs of a K-branch System-1 / System-2 run.

    * ``prop_00 .. prop_{K-1}`` (zero-padded to ``max(2, len(str(K-1)))`` digits, so
      lexicographic and natural order agree; ``key_width`` fixes the number of digits
      independently of K -- it must be able to hold ``K-1`` -- so that runs with different
      K share node keys, and therefore node ids and keyed RNG streams, on their common
      prefix) of kind ``proposer_kind`` with params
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
    if key_width is not None:
        if type(key_width) is not int or key_width < len(str(k - 1)):
            raise ValueError(f"key_width must be an int >= {len(str(k - 1))} (the digits of k-1)")
        width = key_width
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


@dataclass(frozen=True)
class SeparabilityReport:
    """Whether removing a merge input equals removing the proposal it came from.

    Computed from the folded graph alone (:meth:`PhiView.separability`); ancestry follows
    dataflow and creator edges.

    ``players``  the phi input ids examined (natural order).
    ``nested``   pairs ``(a, b)``: player ``a`` is an ancestor of player ``b`` (rounds of
                 a refinement loop merged together).
    ``crossed``  pairs ``(origin, b)``: the lineage origin of some player ``a != b`` (see
                 :meth:`PhiView.lineage`; every dataflow input of ``a`` when its origin is
                 ambiguous) is an ancestor of player ``b`` (batched or listwise S2: ``b``'s
                 recorded output saw ``a``'s proposal).
    ``shared_by_ancestor``  informational: ``{ancestor id: players}`` for every ancestor
                 that itself has parents and is shared by at least two players.  It does
                 not affect ``separable``.
    ``separable``  True iff ``nested`` and ``crossed`` are both empty.

    What ``separable`` guarantees: for every player, none of the *other* players'
    recorded outputs is downstream of that player or of its lineage origin (the node it
    directly scored).  Removing a set of players, or their lineage origins, and
    re-executing therefore leaves every remaining player's recorded output in place, which
    is what the pin game assumes.  What it does not cover: an ancestor *above* the lineage
    origin that several players share is not a refusal (non-root ones are listed in
    ``shared_by_ancestor``; removing such a node is a different intervention from removing
    one player), and dependence through state outside the graph is invisible here.
    """

    separable: bool
    players: tuple[str, ...]
    nested: tuple[tuple[str, str], ...]
    crossed: tuple[tuple[str, str], ...]
    shared_by_ancestor: Mapping[str, tuple[str, ...]]

    @property
    def shared_nonroot(self) -> dict[tuple[str, str], list[str]]:
        """``{(a, b): [shared non-root ancestor ids]}`` for player pairs in natural order
        (informational; quadratic in the number of players sharing an ancestor)."""
        out: dict[tuple[str, str], list[str]] = {}
        for ancestor, holders in self.shared_by_ancestor.items():
            for i, a in enumerate(holders):
                for b in holders[i + 1:]:
                    out.setdefault((a, b), []).append(ancestor)
        return out

    def to_dict(self) -> dict:
        """Canonical (JSON-safe) form: pairs as two-element lists."""
        return {
            "separable": self.separable,
            "players": list(self.players),
            "nested": [list(pair) for pair in self.nested],
            "crossed": [list(pair) for pair in self.crossed],
            "shared_nonroot": {k: list(v) for k, v in self.shared_by_ancestor.items()},
        }

    def describe(self, limit: int = 6) -> str:
        """A short human-readable list of the offending pairs."""
        parts = []
        for label, pairs in (("nested", self.nested), ("crossed", self.crossed)):
            if pairs:
                shown = ", ".join(f"{a} -> {b}" for a, b in pairs[:limit])
                more = f" (+{len(pairs) - limit} more)" if len(pairs) > limit else ""
                parts.append(f"{label}: {shown}{more}")
        return "; ".join(parts) if parts else "separable"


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
    _separability: dict = field(default_factory=dict, repr=False, compare=False)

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
        """The selector's :class:`~jepadag.selectors.Selection` over ``coalition``.
        Raises :class:`~jepadag.selectors.Abstained` (reason and basis from the
        evaluation) when the selector abstains on it; use :meth:`evaluate` to get the
        abstention as a value."""
        evaluation = self.evaluate(coalition)
        if evaluation.selection is None:
            raise _abstained(evaluation)
        return evaluation.selection

    # ------------------------------------------------------------------ lineage
    def _origins(self, input_id: str) -> tuple[str | None, tuple[str, ...]]:
        """``(origin or None, nodes to treat as origins)`` of one phi input."""
        rec = self.graph.nodes[input_id]
        inputs = tuple(rec.inputs)
        if not inputs:
            return None, ()
        if len(inputs) == 1:
            return inputs[0], inputs
        wanted = rec.params.get("proposal") if isinstance(rec.params, Mapping) else None
        if isinstance(wanted, str):
            matches = [i for i in inputs if split_id(i)[0] == wanted]
            if len(matches) == 1:
                return matches[0], (matches[0],)
        return None, inputs

    def lineage(self) -> dict[str, str | None]:
        """``{phi input id: origin node id or None}`` for every phi input (declared order).

        The origin of a phi input is the node whose output it scored: its single dataflow
        input, or -- with several inputs -- the one whose key equals the input node's
        ``params["proposal"]`` (what :func:`build_s1s2` logs).  ``None`` when the phi input
        has no inputs (it is itself the System-1 output, as in pure self-consistency) or
        when the origin cannot be identified (several inputs, no matching ``proposal``).
        Read from the folded graph; nothing is added to the log.
        """
        return {input_id: self._origins(input_id)[0] for input_id in self.inputs}

    def separability(self, players: Iterable[str] | None = None) -> SeparabilityReport:
        """The :class:`SeparabilityReport` of ``players`` (phi input ids; default: the
        valid contributors, :attr:`players`).  Graph traversal only: zero executor calls
        and zero phi evaluations."""
        if players is None:
            members = tuple(self.players)
        else:
            if isinstance(players, str):
                raise TypeError("players must be a collection of input ids, not a str")
            members = tuple(sorted(set(players), key=natural_key))
            unknown = set(members).difference(self.inputs)
            if unknown:
                raise ValueError(f"not inputs of {self.phi_id}: {sorted(unknown, key=natural_key)}")
        if members in self._separability:
            return self._separability[members]
        member_set = set(members)
        by_origin: dict[str, list[str]] = {}
        for a in members:
            for origin in self._origins(a)[1]:
                by_origin.setdefault(origin, []).append(a)
        nested: list[tuple[str, str]] = []
        crossed: list[tuple[str, str]] = []
        holders: dict[str, list[str]] = {}
        nodes = self.graph.nodes
        for b in members:
            ancestors = sorted(self.graph.ancestors(b), key=natural_key)
            for node in ancestors:
                if node in member_set and node != b:
                    nested.append((node, b))
                if any(a != b for a in by_origin.get(node, ())):
                    crossed.append((node, b))
                rec = nodes[node]
                if rec.inputs or rec.creator is not None:
                    holders.setdefault(node, []).append(b)
        shared = {
            node: tuple(group)
            for node, group in sorted(holders.items(), key=lambda item: natural_key(item[0]))
            if len(group) > 1
        }
        report = SeparabilityReport(
            separable=not nested and not crossed,
            players=members,
            nested=tuple(nested),
            crossed=tuple(crossed),
            shared_by_ancestor=shared,
        )
        self._separability[members] = report
        return report

    # ------------------------------------------------------------------ budget prefixes
    def _prefix_ids(self, n: int, over: str) -> list[str]:
        if over not in ("inputs", "players"):
            raise ValueError("over must be 'inputs' or 'players'")
        pool = sorted(self.inputs if over == "inputs" else self.players, key=natural_key)
        if type(n) is not int or not 1 <= n <= len(pool):
            raise ValueError(f"n must be an int in [1, {len(pool)}], got {n!r}")
        return pool[:n]

    def prefix(self, n: int, *, over: str = "inputs") -> PhiEvaluation:
        """Re-evaluate the phi over the first ``n`` of its inputs in natural id order
        (zero executor calls).

        With ``over="inputs"`` (default) the prefix is taken over *all* phi inputs, valid
        or not, so the evaluation -- validity report included -- is what the same phi
        policy computes on those ``n`` recorded inputs.  That equals the phi output of a
        separate run with ``K = n`` only to the extent that run would record the same
        inputs under the same node ids: same keys (``build_s1s2(key_width=...)``), same
        per-node params and executors that are functions of their request.  This method
        does not check that.  ``over="players"`` takes the first ``n`` valid contributors
        instead.  Raises :class:`PhiError` when the prefix fails closed (below quorum).
        """
        return self.evaluate(self._prefix_ids(n, over))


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


def _abstained(evaluation: PhiEvaluation) -> Abstained:
    """The :class:`Abstained` carried by an abstaining evaluation."""
    basis = evaluation.output["phi"].get("abstention") or {}
    return Abstained(str(basis.get("reason", "abstained")), basis)


def _correct(selector: Selector, selection: Selection, gold: Any, judge: Callable[[str, str], bool] | None) -> bool:
    if judge is not None:
        raw = selector.raw_answer(selection.output, selection.chosen_id)
        return bool(judge(selector.answer_text(raw), selector.answer_text(gold)))
    return selection.basis["winner"] == selector.normalize_value(gold)


def _exact_number(value: Any, what: str) -> tuple[Fraction, bool]:
    """``(Fraction, was_float)`` of a value-function result.  A finite float is converted
    exactly (``Fraction(float)`` is the binary64 value, not a rounding of it)."""
    if isinstance(value, bool):
        return Fraction(int(value)), False
    if isinstance(value, (int, Fraction)):
        return Fraction(value), False
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{what} is not finite: {value!r}")
        return Fraction(value), True
    raise TypeError(f"{what} must be an int, Fraction or float, got {type(value).__name__}: {value!r}")


def _id_tuple(values: Any, what: str) -> tuple[str, ...]:
    if isinstance(values, str):
        raise TypeError(f"{what} must be a sequence of input ids, not a str")
    out = tuple(values)
    if len(set(out)) != len(out):
        raise ValueError(f"duplicate ids in {what}: {out}")
    return tuple(sorted(out, key=natural_key))


class _FieldValue:
    """``value(selection) = selection.output[field]`` (see :func:`value_field`)."""

    def __init__(self, field_name: str) -> None:
        if not isinstance(field_name, str) or not field_name:
            raise TypeError("field must be a non-empty str")
        self.field = field_name
        self.__qualname__ = f"value_field({field_name})"

    def of_output(self, output: Mapping[str, Any], cid: str = "?") -> Any:
        """The field's value in one candidate output (``ValueError`` if absent or not a number)."""
        value = output.get(self.field)
        if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
            raise ValueError(f"{cid}: field {self.field!r} is not a number: {value!r}")
        return value

    def __call__(self, selection: Selection) -> Any:
        return self.of_output(selection.output, selection.chosen_id)

    def __repr__(self) -> str:
        return self.__qualname__


def value_field(field: str) -> Callable[[Selection], Any]:
    """A value function for :class:`PhiGame` / :func:`budget_curve`: the numeric ``field``
    of the selected candidate's recorded output (e.g. ``value_field("energy")``).

    The value of a coalition is that number converted exactly to a ``Fraction`` (a float
    is taken at its binary64 value).  A selected output without the field, or with a
    non-numeric one, raises ``ValueError``.  Because the value depends only on which
    candidate is selected, closed-form Shapley applies to it where the selector allows.
    """
    return _FieldValue(field)


_UTILITY_KEYS = ("correct", "wrong", "abstained")


class _Valuation:
    """The value of one phi evaluation under ``value`` / ``gold`` / ``judge`` / ``utility``."""

    def __init__(self, view: PhiView, gold: Any, value: Any, judge: Any, utility: Any) -> None:
        self.selector = view.selector
        self.gold = gold
        self.judge = judge
        self.float_converted = False
        self.fn: Callable[[Selection], Any] | None = None
        self.target: str | None = None
        self.target_abstained = False
        if judge is not None and not callable(judge):
            raise TypeError("judge must be callable")
        if value == "corr" or value == "ans":
            self.kind = value
            self.label = value
        elif callable(value):
            self.kind = "custom"
            self.fn = value
            name = getattr(value, "__qualname__", None) or getattr(value, "__name__", None) or type(value).__qualname__
            self.label = f"custom:{name}"
        else:
            raise ValueError(f"value must be 'corr', 'ans' or a callable, got {value!r}")
        if self.kind == "corr" and gold is None:
            raise ValueError("value='corr' requires gold")
        if self.kind == "ans":
            if view.full is None:
                raise ValueError(f"value='ans' needs a phi whose full merge succeeds ({view.full_error})")
            if view.full.selection is None:
                self.target_abstained = True
            else:
                self.target = view.full.selection.basis["winner"]
        allowed = {"corr": _UTILITY_KEYS, "custom": ("abstained",), "ans": ()}[self.kind]
        self.utility: dict[str, Fraction] | None = None
        if utility is not None:
            if not isinstance(utility, Mapping):
                raise TypeError("utility must be a mapping")
            if not allowed:
                raise ValueError("utility is not used with value='ans' (an abstention agrees with the full "
                                 "merge iff the full merge abstained)")
            if set(utility) != set(allowed):
                raise ValueError(f"utility keys for value {self.label!r} must be exactly {list(allowed)}, "
                                 f"got {sorted(map(str, utility))}")
            exact: dict[str, Fraction] = {}
            for name in allowed:
                number = utility[name]
                if isinstance(number, bool) or not isinstance(number, (int, Fraction)):
                    raise TypeError(f"utility[{name!r}] must be an exact number (int or Fraction), got {number!r}")
                exact[name] = Fraction(number)
            self.utility = exact

    # -- description -----------------------------------------------------------------
    def utility_dict(self) -> dict[str, Fraction] | None:
        return None if self.utility is None else dict(self.utility)

    @property
    def abstain_value(self) -> Fraction | None:
        """The declared value of an abstaining coalition, or ``None`` (undeclared: raise)."""
        if self.kind == "ans":
            return Fraction(int(self.target_abstained))
        return None if self.utility is None else self.utility["abstained"]

    # -- values ----------------------------------------------------------------------
    def _corr(self, correct: bool) -> Fraction:
        if self.utility is None:
            return Fraction(int(correct))
        return self.utility["correct" if correct else "wrong"]

    def _exact(self, number: Any, what: str) -> Fraction:
        value, was_float = _exact_number(number, what)
        self.float_converted = self.float_converted or was_float
        return value

    def of_evaluation(self, evaluation: PhiEvaluation) -> Fraction:
        """Exact value of one evaluation; raises ``Abstained`` for an abstention whose
        value is not declared."""
        selection = evaluation.selection
        if selection is None:
            declared = self.abstain_value
            if declared is None:
                raise _abstained(evaluation)
            return declared
        if self.kind == "corr":
            return self._corr(_correct(self.selector, selection, self.gold, self.judge))
        if self.kind == "ans":
            return Fraction(int(not self.target_abstained and selection.basis["winner"] == self.target))
        return self._exact(self.fn(selection), f"value of selecting {selection.chosen_id}")  # type: ignore[misc]

    def of_candidates(self, candidates: Sequence[Candidate]) -> dict[str, Fraction] | None:
        """Per-candidate values ``{id: value when that candidate is the one selected}``, or
        ``None`` when the value is not a function of the selected candidate alone (an
        arbitrary callable may read the selection basis)."""
        selector = self.selector
        out: dict[str, Fraction] = {}
        if self.kind == "custom":
            if not isinstance(self.fn, _FieldValue):
                return None
            for cand in candidates:
                out[cand.id] = self._exact(self.fn.of_output(cand.output, cand.id), f"value of {cand.id}")
            return out
        gold_answer = selector.normalize_value(self.gold) if self.kind == "corr" and self.judge is None else None
        gold_text = selector.answer_text(self.gold) if self.kind == "corr" and self.judge is not None else None
        for cand in candidates:
            if self.kind == "ans":
                agrees = not self.target_abstained and selector.answer_of(cand.output, cand.id) == self.target
                out[cand.id] = Fraction(int(agrees))
            elif self.judge is not None:
                raw = selector.raw_answer(cand.output, cand.id)
                out[cand.id] = self._corr(bool(self.judge(selector.answer_text(raw), gold_text)))
            else:
                out[cand.id] = self._corr(selector.answer_of(cand.output, cand.id) == gold_answer)
        return out


def _members_value(view: PhiView, valuation: _Valuation, members: Iterable[str]) -> Fraction:
    """Value of the phi re-evaluated over ``members`` (non-empty): 0 below quorum and for
    a missing required anchor; other merge failures propagate."""
    try:
        evaluation = view.evaluate(members)
    except PhiError as exc:
        if exc.reason == "quorum_not_met" or isinstance(exc.__cause__, MissingAnchor):
            return Fraction(0)
        raise
    return valuation.of_evaluation(evaluation)


class PhiGame(Game):
    """The exact merge game of a stored phi: players are its valid contributors.

    **What is computed.**  For a coalition ``S`` the phi is re-evaluated over the
    *recorded* outputs of the inputs in ``S`` (zero executor calls).  This is the pin
    game: the controlled direct effect of removing merge inputs with all recorded
    upstream outputs held fixed.  It equals the proposal-removal counterfactual (remove
    the lineage origins of the absent inputs -- the proposals they scored -- and
    re-execute) only when the players are separable (:meth:`PhiView.separability`).  ``semantics="auto"`` (default) therefore
    raises :class:`NonSeparableGame` for a non-separable phi; ``semantics="pin"`` computes
    the pin game regardless and :meth:`report` labels it (``"semantics": "pin"``,
    ``"separable": False``).  The total effect of a proposal on a non-separable graph
    needs re-execution and is not computed here (see ``jepadag.games.CounterfactualGame``
    where available).

    **Values.**  ``v(empty) = 0`` unless ``fixed`` is given.  For a non-empty ``S``:

    * ``value="corr"``: ``1[merge correct against gold]`` (normalized equality under the
      selector, or ``judge(answer_text, gold_text)``);
    * ``value="ans"``: ``1[outcome(S) == outcome(all valid contributors)]`` where an
      outcome is the normalized winner or the abstention;
    * ``value=callable``: ``value(selection)``, an ``int``, ``Fraction`` or finite
      ``float`` (a float is converted exactly with ``Fraction(float)``; :meth:`report`
      records ``"value": "custom:<qualname>"`` and whether any float was converted).
      :func:`value_field` builds the common case.  The callable has no logged identity:
      the report names it, nothing checks it.

    A coalition whose merge fails closed below the phi's quorum has value 0, and so does
    one on which an anchor-required selector (``on_missing_anchor="fail"``) finds no
    anchor.  Excluded contributors are not players; :attr:`n_valid` / :attr:`n_excluded` /
    :attr:`excluded` report the selection effect (J7).

    **Abstention.**  When the selector abstains on a coalition, the value is
    ``utility["abstained"]`` if a ``utility`` is declared: for ``value="corr"`` a mapping
    ``{"correct": a, "wrong": b, "abstained": c}`` of exact numbers (``int``/``Fraction``)
    that replaces the 1/0 above; for a callable value ``{"abstained": c}``.  Without a
    declared utility an abstaining coalition raises
    :class:`~jepadag.selectors.Abstained` (``value="ans"`` needs none).  ``v(empty)`` and
    coalitions below quorum stay 0 under any utility.

    **Removal policy.**  ``required=(ids,)``: these players stay players, and every
    coalition lacking one of them has value 0.  ``fixed=(ids,)``: these valid
    contributors are always present in the merge and are *not* players; then
    ``v(empty)`` is the value of the merge over the fixed inputs alone, and the Shapley
    values sum to ``v(N) - v(empty)``.  Both must name valid contributors.

    **Scale.**  Construction never enumerates.  :meth:`shapley` uses a closed form when
    one applies, enumerates up to :data:`~jepadag.attribution.MAX_PLAYERS` players and
    otherwise raises :class:`TooManyPlayers`; :meth:`estimate` samples.
    """

    def __init__(
        self,
        view: PhiView,
        gold: Any = None,
        value: Any = "corr",
        *,
        judge: Callable[[str, str], bool] | None = None,
        semantics: str = "auto",
        required: Iterable[str] = (),
        fixed: Iterable[str] = (),
        utility: Mapping[str, Any] | None = None,
    ) -> None:
        if semantics not in ("auto", "pin"):
            raise ValueError(f"semantics must be 'auto' or 'pin', got {semantics!r}")
        valuation = _Valuation(view, gold, value, judge, utility)
        required_ids = _id_tuple(required, "required")
        fixed_ids = _id_tuple(fixed, "fixed")
        valid = set(view.players)
        for what, ids in (("required", required_ids), ("fixed", fixed_ids)):
            unknown = [i for i in ids if i not in valid]
            if unknown:
                raise ValueError(f"{what} ids are not valid contributors of {view.phi_id}: {unknown}")
        both = sorted(set(required_ids) & set(fixed_ids), key=natural_key)
        if both:
            raise ValueError(f"ids cannot be both required and fixed: {both}")
        separability = view.separability()
        if semantics == "auto" and not separability.separable:
            raise NonSeparableGame(
                f"the players of phi {view.phi_id} are not separable ({separability.describe()}): "
                f"re-evaluating the merge over recorded outputs is not the proposal-removal game. "
                f"Pass semantics='pin' for the direct-effect game over the merge inputs.",
                separability,
            )
        self.view = view
        self.gold = gold
        self.value_kind = valuation.label
        self.judge = judge
        self.semantics = "pin"
        self.separability = separability
        self.required = required_ids
        self.fixed = fixed_ids
        self._valuation = valuation
        fixed_set = frozenset(fixed_ids)

        def v(coalition: frozenset) -> Fraction:
            for player in required_ids:
                if player not in coalition:
                    return Fraction(0)
            members = coalition | fixed_set
            if not members:
                return Fraction(0)
            return _members_value(view, valuation, members)

        players = tuple(p for p in view.players if p not in fixed_set)
        super().__init__(players, v, max_players=max(MAX_PLAYERS, len(players)))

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
        """Number of valid contributors (players plus ``fixed`` inputs)."""
        return self.view.n_valid

    @property
    def n_excluded(self) -> int:
        """Number of excluded inputs."""
        return self.view.n_excluded

    @property
    def excluded(self) -> dict[str, str]:
        """``{input_id: reason}`` of the excluded inputs."""
        return self.view.excluded

    @property
    def removal_policy(self) -> dict[str, Any]:
        """Canonical record of what removing a player means in this game:
        ``{"required": [...], "fixed": [...], "quorum_value": 0, "missing_anchor_value": 0}``
        (the last two are the values of a coalition below quorum and of one without a
        required anchor)."""
        return {
            "required": list(self.required),
            "fixed": list(self.fixed),
            "quorum_value": 0,
            "missing_anchor_value": 0,
        }

    # ------------------------------------------------------------------ Shapley
    def closed_form(self) -> dict[str, Fraction] | None:
        """Exact Shapley values by :func:`jepadag.attribution.selection_closed_form`, or
        ``None`` when no closed form applies.

        A closed form is used only when all of these hold: the value depends on the
        selected candidate alone (``"corr"``, ``"ans"`` or :func:`value_field`); the phi's
        quorum is 1; no ``required`` / ``fixed`` policy is set; and the selector
        configuration is one ``selection_closed_form`` supports.  If a single candidate
        makes the selector abstain and no abstention value is declared, this raises
        :class:`~jepadag.selectors.Abstained`, as enumeration would.
        """
        if not self.players or self.required or self.fixed or self.view.executor.min_valid != 1:
            return None
        candidates = self.view.candidates(self.players)
        values = self._valuation.of_candidates(candidates)
        if values is None:
            return None
        declared = self._valuation.abstain_value
        selector = self.selector
        phi = selection_closed_form(
            selector, candidates, values, abstain_value=0 if declared is None else declared,
        )
        if phi is None:
            return None
        if declared is None:
            # For the supported selectors a coalition abstains iff each of its members
            # does alone, so checking singletons finds every abstaining coalition.
            for cand in candidates:
                try:
                    selector.select([cand])  # Abstained propagates
                except MissingAnchor:
                    pass
        return {player: phi[player] for player in self.players}

    def _resolve(self, method: str) -> tuple[str, dict[str, Fraction]]:
        if method not in ("auto", "enumerate", "closed_form"):
            raise ValueError(f"method must be 'auto', 'enumerate' or 'closed_form', got {method!r}")
        n = len(self.players)
        if method != "enumerate":
            phi = self.closed_form()
            if phi is not None:
                return "closed_form", phi
            if method == "closed_form":
                raise ValueError(
                    f"no closed form applies to phi {self.phi_id} (selector {self.selector.name!r}, "
                    f"value {self.value_kind!r}, quorum {self.view.executor.min_valid}, "
                    f"removal policy {self.removal_policy})"
                )
        if n > MAX_PLAYERS:
            raise TooManyPlayers(
                f"phi {self.phi_id} has {n} players: exact Shapley by enumeration needs 2^{n} merges "
                f"(limit {MAX_PLAYERS}) and no closed form applies.  Use "
                f"PhiGame.estimate(n_permutations, seed, ...) for a sampled estimate with an interval."
            )
        return "enumerate", _enumerate_shapley(self.players, self, max_players=MAX_PLAYERS)

    def shapley(self, method: str = "auto") -> dict[str, Fraction]:  # type: ignore[override]
        """Exact Shapley values (Fractions, players order).

        ``method="auto"`` uses the closed form when :meth:`closed_form` returns one (any
        player count), otherwise enumerates all ``2^n`` coalitions when
        ``n <= MAX_PLAYERS``, otherwise raises :class:`TooManyPlayers`.
        ``"enumerate"`` forces enumeration (``TooManyPlayers`` above the limit);
        ``"closed_form"`` raises ``ValueError`` when none applies.  Both routes are
        exact, so they return equal vectors.
        """
        return self._resolve(method)[1]

    def estimate(self, n_permutations: int, seed: int, **kwargs: Any) -> ShapleyEstimate:
        """A sampled *estimate* of the Shapley values for any player count: a thin call
        to :func:`jepadag.attribution.shapley_estimate` (``antithetic``,
        ``marginal_range``, ``confidence`` pass through; see there for what the interval
        does and does not guarantee).  Costs ``1 + n * n_permutations`` phi
        re-evaluations and zero executor calls."""
        return shapley_estimate(self, n_permutations, seed=seed, **kwargs)

    def axioms(self, phi: Mapping[Any, Fraction] | None = None) -> dict[str, Any]:
        """Enumerative axiom report (:func:`jepadag.attribution.check_axioms`);
        :class:`TooManyPlayers` above ``MAX_PLAYERS``."""
        if len(self.players) > MAX_PLAYERS:
            raise TooManyPlayers(
                f"the axiom checks enumerate 2^{len(self.players)} coalitions (limit {MAX_PLAYERS})"
            )
        return check_axioms(self.players, self, phi, max_players=MAX_PLAYERS)

    def report(self, method: str = "auto", *, estimate: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Attribution report.

        Always present: ``run_id``, ``phi_id``, ``players``, ``shapley``, ``loo``
        (Fractions), ``v_full``, ``v_empty``, ``efficiency``, ``symmetry``,
        ``null_player``, ``symmetric_pairs``, ``null_players``, ``n_valid``,
        ``n_excluded``, ``excluded``, ``selector`` (descriptor), ``value``, ``method``,
        ``semantics`` (always ``"pin"``: see the class docstring), ``separable``,
        ``separability`` (:meth:`SeparabilityReport.to_dict`), ``removal_policy``,
        ``utility`` and ``float_converted`` (a custom value returned a float that was
        converted exactly; reflects the evaluations made so far, which include all those
        behind this report).

        ``method``:

        * ``"auto"`` -- ``"enumerate"`` when ``n <= MAX_PLAYERS`` (the full enumerative
          report), ``"closed_form"`` above (:class:`TooManyPlayers` if none applies);
        * ``"enumerate"`` -- Shapley and all three axiom checks by enumeration;
        * ``"closed_form"`` -- Shapley from :meth:`closed_form`.  The enumerative fields
          ``symmetry``, ``null_player``, ``symmetric_pairs`` and ``null_players`` are
          ``None`` (not checked), and ``efficiency`` is checked from the sum:
          ``sum(shapley) == v_full - v_empty``;
        * ``"estimate"`` -- ``estimate`` must hold the keyword arguments of
          :meth:`estimate`; ``shapley`` then holds the *estimated* values and the report
          gains ``"estimate"`` (``stderr``, ``ci``, ``ci_method``, ``confidence``,
          ``n_permutations``, ``n_units``, ``evaluations``, ``antithetic``, ``seed``).
          Axiom fields are ``None`` except ``efficiency`` (from the sum; it holds exactly
          for permutation sampling because every permutation's marginals telescope).
        """
        n = len(self.players)
        if method == "auto":
            method = "enumerate" if n <= MAX_PLAYERS else "closed_form"
            if method == "closed_form" and self.closed_form() is None:
                self._resolve("auto")  # raises TooManyPlayers
        estimated: ShapleyEstimate | None = None
        if method == "estimate":
            if estimate is None:
                raise ValueError("method='estimate' needs estimate={'n_permutations': ..., 'seed': ...}")
            estimated = self.estimate(**dict(estimate))
            phi = dict(estimated.values)
        elif estimate is not None:
            raise ValueError("estimate= is only used with method='estimate'")
        else:
            method, phi = self._resolve(method)
        v_full = self(self.grand)
        v_empty = self(frozenset())
        if method == "enumerate":
            axioms = check_axioms(self.players, self, phi, max_players=MAX_PLAYERS)
        else:
            axioms = {
                "efficiency": sum(phi.values(), Fraction(0)) == v_full - v_empty,
                "symmetry": None,
                "null_player": None,
                "symmetric_pairs": None,
                "null_players": None,
            }
        report = {
            "run_id": self.run_id,
            "phi_id": self.phi_id,
            "players": list(self.players),
            "shapley": phi,
            "loo": self.loo(),
            "v_full": v_full,
            "v_empty": v_empty,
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
            "method": method,
            "semantics": self.semantics,
            "separable": self.separability.separable,
            "separability": self.separability.to_dict(),
            "removal_policy": self.removal_policy,
            "utility": self._valuation.utility_dict(),
            "float_converted": self._valuation.float_converted,
        }
        if estimated is not None:
            report["estimate"] = {
                "stderr": dict(estimated.stderr),
                "ci": dict(estimated.ci),
                "ci_method": estimated.ci_method,
                "confidence": estimated.confidence,
                "n_permutations": estimated.n_permutations,
                "n_units": estimated.n_units,
                "evaluations": estimated.evaluations,
                "antithetic": estimated.antithetic,
                "seed": estimated.seed,
            }
        return report


def phi_game(
    log: EventLog,
    run_id: str,
    phi_id: str,
    gold: Any = None,
    value: Any = "corr",
    *,
    registry: SelectorRegistry | Iterable[Selector] | None = None,
    judge: Callable[[str, str], bool] | None = None,
    semantics: str = "auto",
    required: Iterable[str] = (),
    fixed: Iterable[str] = (),
    utility: Mapping[str, Any] | None = None,
) -> PhiGame:
    """Return the exact merge game ``v(S)`` of a stored phi (see :class:`PhiGame`).

    ``game(S)`` evaluates one coalition (a Fraction); ``game.shapley()``, ``game.loo()``
    and ``game.report()`` give exact attribution over the valid contributors.  Every
    coalition is a pure re-evaluation over recorded outputs: zero executor calls.  With
    the default ``semantics="auto"`` a phi whose players are not separable raises
    :class:`NonSeparableGame`; ``semantics="pin"`` returns the direct-effect game over
    the merge inputs (labelled in the report).
    """
    view = PhiView.load(log, run_id, phi_id, registry=registry)
    return PhiGame(view, gold, value, judge=judge, semantics=semantics, required=required,
                   fixed=fixed, utility=utility)


def budget_curve(
    view: PhiView,
    value: Any = "corr",
    *,
    gold: Any = None,
    judge: Callable[[str, str], bool] | None = None,
    utility: Mapping[str, Any] | None = None,
    over: str = "inputs",
) -> list[Fraction]:
    """Exact values of the phi over its first ``n`` inputs, for ``n = 1 .. K``, from one
    stored run (zero executor calls).

    Entry ``n - 1`` is the value of :meth:`PhiView.prefix` ``(n, over=over)`` under
    ``value`` / ``gold`` / ``judge`` / ``utility`` exactly as in :class:`PhiGame`
    (``"corr"``, ``"ans"`` -- agreement with the full merge -- or a callable); a prefix
    below the phi's quorum, or without a required anchor, has value 0.  The curve is
    nested by construction: every point re-merges recorded outputs of the same run.  It
    is the budget curve of separate ``K = n`` runs only under the conditions stated at
    :meth:`PhiView.prefix`, and -- like every pin computation -- only for separable
    players; this function does not check either.
    """
    valuation = _Valuation(view, gold, value, judge, utility)
    if over not in ("inputs", "players"):
        raise ValueError("over must be 'inputs' or 'players'")
    total = len(view.inputs if over == "inputs" else view.players)
    return [_members_value(view, valuation, view._prefix_ids(n, over)) for n in range(1, total + 1)]


# ====================================================================== verifier ledger


class _CheckedFallback:
    """Delegates to the fallback selector; turns its abstention into :class:`FallbackAbstained`."""

    def __init__(self, selector: Selector) -> None:
        self._selector = selector

    def __getattr__(self, name: str) -> Any:
        return getattr(self._selector, name)

    def select(self, candidates: Iterable[Candidate]) -> Selection:
        try:
            return self._selector.select(candidates)
        except Abstained as exc:
            raise FallbackAbstained(
                f"fallback selector {self._selector.name!r} abstained on a verifier-absent coalition "
                f"({exc.reason}); verifier_ledger needs a fallback that always answers"
            ) from exc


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
    lineage: Any = "auto",
    s1_validity: ValidityFilter | None = None,
    semantics: str = "auto",
) -> dict[str, Any]:
    """The verifier as a Shapley player at a stored phi (zero executor calls).

    A coalition containing ``verifier`` is merged by the logged selector (resolved by
    identity) over recorded verifier outputs; a coalition without it by the declared
    ``fallback_selector`` over outputs *stripped* of ``strip_fields`` (a fallback that
    needs a stripped field fails closed; one that abstains raises
    :class:`FallbackAbstained`).  Coalitions with fewer contributors than the phi's
    quorum have value 0.

    **Which outputs the verifier-absent world reads** (``ledger_mode`` in the result).
    Each phi input is a lineage: a proposal and the S2 call that scored it
    (:meth:`PhiView.lineage`).  An excluded phi input is classified with ``s1_validity``
    (default ``ValidityFilter(required_fields=(key,), timeout_field="timed_out")``)
    applied to its origin proposal: ``excluded_by_s1`` when the proposal itself did not
    complete or is invalid, ``excluded_by_s2`` when the proposal is valid and only the S2
    step failed.

    * ``"legacy"`` -- no input is excluded by S2.  Players are the phi's valid
      contributors plus the verifier, and the fallback reads the stripped *verifier*
      outputs (:func:`jepadag.attribution.verifier_player_game`); nothing differs from
      the computation without lineage.
    * ``"lineage"`` -- some S2 call failed for a proposal S1 did produce.  Players are
      all lineages with an S1-valid proposal (named by their phi input ids, the
      S2-failed ones included) plus the verifier.  Verifier-present coalitions merge the
      valid verifier outputs among them with the logged selector; verifier-absent
      coalitions merge the stripped *proposer* outputs of their S1-valid lineages with
      the fallback.  An S2 failure therefore cannot remove a proposal from the S1-only
      world.  The quorum counts valid verifier outputs in the first case and S1-valid
      proposals in the second.

    ``lineage="auto"`` (default) picks the mode as above and raises
    :class:`UnseparableVerifier` when an excluded input's proposal cannot be identified.
    ``lineage=False`` forces the legacy computation and raises
    :class:`UnseparableVerifier` when an input is excluded by S2 (the case in which the
    legacy number is wrong).

    **Separability.**  Both modes hold recorded outputs fixed.  With
    ``semantics="auto"`` (default) :class:`NonSeparableGame` is raised unless the players
    are separable (:meth:`PhiView.separability`); ``semantics="pin"`` computes the pin
    ledger anyway.  Separability is a graph property: S2 information that reaches the
    merge through fields not listed in ``strip_fields`` is not detected.

    Returns ``{"delta_v"`` (v(N) - v(N \\ {V})), ``"verdict"`` (``"rescued"``,
    ``"broke"`` or ``"neutral"``), ``"phi_v"`` (the verifier's Shapley value),
    ``"loo_v"``, ``"shapley"``, ``"loo"`` (all Fractions), ``"v_full"``,
    ``"v_without_verifier"``, ``"players"``, ``"verifier"``, ``"n_valid"``,
    ``"n_excluded"``, ``"excluded"`` (the phi's own partition), ``"excluded_by_s1"``,
    ``"excluded_by_s2"``, ``"lineage"``, ``"ledger_mode"``, ``"semantics"``,
    ``"separable"``, ``"selector"`` and ``"fallback"`` (descriptors), ``"strip_fields"``,
    ``"fallback_keys"``, ``"game"}``.  Shapley is by enumeration, so more than
    ``MAX_PLAYERS - 1`` lineages raise ``ValueError``.
    """
    if not isinstance(fallback_selector, Selector):
        raise TypeError("fallback_selector must be a Selector")
    if lineage != "auto" and lineage is not False:
        raise ValueError(f"lineage must be 'auto' or False, got {lineage!r}")
    if semantics not in ("auto", "pin"):
        raise ValueError(f"semantics must be 'auto' or 'pin', got {semantics!r}")
    if value not in ("corr", "ans"):
        raise ValueError(f"value must be 'corr' or 'ans', got {value!r}")
    if isinstance(strip_fields, str):
        raise TypeError("strip_fields must be a sequence of field names, not a str")
    strip = tuple(strip_fields)
    view = PhiView.load(log, run_id, phi_id, registry=registry)
    selector = view.selector
    if s1_validity is None:
        s1_validity = ValidityFilter(required_fields=(selector.key,), timeout_field="timed_out")
    elif not isinstance(s1_validity, ValidityFilter):
        raise TypeError("s1_validity must be a ValidityFilter")
    graph = view.graph
    origins = view.lineage()

    def proposal_of(input_id: str) -> Any:
        """The recorded S1 output (or failed-input record) behind one phi input."""
        origin = origins[input_id]
        if origin is None:
            return graph.inputs_of(view.phi_id, include=(input_id,))[input_id]
        return graph.inputs_of(input_id, include=(origin,))[origin]

    by_s1: dict[str, str] = {}
    by_s2: dict[str, str] = {}
    unidentified: list[str] = []
    for input_id, reason in view.report.excluded.items():
        if origins[input_id] is None and graph.nodes[input_id].inputs:
            unidentified.append(input_id)
            continue
        if origins[input_id] is None:
            by_s1[input_id] = reason
            continue
        s1_reason = s1_validity.check(proposal_of(input_id))
        if s1_reason is None:
            by_s2[input_id] = reason
        else:
            by_s1[input_id] = s1_reason
    if lineage is False:
        if by_s2:
            raise UnseparableVerifier(
                f"phi {phi_id}: the S2 call failed for proposals that S1 did produce "
                f"({by_s2}); the legacy ledger would drop them from the verifier-absent world. "
                f"Use lineage='auto'.",
                by_s2,
            )
    elif unidentified:
        raise UnseparableVerifier(
            f"phi {phi_id}: cannot identify the proposal behind excluded input(s) {unidentified} "
            f"(several inputs and no matching params['proposal']), so an S1 failure cannot be told "
            f"from an S2 failure.  Pass lineage=False for the legacy computation.",
            unidentified,
        )
    lineage_ids = tuple(sorted(set(view.players) | set(by_s2), key=natural_key))
    separability = view.separability(lineage_ids)
    if semantics == "auto" and not separability.separable:
        raise NonSeparableGame(
            f"the lineages of phi {phi_id} are not separable ({separability.describe()}): the "
            f"verifier's information reaches the merge through recorded outputs that the ledger holds "
            f"fixed.  Pass semantics='pin' for the pin ledger.",
            separability,
        )
    quorum = view.executor.min_valid
    checked_fallback = _CheckedFallback(fallback_selector)
    if not by_s2:
        mode = "legacy"
        candidates = view.candidates()
        if not candidates:
            raise ValueError(f"phi {phi_id} has no valid contributors")
        result = verifier_player_game(
            candidates, selector, checked_fallback, gold, strip,  # type: ignore[arg-type]
            verifier=verifier, value=value, judge=judge,
        )
        game: Game = result["game"]
        fallback_keys = result["fallback_keys"]
        if quorum > 1:
            base = game

            def v_quorum(coalition: frozenset) -> Fraction:
                return Fraction(0) if len(coalition - {verifier}) < quorum else base(coalition)

            game = Game(base.players, v_quorum)
    else:
        mode = "lineage"
        if selector.key != fallback_selector.key:
            raise ValueError(f"with_v reads {selector.key!r} but without_v reads {fallback_selector.key!r}")
        if verifier in lineage_ids:
            raise ValueError(f"verifier player id {verifier!r} collides with a candidate id")
        if value == "corr" and gold is None:
            raise ValueError("value='corr' requires gold")
        with_v = {c.id: c for c in view.candidates()}
        without_v: dict[str, Candidate] = {}
        for input_id in lineage_ids:
            proposal = proposal_of(input_id)
            if s1_validity.check(proposal) is None:
                without_v[input_id] = Candidate(input_id, proposal).without_fields(strip)
        fallback_keys = sorted({k for c in without_v.values() for k in c.output})
        target: str | None = None
        if value == "ans":
            if view.full is None or view.full.selection is None:
                raise ValueError("value='ans' needs a phi whose full merge selects a candidate")
            full_selection = view.full.selection
            target = selector.normalize_value(selector.raw_answer(full_selection.output, full_selection.chosen_id))

        def v_lineage(coalition: frozenset) -> int:
            present = verifier in coalition
            pool_of = with_v if present else without_v
            pool = [pool_of[i] for i in lineage_ids if i in coalition and i in pool_of]
            if not pool or len(pool) < quorum:
                return 0
            chosen_by: Any = selector if present else checked_fallback
            selection = chosen_by.select(pool)
            if value == "corr":
                return int(_correct(chosen_by, selection, gold, judge))
            raw = chosen_by.raw_answer(selection.output, selection.chosen_id)
            return int(selector.normalize_value(raw) == target)

        game = Game(lineage_ids + (verifier,), v_lineage)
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
        "excluded_by_s1": by_s1,
        "excluded_by_s2": by_s2,
        "lineage": origins,
        "ledger_mode": mode,
        "semantics": "pin",
        "separable": separability.separable,
        "selector": selector.describe(),
        "fallback": fallback_selector.describe(),
        "strip_fields": list(strip),
        "fallback_keys": fallback_keys,
        "game": game,
    }

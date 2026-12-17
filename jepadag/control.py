"""Control flow as data: routers, refinement loops, budgets and anytime activities.

Standard library only.  Nothing here changes the runner, the fold or the log format: every
construct compiles to ordinary :class:`~jepadag.graph.NodeSpec` nodes whose *params* carry
the whole declaration (under the reserved params key ``"control"``) and whose *output*
carries the decision.  Both are logged and hash-covered like any other node, so a run that
uses this module replays, verifies and serves as a counterfactual source with the existing
machinery.  A run that does not use it is unaffected.

What the module provides

* **Routing** (:class:`RouteSpec`, :func:`router_executor`, :func:`force_branch`,
  :func:`router_game`, :func:`routers_game`).  A router node declares a set of named
  branches, each a template of node specs.  Its executor only *names* a branch; this module
  expands the declared template.  The decision, whether it was forced, the declared
  default and (optionally) the propensities the router reported are in the node's output.
  ``force_branch`` is the intervention do(decision := branch): the run is re-executed down
  another declared branch.
* **Gates and cascades** (:func:`build_gate`, :func:`build_cascade`,
  :class:`ThresholdRule`).  Cheap stage first; a logged threshold rule on a logged
  confidence decides whether the next stage runs.
* **Loops** (:class:`LoopSpec`, :func:`loop_executor`, :func:`stop_at_round`,
  :func:`run_more_rounds`, :func:`round_game`).  A refinement loop is a chain of *governor*
  nodes, one per round, each with a logged continue/stop decision, under a declared cap.
  Round ``r`` re-creates the body keys as new generations with the logical addresses
  ``["loop", name, r, key]``, so interventions bind to a round wherever it is re-created.
* **Budgets** (:class:`BudgetSpec`, the ``"control.ledger"`` kind).  A budget is a root
  node; routers and governors read it as an input and write the updated ledger into their
  output.  Consumption is therefore dataflow, and replay is exact.
* **Anytime activities** (:func:`record_anytime`, :func:`anytime_handlers`).  A
  deadline-bounded computation records the work units it consumed; a counterfactual
  re-executes it to the recorded count instead of to a wall-clock deadline.

What is guaranteed

* A router or governor node that completes named a declared branch / respected its cap;
  anything else fails the node terminally with a reason code (``"undeclared_branch"``,
  ``"cap_exceeded"``, ``"budget_overrun"``, ...).  :func:`verify_control` re-derives every
  expansion from the logged declaration and decision and reports any difference, so an
  expansion fused into executor code (or written by hand through ``replace_outputs``) is
  detected from the log alone.
* Forced decisions are logged as forced (``"forced": true``) in the node's params and
  output; they are ``replace_params`` interventions, so they are inherited by chained
  counterfactuals and bind by address or key to re-created nodes.
* A budget ledger is a pure function of logged inputs.  Spending more than the limit fails
  the charging node (``"budget_overrun"``); it is never clipped.

What is not guaranteed

* Declarations are data, not proofs: a ``decide`` callable is identified only if it has a
  ``describe()`` method; reported propensities are recorded, not checked against anything;
  metered amounts are what the metered nodes *report* in their output, not what the runner
  billed.
* The router and round games are re-execution games: their values are exact for the stored
  runs they make, and they inherit every limit of
  :class:`~jepadag.games.CounterfactualGame` (stochastic nodes re-draw unless reused, a
  replacement executor is not inherited, and so on).
* The value of a router depends on the declared default branch, and the value of a round
  on the declared :class:`UnrollPolicy`.  Both are part of the report; neither is canonical.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Iterable, Mapping, Sequence

from .activities import Context, is_failed_input
from .canonical import as_tree, decode, dumps_tree, to_canonical
from .games import Absent, CounterfactualGame, _number, stored_result
from .graph import Graph, GraphError, JoinSpec, NodeSpec, NodeState, spec_from_dict, split_id
from .log import EventLog
from .runner import ExecutionResult, Runner, RunResult, Target, TerminalError, load_run

__all__ = [
    "CONTROL_PARAM",
    "BUDGET_UNITS",
    "ANYTIME_UNITS_KIND",
    "ROUTER_KIND",
    "GATE_KIND",
    "LOOP_KIND",
    "BUDGET_KIND",
    "LEDGER_KIND",
    "EMIT_KIND",
    "ControlError",
    "UndeclaredBranch",
    "CapExceeded",
    "BudgetOverrun",
    "AnytimeUnreplayable",
    "ControlViolation",
    "BranchFailed",
    "ThresholdRule",
    "BudgetSpec",
    "RouteSpec",
    "RouteView",
    "UnrollPolicy",
    "LoopSpec",
    "LoopView",
    "router_executor",
    "loop_executor",
    "control_executors",
    "ledger_node",
    "build_gate",
    "build_cascade",
    "route_decisions",
    "loop_rounds",
    "verify_control",
    "branch_intervention",
    "stop_intervention",
    "extend_intervention",
    "skip_intervention",
    "unroll_intervention",
    "apply_interventions",
    "force_branch",
    "stop_at_round",
    "run_more_rounds",
    "unroll",
    "router_game",
    "routers_game",
    "round_game",
    "record_anytime",
    "anytime_handlers",
]

CONTROL_PARAM = "control"
BUDGET_UNITS = ("calls", "cost", "work_units")
ANYTIME_UNITS_KIND = "control.anytime.units"
ROUTER_KIND = "control.router"
GATE_KIND = "control.gate"
LOOP_KIND = "control.loop"
BUDGET_KIND = "control.budget"
LEDGER_KIND = "control.ledger"
EMIT_KIND = "control.emit"

_OPS = {
    ">=": lambda a, b: a >= b,
    ">": lambda a, b: a > b,
    "<=": lambda a, b: a <= b,
    "<": lambda a, b: a < b,
    "==": lambda a, b: a == b,
}
_UNROLL_ABSENT = ("passthrough", "truncate")
_UNROLL_STOPS = ("recorded", "rule")
_COLLECT = ("last", "all")
_PROPENSITY_TOLERANCE = 1e-9


# ====================================================================== errors
class ControlError(TerminalError):
    """A control-flow declaration was violated.

    Raised inside an executor it fails the node terminally (never retried) with
    ``reason`` as the node's error reason; raised by a helper of this module it is raised
    before anything is logged.
    """

    default_reason = "control_violation"

    def __init__(self, message: str = "", *, reason: str | None = None) -> None:
        super().__init__(message, reason=reason or self.default_reason)


class UndeclaredBranch(ControlError):
    """A router (or a ``force_branch`` call) named a branch the route does not declare."""

    default_reason = "undeclared_branch"


class CapExceeded(ControlError):
    """A loop was asked to run beyond its declared cap."""

    default_reason = "cap_exceeded"


class BudgetOverrun(ControlError):
    """A ledger was charged, or a branch needs, more than the budget has left."""

    default_reason = "budget_overrun"


class AnytimeUnreplayable(ControlError):
    """An anytime activity cannot be re-executed to its recorded work-unit count."""

    default_reason = "anytime_unreplayable"


class ControlViolation(ValueError):
    """:func:`verify_control` found a logged expansion or decision that the logged
    declaration does not produce.  ``problems`` lists them."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


class BranchFailed(RuntimeError):
    """A branch run of :func:`router_game` did not produce a terminal output.
    ``failures`` maps the branch to the run id and status."""

    def __init__(self, failures: Mapping[str, Mapping[str, Any]]) -> None:
        self.failures = {k: dict(v) for k, v in failures.items()}
        super().__init__(f"branches without a terminal output: {sorted(self.failures)}")


# ====================================================================== small helpers
def _amount(value: Any, what: str, *, error: type[Exception] = ValueError) -> Any:
    """Return ``value`` if it is a finite, non-negative int, float or Fraction."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise error(f"{what} must be a non-negative number, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise error(f"{what} must be finite, got {value!r}")
    if value < 0:
        raise error(f"{what} must be >= 0, got {value!r}")
    return value


def _spec_tuple(specs: Any, what: str) -> tuple[NodeSpec | JoinSpec, ...]:
    if isinstance(specs, (NodeSpec, JoinSpec)):
        specs = (specs,)
    out = tuple(specs)
    for spec in out:
        if not isinstance(spec, (NodeSpec, JoinSpec)):
            raise TypeError(f"{what} must contain NodeSpec / JoinSpec objects, got {type(spec).__name__}")
    keys = [spec.key for spec in out]
    if len(set(keys)) != len(keys):
        raise GraphError(f"{what}: duplicate keys {sorted(k for k in set(keys) if keys.count(k) > 1)}")
    return out


def _user_params(params: Any, what: str) -> dict:
    if not isinstance(params, Mapping):
        raise TypeError(f"{what} must be a mapping")
    if CONTROL_PARAM in params:
        raise ValueError(f"{what} may not use the reserved key {CONTROL_PARAM!r}")
    return dict(params)


def _describe(obj: Any, what: str) -> Any:
    """Canonical identity record of a rule: a mapping, or an object with ``describe()``."""
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return to_canonical(dict(obj))
    describe = getattr(obj, "describe", None)
    if callable(describe) and not isinstance(obj, type):
        return to_canonical(dict(describe()))
    raise TypeError(f"{what} must be a mapping or an object with describe()")


def _control(ctx: Context, kind: str) -> dict:
    declared = ctx.params.get(CONTROL_PARAM)
    if not isinstance(declared, Mapping) or declared.get("type") != kind:
        raise ControlError(
            f"node {ctx.node_id!r}: params[{CONTROL_PARAM!r}] does not declare a {kind!r} "
            "(build the node with this module's spec classes)",
            reason="control_undeclared",
        )
    return dict(declared)


def _matching(ctx: Context, ref: str) -> list[str]:
    """Input ids named by ``ref`` (an id, or a lineage key)."""
    return [nid for nid in ctx.inputs if nid == ref or split_id(nid)[0] == ref]


def _one_input(ctx: Context, ref: str, what: str) -> str:
    found = _matching(ctx, ref)
    if len(found) != 1:
        raise ControlError(
            f"node {ctx.node_id!r}: {what} {ref!r} names {len(found)} inputs, expected exactly one",
            reason="control_input_missing",
        )
    return found[0]


def _read_path(value: Any, path: Sequence[str]) -> Any:
    for part in path:
        if not isinstance(value, Mapping) or part not in value:
            raise KeyError(part)
        value = value[part]
    return value


# ====================================================================== rules
@dataclass(frozen=True)
class ThresholdRule:
    """A pure, logged rule: ``output[field] <op> value``.

    ``field`` is a key or a tuple path into a node output; ``op`` is one of ``>=``, ``>``,
    ``<=``, ``<``, ``==``; ``value`` is a number.  ``step`` (loops only) names the body key
    whose output is read; the default is the loop's carry step.  The rule's record
    (:meth:`describe`) is stored in the params of the node that applies it, so the rule is
    part of the log and ``replace_params`` can change it (do(threshold)).

    Evaluation fails closed: a missing field, a non-number or a failed input fails the
    node (reason ``"rule_unreadable"``) instead of counting as "rule does not hold".
    """

    field: Any
    op: str
    value: Any
    step: str | None = None

    def __post_init__(self) -> None:
        path = (self.field,) if isinstance(self.field, str) else tuple(self.field)
        if not path or not all(isinstance(p, str) and p for p in path):
            raise ValueError("field must be a non-empty str or a tuple of them")
        object.__setattr__(self, "field", path)
        if self.op not in _OPS:
            raise ValueError(f"op must be one of {sorted(_OPS)}, got {self.op!r}")
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float, Fraction)):
            raise ValueError("value must be a number")
        if self.step is not None and (not isinstance(self.step, str) or not self.step):
            raise ValueError("step must be a non-empty str")

    def describe(self) -> dict:
        """The canonical record logged with the node that applies the rule."""
        out = {"rule": "threshold", "version": 1, "field": list(self.field), "op": self.op, "value": self.value}
        if self.step is not None:
            out["step"] = self.step
        return out


def _apply_rule(rule: Mapping[str, Any], output: Any, node_id: str) -> tuple[bool, Any]:
    """Evaluate a logged threshold rule record on one output; return (holds, observed)."""
    if rule.get("rule") != "threshold" or rule.get("op") not in _OPS:
        raise ControlError(f"node {node_id!r}: unknown rule record {dict(rule)!r}", reason="rule_unreadable")
    if is_failed_input(output):
        raise ControlError(f"node {node_id!r}: the rule's subject did not complete", reason="rule_unreadable")
    try:
        observed = _read_path(output, list(rule["field"]))
    except KeyError as exc:
        raise ControlError(
            f"node {node_id!r}: rule field {rule['field']} is missing ({exc})", reason="rule_unreadable"
        ) from None
    if isinstance(observed, bool) or not isinstance(observed, (int, float, Fraction)):
        raise ControlError(
            f"node {node_id!r}: rule field {rule['field']} is not a number: {observed!r}",
            reason="rule_unreadable",
        )
    if isinstance(observed, float) and not math.isfinite(observed):
        raise ControlError(f"node {node_id!r}: rule field is not finite", reason="rule_unreadable")
    return bool(_OPS[rule["op"]](observed, rule["value"])), observed


# ====================================================================== budgets
@dataclass(frozen=True)
class BudgetSpec:
    """A logged budget: ``limit`` units of ``unit`` (one of :data:`BUDGET_UNITS`).

    :meth:`node` is a root node of kind ``"control.budget"`` whose output is the opening
    ledger ``{"budget": {"unit", "limit", "consumed": 0, "remaining": limit, "charged": [],
    "root": <its id>}}``.  A router, governor or ``"control.ledger"`` node that declares
    ``budget=<key>`` takes a ledger-carrying node as an input, charges the amounts its
    metered inputs report and writes the new ledger into its own output, which the next
    control node reads.  The ledger is dataflow: replay recomputes the same numbers and
    do(budget) is an ordinary ``replace_params`` / ``replace_outputs`` on the budget node.

    Use ints or Fractions for exact arithmetic; floats are added in input order (which is
    deterministic, but ``0.1 + 0.2 > 0.3``).  Not provided: metering from the runner's own
    billed costs.  Amounts are what the metered nodes report.
    """

    key: str = "budget"
    unit: str = "calls"
    limit: Any = 0
    address: Any = None

    def __post_init__(self) -> None:
        if self.unit not in BUDGET_UNITS:
            raise ValueError(f"unit must be one of {BUDGET_UNITS}, got {self.unit!r}")
        _amount(self.limit, "limit")

    def node(self) -> NodeSpec:
        """The root node that logs the budget."""
        return NodeSpec(
            self.key,
            BUDGET_KIND,
            params={CONTROL_PARAM: {"type": "budget", "unit": self.unit, "limit": self.limit}},
            address=self.address,
        )


def _budget_use(source: str | None, meter: Iterable[str], field_name: str, what: str) -> dict | None:
    meter = tuple(meter)
    if source is None:
        if meter:
            raise ValueError(f"{what}: meter needs budget=<key of a ledger-carrying node>")
        return None
    if not isinstance(source, str) or not source:
        raise TypeError(f"{what}: budget must be the key or id of a ledger-carrying node")
    if not all(isinstance(m, str) and m for m in meter):
        raise TypeError(f"{what}: meter must list keys or ids")
    if not isinstance(field_name, str) or not field_name:
        raise TypeError(f"{what}: budget_field must be a non-empty str")
    return {"source": source, "meter": list(meter), "field": field_name}


def _settle(ctx: Context, use: Mapping[str, Any], *, source: str | None = None, charge: bool = True) -> dict:
    """Read the ledger from the declared source input, charge the metered inputs and
    return the new ledger.  Fails closed on a missing ledger, an unreported amount, a
    failed metered input and an overrun."""
    src = _one_input(ctx, source or use["source"], "budget source")
    prior = ctx.inputs[src]
    ledger = None if is_failed_input(prior) else prior.get("budget") if isinstance(prior, Mapping) else None
    if not isinstance(ledger, Mapping) or not {"unit", "limit", "consumed"} <= set(ledger):
        raise ControlError(
            f"node {ctx.node_id!r}: input {src!r} carries no budget ledger", reason="budget_missing"
        )
    consumed = _amount(ledger["consumed"], "ledger consumed", error=ControlError)
    limit = _amount(ledger["limit"], "ledger limit", error=ControlError)
    charged: list[dict] = []
    if charge:
        for ref in use["meter"]:
            for nid in _matching(ctx, ref) or [None]:
                if nid is None:
                    raise ControlError(
                        f"node {ctx.node_id!r}: metered node {ref!r} is not an input",
                        reason="budget_unreported",
                    )
                out = ctx.inputs[nid]
                if is_failed_input(out) or not isinstance(out, Mapping) or use["field"] not in out:
                    raise ControlError(
                        f"node {ctx.node_id!r}: metered input {nid!r} reports no {use['field']!r}",
                        reason="budget_unreported",
                    )
                try:
                    amount = _amount(out[use["field"]], f"{nid}.{use['field']}")
                except ValueError as exc:
                    raise ControlError(f"node {ctx.node_id!r}: {exc}", reason="budget_unreported") from None
                consumed = consumed + amount
                charged.append({"node": nid, "amount": amount})
    if consumed > limit:
        raise BudgetOverrun(
            f"node {ctx.node_id!r}: budget overrun: {consumed!r} {ledger['unit']} consumed, limit {limit!r}"
        )
    return {
        "unit": ledger["unit"],
        "limit": limit,
        "consumed": consumed,
        "remaining": limit - consumed,
        "charged": charged,
        "root": ledger.get("root", src),
        "via": src,
    }


class _BuiltIn:
    """Base of the built-in executors: a stable logged identity."""

    name = ""
    version = 1

    def describe(self) -> dict:
        return {"name": self.name, "version": self.version}


class _BudgetExecutor(_BuiltIn):
    name = "jepadag.control.budget"

    def __call__(self, ctx: Context) -> dict:
        declared = _control(ctx, "budget")
        if declared.get("unit") not in BUDGET_UNITS:
            raise ControlError(f"node {ctx.node_id!r}: unknown budget unit", reason="control_undeclared")
        limit = _amount(declared.get("limit"), "budget limit", error=ControlError)
        return {
            "budget": {
                "unit": declared["unit"],
                "limit": limit,
                "consumed": 0,
                "remaining": limit,
                "charged": [],
                "root": ctx.node_id,
            }
        }


class _LedgerExecutor(_BuiltIn):
    name = "jepadag.control.ledger"

    def __call__(self, ctx: Context) -> dict:
        declared = _control(ctx, "ledger")
        return {"budget": _settle(ctx, declared["budget"])}


class _EmitExecutor(_BuiltIn):
    """Copies its inputs' outputs: ``{"from": [ids], "values": [outputs], "value": last}``.
    Used as the single exit node of a branch or a loop, so that the consumer of a control
    construct has one key to read whatever path was taken."""

    name = "jepadag.control.emit"

    def __call__(self, ctx: Context) -> dict:
        if not ctx.inputs:
            raise ControlError(f"node {ctx.node_id!r}: emit needs an input", reason="control_input_missing")
        ids = list(ctx.inputs)
        values = [ctx.inputs[i] for i in ids]
        return {"from": ids, "values": values, "value": values[-1]}


def ledger_node(key: str, budget: str, meter: Iterable[str], *, budget_field: str = "spent", address: Any = None) -> NodeSpec:
    """A ``"control.ledger"`` node: charges ``meter`` to the ledger carried by ``budget``
    and outputs the new ledger.  Fails (``"budget_overrun"``) when the limit is exceeded."""
    use = _budget_use(budget, meter, budget_field, "ledger_node")
    assert use is not None
    return NodeSpec(
        key,
        LEDGER_KIND,
        inputs=(budget, *use["meter"]),
        params={CONTROL_PARAM: {"type": "ledger", "budget": use}},
        address=address,
    )



# ====================================================================== routing
@dataclass(frozen=True)
class RouteView:
    """What a ``decide(ctx, view)`` callable of :func:`router_executor` is shown besides
    the context: the route ``name``, the declared ``branches`` (names, sorted), the declared
    ``default`` (or ``None``), the ledger after this node's charges (``budget``; ``None``
    without a budget) and the declared ``reserve`` per branch."""

    name: str
    branches: tuple[str, ...]
    default: str | None
    budget: Mapping[str, Any] | None
    reserve: Mapping[str, Any]


@dataclass(frozen=True)
class RouteSpec:
    """A router node whose output names one of a set of declared branches.

    ``key`` / ``kind`` / ``inputs`` / ``params`` / ``address`` / ``allow_failed_inputs``
    are those of the router's node (``params`` may not use the key ``"control"``).  ``kind``
    must be registered as a :func:`router_executor` (or as the built-in gate,
    ``"control.gate"``).  ``branches`` maps a branch name to a template: the node specs
    created, with the router as their creator, when that branch is taken (an empty
    template is allowed).  Template inputs are resolved when the branch is created: a key
    names a sibling of the template or the latest generation of an existing lineage.  A
    template may contain further routers and loops (their ``node()`` / ``nodes()``).

    ``default`` names the branch that stands for "router absent" in router games.
    ``budget`` / ``meter`` / ``budget_field`` attach a ledger (see :class:`BudgetSpec`):
    the router charges the amounts its metered inputs report *before* deciding, and
    ``reserve`` maps a branch to the amount that must still be available to take it
    (taking a branch whose reserve exceeds the remaining budget fails the node with
    ``"budget_overrun"``, also when the branch was forced).  ``rule`` / ``subject`` are
    read by the built-in gate only.

    Guaranteed: the logged declaration is the only source of the expansion (the executor
    cannot add other nodes), and an undeclared name fails the node.  Not guaranteed: that
    the ``decide`` callable is a function of logged inputs only; that is the executor
    contract of the runner and is checked, as for any executor, by pinned replay.
    """

    key: str
    kind: str
    branches: Mapping[str, Sequence[NodeSpec | JoinSpec]]
    inputs: tuple[str, ...] = ()
    params: Mapping[str, Any] = field(default_factory=dict)
    default: str | None = None
    address: Any = None
    allow_failed_inputs: bool = False
    budget: str | None = None
    meter: tuple[str, ...] = ()
    budget_field: str = "spent"
    reserve: Mapping[str, Any] = field(default_factory=dict)
    rule: Any = None
    subject: str | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.branches, Mapping) or not self.branches:
            raise ValueError("branches must be a non-empty mapping {name: [NodeSpec, ...]}")
        table: dict[str, tuple] = {}
        for branch, template in self.branches.items():
            if not isinstance(branch, str) or not branch:
                raise ValueError("branch names must be non-empty str")
            table[branch] = _spec_tuple(template, f"branch {branch!r}")
            if any(spec.key == self.key for spec in table[branch]):
                raise GraphError(f"branch {branch!r} re-creates the router's own key {self.key!r}")
        object.__setattr__(self, "branches", table)
        if self.default is not None and self.default not in table:
            raise UndeclaredBranch(f"default {self.default!r} is not a declared branch {sorted(table)}")
        object.__setattr__(self, "params", _user_params(self.params, "RouteSpec.params"))
        object.__setattr__(self, "meter", tuple(self.meter))
        _budget_use(self.budget, self.meter, self.budget_field, "RouteSpec")
        reserve = dict(self.reserve)
        for branch, amount in reserve.items():
            if branch not in table:
                raise UndeclaredBranch(f"reserve names the undeclared branch {branch!r}")
            _amount(amount, f"reserve[{branch!r}]")
        if reserve and self.budget is None:
            raise ValueError("reserve needs budget=")
        object.__setattr__(self, "reserve", reserve)
        if self.name is None:
            object.__setattr__(self, "name", self.key)
        self.node()  # validates key, kind, inputs, address and canonical params now

    def declaration(self) -> dict:
        """The record stored under ``params["control"]`` of the router node."""
        out: dict[str, Any] = {
            "type": "route",
            "name": self.name,
            "branches": {b: [spec.to_dict() for spec in t] for b, t in self.branches.items()},
            "default": self.default,
            "force": None,
        }
        use = _budget_use(self.budget, self.meter, self.budget_field, "RouteSpec")
        if use is not None:
            out["budget"] = use
            out["reserve"] = dict(self.reserve)
        if self.rule is not None:
            out["rule"] = _describe(self.rule, "rule")
        if self.subject is not None:
            out["subject"] = self.subject
        return out

    def node(self) -> NodeSpec:
        """The router's :class:`~jepadag.graph.NodeSpec` (use it as a seed or in a
        template).  The budget source and metered nodes are appended to ``inputs`` when
        they are not already listed."""
        inputs = list(self.inputs)
        for ref in ((self.budget,) if self.budget else ()) + tuple(self.meter):
            if ref not in inputs:
                inputs.append(ref)
        if self.subject is not None and self.subject not in inputs:
            inputs.append(self.subject)
        params = dict(self.params)
        params[CONTROL_PARAM] = self.declaration()
        return NodeSpec(
            self.key,
            self.kind,
            inputs=tuple(inputs),
            params=params,
            allow_failed_inputs=self.allow_failed_inputs,
            address=self.address,
        )


def _check_propensities(raw: Any, branches: Mapping[str, Any], chosen: str, node_id: str) -> dict:
    if not isinstance(raw, Mapping) or not raw:
        raise ControlError(f"node {node_id!r}: propensities must be a non-empty mapping", reason="bad_propensities")
    total: Any = 0
    exact = True
    for branch, p in raw.items():
        if branch not in branches:
            raise UndeclaredBranch(f"node {node_id!r}: propensities name the undeclared branch {branch!r}")
        try:
            _amount(p, f"propensity of {branch!r}")
        except ValueError as exc:
            raise ControlError(f"node {node_id!r}: {exc}", reason="bad_propensities") from None
        exact = exact and not isinstance(p, float)
        total = total + p
    off = total != 1 if exact else abs(total - 1) > _PROPENSITY_TOLERANCE
    if off:
        raise ControlError(f"node {node_id!r}: propensities sum to {total!r}, not 1", reason="bad_propensities")
    if not raw.get(chosen, 0) > 0:
        raise ControlError(
            f"node {node_id!r}: the chosen branch {chosen!r} has propensity 0", reason="bad_propensities"
        )
    return {b: raw[b] for b in sorted(raw)}


class _RouterExecutor:
    """See :func:`router_executor`."""

    def __init__(self, decide: Callable[[Context, RouteView], Any]) -> None:
        if not callable(decide):
            raise TypeError("decide must be callable")
        self.decide = decide

    def describe(self) -> dict | None:
        describe = getattr(self.decide, "describe", None)
        if not callable(describe) or isinstance(self.decide, type):
            return None
        return {"name": "jepadag.control.router", "version": 1, "decide": dict(describe())}

    def __call__(self, ctx: Context) -> ExecutionResult:
        declared = _control(ctx, "route")
        branches = declared.get("branches")
        if not isinstance(branches, Mapping) or not branches:
            raise ControlError(f"node {ctx.node_id!r}: no declared branches", reason="control_undeclared")
        use = declared.get("budget")
        ledger = _settle(ctx, use) if use else None
        reserve = dict(declared.get("reserve") or {})
        forced = declared.get("force")
        record: dict[str, Any] = {
            "name": declared.get("name"),
            "declared": sorted(branches),
            "default": declared.get("default"),
        }
        if forced is not None:
            branch = forced
            record.update(branch=branch, forced=True, reason="forced")
        else:
            view = RouteView(
                name=str(declared.get("name")),
                branches=tuple(sorted(branches)),
                default=declared.get("default"),
                budget=ledger,
                reserve=reserve,
            )
            raw = self.decide(ctx, view)
            if isinstance(raw, str):
                raw = {"branch": raw}
            if not isinstance(raw, Mapping) or not isinstance(raw.get("branch"), str):
                raise ControlError(
                    f"node {ctx.node_id!r}: the router must return a branch name or "
                    "{'branch': name, 'propensities': ..., 'detail': ...}",
                    reason="undeclared_branch",
                )
            unknown = sorted(set(raw) - {"branch", "propensities", "detail", "reason"})
            if unknown:
                raise ControlError(f"node {ctx.node_id!r}: unknown router fields {unknown}", reason="bad_decision")
            branch = raw["branch"]
            record.update(branch=branch, forced=False, reason=str(raw.get("reason", "rule")))
            if raw.get("propensities") is not None:
                if branch in branches:
                    record["propensities"] = _check_propensities(raw["propensities"], branches, branch, ctx.node_id)
            if raw.get("detail") is not None:
                record["detail"] = raw["detail"]
        if branch not in branches:
            raise UndeclaredBranch(
                f"node {ctx.node_id!r}: branch {branch!r} is not declared (declared: {sorted(branches)})"
            )
        if ledger is not None and branch in reserve and reserve[branch] > ledger["remaining"]:
            raise BudgetOverrun(
                f"node {ctx.node_id!r}: branch {branch!r} reserves {reserve[branch]!r} {ledger['unit']}, "
                f"{ledger['remaining']!r} left"
            )
        output: dict[str, Any] = {"route": record}
        if ledger is not None:
            output["budget"] = ledger
        return ExecutionResult(output, tuple(spec_from_dict(d) for d in branches[branch]))


def router_executor(decide: Callable[[Context, RouteView], Any]) -> Callable[[Context], ExecutionResult]:
    """Wrap ``decide(ctx, view)`` as the executor of a :class:`RouteSpec` kind.

    ``decide`` returns a branch name, or ``{"branch": name, "propensities": {branch: p},
    "detail": <canonical>, "reason": str}`` (all but ``branch`` optional).  It may record
    activities through ``ctx`` (an LLM router) like any executor.  The wrapper, not
    ``decide``, creates the branch's nodes from the logged declaration.

    Output: ``{"route": {"name", "branch", "forced", "reason", "declared", "default",
    "propensities"?, "detail"?}, "budget"?: ledger}``.

    Fails the node terminally when the name is not declared (``"undeclared_branch"``),
    when propensities name an undeclared branch, do not sum to 1 (exactly for ints and
    Fractions, within 1e-9 for floats) or give the chosen branch probability 0
    (``"bad_propensities"``), and on budget errors.  Propensities are recorded as reported:
    nothing checks that the router samples from them.

    When the node's params carry a forced branch (see :func:`force_branch`), ``decide`` is
    not called and no propensities are recorded.

    The executor has a logged identity only if ``decide`` has a ``describe()`` method.
    """
    return _RouterExecutor(decide)


class _GateDecide:
    """The built-in gate: a logged :class:`ThresholdRule` on a logged confidence."""

    def describe(self) -> dict:
        return {"name": "jepadag.control.gate", "version": 1}

    def __call__(self, ctx: Context, view: RouteView) -> dict:
        declared = ctx.params[CONTROL_PARAM]
        rule, subject = declared.get("rule"), declared.get("subject")
        if not isinstance(rule, Mapping) or not isinstance(subject, str):
            raise ControlError(f"node {ctx.node_id!r}: a gate needs rule and subject", reason="control_undeclared")
        src = _one_input(ctx, subject, "gate subject")
        holds, observed = _apply_rule(rule, ctx.inputs[src], ctx.node_id)
        detail = {"subject": src, "observed": observed, "holds": holds}
        if holds:
            return {"branch": "accept", "detail": detail, "reason": "rule"}
        need = view.reserve.get("escalate")
        if view.budget is not None and need is not None and need > view.budget["remaining"]:
            detail["needed"] = need
            return {"branch": "accept", "detail": detail, "reason": "budget_exhausted"}
        return {"branch": "escalate", "detail": detail, "reason": "rule"}


def build_cascade(
    name: str,
    stages: Sequence[NodeSpec],
    rule: Any,
    *,
    budget: str | None = None,
    budget_field: str = "spent",
    reserves: Sequence[Any] | None = None,
    out_key: str | None = None,
) -> tuple[NodeSpec, ...]:
    """Build a cascade: run ``stages[0]``; a gate accepts its answer when the logged rule
    holds on its output, otherwise escalates to ``stages[1]``, and so on.  The last stage
    is always accepted.

    ``stages`` are ordinary node specs (the cheap System 1 first); a later stage may list
    an earlier stage's key as an input.  ``rule`` is one :class:`ThresholdRule` (applied
    after every stage but the last) or one per gate; the rule *holding* means "confident:
    accept".  The seeds returned are ``(stages[0], gate 1)``; everything else is created
    by the gates.  Keys: gates ``<name>:gate<i>`` (addresses ``["cascade", name, i]``),
    the single exit ``out_key`` (default ``<name>:out``, kind ``"control.emit"``, address
    ``["cascade", name, "out"]``), whose output ``value`` is the accepted stage's output.
    Run with ``terminal=<out_key>``.

    With ``budget`` (the key of a :class:`BudgetSpec` node), each gate charges the amount
    its stage reports in ``output[budget_field]`` and a final ``<name>:ledger`` node charges
    the last stage.  ``reserves[i]`` is the amount that must be left to escalate from stage
    ``i + 1``: if it is not, the gate accepts with reason ``"budget_exhausted"`` (a logged
    decision).  An actual overrun fails the charging node.

    Every gate is a :class:`RouteSpec` with branches ``"accept"`` / ``"escalate"`` and
    default ``"escalate"``, so :func:`force_branch` and the router games apply.  Register
    :func:`control_executors` in the runner.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty str")
    stages = tuple(stages)
    if not stages or not all(isinstance(s, NodeSpec) for s in stages):
        raise TypeError("stages must be a non-empty sequence of NodeSpec")
    n = len(stages)
    rules = [rule] * (n - 1) if not isinstance(rule, (list, tuple)) else list(rule)
    if len(rules) != n - 1:
        raise ValueError(f"need one rule or {n - 1} rules, got {len(rules)}")
    for r in rules:
        _describe(r, "rule")
    if reserves is not None:
        reserves = list(reserves)
        if budget is None or len(reserves) != n - 1:
            raise ValueError(f"reserves needs budget= and {n - 1} entries")
    out = out_key or f"{name}:out"

    def emit(stage: NodeSpec) -> NodeSpec:
        return NodeSpec(out, EMIT_KIND, inputs=(stage.key,), address=["cascade", name, "out"])

    last = stages[-1]
    tail: tuple[NodeSpec, ...] = (last, emit(last))
    if budget is not None:
        source = budget if n == 1 else f"{name}:gate{n - 1}"
        tail += (ledger_node(f"{name}:ledger", source, (last.key,), budget_field=budget_field),)
    for i in range(n - 1, 0, -1):
        stage = stages[i - 1]
        gate = RouteSpec(
            key=f"{name}:gate{i}",
            kind=GATE_KIND,
            branches={"accept": (emit(stage),), "escalate": tail},
            default="escalate",
            address=["cascade", name, i],
            budget=None if budget is None else (budget if i == 1 else f"{name}:gate{i - 1}"),
            meter=() if budget is None else (stage.key,),
            budget_field=budget_field,
            reserve={} if reserves is None else {"escalate": reserves[i - 1]},
            rule=rules[i - 1],
            subject=stage.key,
            name=f"{name}:gate{i}",
        )
        tail = (stage, gate.node())
    return tail


def build_gate(name: str, s1: NodeSpec, s2: NodeSpec, rule: Any, **options: Any) -> tuple[NodeSpec, ...]:
    """A two-stage cascade: run ``s1``; run ``s2`` only when ``rule`` does not hold on
    ``s1``'s output.  Options and guarantees as for :func:`build_cascade`."""
    return build_cascade(name, (s1, s2), rule, **options)


# ====================================================================== loops
@dataclass(frozen=True)
class UnrollPolicy:
    """What "round r is absent" means in :func:`round_game`.  It must be declared.

    ``absent="passthrough"``: an absent round is the identity on the loop state (its body
    is not created; later rounds run on the state the round would have received).
    ``absent="truncate"``: a round cannot exist without the rounds before it, so the loop
    of a coalition stops after its longest prefix ``1..m`` (a precedence game).

    ``stops="recorded"`` (passthrough only): every coalition runs the recorded number of
    rounds; the stop decisions are fixed to the recorded ones, logged with reason
    ``"unrolled"``.  ``stops="rule"``: stop decisions are re-evaluated in every coalition
    (a governor after an absent round continues, since there is nothing to judge), so a
    coalition may run fewer or more rounds than the source; rounds beyond the recorded
    ones belong to no player.
    """

    absent: str
    stops: str = "recorded"

    def __post_init__(self) -> None:
        if self.absent not in _UNROLL_ABSENT:
            raise ValueError(f"absent must be one of {_UNROLL_ABSENT}, got {self.absent!r}")
        if self.stops not in _UNROLL_STOPS:
            raise ValueError(f"stops must be one of {_UNROLL_STOPS}, got {self.stops!r}")

    def describe(self) -> dict:
        return {"absent": self.absent, "stops": self.stops}


@dataclass(frozen=True)
class LoopView:
    """What a ``decide(ctx, view)`` callable of :func:`loop_executor` is shown: the loop
    ``name``, the ``round`` just finished, ``outputs`` (``{body key: output}`` of that
    round's steps the governor reads: the carry step, ``watch`` and ``meter``),
    ``state`` (the id of the node holding the loop state), ``history`` (state ids, initial
    state first), the ledger after this round's charges (``budget``, or ``None``) and the
    logged ``rule`` record (or ``None``)."""

    name: str
    round: int
    outputs: Mapping[str, Any]
    state: str
    history: tuple[str, ...]
    budget: Mapping[str, Any] | None
    rule: Any


@dataclass(frozen=True)
class LoopSpec:
    """A refinement loop (propose -> critique -> revise) with explicit rounds.

    ``body`` is the template of one round: node specs whose inputs name sibling body keys,
    outer keys or ids, or ``state`` (default ``"state"``), the alias of the node holding
    the loop state: ``init`` before round 1, afterwards the previous round's ``carry``
    step.  Round ``r`` creates every body key again (a new generation of the same
    lineage) with address ``["loop", name, r, key]`` and params extended by
    ``{"control": {"type": "round", "loop": name, "round": r}}``; body specs therefore may
    not declare an address or use the params key ``"control"``.

    A *governor* node (key ``<name>:gov``, kind ``kind``, address ``["loop", name, r,
    "gov"]``) follows each round, and one precedes round 1 (round 0).  It logs
    ``{"loop": {"round", "decision": "continue" | "stop", "reason", "forced", "state",
    "history", ...}}`` and creates either the next round or the exit.  Reasons, in order
    of precedence: ``"forced"`` (:func:`stop_at_round`), ``"unrolled"``, ``"extended"``
    (:func:`run_more_rounds`), ``"cap"`` (round == ``cap``), ``"min_rounds"``,
    ``"skipped"`` (the round was absent), ``"rule"``, and ``"budget_exhausted"`` (the rule
    would continue but the budget left is 0 or below ``reserve``).

    ``stop`` is the stop rule: a :class:`ThresholdRule` for the built-in kind
    ``"control.loop"`` (``None``: run to the cap), or, for a kind registered with
    :func:`loop_executor`, any mapping / object with ``describe()`` (logged as the rule's
    identity).  ``cap`` (>= 1) is the declared maximum number of rounds: the governor of
    round ``cap`` stops, and a governor asked to continue beyond it, or created for a
    round above it, fails (``"cap_exceeded"``).  ``unroll`` is the declared
    :class:`UnrollPolicy` used by :func:`round_game`; it is required.

    Exit.  On stop the governor creates ``exit`` (a template; the alias names the final
    state node) or, by default, one ``"control.emit"`` node ``out_key`` (default
    ``<name>:out``, address ``["loop", name, "out"]``) reading the final state
    (``collect="last"``) or every round's state by explicit id (``collect="all"``).  The
    exit reads exact generations, not "the latest generation of a key".

    Budget.  ``budget`` (key of a ledger-carrying node), ``meter`` (body keys whose
    outputs report ``budget_field``) and ``reserve`` (what must be left to start another
    round) attach a ledger: each governor charges its round and carries the ledger on.

    Guaranteed: one logged decision per round; at most ``cap`` rounds; the expansion comes
    from the logged declaration only.  Not guaranteed: termination of a body step, or that
    a custom ``decide`` is a function of logged inputs (pinned replay checks it).
    A body step that fails blocks its governor: the loop does not silently go on.
    """

    name: str
    body: Sequence[NodeSpec]
    carry: str
    init: str
    cap: int
    unroll: UnrollPolicy
    stop: Any = None
    kind: str = LOOP_KIND
    state: str = "state"
    watch: tuple[str, ...] = ()
    min_rounds: int = 1
    exit: Sequence[NodeSpec | JoinSpec] | None = None
    out_key: str | None = None
    collect: str = "last"
    budget: str | None = None
    meter: tuple[str, ...] = ()
    budget_field: str = "spent"
    reserve: Any = 0
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty str")
        if not isinstance(self.unroll, UnrollPolicy):
            raise TypeError("unroll must be an UnrollPolicy (the unroll policy must be declared)")
        body = _spec_tuple(self.body, "body")
        if not body or not all(isinstance(s, NodeSpec) for s in body):
            raise TypeError("body must be a non-empty sequence of NodeSpec")
        object.__setattr__(self, "body", body)
        keys = [s.key for s in body]
        reserved = {self.gov_key, self.exit_key, self.state}
        for spec in body:
            if spec.address is not None:
                raise GraphError(f"body step {spec.key!r} may not declare an address (rounds get one)")
            if CONTROL_PARAM in spec.params:
                raise ValueError(f"body step {spec.key!r} may not use the params key {CONTROL_PARAM!r}")
            if spec.key in reserved:
                raise GraphError(f"body key {spec.key!r} is reserved by the loop")
        if self.carry not in keys:
            raise GraphError(f"carry {self.carry!r} is not a body key {keys}")
        for label, group in (("watch", self.watch), ("meter", self.meter)):
            object.__setattr__(self, label, tuple(group))
            for key in getattr(self, label):
                if key not in keys:
                    raise GraphError(f"{label} entry {key!r} is not a body key {keys}")
        if type(self.cap) is not int or self.cap < 1:
            raise ValueError("cap must be an int >= 1")
        if type(self.min_rounds) is not int or not 0 <= self.min_rounds <= self.cap:
            raise ValueError("min_rounds must be an int in [0, cap]")
        if self.collect not in _COLLECT:
            raise ValueError(f"collect must be one of {_COLLECT}")
        if not isinstance(self.init, str) or not self.init:
            raise TypeError("init must be the key or id of the initial-state node")
        if self.exit is not None:
            object.__setattr__(self, "exit", _spec_tuple(self.exit, "exit"))
            if any(s.key in keys or s.key == self.gov_key for s in self.exit):
                raise GraphError("exit keys may not repeat body keys or the governor key")
        object.__setattr__(self, "params", _user_params(self.params, "LoopSpec.params"))
        _budget_use(self.budget, self.meter, self.budget_field, "LoopSpec")
        _amount(self.reserve, "reserve")
        if isinstance(self.stop, ThresholdRule) and self.stop.step is not None and self.stop.step not in keys:
            raise GraphError(f"stop rule step {self.stop.step!r} is not a body key {keys}")
        _describe(self.stop, "stop")
        self.nodes()

    @property
    def gov_key(self) -> str:
        """The lineage key of the governor nodes."""
        return f"{self.name}:gov"

    @property
    def exit_key(self) -> str:
        """The key of the default exit node."""
        return self.out_key or f"{self.name}:out"

    def declaration(self) -> dict:
        """The record stored under ``params["control"]`` of the round-0 governor (later
        governors carry the same record with their own round number)."""
        reads = [self.carry]
        rule = _describe(self.stop, "stop")
        extra = list(self.watch) + list(self.meter)
        if isinstance(rule, Mapping) and isinstance(rule.get("step"), str):
            extra.append(rule["step"])
        for key in extra:
            if key not in reads:
                reads.append(key)
        out: dict[str, Any] = {
            "type": "loop",
            "name": self.name,
            "round": 0,
            "cap": self.cap,
            "min_rounds": self.min_rounds,
            "body": [spec.to_dict() for spec in self.body],
            "carry": self.carry,
            "alias": self.state,
            "init": self.init,
            "reads": reads,
            "exit": None if self.exit is None else [spec.to_dict() for spec in self.exit],
            "out_key": self.exit_key,
            "collect": self.collect,
            "rule": rule,
            "unroll": self.unroll.describe(),
            "gov_key": self.gov_key,
            "kind": self.kind,
            "force": None,
            "skip_next": False,
            "extend_to": None,
            "then": None,
            "unrolled": None,
        }
        use = _budget_use(self.budget, self.meter, self.budget_field, "LoopSpec")
        if use is not None:
            out["budget"] = use
            out["reserve"] = self.reserve
        return out

    def nodes(self) -> tuple[NodeSpec, ...]:
        """The seed of the loop: the round-0 governor (use it as a run seed or in a
        template).  The node named by ``init`` (and ``budget``) must exist or be a
        sibling."""
        inputs = [self.init] + ([self.budget] if self.budget else [])
        params = dict(self.params)
        params[CONTROL_PARAM] = self.declaration()
        return (
            NodeSpec(self.gov_key, self.kind, inputs=tuple(inputs), params=params, address=_gov_address(self.name, 0)),
        )


def _gov_address(name: str, round_number: int) -> list:
    return ["loop", name, round_number, "gov"]


def _loop_expansion(node_id: str, user_params: Mapping[str, Any], declared: Mapping[str, Any], record: Mapping[str, Any]) -> list[dict]:
    """The spec records a governor adds, as a pure function of its logged params
    (``declared``), its id and its logged decision record."""
    name, rnd = declared["name"], declared["round"]
    alias, state = declared["alias"], record["state"]

    def bind(spec: Mapping[str, Any]) -> list[str]:
        return [state if ref == alias else ref for ref in spec.get("inputs", ())]

    if record["decision"] == "stop":
        if declared.get("exit") is not None:
            out = []
            for spec in declared["exit"]:
                item = dict(spec)
                if item.get("type") == "node":
                    item["inputs"] = bind(spec)
                out.append(item)
            return out
        inputs = list(record["history"]) if declared.get("collect") == "all" else [state]
        return [
            NodeSpec(
                declared["out_key"],
                EMIT_KIND,
                inputs=tuple(dict.fromkeys(inputs)),
                params={CONTROL_PARAM: {"type": "emit", "loop": name, "rounds": rnd}},
                address=["loop", name, "out"],
            ).to_dict()
        ]
    nxt = dict(declared)
    nxt.update(round=rnd + 1, force=None, skip_next=False)
    params = dict(user_params)
    params[CONTROL_PARAM] = nxt
    out = []
    gov_inputs = [node_id]
    if not record["next_skipped"]:
        for spec in declared["body"]:
            item = dict(spec)
            item["inputs"] = bind(spec)
            step_params = dict(decode(spec.get("params", {})))
            step_params[CONTROL_PARAM] = {"type": "round", "loop": name, "round": rnd + 1}
            item["params"] = as_tree(step_params)
            item["address"] = ["loop", name, rnd + 1, spec["key"]]
            out.append(item)
        gov_inputs += list(declared["reads"])
    out.append(
        NodeSpec(
            declared["gov_key"],
            declared["kind"],
            inputs=tuple(gov_inputs),
            params=params,
            address=_gov_address(name, rnd + 1),
        ).to_dict()
    )
    return out


class _LoopExecutor:
    """See :func:`loop_executor`."""

    def __init__(self, decide: Callable[[Context, LoopView], Any] | None) -> None:
        if decide is not None and not callable(decide):
            raise TypeError("decide must be callable or None")
        self.decide = decide

    def describe(self) -> dict | None:
        if self.decide is None:
            return {"name": "jepadag.control.loop", "version": 1}
        describe = getattr(self.decide, "describe", None)
        if not callable(describe) or isinstance(self.decide, type):
            return None
        return {"name": "jepadag.control.loop", "version": 1, "decide": dict(describe())}

    def _rule(self, ctx: Context, view: LoopView, declared: Mapping[str, Any]) -> tuple[bool, Any]:
        if self.decide is not None:
            raw = self.decide(ctx, view)
            if isinstance(raw, bool):
                return raw, None
            if isinstance(raw, Mapping) and type(raw.get("stop")) is bool and set(raw) <= {"stop", "detail"}:
                return raw["stop"], raw.get("detail")
            raise ControlError(
                f"node {ctx.node_id!r}: the stop rule must return a bool or {{'stop': bool, 'detail': ...}}",
                reason="bad_decision",
            )
        rule = declared.get("rule")
        if rule is None:
            return False, None
        step = rule.get("step") or declared["carry"]
        if step not in view.outputs:
            raise ControlError(f"node {ctx.node_id!r}: rule step {step!r} was not read", reason="rule_unreadable")
        holds, observed = _apply_rule(rule, view.outputs[step], ctx.node_id)
        return holds, {"step": step, "observed": observed, "holds": holds}

    def __call__(self, ctx: Context) -> ExecutionResult:
        declared = _control(ctx, "loop")
        name, rnd, cap = declared["name"], declared["round"], declared["cap"]
        if type(rnd) is not int or type(cap) is not int or rnd < 0:
            raise ControlError(f"node {ctx.node_id!r}: bad round / cap", reason="control_undeclared")
        if rnd > cap:
            raise CapExceeded(f"node {ctx.node_id!r}: round {rnd} of loop {name!r} exceeds the cap {cap}")
        use = declared.get("budget")
        outputs: dict[str, Any] = {}
        skipped = False
        if rnd == 0:
            state = _one_input(ctx, declared["init"], "loop init")
            history = [state]
            ledger = _settle(ctx, use, charge=False) if use else None
        else:
            prev_id = _one_input(ctx, declared["gov_key"], "previous governor")
            prev = ctx.inputs[prev_id]
            prev = prev.get("loop") if isinstance(prev, Mapping) and not is_failed_input(prev) else None
            if not isinstance(prev, Mapping) or prev.get("round") != rnd - 1 or prev.get("decision") != "continue":
                raise ControlError(
                    f"node {ctx.node_id!r}: input {prev_id!r} is not the continuing governor of round {rnd - 1}",
                    reason="control_input_missing",
                )
            skipped = bool(prev.get("next_skipped"))
            if skipped:
                state = prev["state"]
            else:
                state = _one_input(ctx, declared["carry"], "carry step")
                for key in declared["reads"]:
                    outputs[key] = ctx.inputs[_one_input(ctx, key, "body step")]
            history = list(prev["history"]) + [state]
            ledger = _settle(ctx, use, source=declared["gov_key"], charge=not skipped) if use else None

        view = LoopView(name, rnd, outputs, state, tuple(history), ledger, declared.get("rule"))
        force, unrolled, extend_to = declared.get("force"), declared.get("unrolled"), declared.get("extend_to")
        detail = None
        budget_checked = False
        if force is not None:
            if force not in ("stop", "continue"):
                raise ControlError(f"node {ctx.node_id!r}: bad forced decision {force!r}", reason="bad_decision")
            stop, reason, forced = force == "stop", "forced", True
        elif unrolled is not None:
            if rnd > unrolled:
                raise CapExceeded(f"node {ctx.node_id!r}: round {rnd} beyond the unrolled length {unrolled}")
            stop, reason, forced = rnd == unrolled, "unrolled", True
        elif extend_to is not None and rnd < extend_to:
            stop, reason, forced = False, "extended", True
        elif extend_to is not None and rnd == extend_to and declared.get("then") == "stop":
            stop, reason, forced = True, "extended", True
        elif rnd >= cap:
            stop, reason, forced = True, "cap", False
        elif rnd < declared["min_rounds"]:
            stop, reason, forced, budget_checked = False, "min_rounds", False, True
        elif skipped:
            stop, reason, forced, budget_checked = False, "skipped", False, True
        else:
            stop, detail = self._rule(ctx, view, declared)
            reason, forced, budget_checked = "rule", False, True
        if not stop and rnd >= cap:
            raise CapExceeded(
                f"node {ctx.node_id!r}: loop {name!r} was asked to continue after round {rnd}, cap {cap}"
            )
        if not stop and budget_checked and ledger is not None:
            reserve = declared.get("reserve", 0)
            if ledger["remaining"] <= 0 or ledger["remaining"] < reserve:
                stop, reason = True, "budget_exhausted"
        record: dict[str, Any] = {
            "name": name,
            "round": rnd,
            "decision": "stop" if stop else "continue",
            "reason": reason,
            "forced": forced,
            "cap": cap,
            "state": state,
            "history": history,
            "skipped": skipped,
            "next_skipped": bool(declared.get("skip_next")) and not stop,
            "rule": declared.get("rule"),
        }
        if detail is not None:
            record["detail"] = detail
        user = {k: v for k, v in ctx.params.items() if k != CONTROL_PARAM}
        added = _loop_expansion(ctx.node_id, user, declared, record)
        output: dict[str, Any] = {"loop": record}
        if ledger is not None:
            output["budget"] = ledger
        return ExecutionResult(output, tuple(spec_from_dict(d) for d in added))


def loop_executor(decide: Callable[[Context, LoopView], Any] | None = None) -> Callable[[Context], ExecutionResult]:
    """The governor executor of a :class:`LoopSpec` kind.

    ``decide(ctx, view) -> bool | {"stop": bool, "detail": <canonical>}`` is the stop rule
    (``True`` = stop).  It may record activities (an LLM judge deciding whether the answer
    is good enough).  ``decide=None`` is the built-in governor, which evaluates the logged
    :class:`ThresholdRule` (rule holds = stop; no rule = run to the cap).  ``decide`` is
    consulted only when no forced decision, cap, ``min_rounds`` or absent round decides
    first (see :class:`LoopSpec`); whatever it returns, the governor never continues past
    the cap.  The executor has a logged identity if ``decide`` is ``None`` or has a
    ``describe()`` method.
    """
    return _LoopExecutor(decide)


def control_executors() -> dict[str, Callable[[Context], Any]]:
    """The built-in kinds, to merge into a runner registry:
    ``Runner(log, {**control_executors(), "my.kind": ...})``.

    ``"control.budget"``, ``"control.ledger"``, ``"control.emit"``, ``"control.gate"``
    (threshold gate) and ``"control.loop"`` (threshold-rule governor).  All are pure
    functions of params and inputs and declare an identity (name and version), so pinned
    replay refuses a run made with a different version.
    """
    return {
        BUDGET_KIND: _BudgetExecutor(),
        LEDGER_KIND: _LedgerExecutor(),
        EMIT_KIND: _EmitExecutor(),
        GATE_KIND: _RouterExecutor(_GateDecide()),
        LOOP_KIND: _LoopExecutor(None),
    }


# ====================================================================== reading a run
def _graph_of(source: Any, run_id: str | None = None) -> Graph:
    if isinstance(source, Graph):
        return source
    if isinstance(source, RunResult):
        return source.graph
    if isinstance(source, Runner):
        source = source.log
    if isinstance(source, EventLog) and run_id is not None:
        return load_run(source, run_id)
    raise TypeError("expected a Graph, a RunResult, or a Runner / EventLog with a run id")


def _declared(rec: Any, kind: str) -> dict | None:
    declared = decode(rec.params).get(CONTROL_PARAM) if isinstance(rec.params, Mapping) else None
    if isinstance(declared, Mapping) and declared.get("type") == kind:
        return dict(declared)
    return None


def route_decisions(graph: Any) -> list[dict]:
    """The logged router decisions of a run, in dispatch order: one record per router
    node ``{"node", "key", "name", "address", "state", "branch", "forced", "reason",
    "default", "declared", "propensities"?, "added"}`` (``branch`` is ``None`` for a
    router that did not complete).  Read from the log; nothing is executed."""
    graph = _graph_of(graph)
    out = []
    for nid in graph._order(graph.nodes):
        rec = graph.nodes[nid]
        declared = _declared(rec, "route")
        if declared is None:
            continue
        route = decode(rec.output).get("route", {}) if rec.state == NodeState.COMPLETED else {}
        item = {
            "node": nid,
            "key": rec.key,
            "name": declared.get("name"),
            "address": rec.address,
            "state": rec.state,
            "branch": route.get("branch"),
            "forced": route.get("forced"),
            "reason": route.get("reason"),
            "default": declared.get("default"),
            "declared": sorted(declared.get("branches", {})),
            "added": list(rec.added),
        }
        if "propensities" in route:
            item["propensities"] = route["propensities"]
        out.append(item)
    return out


def loop_rounds(graph: Any, name: str) -> list[dict]:
    """The governor records of loop ``name``, ordered by round: ``{"node", "round",
    "state" (node state), "decision", "reason", "forced", "skipped", "loop_state"
    (id of the state node), "added"}``.  Raises ``ValueError`` when the run has no such
    loop."""
    graph = _graph_of(graph)
    out = []
    for nid, rec in graph.nodes.items():
        declared = _declared(rec, "loop")
        if declared is None or declared.get("name") != name:
            continue
        loop = decode(rec.output).get("loop", {}) if rec.state == NodeState.COMPLETED else {}
        out.append(
            {
                "node": nid,
                "round": declared["round"],
                "state": rec.state,
                "decision": loop.get("decision"),
                "reason": loop.get("reason"),
                "forced": loop.get("forced"),
                "skipped": loop.get("skipped"),
                "loop_state": loop.get("state"),
                "added": list(rec.added),
            }
        )
    if not out:
        raise ValueError(f"no loop {name!r} in this run")
    return sorted(out, key=lambda item: item["round"])


def verify_control(graph: Any, *, raise_on_problem: bool = True) -> list[str]:
    """Check every completed router and governor node of a stored run against its own
    logged declaration, from the log alone.

    For a router: the logged branch is declared and the specs the node added are exactly
    the declared template of that branch.  For a governor: the round is within the cap,
    a continuing governor is below the cap, and the added specs are exactly the next
    round (or the exit) derived from the declaration, the decision and the node id.
    A node of either kind whose output lacks the decision record is a problem.

    Returns the list of problems (empty = consistent) or, with ``raise_on_problem``
    (default), raises :class:`ControlViolation` when there is one.  Not checked: that a
    custom ``decide`` would return the logged decision again (pinned replay does that),
    and nodes that never completed.
    """
    graph = _graph_of(graph)
    problems: list[str] = []
    for nid in graph._order(graph.nodes):
        rec = graph.nodes[nid]
        if rec.state != NodeState.COMPLETED:
            continue
        added = [dumps_tree(as_tree(spec)) for spec in rec.added_specs]
        route, loop = _declared(rec, "route"), _declared(rec, "loop")
        output = decode(rec.output)
        if route is not None:
            decision = output.get("route")
            branch = decision.get("branch") if isinstance(decision, Mapping) else None
            if branch not in route.get("branches", {}):
                problems.append(f"{nid}: logged branch {branch!r} is not declared")
                continue
            if route.get("force") is not None and (branch != route["force"] or decision.get("forced") is not True):
                problems.append(f"{nid}: params force branch {route['force']!r} but the output says {branch!r}")
            expected = [dumps_tree(as_tree(spec)) for spec in route["branches"][branch]]
            if added != expected:
                problems.append(f"{nid}: the nodes added are not the declared template of branch {branch!r}")
        elif loop is not None:
            decision = output.get("loop")
            if not isinstance(decision, Mapping) or decision.get("decision") not in ("stop", "continue"):
                problems.append(f"{nid}: no logged loop decision")
                continue
            if loop["round"] > loop["cap"] or (decision["decision"] == "continue" and loop["round"] >= loop["cap"]):
                problems.append(f"{nid}: round {loop['round']} violates the cap {loop['cap']}")
                continue
            user = {k: v for k, v in decode(rec.params).items() if k != CONTROL_PARAM}
            try:
                expected = [dumps_tree(as_tree(spec)) for spec in _loop_expansion(nid, user, loop, decision)]
            except Exception as exc:  # a malformed record is a problem, not a crash
                problems.append(f"{nid}: the loop record cannot be expanded: {exc}")
                continue
            if added != expected:
                problems.append(f"{nid}: the nodes added are not the declared next round / exit")
    if problems and raise_on_problem:
        raise ControlViolation(problems)
    return problems


# ====================================================================== interventions
def _resolve_one(graph: Graph, target: Any, kind: str, what: str) -> tuple[Target, str, dict, dict]:
    """Resolve ``target`` (a key, id, address list or Target) to exactly one node of the
    given control type; return (binding target, node id, params, declaration)."""
    if isinstance(target, RouteSpec):
        target = Target.address(target.address) if target.address is not None else Target.key(target.key)
    elif isinstance(target, (list, tuple)):
        target = Target.address(list(target))
    elif isinstance(target, str):
        target = Target.id(target) if target in graph.nodes else Target.key(target)
    if not isinstance(target, Target):
        raise TypeError(f"{what}: expected a key, a node id, an address or a Target")
    ids = [
        nid for nid, rec in graph.nodes.items()
        if target.matches(nid, rec.key, rec.kind, rec.address) and _declared(rec, kind) is not None
    ]
    if len(ids) != 1:
        raise ValueError(f"{what}: {target} names {len(ids)} {kind} nodes of the run, expected exactly one")
    rec = graph.nodes[ids[0]]
    # Bind by address when there is one, else by lineage key: an id would miss the node
    # when an upstream change re-creates it at another generation.
    bind = Target.address(rec.address) if rec.address is not None else Target.key(rec.key)
    others = [n for n, r in graph.nodes.items() if n != ids[0] and bind.matches(n, r.key, r.kind, r.address)]
    if others:
        raise ValueError(
            f"{what}: node {ids[0]} has no address and shares its key with {sorted(others)}; "
            "declare an address so the intervention can bind to it"
        )
    params = dict(decode(rec.params))
    return bind, ids[0], params, dict(params[CONTROL_PARAM])


def _with(params: Mapping[str, Any], **changes: Any) -> dict:
    out = dict(params)
    declared = dict(out[CONTROL_PARAM])
    declared.update(changes)
    out[CONTROL_PARAM] = declared
    return out


def branch_intervention(graph: Any, route: Any, branch: str) -> Absent:
    """do(decision := ``branch``) on one router of a stored run, as an
    :class:`~jepadag.games.Absent` (a ``replace_params`` on the router, bound by its
    address, or by its key when it has none).  ``route`` is the router's key, id, address,
    :class:`RouteSpec` or a :class:`~jepadag.runner.Target` naming exactly one router node.
    Raises :class:`UndeclaredBranch` when the router does not declare ``branch``."""
    graph = _graph_of(graph)
    bind, nid, params, declared = _resolve_one(graph, route, "route", "branch_intervention")
    if branch not in declared.get("branches", {}):
        raise UndeclaredBranch(
            f"router {nid}: branch {branch!r} is not declared (declared: {sorted(declared.get('branches', {}))})"
        )
    return Absent.replace_params(bind, _with(params, force=branch))


def _governors(graph: Graph, loop: str) -> list[dict]:
    rounds = loop_rounds(graph, loop)
    if [g["round"] for g in rounds] != list(range(len(rounds))):
        raise ValueError(f"loop {loop!r}: governor rounds are not 0..R: {[g['round'] for g in rounds]}")
    return rounds


def _governor(graph: Graph, loop: str, round_number: int) -> tuple[Target, dict, dict]:
    rounds = _governors(graph, loop)
    if type(round_number) is not int or not 0 <= round_number < len(rounds):
        raise ValueError(
            f"loop {loop!r} has governors for rounds 0..{len(rounds) - 1}; round {round_number!r} has none"
        )
    bind, _, params, declared = _resolve_one(
        graph, Target.address(_gov_address(loop, round_number)), "loop", "loop intervention"
    )
    return bind, params, declared


def _final_round(graph: Graph, loop: str) -> int:
    rounds = _governors(graph, loop)
    if rounds[-1]["decision"] != "stop":
        raise ValueError(f"loop {loop!r} did not reach a stop decision in this run (last: {rounds[-1]})")
    return rounds[-1]["round"]


def stop_intervention(graph: Any, loop: str, round_number: int) -> Absent:
    """'Stop at round r': the governor of round ``round_number`` (0 = before the first
    round) is forced to stop.  The round must have a governor in the run."""
    bind, params, _ = _governor(_graph_of(graph), loop, round_number)
    return Absent.replace_params(bind, _with(params, force="stop"))


def skip_intervention(graph: Any, loop: str, round_number: int) -> Absent:
    """Round ``round_number`` (>= 1) becomes the identity on the loop state: the governor
    of the round before it creates the next governor without the body.  If that governor
    stops, nothing is skipped."""
    if type(round_number) is not int or round_number < 1:
        raise ValueError("round_number must be an int >= 1")
    bind, params, _ = _governor(_graph_of(graph), loop, round_number - 1)
    return Absent.replace_params(bind, _with(params, skip_next=True))


def extend_intervention(graph: Any, loop: str, k: int, *, then: str = "stop", cap: int | None = None) -> Absent:
    """'Run k more rounds': the governor that stopped the loop after round ``R`` is forced
    to continue, as are those of rounds ``R+1 .. R+k-1``; the governor of round ``R+k``
    stops (``then="stop"``) or applies the stop rule again (``then="rule"``, which may run
    further, up to the cap).

    Raises :class:`CapExceeded` when ``R + k`` is above the declared cap, unless ``cap``
    (>= ``R + k``) is given: that is do(cap), logged in the governors' params.
    """
    graph = _graph_of(graph)
    if type(k) is not int or k < 1:
        raise ValueError("k must be an int >= 1")
    if then not in ("stop", "rule"):
        raise ValueError("then must be 'stop' or 'rule'")
    final = _final_round(graph, loop)
    bind, params, declared = _governor(graph, loop, final)
    limit = declared["cap"]
    if cap is not None:
        if type(cap) is not int or cap < final + k:
            raise CapExceeded(f"cap={cap!r} does not cover round {final + k}")
        limit = cap
    if final + k > limit:
        raise CapExceeded(
            f"loop {loop!r} stopped after round {final}; {k} more rounds exceed the declared cap {limit} "
            "(pass cap= to change the cap explicitly)"
        )
    return Absent.replace_params(bind, _with(params, extend_to=final + k, then=then, cap=limit, force=None))


def unroll_intervention(graph: Any, loop: str) -> Absent:
    """Fix the loop to its recorded length ``R``: every governor continues below ``R`` and
    stops at ``R`` (reason ``"unrolled"``), whatever the stop rule would say."""
    graph = _graph_of(graph)
    final = _final_round(graph, loop)
    bind, params, _ = _governor(graph, loop, 0)
    return Absent.replace_params(bind, _with(params, unrolled=final))


def apply_interventions(runner: Runner, source_run_id: str, interventions: Iterable[Absent], **kwargs: Any) -> RunResult:
    """Run one counterfactual of ``source_run_id`` under several :class:`Absent`
    interventions (those built by this module, or any other).  ``kwargs`` go to
    :meth:`~jepadag.runner.Runner.counterfactual` and may not repeat the groups the
    interventions fill.  Two interventions with the same target raise ``ValueError``."""
    groups: dict[str, Any] = {"remove": [], "replace_outputs": {}, "replace_params": {}, "replace_executors": {}}
    for item in ([interventions] if isinstance(interventions, Absent) else list(interventions)):
        if not isinstance(item, Absent):
            raise TypeError("interventions must be Absent objects")
        if item.op == "remove":
            groups["remove"].append(item.target)
            continue
        if item.target in groups[item.op]:
            raise ValueError(f"two {item.op} interventions target {item.target}")
        groups[item.op][item.target] = item.value
    clash = sorted(set(groups) & set(kwargs))
    if clash:
        raise ValueError(f"kwargs may not set {clash}: pass them as interventions")
    filled = {name: value for name, value in groups.items() if value}
    return runner.counterfactual(source_run_id, **filled, **kwargs)


def force_branch(runner: Runner, source_run_id: str, route: Any, branch: str, **kwargs: Any) -> RunResult:
    """Re-run a stored run down another declared branch of one router.

    The counterfactual re-creates the router with ``force = branch`` in its params; the
    router logs ``{"branch": branch, "forced": true}`` and creates that branch's declared
    template.  Everything outside the router's cone is reproduced from pins.  The forced
    decision is a ``replace_params`` intervention: a later counterfactual on the result
    inherits it.  Raises :class:`UndeclaredBranch` before anything is logged when the
    router does not declare ``branch``.  ``kwargs`` go to
    :meth:`~jepadag.runner.Runner.counterfactual`.
    """
    graph = load_run(runner.log, source_run_id)
    return apply_interventions(runner, source_run_id, [branch_intervention(graph, route, branch)], **kwargs)


def stop_at_round(runner: Runner, source_run_id: str, loop: str, round_number: int, **kwargs: Any) -> RunResult:
    """Re-run a stored run with loop ``loop`` stopped after round ``round_number``
    (see :func:`stop_intervention`).  Rounds up to it are reproduced from pins."""
    graph = load_run(runner.log, source_run_id)
    return apply_interventions(runner, source_run_id, [stop_intervention(graph, loop, round_number)], **kwargs)


def run_more_rounds(
    runner: Runner, source_run_id: str, loop: str, k: int, *, then: str = "stop", cap: int | None = None, **kwargs: Any
) -> RunResult:
    """Re-run a stored run with ``k`` more rounds of loop ``loop`` (see
    :func:`extend_intervention`).  The recorded rounds are reproduced from pins; the new
    rounds are fresh nodes.  Raises :class:`CapExceeded` before anything is logged when the
    declared cap does not allow it."""
    graph = load_run(runner.log, source_run_id)
    return apply_interventions(
        runner, source_run_id, [extend_intervention(graph, loop, k, then=then, cap=cap)], **kwargs
    )


def unroll(runner: Runner, source_run_id: str, loop: str, **kwargs: Any) -> RunResult:
    """Re-run a stored run with loop ``loop`` fixed to its recorded number of rounds
    (see :func:`unroll_intervention`).  With deterministic steps the outputs equal the
    source's; only the governors' reasons differ.  ``reuse_unchanged`` defaults to True
    so body steps are reproduced from pins rather than called again."""
    graph = load_run(runner.log, source_run_id)
    kwargs.setdefault("reuse_unchanged", True)
    return apply_interventions(runner, source_run_id, [unroll_intervention(graph, loop)], **kwargs)


# ====================================================================== games
def router_game(
    runner: Runner,
    source_run_id: str,
    route: Any,
    *,
    value: Callable[[RunResult], Any],
    default: str | None = None,
    on_failure: Any = "refuse",
    **kwargs: Any,
) -> dict:
    """The value of every declared branch of one router, and of the router itself.

    For each declared branch ``b`` the run is re-executed with the router forced to ``b``
    (one stored, verified counterfactual per branch; the branch the source took costs no
    run) and ``value(result)`` is converted to an exact Fraction.  The router's value is
    ``v(chosen) - v(default)``: what the routing decision was worth against always taking
    the declared default.  ``default`` overrides the default declared in the
    :class:`RouteSpec`; without either the call raises ``ValueError``, because the number
    is meaningless without the "router absent" convention.

    Returns ``{"route", "node", "chosen", "forced", "default", "values": {branch:
    Fraction}, "runs": {branch: run id}, "router_value", "regret" (best value minus the
    chosen one), "best": [branches], "propensities" (as recorded, or None),
    "expected_value" (sum of p * v over the recorded propensities, with an unlisted branch
    counted as probability 0, or None), "imputed": [branches]}``.

    A branch whose run has no terminal output raises :class:`BranchFailed`
    (``on_failure="refuse"``) or takes the exact number given as ``on_failure`` and is
    listed in ``imputed``.  ``kwargs`` go to every counterfactual.  The values are exact
    for these runs; a stochastic node inside a branch is drawn once.
    """
    if not callable(value):
        raise TypeError("value must be callable")
    imputed_value = None if on_failure == "refuse" else _number(on_failure, "on_failure")[0]
    source = stored_result(runner.log, source_run_id)
    _, nid, _, declared = _resolve_one(source.graph, route, "route", "router_game")
    rec = source.graph.nodes[nid]
    if rec.state != NodeState.COMPLETED:
        raise ValueError(f"router {nid} did not complete in {source_run_id!r}")
    decision = decode(rec.output)["route"]
    chosen = decision["branch"]
    base = default if default is not None else declared.get("default")
    if base is None:
        raise ValueError("router_game needs a default branch (RouteSpec(default=...) or default=)")
    if base not in declared["branches"]:
        raise UndeclaredBranch(f"default {base!r} is not a declared branch {sorted(declared['branches'])}")
    values: dict[str, Fraction] = {}
    runs: dict[str, str] = {}
    failures: dict[str, dict] = {}
    imputed: list[str] = []
    for branch in sorted(declared["branches"]):
        result = source if branch == chosen else force_branch(runner, source_run_id, nid, branch, **kwargs)
        runs[branch] = result.run_id
        if result.terminal_output is None:
            if imputed_value is None:
                failures[branch] = {"run_id": result.run_id, "status": result.status}
            else:
                values[branch] = imputed_value
                imputed.append(branch)
            continue
        values[branch] = _number(value(result), f"value of branch {branch!r}")[0]
    if failures:
        raise BranchFailed(failures)
    best = max(values.values())
    propensities = decision.get("propensities")
    expected = None
    if propensities is not None:
        expected = sum((Fraction(p) * values[b] for b, p in propensities.items()), Fraction(0))
    return {
        "route": declared.get("name"),
        "node": nid,
        "chosen": chosen,
        "forced": bool(decision.get("forced")),
        "default": base,
        "values": values,
        "runs": runs,
        "router_value": values[chosen] - values[base],
        "regret": best - values[chosen],
        "best": [b for b in sorted(values) if values[b] == best],
        "propensities": propensities,
        "expected_value": expected,
        "imputed": imputed,
    }


def routers_game(
    runner: Runner,
    source_run_id: str,
    routes: Sequence[Any],
    *,
    value: Callable[[RunResult], Any],
    defaults: Mapping[str, str] | None = None,
    **game_kwargs: Any,
) -> CounterfactualGame:
    """A re-execution game whose players are routers: a router that is absent takes its
    default branch (the declared one, or ``defaults[<route name>]``).

    Returns a :class:`~jepadag.games.CounterfactualGame` with one player
    ``"route:<name>"`` per entry of ``routes`` (keys, ids, addresses, specs or targets,
    each naming exactly one router of the source run); ``shapley()`` then splits
    ``v(all routers decide) - v(all take their default)`` among the routers.  A router
    whose default is not declared raises ``ValueError``.  With one router the Shapley
    value equals :func:`router_game`'s ``router_value``.
    """
    graph = load_run(runner.log, source_run_id)
    players: dict[str, Absent] = {}
    for route in routes:
        _, nid, _, declared = _resolve_one(graph, route, "route", "routers_game")
        name = str(declared.get("name"))
        base = (defaults or {}).get(name, declared.get("default"))
        if base is None:
            raise ValueError(f"router {name!r} declares no default branch; pass defaults={{{name!r}: ...}}")
        player = f"route:{name}"
        if player in players:
            raise ValueError(f"two routers are named {name!r}")
        players[player] = branch_intervention(graph, nid, base)
    return CounterfactualGame(runner, source_run_id, players, value=value, **game_kwargs)


def round_game(
    runner: Runner,
    source_run_id: str,
    loop: str,
    *,
    value: Callable[[RunResult], Any],
    policy: UnrollPolicy | None = None,
    **game_kwargs: Any,
) -> CounterfactualGame:
    """Per-round attribution of a loop: a re-execution game with one player
    ``"round:<r>"`` per recorded round ``1..R``.

    What an absent round means is the loop's declared :class:`UnrollPolicy` (``policy``
    overrides it, and the override is the caller's to report):

    * ``passthrough`` / ``recorded``: the game's source is first re-run *unrolled* to its
      recorded length (:func:`unroll`; one extra stored run, whose id is the returned
      game's ``source_run_id``); an absent round is skipped and the others run on;
    * ``passthrough`` / ``rule``: as above without unrolling: stop decisions are
      re-evaluated in each coalition;
    * ``truncate``: an absent round stops the loop before it, so ``v(S)`` is the value of
      the longest recorded prefix inside ``S`` and later rounds get credit only on top of
      all earlier ones.

    Each player is one ``replace_params`` on the governor before its round, bound by
    address, so it binds to that governor wherever a coalition re-creates it.  The game
    is an ordinary :class:`~jepadag.games.CounterfactualGame` (``shapley()``,
    ``report()``, ``write_manifest()``); ``game_kwargs`` are its options.  Raises
    ``ValueError`` when the loop did not stop in the source run or ran no round.
    """
    graph = load_run(runner.log, source_run_id)
    final = _final_round(graph, loop)
    if final < 1:
        raise ValueError(f"loop {loop!r} ran no round in {source_run_id!r}: there is no player")
    if policy is None:
        _, _, declared = _governor(graph, loop, 0)
        policy = UnrollPolicy(**declared["unroll"])
    if not isinstance(policy, UnrollPolicy):
        raise TypeError("policy must be an UnrollPolicy")
    base_id = source_run_id
    if policy.absent == "passthrough" and policy.stops == "recorded":
        base_id = unroll(runner, source_run_id, loop).run_id
        graph = load_run(runner.log, base_id)
    players: dict[str, Absent] = {}
    for r in range(1, final + 1):
        if policy.absent == "truncate":
            players[f"round:{r}"] = stop_intervention(graph, loop, r - 1)
        else:
            players[f"round:{r}"] = skip_intervention(graph, loop, r)
    game = CounterfactualGame(runner, base_id, players, value=value, **game_kwargs)
    game.unroll_policy = policy.describe()  # type: ignore[attr-defined]
    return game


# ====================================================================== anytime activities
def _anytime_slot(ctx: Context, slot: Any) -> Any:
    if slot is not None:
        return to_canonical(slot)
    return ctx.address if ctx.address is not None else ctx.key


def record_anytime(
    ctx: Context,
    kind: str,
    request: Any,
    work: Callable[[], Iterable[Any]],
    *,
    max_units: int,
    deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    slot: Any = None,
    cost_per_unit: float = 0.0,
    fingerprint: Any = None,
) -> dict:
    """Run a deadline-bounded (anytime) computation and record how much work it did.

    ``work()`` returns an iterator; each item it yields completes one *work unit* and is
    the current answer (a canonical value).  The first execution consumes units until
    ``deadline`` seconds have passed on ``clock`` (checked before each unit), ``max_units``
    are done or the iterator ends.  Returns ``{"work_units": n, "value": <last item or
    None>, "stopped": "deadline" | "max_units" | "exhausted", "allowed": <units the
    deadline allowed>}``.

    Two activities are recorded.  ``"control.anytime.units"`` (declared effect
    ``"irreproducible"``, or ``"deterministic"`` when there is no deadline; request
    ``{"activity": kind, "slot", "deadline", "max_units"}``, which does not contain
    ``request``) holds the allowance: how many units the deadline
    let through and why it stopped.  ``kind`` (declared ``"deterministic"``; request
    ``{"request", "allowed", "stopped"}``) holds the answer; its cost is
    ``cost_per_unit`` times the units done on the first execution, and times the
    *allowance* when it is re-executed (the cost is declared before the work runs).
    ``slot`` identifies the call site across re-creations of the node; it defaults to the
    node's address, or its lineage key.  Use an explicit slot when one node makes two
    anytime calls of the same kind.

    Replay is exact: both activities replay from the log and ``work`` is not called.
    In a counterfactual a fresh allowance would be a new wall-clock measurement, so the
    runner refuses it unless ``effect_handlers=anytime_handlers(...)`` supplies the
    recorded one; ``work`` is then re-executed (on the counterfactual's inputs) for
    exactly the recorded number of units.  Two cases cannot be reproduced and fail the
    node (:class:`AnytimeUnreplayable`): the recorded run stopped because its iterator
    ended (so the deadline's allowance is unknown) and the re-executed work wants more
    units than that; and a recorded allowance that is missing or ambiguous.  If the
    re-executed work ends *before* the allowance, that is what the deadline would have
    permitted, and the result says ``"stopped": "exhausted"``.

    Guaranteed only if ``work`` is a deterministic function of ``request`` (and of
    activity results): units must not depend on time themselves.
    """
    if type(max_units) is not int or max_units < 0:
        raise ValueError("max_units must be an int >= 0")
    if deadline is not None:
        _amount(deadline, "deadline")
    if not callable(work):
        raise TypeError("work must be a callable returning an iterator")
    request_tree = to_canonical(request)
    done: dict[str, Any] = {}

    def run(limit: int, timed: bool) -> tuple[int, Any, str]:
        start = clock() if timed and deadline is not None else None
        iterator = iter(work())
        units, last = 0, None
        while True:
            if units >= limit:
                return units, last, "max_units"
            if start is not None and clock() - start >= deadline:
                return units, last, "deadline"
            try:
                last = to_canonical(next(iterator))
            except StopIteration:
                return units, last, "exhausted"
            units += 1

    def measure() -> dict:
        units, last, why = run(max_units, True)
        done.update(units=units, value=last, stopped=why)
        return {"work_units": units, "stopped": why}

    allowance = ctx.record(
        ANYTIME_UNITS_KIND,
        {"activity": kind, "slot": _anytime_slot(ctx, slot), "deadline": deadline, "max_units": max_units},
        measure,
        effect="irreproducible" if deadline is not None else "deterministic",
    )
    allowed, why = allowance["work_units"], allowance["stopped"]

    def answer() -> dict:
        if done:
            return {"work_units": done["units"], "value": done["value"], "stopped": done["stopped"]}
        if why == "exhausted":
            # The recorded deadline never bound: how far it would have let other inputs
            # run is unknown.  Accept only work that ends within the recorded count.
            units, last, now = run(allowed + 1, False)
            if units > allowed:
                raise AnytimeUnreplayable(
                    f"node {ctx.node_id!r}: activity {kind!r} recorded {allowed} work units because its "
                    "work ended; re-executed work needs more and the deadline's allowance is unknown"
                )
            return {"work_units": units, "value": last, "stopped": "exhausted"}
        units, last, now = run(allowed, False)
        return {"work_units": units, "value": last, "stopped": why if units == allowed else "exhausted"}

    result = ctx.record(
        kind,
        {"request": request_tree, "allowed": allowed, "stopped": why},
        answer,
        effect="deterministic",
        fingerprint=fingerprint,
        cost=float(cost_per_unit) * (done["units"] if done else allowed),
    )
    return {"work_units": result["work_units"], "value": result["value"], "stopped": result["stopped"], "allowed": allowed}


class _AnytimeHandler:
    """Answers a fresh ``control.anytime.units`` activity from a source run's log."""

    def __init__(self, table: Mapping[str, list], source_run_id: str | None) -> None:
        self.table = table
        self.source_run_id = source_run_id

    def describe(self) -> dict:
        return {"name": "jepadag.control.anytime_units", "version": 1, "source_run_id": self.source_run_id}

    def __call__(self, request: Any) -> Any:
        found = self.table.get(dumps_tree(to_canonical(request)), [])
        if len(found) != 1:
            raise AnytimeUnreplayable(
                f"anytime allowance for {request!r}: {len(found)} distinct records in the source run "
                f"{self.source_run_id!r} (need exactly one; give each call site its own slot)"
            )
        return decode(found[0])


def anytime_handlers(source: Any, run_id: str | None = None) -> dict[str, Callable[[Any], Any]]:
    """``effect_handlers`` for a counterfactual of a run that used :func:`record_anytime`:
    ``runner.counterfactual(run_id, ..., effect_handlers=anytime_handlers(runner, run_id))``.

    The handler answers every fresh allowance request with the one the source run
    recorded for the same activity kind, slot, deadline and unit cap, so the work is
    re-executed to the recorded count.  A request with no record, or with two different
    records, fails the node (:class:`AnytimeUnreplayable`): the handler never measures.
    ``source`` is a graph or run result, or a runner / log with ``run_id``.
    """
    graph = _graph_of(source, run_id)
    table: dict[str, list] = {}
    for records in graph.activities.values():
        for record in records.values():
            if record.kind != ANYTIME_UNITS_KIND:
                continue
            seen = table.setdefault(dumps_tree(record.request), [])
            if not any(dumps_tree(record.result) == dumps_tree(other) for other in seen):
                seen.append(record.result)
    return {ANYTIME_UNITS_KIND: _AnytimeHandler(table, graph.run_id)}

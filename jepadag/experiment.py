"""Experiments: a hash-chained record of many runs, with paired statistics (standard library
only; imported explicitly, never from ``jepadag``).

An *experiment* is a grid of cells ``(arm, problem, seed)``.  Each cell is one ordinary run
made by :class:`jepadag.runner.Runner`; the experiment adds a record that says which run
belongs to which cell and what its chain digest was.

The record
  The record of the experiment ``name`` is the chain ``experiment-<name>`` of an
  :class:`~jepadag.log.EventLog` (the same kind of chain a run is, so it is hash-chained and
  stored like one).  It holds, in order:

  * one ``ext:experiment_declared`` event: the arms (descriptor and identity), the problems
    (id and digest of the payload), the seeds and the scorer descriptor;
  * one ``ext:experiment_cell`` event per finished cell: arm, problem, seed, run id, run
    digest, status, score and cost;
  * optionally ``ext:experiment_attribution`` events: one attribution vector per cell.

  The chain is not a run: :func:`jepadag.runner.verify_run` and
  :class:`jepadag.graph.Graph` do not apply to it.  Use :meth:`Experiment.verify`.

What is guaranteed
  * A finished cell is never rerun: :meth:`Experiment.run` skips every cell that has a
    record, and re-opening an experiment with a declaration that differs by one byte from
    the stored one is refused (:class:`ExperimentError`).
  * :meth:`Experiment.verify` re-checks, from the logs alone, that every recorded cell's run
    exists, passes ``verify_run(sources=True)``, has the recorded digest, seed, status and
    cost, and (when a scorer is available) the recorded score.
  * Statistics are exact where the inputs are: scores are ``Fraction``; accuracies, paired
    differences, the sign/McNemar p-value, Holm-adjusted p-values and bootstrap interval
    endpoints are ``Fraction``.  The bootstrap is a deterministic function of the declared
    seed (see :func:`bootstrap_mean_interval`).  Billed cost is a sum of floats and is a
    float.
  * Statistics over an incomplete grid raise :class:`IncompleteExperiment` unless the
    caller asks for the complete problems only, in which case the result says how many
    problems were dropped.

What is not guaranteed
  * The chain is unkeyed (see :mod:`jepadag.log`): a consistent rewrite of the record is
    detected only against a digest kept outside the store (``expected_digest=``).
  * An arm's identity is the hash of what the arm *declares* (its ``config``, its builder's
    and executors' ``describe()`` descriptors or, failing that, their qualified names).
    Nothing checks that a callable does what its name says.
  * The scorer has no logged code identity; a recorded score is re-derived only when the
    scorer is passed again.
  * A bootstrap interval is a resampling estimate over the problems that were run; it says
    nothing about problems that were not.  The exact tests assume independent problems.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Iterable, Mapping, Sequence

from .canonical import as_tree, decode, dumps_tree, to_canonical, tree_sha256
from .determinism import rng_for
from .graph import GraphError, JoinSpec, NodeSpec
from .log import ChainError, EventLog, verify_events
from .runner import CallCounts, Runner, RunResult, load_run, verify_run

__all__ = [
    "EXPERIMENT_KIND",
    "DECLARED_EVENT",
    "CELL_EVENT",
    "ATTRIBUTION_EVENT",
    "ExperimentError",
    "IncompleteExperiment",
    "Arm",
    "AnswerMatches",
    "Experiment",
    "experiment_chain_id",
    "sign_test",
    "mcnemar_exact",
    "holm",
    "bootstrap_mean_interval",
    "paired_comparison",
    "aggregate_attribution",
    "attribution_stats",
    "to_plain",
]

#: Format tag of the declaration event.
EXPERIMENT_KIND = "jepadag.experiment/1"
DECLARED_EVENT = "ext:experiment_declared"
CELL_EVENT = "ext:experiment_cell"
ATTRIBUTION_EVENT = "ext:experiment_attribution"

_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.:\-]*$")
_DEFAULT_CONFIDENCE = Fraction(19, 20)
_DEFAULT_BOOT = 2000


class ExperimentError(ValueError):
    """The experiment record, its declaration or a cell is inconsistent, or an operation
    would have to guess (a changed declaration, a run that does not match its cell, a
    report that names another run)."""


class IncompleteExperiment(ExperimentError):
    """A statistic was asked over cells that have not all been run."""


def experiment_chain_id(name: str) -> str:
    """Return the id of the chain that holds the record of the experiment ``name``."""
    return "experiment-" + _check_name(name, "experiment name")


def _check_name(value: Any, what: str) -> str:
    if not isinstance(value, str) or not _NAME_RE.match(value):
        raise ExperimentError(
            f"{what} must match [A-Za-z0-9_][A-Za-z0-9_.:-]* (no '/' or spaces), got {value!r}"
        )
    return value


def _callable_name(fn: Any) -> str:
    module = getattr(fn, "__module__", None) or type(fn).__module__
    qual = getattr(fn, "__qualname__", None) or type(fn).__qualname__
    return f"{module}.{qual}"


def _identity_of(fn: Any, what: str) -> dict:
    """Descriptor of a callable: its ``describe()`` tree when it has one, else its name.

    The two cases are told apart by the key (``"descriptor"`` or ``"name"``)."""
    describe = getattr(fn, "describe", None)
    if callable(describe):
        tree = as_tree(to_canonical(describe()))
        if not isinstance(tree, dict):
            raise ExperimentError(f"{what}.describe() must return a dict")
        return {"descriptor": tree}
    return {"name": _callable_name(fn)}


def _exact(value: Any, what: str) -> tuple[Fraction, bool]:
    """Return ``(Fraction, was_float)`` for a score-like number; refuse anything else."""
    if isinstance(value, bool):
        return Fraction(int(value)), False
    if isinstance(value, int):
        return Fraction(value), False
    if isinstance(value, Fraction):
        return value, False
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ExperimentError(f"{what} is not finite: {value!r}")
        return Fraction(value), True
    raise ExperimentError(f"{what} must be a bool, int, Fraction or finite float, got {type(value).__name__}")


def _confidence(value: Any) -> Fraction:
    if isinstance(value, float):
        raise ExperimentError("confidence must be exact: pass a Fraction such as Fraction(19, 20)")
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise ExperimentError("confidence must be a Fraction strictly between 0 and 1")
    level = Fraction(value)
    if not 0 < level < 1:
        raise ExperimentError("confidence must be strictly between 0 and 1")
    return level


# ====================================================================== exact statistics
def sign_test(n_pos: int, n_neg: int) -> Fraction:
    """Exact two-sided sign test: the probability, under a fair coin, of a split at least
    as uneven as ``n_pos`` versus ``n_neg`` (ties must already be dropped).

    ``p = min(1, 2 * sum_{i <= min(n_pos, n_neg)} C(n, i) / 2**n)`` with ``n = n_pos +
    n_neg``, as a ``Fraction``; ``1`` when ``n == 0``.  Exact for any ``n``; it assumes
    the pairs are independent.
    """
    for value in (n_pos, n_neg):
        if type(value) is not int or value < 0:
            raise ValueError("sign_test counts must be ints >= 0")
    n = n_pos + n_neg
    if n == 0:
        return Fraction(1)
    tail = sum(math.comb(n, i) for i in range(min(n_pos, n_neg) + 1))
    return min(Fraction(1), Fraction(2 * tail, 2**n))


def mcnemar_exact(b: int, c: int) -> Fraction:
    """Exact (binomial) McNemar test for paired binary outcomes: ``b`` pairs where only the
    first arm is correct, ``c`` where only the second is.  The same number as
    :func:`sign_test` ``(b, c)``; concordant pairs do not enter."""
    return sign_test(b, c)


def holm(pvalues: Mapping[Any, Fraction]) -> dict:
    """Holm step-down adjustment of a family of p-values (exact arithmetic).

    Sort ascending (ties keep the mapping's order); the i-th smallest (i from 0) of ``m``
    becomes ``min(1, max over j <= i of (m - j) * p_j)``.  Controls the family-wise error
    rate for any dependence between the tests.  Returns ``{key: adjusted}`` in the input
    order.
    """
    keys = list(pvalues)
    values = {k: Fraction(pvalues[k]) for k in keys}
    for k in keys:
        if not 0 <= values[k] <= 1:
            raise ValueError(f"p-value of {k!r} is outside [0, 1]")
    order = sorted(range(len(keys)), key=lambda i: (values[keys[i]], i))
    adjusted: dict = {}
    running = Fraction(0)
    m = len(keys)
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * values[keys[index]])
        adjusted[keys[index]] = min(Fraction(1), running)
    return {k: adjusted[k] for k in keys}


def bootstrap_mean_interval(
    values: Sequence[Any],
    *,
    seed: Any = 0,
    n_boot: int = _DEFAULT_BOOT,
    confidence: Fraction = _DEFAULT_CONFIDENCE,
    label: Any = None,
) -> dict:
    """Percentile bootstrap interval of the mean of ``values`` (one value per problem).

    Procedure, fully determined by the arguments: the generator is
    ``rng_for(seed, "jepadag.experiment.bootstrap", label)`` (a SHA-256 keyed
    ``random.Random``); each of the ``n_boot`` resamples draws ``n`` indices as
    ``int(rng.random() * n)`` and takes the exact mean; with the resample means sorted and
    ``a = (1 - confidence) / 2``, the interval is ``[means[floor(a * n_boot)],
    means[ceil((1 - a) * n_boot) - 1]]``.

    Returns ``{"low", "high", "mean", "n", "n_boot", "seed", "confidence", "method"}``;
    ``low``/``high``/``mean`` are ``Fraction`` (floats in ``values`` are converted
    exactly).  The same arguments give the same interval on every platform, because
    ``random.random()`` is reproducible for a given seed.  It is an estimate of sampling
    variation over problems, not a guarantee of coverage; with few problems it is
    typically too narrow.  Raises ``ValueError`` for no values.
    """
    exact = [_exact(v, "bootstrap value")[0] for v in values]
    if not exact:
        raise ValueError("bootstrap_mean_interval needs at least one value")
    if type(n_boot) is not int or n_boot < 1:
        raise ValueError("n_boot must be an int >= 1")
    level = _confidence(confidence)
    n = len(exact)
    rng = rng_for(seed, "jepadag.experiment.bootstrap", label)
    means = []
    for _ in range(n_boot):
        total = Fraction(0)
        for _ in range(n):
            total += exact[int(rng.random() * n)]
        means.append(total / n)
    means.sort()
    alpha = (1 - level) / 2
    low_index = math.floor(alpha * n_boot)
    high_index = max(low_index, math.ceil((1 - alpha) * n_boot) - 1)
    return {
        "low": means[low_index],
        "high": means[min(high_index, n_boot - 1)],
        "mean": sum(exact, Fraction(0)) / n,
        "n": n,
        "n_boot": n_boot,
        "seed": seed,
        "confidence": level,
        "method": "percentile bootstrap over problems",
    }


def paired_comparison(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    *,
    seed: Any = 0,
    n_boot: int = _DEFAULT_BOOT,
    confidence: Fraction = _DEFAULT_CONFIDENCE,
    label: Any = None,
) -> dict:
    """Compare two arms on the same problems.

    ``a`` and ``b`` map problem id to that arm's score on the problem; the key sets must be
    equal (``ExperimentError`` otherwise: pairing is never guessed) and non-empty.  The
    difference of a problem is ``a - b``.

    Returns ``"n"``, ``"mean_a"``, ``"mean_b"``, ``"mean_difference"`` (exact),
    ``"n_positive"``/``"n_negative"``/``"n_ties"`` (problems where ``a`` is higher, lower,
    equal), ``"p_value"`` (exact two-sided sign test on the non-tied problems),
    ``"test"`` (``"mcnemar_exact"`` when every score is 0 or 1, in which case
    ``"table"`` holds the 2x2 counts, else ``"sign_exact"``) and ``"interval"`` (the
    :func:`bootstrap_mean_interval` of the differences).
    """
    if set(a) != set(b):
        only = sorted(set(a) ^ set(b))
        raise ExperimentError(f"paired comparison needs the same problems in both arms; unpaired: {only[:8]}")
    if not a:
        raise ExperimentError("paired comparison needs at least one problem")
    problems = list(a)
    sa = {p: _exact(a[p], f"score of {p!r}")[0] for p in problems}
    sb = {p: _exact(b[p], f"score of {p!r}")[0] for p in problems}
    diffs = [sa[p] - sb[p] for p in problems]
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    binary = all(v in (0, 1) for v in sa.values()) and all(v in (0, 1) for v in sb.values())
    n = len(problems)
    out: dict[str, Any] = {
        "n": n,
        "mean_a": sum(sa.values(), Fraction(0)) / n,
        "mean_b": sum(sb.values(), Fraction(0)) / n,
        "mean_difference": sum(diffs, Fraction(0)) / n,
        "n_positive": pos,
        "n_negative": neg,
        "n_ties": n - pos - neg,
        "p_value": sign_test(pos, neg),
        "test": "mcnemar_exact" if binary else "sign_exact",
        "interval": bootstrap_mean_interval(diffs, seed=seed, n_boot=n_boot, confidence=confidence, label=label),
    }
    if binary:
        out["table"] = {
            "both": sum(1 for p in problems if sa[p] == 1 and sb[p] == 1),
            "a_only": pos,
            "b_only": neg,
            "neither": sum(1 for p in problems if sa[p] == 0 and sb[p] == 0),
        }
    return out


def aggregate_attribution(
    vectors: Mapping[str, Mapping[str, Any]],
    *,
    seed: Any = 0,
    n_boot: int = _DEFAULT_BOOT,
    confidence: Fraction = _DEFAULT_CONFIDENCE,
    correction: str | None = "holm",
) -> dict:
    """Aggregate per-problem attribution vectors into one row per role.

    ``vectors`` maps problem id -> ``{role: value}`` (for example Shapley values).  Every
    problem must name exactly the same roles (``ExperimentError`` otherwise: a missing
    role is never read as zero).

    Returns ``{"n_problems", "roles": {role: {...}}, "correction", "seed", "n_boot",
    "confidence"}`` where each role has ``"mean"`` (exact), ``"interval"``
    (:func:`bootstrap_mean_interval` over problems, labelled by the role),
    ``"n_positive"``, ``"n_negative"``, ``"n_zero"``, ``"p_value"`` (exact two-sided sign
    test that positive and negative values are equally likely) and ``"p_adjusted"``
    (Holm over the roles when ``correction="holm"``, equal to ``p_value`` for ``None``).
    """
    if correction not in (None, "holm"):
        raise ValueError("correction must be 'holm' or None")
    if not vectors:
        raise ExperimentError("aggregate_attribution needs at least one problem")
    problems = list(vectors)
    roles = list(vectors[problems[0]])
    exact: dict[str, dict[str, Fraction]] = {}
    for p in problems:
        if set(vectors[p]) != set(roles):
            raise ExperimentError(
                f"problem {p!r} has roles {sorted(map(str, vectors[p]))}, the first problem {sorted(map(str, roles))}"
            )
        exact[p] = {r: _exact(vectors[p][r], f"attribution of {r!r} on {p!r}")[0] for r in roles}
    rows: dict[str, dict] = {}
    pvalues: dict[str, Fraction] = {}
    for role in roles:
        values = [exact[p][role] for p in problems]
        pos = sum(1 for v in values if v > 0)
        neg = sum(1 for v in values if v < 0)
        pvalues[role] = sign_test(pos, neg)
        rows[role] = {
            "mean": sum(values, Fraction(0)) / len(values),
            "interval": bootstrap_mean_interval(
                values, seed=seed, n_boot=n_boot, confidence=confidence, label=["role", str(role)]
            ),
            "n_positive": pos,
            "n_negative": neg,
            "n_zero": len(values) - pos - neg,
            "p_value": pvalues[role],
        }
    adjusted = holm(pvalues) if correction == "holm" else pvalues
    for role in roles:
        rows[role]["p_adjusted"] = adjusted[role]
    return {
        "n_problems": len(problems),
        "roles": rows,
        "correction": correction,
        "seed": seed,
        "n_boot": n_boot,
        "confidence": _confidence(confidence),
    }


def _role_vector(shapley: Mapping[Any, Any], roles: Mapping[Any, str] | None) -> dict[str, Fraction]:
    """Sum a player vector into roles (``roles``: player -> role; identity when None)."""
    out: dict[str, Fraction] = {}
    for player, value in shapley.items():
        if roles is None:
            role = str(player)
        elif player in roles:
            role = str(roles[player])
        else:
            raise ExperimentError(f"player {player!r} has no role in the roles mapping")
        out[role] = out.get(role, Fraction(0)) + _exact(value, f"attribution of {player!r}")[0]
    return out


def attribution_stats(
    reports: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
    *,
    correction: str | None = "holm",
    roles: Mapping[Any, str] | None = None,
    seed: Any = 0,
    n_boot: int = _DEFAULT_BOOT,
    confidence: Fraction = _DEFAULT_CONFIDENCE,
) -> dict:
    """Statistics of attribution across problems, from game reports.

    ``reports`` is one report per problem: a mapping problem id -> report, or a sequence
    (problems are then numbered ``"0"``, ``"1"``, ...).  A report is a
    :meth:`jepadag.games.CounterfactualGame.report` dict (its ``"shapley"`` vector is
    used) or a plain ``{player: value}`` vector.  ``roles`` maps player -> role; the values
    of the players of a role are added (Shapley values are additive over players).  The
    result is :func:`aggregate_attribution` of the role vectors.
    """
    if isinstance(reports, Mapping):
        items = [(str(k), v) for k, v in reports.items()]
    else:
        items = [(str(i), v) for i, v in enumerate(reports)]
    vectors = {}
    for pid, report in items:
        if not isinstance(report, Mapping):
            raise ExperimentError(f"report of problem {pid!r} is not a mapping")
        vector = report["shapley"] if isinstance(report.get("shapley"), Mapping) else report
        vectors[pid] = _role_vector(vector, roles)
    return aggregate_attribution(vectors, seed=seed, n_boot=n_boot, confidence=confidence, correction=correction)


# ====================================================================== plain export
def to_plain(value: Any) -> Any:
    """Convert a result of this module to JSON-compatible plain data.

    A ``Fraction`` with denominator 1 becomes an ``int``, any other ``Fraction`` the
    string ``"p/q"`` (exact; ``Fraction("p/q")`` reads it back); mappings get string keys;
    tuples, sets and frozensets become lists (sets sorted by text).  Finite floats are
    kept (JSON text round-trips them exactly in Python); a non-finite float raises
    ``ValueError``.
    """
    if isinstance(value, Fraction):
        return value.numerator if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float in export")
        return value
    if isinstance(value, Mapping):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [to_plain(v) for v in sorted(value, key=str)]
    raise ValueError(f"cannot export a {type(value).__name__}")


# ====================================================================== arms and scorers
@dataclass(frozen=True)
class Arm:
    """One declared condition of an experiment: how to build and run a cell.

    ``build(problem, seed)`` returns the seed nodes of the run (a sequence of
    :class:`~jepadag.graph.NodeSpec` / :class:`~jepadag.graph.JoinSpec`) for one problem
    payload and one seed.  ``registry`` is the executor table of the
    :class:`~jepadag.runner.Runner`: a mapping kind -> executor, or a callable
    ``(problem, seed) -> mapping`` when the executors depend on the problem.  The cell's
    seed is the runner's ``run_seed``.  ``max_retries``, ``effects``, ``validators`` and
    ``terminal`` are passed to the runner / the run; ``state`` is an optional callable
    ``(problem, seed) -> state registry``.  ``config`` is any canonical mapping that
    describes the arm (model name, K, prompt version, ...).

    Identity.  :meth:`describe` is the arm's descriptor and :attr:`identity` its SHA-256.
    The descriptor holds the name, ``config``, ``max_retries``, ``effects``, ``terminal``,
    whether a state registry is used, and the identity of the builder and of each executor:
    the tree its ``describe()`` returns when it has one, else its qualified name.  With a
    callable ``registry`` the executors are recorded as ``"per_cell"`` (each run still logs
    the descriptors of its own executors in ``RUN_STARTED``).  The identity therefore
    changes when a declared field changes; it does not change when the code behind an
    undescribed callable changes.
    """

    name: str
    build: Callable[[Any, Any], Sequence[NodeSpec | JoinSpec]]
    registry: Any
    max_retries: int = 1
    effects: Mapping[str, str] | None = None
    validators: Mapping[str, Callable[[dict], Any]] | None = None
    terminal: str | None = None
    config: Mapping[str, Any] = field(default_factory=dict)
    state: Callable[[Any, Any], Any] | None = None

    def __post_init__(self) -> None:
        _check_name(self.name, "arm name")
        if not callable(self.build):
            raise TypeError("Arm.build must be callable: build(problem, seed) -> node specs")
        if not callable(self.registry) and not isinstance(self.registry, Mapping):
            raise TypeError("Arm.registry must be a mapping kind -> executor or a callable (problem, seed) -> mapping")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("Arm.max_retries must be an int >= 0")
        if self.state is not None and not callable(self.state):
            raise TypeError("Arm.state must be a callable (problem, seed) -> state registry")
        if not isinstance(as_tree(to_canonical(dict(self.config))), dict):
            raise TypeError("Arm.config must be a mapping")

    def describe(self) -> dict:
        """Return the arm's canonical descriptor (see the class docstring)."""
        if isinstance(self.registry, Mapping):
            executors: Any = {
                kind: _identity_of(self.registry[kind], f"executor {kind!r}") for kind in sorted(self.registry)
            }
        else:
            executors = {"per_cell": _identity_of(self.registry, "registry")}
        return {
            "name": self.name,
            "config": as_tree(to_canonical(dict(self.config))),
            "builder": _identity_of(self.build, "builder"),
            "executors": executors,
            "max_retries": self.max_retries,
            "effects": {k: self.effects[k] for k in sorted(self.effects or {})},
            "terminal": self.terminal,
            "state": self.state is not None,
        }

    @property
    def identity(self) -> str:
        """SHA-256 of :meth:`describe`."""
        return tree_sha256(self.describe())

    def runner(self, log: EventLog, problem: Any, seed: Any) -> Runner:
        """Return the runner of one cell (strict replay verification always on)."""
        registry = self.registry if isinstance(self.registry, Mapping) else self.registry(problem, seed)
        return Runner(
            log,
            registry,
            max_retries=self.max_retries,
            strict_replay=True,
            run_seed=seed,
            validators=self.validators,
            effects=self.effects,
            state=None if self.state is None else self.state(problem, seed),
        )


class AnswerMatches:
    """Scorer: 1 when the run's terminal output field equals the problem's gold field, else 0.

    ``score(result, problem)`` reads ``result.terminal_output[field]`` and
    ``problem[gold_field]`` and compares them with ``==``.  A run whose terminal node did
    not complete, or whose terminal output lacks the field, scores 0 (a failed run is a
    wrong answer, never a missing data point).  A problem without the gold field raises
    ``ExperimentError``.
    """

    def __init__(self, field: str = "final_answer", gold_field: str = "gold") -> None:
        self.field = field
        self.gold_field = gold_field

    def describe(self) -> dict:
        """Descriptor recorded in the experiment declaration."""
        return {"scorer": "jepadag.experiment.AnswerMatches", "field": self.field, "gold_field": self.gold_field}

    def __call__(self, result: RunResult, problem: Any) -> int:
        if not isinstance(problem, Mapping) or self.gold_field not in problem:
            raise ExperimentError(f"problem has no gold field {self.gold_field!r}")
        output = result.terminal_output
        if not isinstance(output, Mapping) or self.field not in output:
            return 0
        return int(output[self.field] == problem[self.gold_field])


def _seed_text(seed: Any) -> str:
    return dumps_tree(as_tree(to_canonical(seed)))


def _seed_tag(seed: Any) -> str:
    text = _seed_text(seed)
    return text if _NAME_RE.match(text) or re.match(r"^-[0-9]+$", text) else "h" + tree_sha256(as_tree(to_canonical(seed)))[:12]


def _stored_result(log: EventLog, run_id: str) -> RunResult:
    """Rebuild the result of a completed, verified run from the log (no executor call)."""
    graph = load_run(log, run_id)
    if graph.completion is None:
        raise ExperimentError(f"run {run_id!r} did not complete")
    report = verify_run(log, run_id, strict=True)
    return RunResult(
        run_id=run_id,
        graph=graph,
        outputs=graph.outputs(),
        digest=report.digest,
        terminal_id=graph.terminal_id,
        calls=CallCounts.from_graph(graph),
        status=graph.status,
        replay=report,
    )


def _cost_of(graph: Any) -> dict:
    calls = CallCounts.from_graph(graph)
    return {
        "billed": graph.billed_cost(),
        "fresh_calls": calls.total_fresh,
        "replayed_calls": calls.total_replayed,
        "executor_calls": calls.total_executor,
    }


# ====================================================================== the experiment
class Experiment:
    """A declared grid of cells and its hash-chained record.

    ``Experiment(log, name, arms=..., problems=..., seeds=..., score=...)`` declares the
    experiment (writing the declaration event when the record does not exist yet) or
    re-opens it (the stored declaration must then be byte-identical).
    :meth:`Experiment.open` re-opens a record read-only, from the log alone, for
    verification, statistics and export.

    ``arms`` is a sequence of :class:`Arm` with distinct names; ``problems`` maps a problem
    id to its canonical payload (handed to the builder and the scorer; only its digest is
    stored in the declaration); ``seeds`` is a non-empty sequence of distinct canonical
    values; ``score`` is an optional callable ``(RunResult, problem) -> bool | int |
    Fraction | finite float`` (a float is converted exactly and the cell is flagged
    ``float_score``).  ``run_log`` is the log the runs are written to (default: ``log``).

    Cells are ordered arm by arm, problem by problem, seed by seed, in declared order.
    The run of a cell has the id ``<name>/<arm>/<problem>/<seed tag>`` (the seed tag is the
    seed's canonical text when it is a simple token, else ``h`` plus 12 hex digits of its
    hash).
    """

    def __init__(
        self,
        log: EventLog,
        name: str,
        *,
        arms: Sequence[Arm] | None,
        problems: Mapping[str, Any] | None,
        seeds: Sequence[Any] = (0,),
        score: Callable[[RunResult, Any], Any] | None = None,
        run_log: EventLog | None = None,
    ) -> None:
        if not isinstance(log, EventLog):
            raise TypeError("log must be an EventLog")
        if run_log is not None and not isinstance(run_log, EventLog):
            raise TypeError("run_log must be an EventLog")
        self.log = log
        self.run_log = log if run_log is None else run_log
        self.name = _check_name(name, "experiment name")
        self.chain_id = experiment_chain_id(name)
        self.score = score
        self._arms: dict[str, Arm] = {}
        self._problems: dict[str, Any] | None = None
        if arms is None and problems is None:
            self._declaration = self._stored_declaration(required=True)
            return
        if arms is None or problems is None:
            raise ExperimentError("pass both arms and problems (or use Experiment.open)")
        for arm in arms:
            if not isinstance(arm, Arm):
                raise TypeError("arms must be Arm objects")
            if arm.name in self._arms:
                raise ExperimentError(f"duplicate arm name {arm.name!r}")
            self._arms[arm.name] = arm
        if not self._arms:
            raise ExperimentError("an experiment needs at least one arm")
        self._problems = {}
        for pid, payload in problems.items():
            self._problems[_check_name(pid, "problem id")] = payload
        if not self._problems:
            raise ExperimentError("an experiment needs at least one problem")
        seed_list = [as_tree(to_canonical(s)) for s in seeds]
        if not seed_list or len({dumps_tree(s) for s in seed_list}) != len(seed_list):
            raise ExperimentError("seeds must be a non-empty sequence of distinct canonical values")
        if len({_seed_tag(decode(s)) for s in seed_list}) != len(seed_list):
            raise ExperimentError("two seeds have the same run-id tag")
        if score is not None and not callable(score):
            raise TypeError("score must be callable: score(result, problem) -> number")
        declaration = {
            "kind": EXPERIMENT_KIND,
            "name": self.name,
            "arms": {a.name: {"descriptor": a.describe(), "identity": a.identity} for a in self._arms.values()},
            "arm_order": list(self._arms),
            "problems": {pid: tree_sha256(as_tree(to_canonical(p))) for pid, p in self._problems.items()},
            "problem_order": list(self._problems),
            "seeds": seed_list,
            "scorer": None if score is None else _identity_of(score, "scorer"),
        }
        stored = self._stored_declaration(required=False)
        if stored is None:
            self.log.append(self.chain_id, DECLARED_EVENT, None, declaration)
        elif dumps_tree(stored) != dumps_tree(as_tree(declaration)):
            changed = sorted(
                k for k in set(stored) | set(declaration)
                if dumps_tree(stored.get(k)) != dumps_tree(as_tree(declaration).get(k))
            )
            raise ExperimentError(
                f"experiment {self.name!r} is already declared differently (fields {changed}); "
                "a declaration is immutable: use a new experiment name"
            )
        self._declaration = as_tree(declaration)

    @classmethod
    def open(cls, log: EventLog, name: str, *, run_log: EventLog | None = None,
             score: Callable[[RunResult, Any], Any] | None = None) -> "Experiment":
        """Re-open a stored experiment from its record alone (read-only).

        The result can verify, compute statistics and export; it cannot run cells (it has
        no builders).  Pass ``score`` to let :meth:`verify` recompute scores; that needs
        problem payloads, which a record does not hold, so score re-derivation is then
        skipped and counted in the report.  Raises :class:`ExperimentError` when the
        record does not exist."""
        return cls(log, name, arms=None, problems=None, score=score, run_log=run_log)

    # ------------------------------------------------------------------ the record
    def _events(self) -> list:
        events = self.log.read(self.chain_id)
        verify_events(events, self.chain_id)
        return events

    def _stored_declaration(self, *, required: bool) -> dict | None:
        events = self._events()
        if not events:
            if required:
                raise ExperimentError(f"no experiment {self.name!r} in the log")
            return None
        first = events[0]
        if first.type != DECLARED_EVENT or first.payload.get("kind") != EXPERIMENT_KIND:
            raise ExperimentError(f"chain {self.chain_id!r} does not start with a {EXPERIMENT_KIND} declaration")
        if first.payload.get("name") != self.name:
            raise ExperimentError(f"chain {self.chain_id!r} declares the name {first.payload.get('name')!r}")
        return first.payload

    @property
    def declaration(self) -> dict:
        """The declaration tree (as stored)."""
        return as_tree(self._declaration)

    @property
    def arm_names(self) -> list[str]:
        """Declared arm names, in order."""
        return list(self._declaration["arm_order"])

    @property
    def problem_ids(self) -> list[str]:
        """Declared problem ids, in order."""
        return list(self._declaration["problem_order"])

    @property
    def seeds(self) -> list:
        """Declared seeds (decoded), in order."""
        return [decode(s) for s in self._declaration["seeds"]]

    def digest(self) -> str:
        """The chain digest of the record (changes with every recorded cell).  Keep it
        outside the store to detect a later rewrite or truncation."""
        return self.log.digest(self.chain_id)

    def cell_run_id(self, arm: str, problem: str, seed: Any) -> str:
        """The run id of a cell's first attempt (see the class docstring)."""
        return f"{self.name}/{arm}/{problem}/{_seed_tag(seed)}"

    def _key(self, arm: str, problem: str, seed: Any) -> tuple[str, str, str]:
        return (arm, problem, _seed_text(seed))

    def _fold(self) -> tuple[dict, dict]:
        """Fold the record into ``(cells, attributions)`` keyed by (arm, problem, seed text).

        Raises :class:`ExperimentError` for an undeclared cell, a duplicate, a second
        declaration or an unknown event type; :class:`~jepadag.log.ChainError` for a broken
        chain."""
        events = self._events()
        if not events:
            raise ExperimentError(f"no experiment {self.name!r} in the log")
        decl = self._declaration
        if dumps_tree(events[0].payload) != dumps_tree(decl):
            raise ExperimentError("the stored declaration changed since this experiment was opened")
        seed_texts = {dumps_tree(s) for s in decl["seeds"]}
        cells: dict = {}
        attributions: dict = {}
        for event in events[1:]:
            p = event.payload
            if event.type not in (CELL_EVENT, ATTRIBUTION_EVENT):
                raise ExperimentError(f"event {event.seq} of {self.chain_id!r} has the unexpected type {event.type!r}")
            if p.get("arm") not in decl["arms"] or p.get("problem") not in decl["problems"] \
                    or dumps_tree(p.get("seed")) not in seed_texts:
                raise ExperimentError(f"event {event.seq}: cell ({p.get('arm')!r}, {p.get('problem')!r}, "
                                      f"{p.get('seed')!r}) is not declared")
            key = (p["arm"], p["problem"], dumps_tree(p["seed"]))
            target = cells if event.type == CELL_EVENT else attributions
            if key in target:
                raise ExperimentError(f"event {event.seq}: cell {key} is recorded twice")
            if event.type == ATTRIBUTION_EVENT and key not in cells:
                raise ExperimentError(f"event {event.seq}: attribution of {key} precedes its cell")
            record = dict(p)
            record["seq"] = event.seq
            target[key] = record
        return cells, attributions

    def cells(self) -> list[dict]:
        """Return the recorded cells in record order.  Each is the stored payload with
        ``score`` decoded to a ``Fraction`` (or ``None``) and ``seed`` decoded, plus
        ``"seq"`` (its position in the record)."""
        cells, _ = self._fold()
        return [self._decoded(c) for c in cells.values()]

    @staticmethod
    def _decoded(record: Mapping[str, Any]) -> dict:
        out = dict(record)
        for name in ("score", "seed", "shapley", "roles", "v_full", "v_empty"):
            if name in out:
                out[name] = decode(out[name])
        return out

    def cell(self, arm: str, problem: str, seed: Any) -> dict | None:
        """Return one recorded cell (decoded as in :meth:`cells`) or ``None``."""
        cells, _ = self._fold()
        record = cells.get(self._key(arm, problem, seed))
        return None if record is None else self._decoded(record)

    def grid(self) -> list[tuple[str, str, Any]]:
        """Every declared cell ``(arm, problem, seed)`` in execution order."""
        return [(a, p, s) for a in self.arm_names for p in self.problem_ids for s in self.seeds]

    def pending(self) -> list[tuple[str, str, Any]]:
        """Declared cells that have no record yet, in execution order."""
        cells, _ = self._fold()
        return [c for c in self.grid() if self._key(*c) not in cells]

    # ------------------------------------------------------------------ execution
    def run(
        self,
        *,
        arms: Iterable[str] | None = None,
        problems: Iterable[str] | None = None,
        seeds: Iterable[Any] | None = None,
        max_cells: int | None = None,
        rerun_aborted: bool = False,
    ) -> dict:
        """Run every pending cell (optionally only some arms, problems or seeds).

        A cell that has a record is skipped: its run is not touched and no executor is
        called.  For a cell without a record:

        * no run with the cell's id exists: the arm's builder and runner make it;
        * a *completed* run with that id exists (the process stopped between the end of
          the run and the record): it is adopted without rerunning, after checking that
          it verifies and that its logged seed nodes, run seed and terminal are the ones
          the arm declares now (:class:`ExperimentError` otherwise);
        * an open or interrupted run exists: it is continued with
          :func:`jepadag.lifecycle.resume_run`;
        * a run aborted for another reason exists: :class:`ExperimentError`, unless
          ``rerun_aborted=True``, in which case a new run ``<id>~<n>`` is made and the
          record lists the aborted ids under ``"superseded"``.

        ``max_cells`` stops after that many cells were run, adopted or resumed.  An
        exception from a run propagates; cells finished before it keep their records, so
        calling :meth:`run` again continues where it stopped.  A run whose nodes failed
        is still a finished cell (its status is recorded and the scorer decides its
        score).

        Returns ``{"ran", "adopted", "resumed", "skipped", "remaining"}``: lists of
        ``[arm, problem, seed]`` and the number of selected cells still pending.
        """
        if self._problems is None:
            raise ExperimentError("this experiment was opened read-only (Experiment.open); it has no arms to run")
        wanted_arms = self._subset(arms, self.arm_names, "arm")
        wanted_problems = self._subset(problems, self.problem_ids, "problem")
        seed_texts = None if seeds is None else {_seed_text(s) for s in seeds}
        if seed_texts is not None and not seed_texts <= {_seed_text(s) for s in self.seeds}:
            raise ExperimentError("run(seeds=...) names a seed that is not declared")
        if max_cells is not None and (type(max_cells) is not int or max_cells < 0):
            raise ValueError("max_cells must be an int >= 0")
        done, _ = self._fold()
        out: dict[str, Any] = {"ran": [], "adopted": [], "resumed": [], "skipped": [], "remaining": 0}
        executed = 0
        for arm, problem, seed in self.grid():
            if arm not in wanted_arms or problem not in wanted_problems:
                continue
            if seed_texts is not None and _seed_text(seed) not in seed_texts:
                continue
            if self._key(arm, problem, seed) in done:
                out["skipped"].append([arm, problem, seed])
                continue
            if max_cells is not None and executed >= max_cells:
                out["remaining"] += 1
                continue
            mode = self._run_cell(arm, problem, seed, rerun_aborted=rerun_aborted)
            out[mode].append([arm, problem, seed])
            executed += 1
        return out

    @staticmethod
    def _subset(values: Iterable[str] | None, declared: list[str], what: str) -> set[str]:
        if values is None:
            return set(declared)
        chosen = set(values)
        unknown = sorted(chosen - set(declared))
        if unknown:
            raise ExperimentError(f"unknown {what}(s) {unknown}")
        return chosen

    def _run_cell(self, arm_name: str, problem_id: str, seed: Any, *, rerun_aborted: bool) -> str:
        from .lifecycle import resume_run  # lifecycle imports the runner; keep the import local

        arm = self._arms[arm_name]
        payload = self._problems[problem_id]  # type: ignore[index]
        specs = list(arm.build(payload, seed))
        for spec in specs:
            if not isinstance(spec, (NodeSpec, JoinSpec)):
                raise ExperimentError(f"arm {arm_name!r}: build() must return NodeSpec/JoinSpec objects")
        runner = arm.runner(self.run_log, payload, seed)
        base = self.cell_run_id(arm_name, problem_id, seed)
        run_id, superseded, mode, result = base, [], "ran", None
        while self.run_log.has_run(run_id):
            graph = load_run(self.run_log, run_id, require_closed=False)
            if graph.completion is not None:
                self._check_adoptable(graph, run_id, specs, seed, arm)
                result, mode = _stored_result(self.run_log, run_id), "adopted"
                break
            reason = ((graph.aborted or {}).get("error") or {}).get("reason") if graph.aborted is not None else None
            if graph.aborted is None or reason == "interrupted":
                self._check_adoptable(graph, run_id, specs, seed, arm)
                result, mode = resume_run(runner, run_id), "resumed"
                break
            if not rerun_aborted:
                raise ExperimentError(
                    f"run {run_id!r} of cell ({arm_name}, {problem_id}, {seed!r}) was aborted "
                    f"(reason {reason!r}) and cannot be resumed; pass rerun_aborted=True to run the cell again"
                )
            superseded.append(run_id)
            run_id = f"{base}~{len(superseded)}"
        if result is None:
            result = runner.run(specs, run_id=run_id, terminal=arm.terminal)
        record: dict[str, Any] = {
            "arm": arm_name,
            "arm_identity": self._declaration["arms"][arm_name]["identity"],
            "problem": problem_id,
            "problem_digest": self._declaration["problems"][problem_id],
            "seed": to_canonical(seed),
            "run_id": result.run_id,
            "run_digest": result.digest,
            "status": result.status,
            "terminal_id": result.terminal_id,
            "score": None,
            "cost": _cost_of(result.graph),
            "mode": mode,
        }
        if self.score is not None:
            value, was_float = _exact(self.score(result, payload), "score")
            record["score"] = to_canonical(value)
            if was_float:
                record["float_score"] = True
        if superseded:
            record["superseded"] = superseded
        self.log.append(self.chain_id, CELL_EVENT, None, record)
        return mode

    @staticmethod
    def _check_adoptable(graph: Any, run_id: str, specs: Sequence[Any], seed: Any, arm: Arm) -> None:
        info = graph.run_info or {}
        expected = {
            "mode": "run",
            "seeds": [as_tree(s.to_dict()) for s in specs],
            "run_seed": as_tree(to_canonical(seed)),
            "terminal": arm.terminal,
        }
        wrong = [k for k, v in expected.items() if dumps_tree(as_tree(info.get(k))) != dumps_tree(as_tree(v))]
        if wrong:
            raise ExperimentError(
                f"run {run_id!r} already exists but was not made by this arm for this cell "
                f"(differs in {wrong}); it is not adopted"
            )

    # ------------------------------------------------------------------ verification
    def verify(self, *, expected_digest: str | None = None, strict: bool = False) -> dict:
        """Check the record and every recorded cell from the logs alone (no executor runs).

        Checks: the record's hash chain (and ``expected_digest`` when given); that it
        folds (declared cells only, none twice); and for every cell that its arm identity
        and problem digest are the declared ones, that its run is in ``run_log``, passes
        ``verify_run(sources=True)``, has the recorded chain digest, was started in mode
        ``"run"`` with the cell's seed, has the id this experiment gives the cell (so a run
        recorded under another cell is found), and has the recorded status, terminal node
        and cost.  When this object has a scorer and the problem payloads, each score is
        recomputed from the stored run and compared exactly; otherwise scores are covered
        by the chain only and ``"scores_rechecked"`` says how many were recomputed.  For
        each attribution record: its run id and digest are the cell's, and, when it names
        a manifest that is in ``run_log``, :func:`jepadag.games.verify_manifest` passes
        (``"manifests_checked"`` counts them; a named manifest that is not in the log is
        a problem).

        Returns ``{"ok", "problems", "cells", "pending", "scores_rechecked",
        "attributions", "manifests_checked", "digest"}``.  With ``strict=True`` a failed
        verification raises :class:`ExperimentError`.
        """
        problems: list[str] = []
        out: dict[str, Any] = {
            "ok": False, "problems": problems, "cells": 0, "pending": 0, "scores_rechecked": 0,
            "attributions": 0, "manifests_checked": 0, "digest": self.log.digest(self.chain_id),
        }
        cells: dict = {}
        attributions: dict = {}
        try:
            verify_events(self.log.read(self.chain_id), self.chain_id, expected_digest=expected_digest)
            cells, attributions = self._fold()
        except (ChainError, ExperimentError) as exc:
            problems.append(f"record: {exc}")
        decl = self._declaration
        for key, cell in cells.items():
            label = f"cell ({cell['arm']}, {cell['problem']}, {decode(cell['seed'])!r})"
            if cell.get("arm_identity") != decl["arms"][cell["arm"]]["identity"]:
                problems.append(f"{label}: arm identity differs from the declaration")
            if cell.get("problem_digest") != decl["problems"][cell["problem"]]:
                problems.append(f"{label}: problem digest differs from the declaration")
            run_id = cell.get("run_id")
            if not isinstance(run_id, str) or not self.run_log.has_run(run_id):
                problems.append(f"{label}: run {run_id!r} is not in the run log")
                continue
            base = self.cell_run_id(cell["arm"], cell["problem"], decode(cell["seed"]))
            retries = cell.get("superseded") or []
            if run_id != (f"{base}~{len(retries)}" if retries else base):
                problems.append(f"{label}: run {run_id!r} is not the run of this cell")
            report = verify_run(self.run_log, run_id, sources=True)
            if not report.ok:
                problems.append(f"{label}: run {run_id!r} does not verify: {list(report.problems)}")
                continue
            if report.digest != cell.get("run_digest"):
                problems.append(f"{label}: run {run_id!r} has another digest than recorded")
                continue
            try:
                graph = load_run(self.run_log, run_id)
            except (ValueError, GraphError) as exc:
                problems.append(f"{label}: run {run_id!r} does not load: {exc}")
                continue
            info = graph.run_info or {}
            if info.get("mode") != "run" or dumps_tree(as_tree(info.get("run_seed"))) != dumps_tree(cell["seed"]):
                problems.append(f"{label}: run {run_id!r} is not a plain run with the cell's seed")
            if graph.status != cell.get("status") or graph.terminal_id != cell.get("terminal_id"):
                problems.append(f"{label}: run {run_id!r} has another status or terminal than recorded")
            if dumps_tree(as_tree(_cost_of(graph))) != dumps_tree(as_tree(cell.get("cost"))):
                problems.append(f"{label}: run {run_id!r} has another cost than recorded")
            if self.score is not None and self._problems is not None and cell.get("score") is not None:
                payload = self._problems[cell["problem"]]
                if tree_sha256(as_tree(to_canonical(payload))) == cell.get("problem_digest"):
                    value = _exact(self.score(_stored_result(self.run_log, run_id), payload), "score")[0]
                    out["scores_rechecked"] += 1
                    if dumps_tree(to_canonical(value)) != dumps_tree(cell["score"]):
                        problems.append(f"{label}: recomputed score differs from the recorded one")
        for key, record in attributions.items():
            label = f"attribution ({record['arm']}, {record['problem']}, {decode(record['seed'])!r})"
            cell = cells[key]
            if record.get("run_id") != cell.get("run_id") or record.get("run_digest") != cell.get("run_digest"):
                problems.append(f"{label}: names another run or digest than its cell")
            digest = record.get("manifest_digest")
            if digest is not None:
                manifest_id = "manifest-" + str(digest)[:16]
                if not self.run_log.has_run(manifest_id):
                    problems.append(f"{label}: manifest {manifest_id!r} is not in the run log")
                else:
                    from .games import ManifestError, verify_manifest

                    try:
                        checked = verify_manifest(self.run_log, manifest_id, strict=False)
                    except ManifestError as exc:
                        checked = {"ok": False, "problems": [str(exc)], "manifest_digest": None}
                    out["manifests_checked"] += 1
                    if not checked["ok"] or checked.get("manifest_digest") != digest:
                        problems.append(f"{label}: manifest {manifest_id!r} does not verify: {checked['problems'][:3]}")
        out["cells"] = len(cells)
        out["attributions"] = len(attributions)
        out["pending"] = len(self.grid()) - len(cells)
        out["ok"] = not problems
        if strict and problems:
            raise ExperimentError("experiment does not verify: " + "; ".join(problems[:5]))
        return out

    # ------------------------------------------------------------------ statistics
    def _per_problem(self, table: Mapping, arm: str, field_name: str, on_missing: str) -> tuple[dict, list[str]]:
        """Return ``({problem: [value per declared seed]}, dropped problems)`` for ``arm``."""
        if arm not in self._declaration["arms"]:
            raise ExperimentError(f"unknown arm {arm!r}")
        if on_missing not in ("raise", "complete"):
            raise ValueError("on_missing must be 'raise' or 'complete'")
        out: dict[str, list] = {}
        dropped: list[str] = []
        for problem in self.problem_ids:
            values = []
            for seed in self.seeds:
                record = table.get(self._key(arm, problem, seed))
                if record is None:
                    values = None
                    break
                values.append(record.get(field_name))
            if values is None:
                dropped.append(problem)
            else:
                out[problem] = values
        if dropped and on_missing == "raise":
            raise IncompleteExperiment(
                f"arm {arm!r}: {len(dropped)} problem(s) lack a cell for some declared seed "
                f"(first: {dropped[:5]}); run them or pass on_missing='complete'"
            )
        return out, dropped

    def scores(self, arm: str, *, on_missing: str = "raise") -> dict[str, Fraction]:
        """Return ``{problem: score}`` for ``arm``: the exact mean of the problem's scores
        over the declared seeds.

        ``on_missing="raise"`` (default) raises :class:`IncompleteExperiment` when a
        declared cell of the arm has no record; ``"complete"`` returns only the problems
        whose cells are all recorded.  A cell recorded without a score (the experiment
        had no scorer) raises :class:`ExperimentError`.
        """
        cells, _ = self._fold()
        per_problem, _ = self._per_problem(cells, arm, "score", on_missing)
        out: dict[str, Fraction] = {}
        for problem, values in per_problem.items():
            if any(v is None for v in values):
                raise ExperimentError(f"cell ({arm}, {problem}) was recorded without a score (no scorer was declared)")
            exact = [decode(v) for v in values]
            out[problem] = sum(exact, Fraction(0)) / len(exact)
        return out

    def accuracy(
        self,
        arm: str,
        *,
        seed: Any = 0,
        n_boot: int = _DEFAULT_BOOT,
        confidence: Fraction = _DEFAULT_CONFIDENCE,
        on_missing: str = "raise",
    ) -> dict:
        """Mean score of ``arm`` over problems, with a bootstrap interval.

        Returns ``{"arm", "n_problems", "n_seeds", "n_dropped", "accuracy"`` (exact mean
        of the per-problem scores), ``"n_correct"`` (the number of problems with score 1
        when every per-problem score is 0 or 1, else ``None``) and ``"interval"``
        (:func:`bootstrap_mean_interval` over problems with the declared ``seed``)``}``.
        ``n_dropped`` is non-zero only with ``on_missing="complete"``.
        """
        values = self.scores(arm, on_missing=on_missing)
        if not values:
            raise IncompleteExperiment(f"arm {arm!r} has no problem with all its cells recorded")
        vector = list(values.values())
        binary = all(v in (0, 1) for v in vector)
        return {
            "arm": arm,
            "n_problems": len(vector),
            "n_seeds": len(self.seeds),
            "n_dropped": len(self.problem_ids) - len(vector),
            "accuracy": sum(vector, Fraction(0)) / len(vector),
            "n_correct": sum(1 for v in vector if v == 1) if binary else None,
            "interval": bootstrap_mean_interval(
                vector, seed=seed, n_boot=n_boot, confidence=confidence, label=["accuracy", arm]
            ),
        }

    def compare(
        self,
        arm_a: str,
        arm_b: str,
        *,
        seed: Any = 0,
        n_boot: int = _DEFAULT_BOOT,
        confidence: Fraction = _DEFAULT_CONFIDENCE,
        on_missing: str = "raise",
    ) -> dict:
        """Paired comparison of two arms over problems (difference ``arm_a - arm_b``).

        The pairs are the problems; a problem's score is its mean over the declared seeds.
        With ``on_missing="complete"`` only problems complete in *both* arms are paired and
        ``"n_dropped"`` counts the others.  Returns :func:`paired_comparison` plus
        ``"arm_a"``, ``"arm_b"`` and ``"n_dropped"``.
        """
        sa = self.scores(arm_a, on_missing=on_missing)
        sb = self.scores(arm_b, on_missing=on_missing)
        common = [p for p in self.problem_ids if p in sa and p in sb]
        if not common:
            raise IncompleteExperiment(f"arms {arm_a!r} and {arm_b!r} share no complete problem")
        out = paired_comparison(
            {p: sa[p] for p in common}, {p: sb[p] for p in common},
            seed=seed, n_boot=n_boot, confidence=confidence, label=["compare", arm_a, arm_b],
        )
        out.update({"arm_a": arm_a, "arm_b": arm_b, "n_dropped": len(self.problem_ids) - len(common)})
        return out

    def compare_all(
        self,
        *,
        baseline: str | None = None,
        correction: str | None = "holm",
        seed: Any = 0,
        n_boot: int = _DEFAULT_BOOT,
        confidence: Fraction = _DEFAULT_CONFIDENCE,
        on_missing: str = "raise",
    ) -> list[dict]:
        """Paired comparisons of every arm against ``baseline``, or of every pair of arms
        when ``baseline`` is None, each with ``"p_adjusted"``: the Holm-adjusted p-value
        over the comparisons made here (``correction=None`` copies ``p_value``).  With
        ``on_missing="complete"`` a pair of arms that shares no complete problem is left
        out of the list (:meth:`report` names such pairs under
        ``"skipped_comparisons"``); with ``"raise"`` it raises."""
        if correction not in (None, "holm"):
            raise ValueError("correction must be 'holm' or None")
        names = self.arm_names
        if baseline is not None:
            if baseline not in names:
                raise ExperimentError(f"unknown baseline arm {baseline!r}")
            pairs = [(a, baseline) for a in names if a != baseline]
        else:
            pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
        rows = []
        for a, b in pairs:
            try:
                rows.append(self.compare(a, b, seed=seed, n_boot=n_boot, confidence=confidence, on_missing=on_missing))
            except IncompleteExperiment:
                if on_missing != "complete":
                    raise
        pvalues = {i: row["p_value"] for i, row in enumerate(rows)}
        adjusted = holm(pvalues) if correction == "holm" else pvalues
        for i, row in enumerate(rows):
            row["p_adjusted"] = adjusted[i]
            row["correction"] = correction
        return rows

    def cost(self, arm: str) -> dict:
        """Cost of the recorded cells of ``arm`` (whatever is recorded; never raises for
        an incomplete grid, ``"n_cells"`` and ``"n_pending"`` say how much that is).

        Returns ``"billed"`` (sum of the cells' billed cost, a float added with
        ``math.fsum``), ``"fresh_calls"``, ``"replayed_calls"``, ``"executor_calls"``
        (exact ints), and the per-cell means ``"billed_per_cell"`` (float) and
        ``"fresh_calls_per_cell"`` (``Fraction``); the means are ``None`` without cells.
        """
        if arm not in self._declaration["arms"]:
            raise ExperimentError(f"unknown arm {arm!r}")
        cells, _ = self._fold()
        mine = [c for c in cells.values() if c["arm"] == arm]
        n = len(mine)
        billed = math.fsum(float(c["cost"]["billed"]) for c in mine)
        fresh = sum(int(c["cost"]["fresh_calls"]) for c in mine)
        return {
            "arm": arm,
            "n_cells": n,
            "n_pending": len(self.problem_ids) * len(self.seeds) - n,
            "billed": billed,
            "fresh_calls": fresh,
            "replayed_calls": sum(int(c["cost"]["replayed_calls"]) for c in mine),
            "executor_calls": sum(int(c["cost"]["executor_calls"]) for c in mine),
            "billed_per_cell": billed / n if n else None,
            "fresh_calls_per_cell": Fraction(fresh, n) if n else None,
        }

    # ------------------------------------------------------------------ attribution
    def record_attribution(
        self,
        arm: str,
        problem: str,
        seed: Any,
        report: Mapping[str, Any],
        *,
        roles: Mapping[Any, str] | None = None,
    ) -> dict:
        """Record the attribution vector of one finished cell.

        ``report`` is a :meth:`jepadag.games.CounterfactualGame.report` dict or any mapping
        with a ``"shapley"`` vector ``{player: number}``.  ``roles`` maps player -> role
        (the players of a role are added); without it every player is its own role.

        Refused (:class:`ExperimentError`): a cell without a record; a second attribution
        for a cell; a report whose ``source_run_id`` / ``source_digest`` (when present)
        are not the cell's run id and digest; a report that declares ``v_full`` and
        ``v_empty`` whose Shapley values do not sum to ``v_full - v_empty``.  A report
        without ``source_run_id`` is accepted and recorded with ``"source_checked":
        False``: the record then only asserts what the caller passed.

        Appends one ``ext:experiment_attribution`` event and returns its payload decoded.
        """
        cells, attributions = self._fold()
        key = self._key(arm, problem, seed)
        cell = cells.get(key)
        if cell is None:
            raise ExperimentError(f"cell ({arm}, {problem}, {seed!r}) has no record; run it first")
        if key in attributions:
            raise ExperimentError(f"cell ({arm}, {problem}, {seed!r}) already has an attribution record")
        if not isinstance(report, Mapping) or not isinstance(report.get("shapley"), Mapping):
            raise ExperimentError("report must be a mapping with a 'shapley' vector")
        checked = "source_run_id" in report
        if checked and (report["source_run_id"] != cell["run_id"] or report.get("source_digest") != cell["run_digest"]):
            raise ExperimentError(
                f"the report is about run {report['source_run_id']!r}, the cell's run is {cell['run_id']!r} "
                "(or its digest differs)"
            )
        shapley = {str(k): _exact(v, f"shapley of {k!r}")[0] for k, v in report["shapley"].items()}
        if len(shapley) != len(report["shapley"]):
            raise ExperimentError("two players have the same name once converted to text")
        role_vector = _role_vector(report["shapley"], roles)
        record: dict[str, Any] = {
            "arm": arm,
            "problem": problem,
            "seed": to_canonical(seed),
            "run_id": cell["run_id"],
            "run_digest": cell["run_digest"],
            "shapley": to_canonical(shapley),
            "roles": to_canonical(role_vector),
            "source_checked": checked,
        }
        if "v_full" in report and "v_empty" in report:
            v_full = _exact(report["v_full"], "v_full")[0]
            v_empty = _exact(report["v_empty"], "v_empty")[0]
            if sum(shapley.values(), Fraction(0)) != v_full - v_empty:
                raise ExperimentError("shapley values do not sum to v_full - v_empty (efficiency)")
            record["v_full"] = to_canonical(v_full)
            record["v_empty"] = to_canonical(v_empty)
        for name in ("manifest_digest", "regime"):
            if report.get(name) is not None:
                record[name] = report[name]
        if roles is not None:
            record["role_map"] = {str(k): str(v) for k, v in roles.items()}
        self.log.append(self.chain_id, ATTRIBUTION_EVENT, None, record)
        return self._decoded(record)

    def attributions(self, arm: str | None = None) -> list[dict]:
        """Return the recorded attribution records (decoded), optionally of one arm."""
        _, attributions = self._fold()
        return [self._decoded(r) for r in attributions.values() if arm is None or r["arm"] == arm]

    def attribution(
        self,
        arm: str,
        *,
        seed: Any = 0,
        n_boot: int = _DEFAULT_BOOT,
        confidence: Fraction = _DEFAULT_CONFIDENCE,
        correction: str | None = "holm",
        on_missing: str = "raise",
    ) -> dict:
        """Aggregate the recorded attribution of ``arm`` across problems.

        A problem's vector is the exact mean, role by role, of its recorded vectors over
        the declared seeds.  Problems without any attribution record are left out and
        counted in ``"n_without_attribution"`` (attribution is often computed on a
        subset).  A problem with records for some but not all declared seeds raises
        :class:`IncompleteExperiment` (``on_missing="raise"``) or is dropped and counted
        in ``"n_dropped"`` (``"complete"``).  Returns :func:`aggregate_attribution` plus
        those two counts and ``"arm"``.
        """
        if on_missing not in ("raise", "complete"):
            raise ValueError("on_missing must be 'raise' or 'complete'")
        if arm not in self._declaration["arms"]:
            raise ExperimentError(f"unknown arm {arm!r}")
        _, attributions = self._fold()
        vectors: dict[str, dict[str, Fraction]] = {}
        without, dropped = 0, []
        for problem in self.problem_ids:
            records = [attributions.get(self._key(arm, problem, s)) for s in self.seeds]
            present = [r for r in records if r is not None]
            if not present:
                without += 1
                continue
            if len(present) != len(records):
                dropped.append(problem)
                continue
            decoded = [decode(r["roles"]) for r in present]
            if any(set(d) != set(decoded[0]) for d in decoded):
                raise ExperimentError(f"problem {problem!r}: the seeds' attribution records name different roles")
            vectors[problem] = {
                role: sum((d[role] for d in decoded), Fraction(0)) / len(decoded) for role in decoded[0]
            }
        if dropped and on_missing == "raise":
            raise IncompleteExperiment(
                f"arm {arm!r}: problems {dropped[:5]} have attribution for some declared seeds only"
            )
        if not vectors:
            raise IncompleteExperiment(f"arm {arm!r} has no attribution records")
        out = aggregate_attribution(vectors, seed=seed, n_boot=n_boot, confidence=confidence, correction=correction)
        out.update({"arm": arm, "n_without_attribution": without, "n_dropped": len(dropped)})
        return out

    # ------------------------------------------------------------------ report and export
    def report(
        self,
        *,
        baseline: str | None = None,
        seed: Any = 0,
        n_boot: int = _DEFAULT_BOOT,
        confidence: Fraction = _DEFAULT_CONFIDENCE,
        correction: str | None = "holm",
        on_missing: str = "raise",
    ) -> dict:
        """Return everything about the experiment as one dict (exact numbers as
        ``Fraction``; see :meth:`export` for JSON-compatible data).

        Keys: ``"kind"``, ``"name"``, ``"digest"`` (of the record), ``"declaration"``,
        ``"cells"`` (decoded records), ``"n_cells"``, ``"n_pending"``, ``"cost"`` (per
        arm), ``"accuracy"`` (per arm), ``"comparisons"`` (:meth:`compare_all`),
        ``"attribution"`` (per arm that has attribution records) and ``"statistics"``
        (the declared bootstrap seed, resample count, confidence, correction and
        ``on_missing``).  Without a scorer ``"accuracy"`` and ``"comparisons"`` are
        ``None``.  An incomplete grid raises :class:`IncompleteExperiment` unless
        ``on_missing="complete"``; then statistics use the complete problems only, an arm
        without any complete problem has accuracy ``None``, and the arm pairs that could
        not be compared are listed under ``"skipped_comparisons"`` (a key present whenever
        there is a scorer).
        """
        cells, attributions = self._fold()
        scored = self._declaration.get("scorer") is not None
        stats = {"seed": seed, "n_boot": n_boot, "confidence": _confidence(confidence),
                 "correction": correction, "on_missing": on_missing}
        common = {"seed": seed, "n_boot": n_boot, "confidence": confidence, "on_missing": on_missing}
        out: dict[str, Any] = {
            "kind": EXPERIMENT_KIND,
            "name": self.name,
            "digest": self.digest(),
            "declaration": self.declaration,
            "cells": [self._decoded(c) for c in cells.values()],
            "n_cells": len(cells),
            "n_pending": len(self.grid()) - len(cells),
            "cost": {arm: self.cost(arm) for arm in self.arm_names},
            "accuracy": None,
            "comparisons": None,
            "attribution": {},
            "statistics": stats,
        }
        if scored:
            out["accuracy"] = {}
            for arm in self.arm_names:
                try:
                    out["accuracy"][arm] = self.accuracy(arm, **common)
                except IncompleteExperiment:
                    if on_missing != "complete":
                        raise
                    out["accuracy"][arm] = None
            out["comparisons"] = self.compare_all(baseline=baseline, correction=correction, **common)
            made = {(row["arm_a"], row["arm_b"]) for row in out["comparisons"]}
            names = self.arm_names
            wanted = [(a, baseline) for a in names if a != baseline] if baseline is not None else \
                [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
            out["skipped_comparisons"] = [list(pair) for pair in wanted if pair not in made]
        for arm in self.arm_names:
            if any(r["arm"] == arm for r in attributions.values()):
                out["attribution"][arm] = self.attribution(
                    arm, seed=seed, n_boot=n_boot, confidence=confidence, correction=correction,
                    on_missing=on_missing,
                )
        return out

    def export(self, **kwargs: Any) -> dict:
        """Return :meth:`report` (same keyword arguments) as JSON-compatible data
        (:func:`to_plain`: a ``Fraction`` is an ``int`` or the exact string ``"p/q"``)."""
        return to_plain(self.report(**kwargs))

    def export_json(self, path: str | None = None, *, indent: int | None = 2, **kwargs: Any) -> str:
        """Return :meth:`export` as JSON text (sorted keys) and, when ``path`` is given,
        also write it there (UTF-8, trailing newline).  The text is a deterministic
        function of the record, the runs and the statistics arguments."""
        text = json.dumps(self.export(**kwargs), sort_keys=True, indent=indent, ensure_ascii=False, allow_nan=False)
        if path is not None:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text + "\n")
        return text

"""Read-only adapter for DYNDAG SQLite event stores: an exact dilution audit of recorded
phi merges, without importing (or running) DYNDAG.

DYNDAG's store (``dyndag/store.py``) is one SQLite table::

    events(seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, type TEXT NOT NULL,
           node_id TEXT, payload TEXT NOT NULL, created_at TEXT NOT NULL)

with ``type`` the lower-case :class:`dyndag.core.EventType` values and ``payload`` JSON.  The
facts this adapter folds (``dyndag/graph.py``, ``dyndag/scheduler.py``):

* ``run_started``    -- ``{"goal": goal}``; GSM8K/MATH goals carry ``problem_id``;
* ``node_created``   -- ``{"node_type", "input_ids", "params", "provenance": {...,
  "generation"}, ["join_key"]}``; the GOAL node (``node_type == "goal"``, id ``goal.g0``)
  has ``params == {"goal": goal}``;
* ``edge_created``   -- ``{"producer", "consumer", "provenance"}``;
* ``node_started`` / ``node_failed`` / ``node_reopened`` -- attempt bookkeeping;
* ``node_completed`` -- ``{"output", "score", "signal", "usage", "cost_usd"}``; a phi
  output (``dyndag/phi.py`` ``PhiExecutor``) is the chosen candidate's output plus
  ``"phi": {"candidates": [ids, id-sorted], "policy", "key", "votes"/"weights"/...,
  "winner", "selected_from"}``;
* ``goal_satisfied`` -- the accepted terminal node; ``run_terminated`` -- ``{"reason"}``.

For every run, :func:`audit_dyndag_store` takes the terminal phi (the goal-satisfying phi,
else the last completed phi), rebuilds its candidates *in the order the merge saw them*
(the logged ``phi.candidates``: DYNDAG sorts id strings, so ``solver_10`` precedes
``solver_2``), rebuilds the merge policy as a jepadag selector, and runs
:func:`jepadag.audit.classify_dilution` against the gold answer of the run's
``problem_id`` (read from the GOAL payload).  The recomputed merge is checked against the
logged ``selected_from``; disagreements are reported (``consistent == False``), never
hidden -- DYNDAG does not log its ``norm``, and it sums scores in floating point where
jepadag sums them exactly.

Supported policies: ``majority_vote`` (count, then summed ``score``, then id order),
``confidence_weighted_vote`` (summed ``score`` with unscored = 1.0, then count, then id
order) and ``greedy_anchored_select`` (with its logged ``margin``).  Runs with another
policy, no completed phi, no ``problem_id`` or no gold are skipped with a reason code.

Standard library only; the store is opened read-only.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping

from ..audit import MAX_ORDERINGS, DilutionClass, audit_runs, classify_dilution, count_distinct_orderings
from ..selectors import GreedyAnchored, MajorityVote, Selector, SelectorError, _Decision, _finite_number

__all__ = [
    "DYNDAG_COLUMNS",
    "DyndagEventType",
    "DyndagStoreError",
    "UnsupportedPolicy",
    "DyndagEvent",
    "DyndagNode",
    "DyndagRun",
    "read_events",
    "read_runs",
    "load_gold",
    "ConfidenceWeightedVote",
    "selector_for_policy",
    "DyndagAuditRow",
    "DyndagAudit",
    "audit_dyndag_store",
]

#: Columns of DYNDAG's ``events`` table (``dyndag/store.py``).
DYNDAG_COLUMNS = ("seq", "run_id", "type", "node_id", "payload", "created_at")


class DyndagEventType:
    """DYNDAG's event type strings (the values of ``dyndag.core.EventType``)."""

    RUN_STARTED = "run_started"
    NODE_CREATED = "node_created"
    EDGE_CREATED = "edge_created"
    NODE_STARTED = "node_started"
    NODE_COMPLETED = "node_completed"
    NODE_FAILED = "node_failed"
    NODE_REOPENED = "node_reopened"
    ACTIVITY_RECORDED = "activity_recorded"
    SUBGRAPH_EMITTED = "subgraph_emitted"
    NODE_PRUNED = "node_pruned"
    JOIN_DECLARED = "join_declared"
    JOIN_CONTRIBUTED = "join_contributed"
    GOAL_SATISFIED = "goal_satisfied"
    RUN_TERMINATED = "run_terminated"

    ALL = frozenset(
        {
            RUN_STARTED, NODE_CREATED, EDGE_CREATED, NODE_STARTED, NODE_COMPLETED, NODE_FAILED,
            NODE_REOPENED, ACTIVITY_RECORDED, SUBGRAPH_EMITTED, NODE_PRUNED, JOIN_DECLARED,
            JOIN_CONTRIBUTED, GOAL_SATISFIED, RUN_TERMINATED,
        }
    )


class DyndagStoreError(ValueError):
    """The file is not a readable DYNDAG event store, or its events contradict DYNDAG's
    fold (e.g. a node created or completed twice, an event for an unknown node)."""


class UnsupportedPolicy(ValueError):
    """A phi's logged merge policy has no faithful jepadag selector here."""


# ================================================================================ events


@dataclass(frozen=True)
class DyndagEvent:
    """One stored DYNDAG event (``payload`` parsed from JSON)."""

    seq: int
    run_id: str
    type: str
    node_id: str | None
    payload: dict
    created_at: str


def _connect_readonly(path: str | Path) -> sqlite3.Connection:
    file = Path(path)
    if not file.is_file():
        raise DyndagStoreError(f"no such store file: {path}")
    try:
        db = sqlite3.connect(f"{file.resolve().as_uri()}?mode=ro", uri=True)
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    except sqlite3.DatabaseError as exc:
        raise DyndagStoreError(f"{path}: not an SQLite database ({exc})") from exc
    if "events" not in tables:
        hint = " (this is a jepadag log: table jepadag_events)" if "jepadag_events" in tables else ""
        db.close()
        raise DyndagStoreError(f"{path}: no DYNDAG 'events' table{hint}")
    columns = {row[1] for row in db.execute("PRAGMA table_info(events)")}
    missing = [c for c in DYNDAG_COLUMNS if c not in columns]
    if missing:
        db.close()
        raise DyndagStoreError(f"{path}: 'events' table lacks DYNDAG columns {missing}")
    return db


def read_events(path: str | Path) -> list[DyndagEvent]:
    """Return every event of a DYNDAG store in ``seq`` order (read-only).

    Raises :class:`DyndagStoreError` if the file is missing, not SQLite, lacks the DYNDAG
    schema, or holds a payload that is not a JSON object.
    """
    db = _connect_readonly(path)
    try:
        rows = db.execute(
            "SELECT seq, run_id, type, node_id, payload, created_at FROM events ORDER BY seq ASC"
        ).fetchall()
    finally:
        db.close()
    events: list[DyndagEvent] = []
    for seq, run_id, typ, node_id, text, created_at in rows:
        try:
            payload = json.loads(text)
        except (TypeError, ValueError) as exc:
            raise DyndagStoreError(f"event seq {seq}: payload is not JSON ({exc})") from exc
        if not isinstance(payload, dict):
            raise DyndagStoreError(f"event seq {seq}: payload is not a JSON object")
        events.append(DyndagEvent(int(seq), str(run_id), str(typ), node_id, payload, str(created_at)))
    return events


# ================================================================================= fold


@dataclass
class DyndagNode:
    """The folded state of one DYNDAG node (mirrors ``dyndag.graph.NodeRecord``)."""

    node_id: str
    node_type: str
    generation: int | None
    input_ids: tuple[str, ...]
    params: dict
    join_key: str | None
    state: str = "created"
    output: Any = None
    score: Any = None
    attempts: int = 0
    completed_seq: int | None = None


@dataclass
class DyndagRun:
    """One DYNDAG run folded from its events (``dyndag.graph.GraphProjection`` semantics)."""

    run_id: str
    goal: Any = None
    nodes: dict[str, DyndagNode] = field(default_factory=dict)
    in_edges: dict[str, list[str]] = field(default_factory=dict)
    joins: dict[str, dict] = field(default_factory=dict)
    terminal_node: str | None = None
    terminated_reason: str | None = None
    n_events: int = 0
    unknown_types: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ problem id
    def _goal_candidates(self) -> list[Any]:
        found: list[Any] = []
        if isinstance(self.goal, dict) and "problem_id" in self.goal:
            found.append(self.goal["problem_id"])
        for node in self.nodes.values():
            if node.node_type == "goal":
                goal = node.params.get("goal") if isinstance(node.params, dict) else None
                if isinstance(goal, dict) and "problem_id" in goal:
                    found.append(goal["problem_id"])
        return found

    @property
    def problem_id(self) -> Any:
        """The run's ``problem_id`` from the RUN_STARTED goal or the GOAL node's params
        (``None`` if absent or if the two disagree)."""
        found = self._goal_candidates()
        if not found or any(json.dumps(f, sort_keys=True) != json.dumps(found[0], sort_keys=True) for f in found):
            return None
        return found[0]

    @property
    def problem_id_conflict(self) -> bool:
        """True iff the RUN_STARTED goal and the GOAL node carry different ``problem_id``s."""
        found = self._goal_candidates()
        return any(json.dumps(f, sort_keys=True) != json.dumps(found[0], sort_keys=True) for f in found)

    # ------------------------------------------------------------------ phi nodes
    def phi_nodes(self) -> list[str]:
        """Ids of the PHI nodes, in creation order."""
        return [n for n, rec in self.nodes.items() if rec.node_type == "phi"]

    def terminal_phi(self) -> str | None:
        """The goal-satisfying node if it is a completed PHI, else the most recently
        completed PHI, else ``None``."""
        term = self.nodes.get(self.terminal_node) if self.terminal_node else None
        if term is not None and term.node_type == "phi" and term.state == "completed":
            return term.node_id
        done = [self.nodes[n] for n in self.phi_nodes() if self.nodes[n].state == "completed"]
        if not done:
            return None
        return max(done, key=lambda rec: rec.completed_seq or -1).node_id

    def phi_basis(self, phi_id: str) -> dict:
        """The ``phi`` record of a completed PHI node's output (``{}`` if absent)."""
        rec = self.nodes[phi_id]
        if isinstance(rec.output, dict) and isinstance(rec.output.get("phi"), dict):
            return rec.output["phi"]
        return {}

    def candidate_ids(self, phi_id: str) -> list[str]:
        """The candidates of a PHI node in the order its merge read them: the logged
        ``phi.candidates``, else the id-sorted producers with dict outputs (DYNDAG's
        ``PhiExecutor`` reads ``sorted(inputs.items())``)."""
        logged = self.phi_basis(phi_id).get("candidates")
        if isinstance(logged, list) and all(isinstance(c, str) for c in logged):
            return list(logged)
        producers = set(self.in_edges.get(phi_id, ())) | set(self.nodes[phi_id].input_ids)
        return sorted(p for p in producers if p in self.nodes and isinstance(self.nodes[p].output, dict))


def _node(run: DyndagRun, event: DyndagEvent) -> DyndagNode:
    rec = run.nodes.get(event.node_id) if event.node_id is not None else None
    if rec is None:
        raise DyndagStoreError(f"event seq {event.seq} ({event.type}) references unknown node {event.node_id!r}")
    return rec


def _apply(run: DyndagRun, e: DyndagEvent) -> None:
    p = e.payload
    t = e.type
    if t == DyndagEventType.RUN_STARTED:
        run.goal = p.get("goal")
    elif t == DyndagEventType.NODE_CREATED:
        if e.node_id is None or e.node_id in run.nodes:
            raise DyndagStoreError(f"event seq {e.seq}: node {e.node_id!r} created twice or without id")
        prov = p.get("provenance") if isinstance(p.get("provenance"), dict) else {}
        gen = prov.get("generation")
        run.nodes[e.node_id] = DyndagNode(
            node_id=e.node_id,
            node_type=str(p.get("node_type")),
            generation=gen if type(gen) is int else None,
            input_ids=tuple(p.get("input_ids") or ()),
            params=p.get("params") if isinstance(p.get("params"), dict) else {},
            join_key=p.get("join_key"),
        )
        run.in_edges.setdefault(e.node_id, [])
    elif t == DyndagEventType.EDGE_CREATED:
        producer, consumer = p.get("producer"), p.get("consumer")
        if producer not in run.nodes or consumer not in run.nodes:
            raise DyndagStoreError(f"event seq {e.seq}: edge {producer!r}->{consumer!r} between unknown nodes")
        edges = run.in_edges.setdefault(consumer, [])
        if producer not in edges:
            edges.append(producer)
    elif t == DyndagEventType.NODE_STARTED:
        rec = _node(run, e)
        rec.state = "started"
        rec.attempts += 1
    elif t == DyndagEventType.NODE_COMPLETED:
        rec = _node(run, e)
        if rec.state == "completed":
            raise DyndagStoreError(f"event seq {e.seq}: {rec.node_id} completed twice (SSA violation)")
        rec.state = "completed"
        rec.output = p.get("output")
        rec.score = p.get("score")
        rec.completed_seq = e.seq
    elif t == DyndagEventType.NODE_FAILED:
        _node(run, e).state = "failed"
    elif t == DyndagEventType.NODE_REOPENED:
        _node(run, e).state = "created"
    elif t == DyndagEventType.GOAL_SATISFIED:
        run.terminal_node = e.node_id
    elif t == DyndagEventType.RUN_TERMINATED:
        run.terminated_reason = p.get("reason")
    elif t == DyndagEventType.JOIN_DECLARED:
        run.joins.setdefault(
            str(p.get("key")),
            {"quorum": p.get("quorum"), "policy": p.get("policy"), "contributors": []},
        )
    elif t == DyndagEventType.JOIN_CONTRIBUTED:
        join = run.joins.get(str(p.get("key")))
        if join is not None and p.get("contributor") not in join["contributors"]:
            join["contributors"].append(p.get("contributor"))
    elif t not in DyndagEventType.ALL and t not in run.unknown_types:
        run.unknown_types.append(t)


def read_runs(path: str | Path) -> list[DyndagRun]:
    """Fold a DYNDAG store into one :class:`DyndagRun` per ``run_id`` (order of first
    event).  Unknown event types are listed in ``unknown_types`` and otherwise ignored;
    contradictions of DYNDAG's fold raise :class:`DyndagStoreError`."""
    runs: dict[str, DyndagRun] = {}
    for event in read_events(path):
        run = runs.setdefault(event.run_id, DyndagRun(event.run_id))
        run.n_events += 1
        _apply(run, event)
    return list(runs.values())


def _gold_key(problem_id: Any) -> str:
    if isinstance(problem_id, str):
        return problem_id
    if isinstance(problem_id, int) and not isinstance(problem_id, bool):
        return str(problem_id)
    return json.dumps(problem_id, sort_keys=True, separators=(",", ":"))


def load_gold(source: str | Path | Mapping[Any, Any]) -> dict[str, Any]:
    """Load the gold answers: a JSON object ``{problem_id: gold}`` (file path or mapping),
    or a JSON list whose index is the ``problem_id``.  Keys are normalized to strings
    (``7 -> "7"``); ``None`` gold values raise ``ValueError``."""
    if isinstance(source, Mapping):
        data: Any = dict(source)
    else:
        with open(source, encoding="utf-8") as fh:
            data = json.load(fh)
    if isinstance(data, list):
        data = {str(i): v for i, v in enumerate(data)}
    if not isinstance(data, dict):
        raise ValueError("gold must be a JSON object {problem_id: gold} or a list")
    out: dict[str, Any] = {}
    for key, value in data.items():
        if value is None:
            raise ValueError(f"gold for problem {key!r} is null")
        out[_gold_key(key)] = value
    return out


# ============================================================================ selectors


class ConfidenceWeightedVote(Selector):
    """DYNDAG's ``confidence_weighted_vote`` as a jepadag selector (for audits).

    Ranking per answer value: the exact sum of ``output[score_field]`` over its candidates
    (a missing/``None`` score weighs 1.0), then the vote count, then the declared tie-break
    (first-seen value in decision order).  Basis extras: ``weights`` (answer -> float),
    ``votes``.
    """

    name = "dyndag_confidence_weighted_vote"

    def __init__(self, key: str = "final_answer", norm: str | None = None,
                 tie_break: str = "lowest_order", score_field: str = "score") -> None:
        if not isinstance(score_field, str) or not score_field:
            raise TypeError("score_field must be a non-empty str")
        super().__init__(key=key, norm=norm, tie_break=tie_break, extra={"score_field": score_field})

    def _decide(self, ordered, decision_order, answers) -> _Decision:
        score_field = self._params["score_field"]
        values, reps, counts = self._first_seen(decision_order, answers)
        weights: dict[str, Fraction] = {v: Fraction(0) for v in values}
        for cand in ordered:
            raw = cand.output.get(score_field)
            weight = Fraction(1) if raw is None else Fraction(
                _finite_number(raw, f"{cand.id}: score field {score_field!r}"))
            weights[answers[cand.id]] += weight
        best = max((weights[v], counts[v]) for v in values)
        top = [v for v in values if (weights[v], counts[v]) == best]
        details = {
            "weights": {v: float(weights[v]) for v in values},
            "votes": self._votes_in_order(ordered, answers),
        }
        return _Decision(reps[top[0]], tuple(top), details)


def selector_for_policy(basis: Mapping[str, Any], *, norm: str | None = None,
                        default_key: str = "final_answer") -> Selector:
    """Rebuild the jepadag selector equivalent to a logged DYNDAG phi basis.

    ``majority_vote`` -> ``MajorityVote(key, norm, score_field="score")``;
    ``confidence_weighted_vote`` -> :class:`ConfidenceWeightedVote`;
    ``greedy_anchored_select`` -> ``GreedyAnchored(key, score_field="score",
    margin=basis["margin"])``.  ``key`` is the logged ``basis["key"]`` (default
    ``default_key``); ``norm`` names a registered jepadag normalizer (DYNDAG does not log
    its own).  Other policies raise :class:`UnsupportedPolicy`.
    """
    policy = basis.get("policy")
    key = basis.get("key") or default_key
    if policy == "majority_vote":
        return MajorityVote(key=key, norm=norm, score_field="score")
    if policy == "confidence_weighted_vote":
        return ConfidenceWeightedVote(key=key, norm=norm)
    if policy == "greedy_anchored_select":
        margin = basis.get("margin", 1.0)
        if isinstance(margin, bool) or not isinstance(margin, (int, float)):
            raise UnsupportedPolicy(f"greedy_anchored_select with non-numeric margin {margin!r}")
        return GreedyAnchored(key=key, score_field="score", margin=float(margin), norm=norm)
    raise UnsupportedPolicy(f"no faithful selector for DYNDAG policy {policy!r}")


# ================================================================================ audit


def _json_safe(value: Any) -> Any:
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


@dataclass(frozen=True)
class DyndagAuditRow:
    """Audit result of one DYNDAG run.

    ``status`` is ``"audited"`` or ``"skipped"`` (``reason`` then holds a code:
    ``no_problem_id``, ``problem_id_conflict``, ``no_gold``, ``no_completed_phi``,
    ``unsupported_policy``, ``no_candidates``, ``candidate_not_completed``,
    ``malformed_candidate``, ``too_many_orderings``; ``detail`` explains).  ``candidate_ids``/``answers`` are in the
    order DYNDAG's merge read them (``answers`` as text); the dilution's branch ``b<i>`` is
    ``candidate_ids[i]``.  ``consistent`` says whether the recomputed merge chose the
    logged ``selected_from`` (``None`` if DYNDAG logged none).
    """

    run_id: str
    problem_id: Any
    status: str
    reason: str | None = None
    detail: str | None = None
    phi_id: str | None = None
    policy: str | None = None
    candidate_ids: tuple[str, ...] = ()
    answers: tuple[str, ...] = ()
    gold: Any = None
    recorded_winner: Any = None
    recorded_selected_from: str | None = None
    recomputed_selected_from: str | None = None
    consistent: bool | None = None
    dilution: DilutionClass | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict (Fractions as ``"p/q"``)."""
        return {
            "run_id": self.run_id,
            "problem_id": self.problem_id,
            "status": self.status,
            "reason": self.reason,
            "detail": self.detail,
            "phi_id": self.phi_id,
            "policy": self.policy,
            "candidate_ids": list(self.candidate_ids),
            "answers": list(self.answers),
            "gold": self.gold,
            "recorded_winner": self.recorded_winner,
            "recorded_selected_from": self.recorded_selected_from,
            "recomputed_selected_from": self.recomputed_selected_from,
            "consistent": self.consistent,
            "dilution": None if self.dilution is None else self.dilution.to_dict(),
        }


@dataclass(frozen=True)
class DyndagAudit:
    """The audit of a whole store: per-run ``rows`` and the exact ``summary``.

    ``summary`` holds :func:`jepadag.audit.audit_runs` over the audited runs (``runs``,
    one count per dilution kind, ``dilutions``, ``gold_present``, ``merge_correct``,
    ``decided_by_tie``, ``tie_share``, ``expected_rescued_under_relabel``) plus
    ``runs_total``, ``runs_audited``, ``runs_skipped``, ``skipped`` (reason -> count),
    ``inconsistent`` (audited runs whose recomputed merge disagrees with the log) and
    ``policies`` (policy -> count of audited runs).
    """

    store: str
    norm: str | None
    judge: str | None
    rows: tuple[DyndagAuditRow, ...]
    summary: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict of the whole audit."""
        return {
            "store": self.store,
            "norm": self.norm,
            "judge": self.judge,
            "summary": _json_safe(dict(self.summary)),
            "runs": [row.to_dict() for row in self.rows],
        }

    def format_table(self) -> str:
        """A fixed-width text table (one line per run) followed by the summary."""
        header = ("run_id", "problem", "K", "answers", "gold", "merged", "kind", "p_relabel", "consistent")
        lines: list[tuple[str, ...]] = [header]
        for row in self.rows:
            d = row.dilution
            kind = d.kind if d is not None else f"skipped:{row.reason}"
            lines.append((
                row.run_id,
                "" if row.problem_id is None else str(row.problem_id),
                str(len(row.candidate_ids)) if row.candidate_ids else "",
                "[" + ",".join(row.answers) + "]" if row.answers else "",
                "" if row.gold is None else str(row.gold),
                "" if d is None or d.merged_answer is None else d.merged_answer,
                kind,
                "" if d is None else str(d.p_correct_under_relabel),
                "" if row.consistent is None else ("yes" if row.consistent else "NO"),
            ))
        widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
        text = ["  ".join(cell.ljust(widths[i]) for i, cell in enumerate(line)).rstrip() for line in lines]
        s = self.summary
        tie_share = s.get("tie_share")
        text.append("")
        text.append(
            f"store {self.store}: {s['runs_total']} run(s), {s['runs_audited']} audited, "
            f"{s['runs_skipped']} skipped, {s['inconsistent']} inconsistent with the log"
        )
        text.append(
            f"dilutions {s['dilutions']}: tie_break {s['tie_break']}, strict_plurality "
            f"{s['strict_plurality']}, normalization_artifact {s['normalization_artifact']}, "
            f"policy_override {s['policy_override']}; "
            f"none {s['none']}; tie_share {'n/a' if tie_share is None else tie_share}; "
            f"expected rescued under relabel {s['expected_rescued_under_relabel']}"
        )
        if s["skipped"]:
            text.append("skipped: " + ", ".join(f"{k} {v}" for k, v in sorted(s["skipped"].items())))
        return "\n".join(text)


#: Selector params that name output fields the merge reads.
_FIELD_PARAMS = ("key", "score_field", "energy_field", "anchor_field")


def _projection(selector: Selector, output: Mapping[str, Any]) -> dict:
    """The part of ``output`` the selector reads (answer, score/energy, anchor flag).

    Merging projected outputs is exactly equivalent to merging the full outputs, and it
    lets branches that differ only in fields the merge ignores (e.g. DYNDAG's free-text
    ``reasoning``) count as the same answer in the relabel enumeration.
    """
    params = selector.params
    fields = [params[name] for name in _FIELD_PARAMS if isinstance(params.get(name), str)]
    return {name: output[name] for name in fields if name in output}


def _skip(run: DyndagRun, reason: str, detail: str | None = None, **extra: Any) -> DyndagAuditRow:
    return DyndagAuditRow(run.run_id, run.problem_id, "skipped", reason, detail, **extra)


def _audit_run(run: DyndagRun, gold: Mapping[str, Any], norm: str | None,
               judge: Callable[[str, str], bool] | None, max_orderings: int) -> DyndagAuditRow:
    if run.problem_id_conflict:
        return _skip(run, "problem_id_conflict", "RUN_STARTED goal and GOAL node disagree")
    pid = run.problem_id
    if pid is None:
        return _skip(run, "no_problem_id")
    key = _gold_key(pid)
    if key not in gold:
        return _skip(run, "no_gold", f"no gold for problem_id {key!r}")
    gold_value = gold[key]
    phi_id = run.terminal_phi()
    if phi_id is None:
        return _skip(run, "no_completed_phi", gold=gold_value)
    basis = run.phi_basis(phi_id)
    policy = basis.get("policy")
    common = {"phi_id": phi_id, "policy": policy, "gold": gold_value,
              "recorded_winner": basis.get("winner"), "recorded_selected_from": basis.get("selected_from")}
    try:
        selector = selector_for_policy(basis, norm=norm)
    except UnsupportedPolicy as exc:
        return _skip(run, "unsupported_policy", str(exc), **common)
    cids = run.candidate_ids(phi_id)
    if not cids:
        return _skip(run, "no_candidates", **common)
    outputs: list[dict] = []
    for cid in cids:
        node = run.nodes.get(cid)
        if node is None or node.state != "completed" or not isinstance(node.output, dict):
            return _skip(run, "candidate_not_completed", f"candidate {cid} has no completed output",
                         candidate_ids=tuple(cids), **common)
        outputs.append(_projection(selector, node.output))
    try:
        answers = tuple(selector.answer_text(selector.raw_answer(o, c)) for c, o in zip(cids, outputs, strict=True))
        n_orderings = count_distinct_orderings(outputs)
        if n_orderings > max_orderings:
            return _skip(run, "too_many_orderings",
                         f"{n_orderings} distinct candidate orderings exceed max_orderings={max_orderings}",
                         candidate_ids=tuple(cids), answers=answers, **common)
        dilution = classify_dilution(outputs, gold_value, selector=selector, judge_equiv=judge,
                                     max_orderings=max_orderings)
    except SelectorError as exc:
        return _skip(run, "malformed_candidate", str(exc), candidate_ids=tuple(cids), **common)
    recomputed = None if dilution.merged_id is None else cids[int(dilution.merged_id[1:])]
    recorded = basis.get("selected_from")
    consistent = None if not isinstance(recorded, str) else recorded == recomputed
    return DyndagAuditRow(
        run.run_id, pid, "audited", None, None, candidate_ids=tuple(cids), answers=answers,
        recomputed_selected_from=recomputed, consistent=consistent, dilution=dilution, **common,
    )


def audit_dyndag_store(
    path: str | Path,
    gold: str | Path | Mapping[Any, Any],
    *,
    norm: str | None = None,
    judge: Callable[[str, str], bool] | None = None,
    max_orderings: int = MAX_ORDERINGS,
) -> DyndagAudit:
    """Audit every run of a DYNDAG store for merge dilution (zero model calls).

    ``gold`` is a ``{problem_id: gold}`` mapping or the path of such a JSON file (see
    :func:`load_gold`).  ``norm`` names a registered jepadag normalizer applied by the
    rebuilt merge (``None`` = DYNDAG's default of no normalization).  ``judge``
    (``judge(answer_text, gold_text) -> bool``, e.g. :func:`jepadag.audit.numeric_judge`)
    decides correctness and enables the ``normalization_artifact`` check; without it
    correctness is normalized equality.  Candidates are projected onto the fields the merge
    reads (answer, score, anchor flag) before classification -- an exact reduction.  A run
    whose candidates have more than ``max_orderings`` distinct orderings (the exact relabel
    enumeration bound) is skipped with reason ``too_many_orderings``.  Returns a
    :class:`DyndagAudit`.
    """
    if type(max_orderings) is not int or max_orderings < 1:
        raise ValueError("max_orderings must be an int >= 1")
    gold_map = load_gold(gold)
    rows = tuple(_audit_run(run, gold_map, norm, judge, max_orderings) for run in read_runs(path))
    audited = [row for row in rows if row.dilution is not None]
    summary: dict[str, Any] = dict(audit_runs(row.dilution for row in audited))
    skipped: dict[str, int] = {}
    policies: dict[str, int] = {}
    for row in rows:
        if row.status == "skipped":
            skipped[str(row.reason)] = skipped.get(str(row.reason), 0) + 1
    for row in audited:
        policies[str(row.policy)] = policies.get(str(row.policy), 0) + 1
    summary.update(
        runs_total=len(rows),
        runs_audited=len(audited),
        runs_skipped=len(rows) - len(audited),
        skipped=skipped,
        inconsistent=sum(1 for row in audited if row.consistent is False),
        policies=policies,
    )
    judge_name = None if judge is None else getattr(judge, "__name__", type(judge).__name__)
    return DyndagAudit(str(path), norm, judge_name, rows, summary)

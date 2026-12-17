"""Read-only views over stored runs (standard library only; imported explicitly, never from
``jepadag``).

Every view is derived data: it reads a log, folds the run and returns plain JSON-compatible
data (dicts, lists, strings, numbers).  Nothing here appends an event, calls an executor or
changes a store.  A separate set of ``format_*`` functions turns each view into text;
:func:`format_view` picks the formatter from the view's ``"view"`` field.

Views

* :func:`catalog` -- the chains of a log (runs, counterfactuals, other chains);
* :func:`run_summary` -- status, nodes by state, cost, calls fresh versus replayed;
* :func:`node_table` -- one row per node;
* :func:`graph_view` -- the nodes by generation with their edges;
* :func:`node_lineage` -- ancestors, descendants, generations and activities of one node;
* :func:`run_diff` -- which nodes of two runs differ and why;
* :func:`merge_decisions` -- per merge node: candidates, energies or votes, winner,
  tie-break;
* :func:`timeline` -- the events in order.

What is guaranteed
  * A view is a deterministic function of the stored events: the same log gives the same
    data and the same text.
  * By default the run's hash chain is verified before anything is shown
    (:class:`~jepadag.log.ChainError` otherwise).  :func:`run_summary` and :func:`catalog`
    report a broken chain in the data instead of raising, so a damaged log can still be
    inspected.
  * An open or aborted run can be viewed (its status says so).

What is not guaranteed
  * A view is not a verification.  Only :func:`run_summary` runs
    :func:`jepadag.runner.verify_run`, and reports its outcome under ``"verify"``.
  * :func:`run_diff` explains differences from what the two logs record.  It does not
    re-execute anything, so it cannot say *why* an executor produced another output, only
    whether the node was intervened on, re-executed, or sits downstream of a difference.
  * :func:`merge_decisions` reports what a merge node logged.  It does not re-evaluate the
    selector (use :func:`jepadag.hybrid.reevaluate_phi` for that).
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from .canonical import as_tree, dumps_tree
from .graph import Graph, GraphError, NodeState
from .log import ChainError, Event, EventLog, EventType, verify_events
from .runner import CallCounts, verify_run

__all__ = [
    "ViewError",
    "catalog",
    "run_summary",
    "node_table",
    "graph_view",
    "node_lineage",
    "run_diff",
    "merge_decisions",
    "timeline",
    "format_view",
    "format_catalog",
    "format_summary",
    "format_node_table",
    "format_graph",
    "format_lineage",
    "format_diff",
    "format_decisions",
    "format_timeline",
]


class ViewError(ValueError):
    """The chain cannot be shown as asked: it is not a run, does not fold, or the node
    named does not exist."""


# ====================================================================== loading
def _load(log: EventLog, run_id: str, *, verify: bool = True) -> tuple[list[Event], Graph]:
    """Read and fold one run.  ``KeyError`` for an unknown run, ``ChainError`` for a broken
    chain (with ``verify``), :class:`ViewError` when the chain is not a foldable run."""
    if not isinstance(log, EventLog):
        raise TypeError("log must be an EventLog")
    events = log.read(run_id)
    if not events:
        raise KeyError(f"unknown run {run_id!r}")
    if verify:
        verify_events(events, run_id)
    if events[0].type != EventType.RUN_STARTED:
        raise ViewError(f"chain {run_id!r} is not a run (its first event is {events[0].type!r})")
    try:
        graph = Graph.replay(events)
    except GraphError as exc:
        raise ViewError(f"run {run_id!r} does not fold: {exc}") from exc
    return events, graph


def _ordered(graph: Graph, ids: Iterable[str] | None = None) -> list[str]:
    return sorted(graph.nodes if ids is None else ids, key=lambda n: (graph.nodes[n].generation, graph.natural_key(n)))


def _resolve_node(graph: Graph, node: str) -> str:
    if node in graph.nodes:
        return node
    latest = graph.latest(node) if isinstance(node, str) else None
    if latest is None:
        raise ViewError(f"run {graph.run_id!r} has no node or lineage key {node!r}")
    return latest


def _counterfactual(graph: Graph) -> dict | None:
    spec = (graph.run_info or {}).get("counterfactual")
    return spec if isinstance(spec, dict) else None


def _reason(error: Any) -> Any:
    return error.get("reason") if isinstance(error, dict) else None


def _same(a: Any, b: Any) -> bool:
    return dumps_tree(as_tree(a)) == dumps_tree(as_tree(b))


def _node_row(graph: Graph, nid: str) -> dict:
    rec = graph.nodes[nid]
    return {
        "id": nid,
        "key": rec.key,
        "kind": rec.kind,
        "generation": rec.generation,
        "state": graph.state_of(nid),
        "origin": rec.origin,
        "inputs": list(rec.inputs),
        "creator": rec.creator,
        "added": list(rec.added),
        "attempts": rec.attempts,
        "failures": rec.failures,
        "fresh_calls": rec.fresh_calls,
        "replayed_calls": rec.replayed_calls,
        "pinned_activities": rec.pinned_activities,
        "cost": rec.cost,
        "address": rec.address,
        "error_reason": _reason(rec.error) if rec.state in NodeState.SETTLED_FAILURES else None,
        "interventions": [str(p.get("op")) for p in rec.interventions],
    }


# ====================================================================== catalog
def catalog(log: EventLog) -> dict:
    """List every chain of ``log`` in order of first appearance.

    Returns ``{"view": "catalog", "chains": [...]}``; each entry has ``"run_id"``,
    ``"kind"`` (``"run"``, ``"counterfactual"``, or ``"other"`` for a chain that does not
    start with ``RUN_STARTED``, such as an attribution manifest or an experiment record),
    ``"first_event"``, ``"events"``, ``"digest"``, ``"chain_ok"``, and for runs
    ``"status"`` (``"running"``, ``"aborted"``, the recorded completion status, or
    ``"unfoldable"``), ``"nodes"``, ``"source_run_id"`` and ``"billed_cost"``.
    Never raises for a damaged chain; it is listed with ``chain_ok: False``.
    """
    chains = []
    for run_id in log.runs():
        events = log.read(run_id)
        entry: dict[str, Any] = {
            "run_id": run_id,
            "kind": "other",
            "first_event": events[0].type if events else None,
            "events": len(events),
            "digest": events[-1].hash if events else None,
            "chain_ok": True,
        }
        try:
            verify_events(events, run_id)
        except ChainError:
            entry["chain_ok"] = False
        if events and events[0].type == EventType.RUN_STARTED:
            entry.update({"kind": "run", "status": "unfoldable", "nodes": None, "source_run_id": None,
                          "billed_cost": None})
            try:
                graph = Graph.replay(events)
            except GraphError:
                graph = None
            if graph is not None:
                spec = _counterfactual(graph)
                entry.update({
                    "kind": "counterfactual" if spec is not None else "run",
                    "status": graph.status,
                    "nodes": len(graph.nodes),
                    "source_run_id": None if spec is None else spec.get("source_run_id"),
                    "billed_cost": graph.billed_cost(),
                })
        chains.append(entry)
    return {"view": "catalog", "chains": chains}


# ====================================================================== summary
def run_summary(log: EventLog, run_id: str) -> dict:
    """Summarize one run.

    Returns ``"view": "summary"`` and: ``"run_id"``, ``"mode"`` (``"run"`` or
    ``"counterfactual"``), ``"format"``, ``"version"``, ``"run_seed"``, ``"status"``,
    ``"closed"``, ``"abort_reason"``, ``"resumes"``, ``"events"``, ``"digest"``,
    ``"chain_ok"`` / ``"chain_problem"``, ``"terminal_id"``, ``"nodes"`` (total),
    ``"nodes_by_state"`` (derived states: completed, failed, removed, blocked, waiting,
    ready, running), ``"nodes_by_kind"``, ``"cost"`` (``billed``: fresh activities of this
    run; ``world``: billed plus the source cost the pins declare), ``"calls"``
    (``executor``, ``pinned_executions``, ``fresh``, ``replayed``, ``pinned``),
    ``"activities_by_kind"`` (per activity kind: ``recorded``, ``pinned``, ``cost``),
    ``"counterfactual"`` (``None`` or source run id, source digest, cone size, affected
    ids and the application records) and ``"verify"`` (``{"ok", "problems"}`` from
    :func:`jepadag.runner.verify_run`; for a run that is not completed ``ok`` is ``None``
    and the problem list says why).

    A broken hash chain is reported (``chain_ok: False``), not raised, as long as the
    events still fold; ``KeyError`` for an unknown run, :class:`ViewError` otherwise.
    """
    chain_ok, chain_problem = True, None
    try:
        events, graph = _load(log, run_id, verify=True)
    except ChainError as exc:
        chain_ok, chain_problem = False, str(exc)
        events, graph = _load(log, run_id, verify=False)
    info = graph.run_info or {}
    states: dict[str, int] = {}
    kinds: dict[str, int] = {}
    for nid in _ordered(graph):
        state = graph.state_of(nid)
        states[state] = states.get(state, 0) + 1
        kind = graph.nodes[nid].kind
        kinds[kind] = kinds.get(kind, 0) + 1
    calls = CallCounts.from_graph(graph)
    by_kind: dict[str, dict] = {}
    for nid in _ordered(graph):
        for act in graph.activities.get(nid, {}).values():
            row = by_kind.setdefault(act.kind, {"recorded": 0, "pinned": 0, "cost": 0.0})
            row["recorded" if act.origin == "recorded" else "pinned"] += 1
            if act.origin == "recorded":
                row["cost"] += act.cost
    spec = _counterfactual(graph)
    counterfactual = None
    if spec is not None:
        counterfactual = {
            "source_run_id": spec.get("source_run_id"),
            "source_digest": spec.get("source_digest"),
            "cone_size": len(spec.get("cone", []) or []),
            "affected": list(spec.get("affected", []) or []),
            "pinned_mode": spec.get("pinned_mode"),
            "reuse_unchanged": spec.get("reuse_unchanged"),
            "interventions": as_tree((graph.completion or {}).get("interventions", []) or []),
        }
    if graph.completion is not None:
        report = verify_run(log, run_id)
        verify = {"ok": report.ok, "problems": list(report.problems)}
    else:
        verify = {"ok": None, "problems": [f"run is {graph.status}: there is no completion record to verify"]}
    return {
        "view": "summary",
        "run_id": run_id,
        "mode": info.get("mode", "run"),
        "format": info.get("format"),
        "version": info.get("version"),
        "run_seed": info.get("run_seed"),
        "status": graph.status,
        "closed": graph.completion is not None or graph.aborted is not None,
        "abort_reason": _reason((graph.aborted or {}).get("error")) if graph.aborted is not None else None,
        "resumes": graph.resumes,
        "events": len(events),
        "digest": events[-1].hash,
        "chain_ok": chain_ok,
        "chain_problem": chain_problem,
        "terminal_id": graph.terminal_id,
        "nodes": len(graph.nodes),
        "nodes_by_state": {k: states[k] for k in sorted(states)},
        "nodes_by_kind": {k: kinds[k] for k in sorted(kinds)},
        "cost": {"billed": graph.billed_cost(), "world": graph.world_cost()},
        "calls": {
            "executor": calls.total_executor,
            "pinned_executions": sum(calls.pinned_executions.values()),
            "fresh": calls.total_fresh,
            "replayed": calls.total_replayed,
            "pinned": calls.total_pinned,
        },
        "activities_by_kind": {k: by_kind[k] for k in sorted(by_kind)},
        "counterfactual": counterfactual,
        "verify": verify,
    }


# ====================================================================== node table, graph
def node_table(log: EventLog, run_id: str, *, verify: bool = True) -> dict:
    """One row per node, in dispatch order (generation, then natural key order).

    Returns ``{"view": "nodes", "run_id", "rows"}``.  A row has ``id``, ``key``, ``kind``,
    ``generation``, ``state`` (derived), ``origin`` (how it settled: ``executed``,
    ``pinned_replay``, ``pinned_copy``, ``replaced``, ``counterfactual``, ``runner`` or
    ``None``), ``inputs``, ``creator``, ``added``, ``attempts``, ``failures``,
    ``fresh_calls``, ``replayed_calls``, ``pinned_activities``, ``cost`` (billed),
    ``address``, ``error_reason`` (settled failures only) and ``interventions`` (the ops
    bound to it).
    """
    _, graph = _load(log, run_id, verify=verify)
    return {"view": "nodes", "run_id": run_id, "rows": [_node_row(graph, n) for n in _ordered(graph)]}


def graph_view(log: EventLog, run_id: str, *, verify: bool = True) -> dict:
    """The graph by generation.

    Returns ``{"view": "graph", "run_id", "status", "terminal_id", "layers", "edges",
    "pending_joins", "cone"}``: ``layers`` is a list of ``{"generation", "nodes"}`` with
    each node as ``{"id", "kind", "state", "inputs", "creator"}``; ``edges`` lists
    ``[from, to, "input" | "creator"]``; ``pending_joins`` the declared joins that have no
    node yet (``key``, ``kind``, ``join_keys``); ``cone`` is, for a counterfactual, the
    logged cone (ids of the source graph), else ``[]``.
    """
    _, graph = _load(log, run_id, verify=verify)
    layers: dict[int, list] = {}
    edges: list[list] = []
    for nid in _ordered(graph):
        rec = graph.nodes[nid]
        layers.setdefault(rec.generation, []).append({
            "id": nid, "kind": rec.kind, "state": graph.state_of(nid),
            "inputs": list(rec.inputs), "creator": rec.creator,
        })
        edges.extend([src, nid, "input"] for src in rec.inputs)
        if rec.creator is not None:
            edges.append([rec.creator, nid, "creator"])
    spec = _counterfactual(graph)
    return {
        "view": "graph",
        "run_id": run_id,
        "status": graph.status,
        "terminal_id": graph.terminal_id,
        "layers": [{"generation": g, "nodes": layers[g]} for g in sorted(layers)],
        "edges": edges,
        "pending_joins": [
            {"key": j.key, "kind": j.kind, "join_keys": list(j.join_keys)} for j in graph.pending_joins()
        ],
        "cone": list((spec or {}).get("cone", []) or []),
    }


# ====================================================================== lineage
def node_lineage(log: EventLog, run_id: str, node: str, *, verify: bool = True) -> dict:
    """Where one node comes from and what depends on it.

    ``node`` is a node id or a lineage key (its latest generation is taken);
    :class:`ViewError` when neither exists.

    Returns ``{"view": "lineage", "run_id", "node"`` (its :func:`node_table` row),
    ``"params"``, ``"generations"`` (every node of the same key: id and state),
    ``"ancestors"`` (each ``{"id", "depth", "kind", "state", "via"}``, nearest first;
    ``depth`` is the shortest distance over input and creator edges, ``via`` the child
    through which it was first reached), ``"consumers"`` (nodes that read it),
    ``"descendants"`` (its cone without itself, dispatch order), ``"activities"`` (kind,
    origin ``recorded``/``pinned``, cost, source run and effect of each activity it holds)
    and ``"counterfactual"`` (``None``, or the source run id, whether the node is in the
    logged cone, and the interventions bound to it)``}``.
    """
    _, graph = _load(log, run_id, verify=verify)
    nid = _resolve_node(graph, node)
    rec = graph.nodes[nid]
    ancestors: list[dict] = []
    seen = {nid}
    frontier = [nid]
    depth = 0
    while frontier:
        depth += 1
        nxt: list[str] = []
        for child in frontier:
            for parent in graph.parents(child):
                if parent not in seen:
                    seen.add(parent)
                    nxt.append(parent)
                    prec = graph.nodes[parent]
                    ancestors.append({"id": parent, "depth": depth, "kind": prec.kind,
                                      "state": graph.state_of(parent), "via": child})
        frontier = nxt
    spec = _counterfactual(graph)
    counterfactual = None
    if spec is not None:
        counterfactual = {
            "source_run_id": spec.get("source_run_id"),
            "in_cone": nid in set(spec.get("cone", []) or []),
            "interventions": as_tree(rec.interventions),
            "source_origin": rec.source_origin,
        }
    activities = [
        {"kind": act.kind, "key": act.key, "origin": act.origin, "cost": act.cost,
         "source_run_id": act.source_run_id, "effect": act.effect}
        for act in graph.activities.get(nid, {}).values()
    ]
    return {
        "view": "lineage",
        "run_id": run_id,
        "node": _node_row(graph, nid),
        "params": as_tree(rec.params),
        "generations": [{"id": g, "state": graph.state_of(g)} for g in graph.generations(rec.key)],
        "ancestors": ancestors,
        "consumers": list(graph.consumers(nid)),
        "descendants": _ordered(graph, graph.descendants(nid)),
        "activities": activities,
        "counterfactual": counterfactual,
    }


# ====================================================================== diff
def _relation(run_a: str, ga: Graph, da: str, run_b: str, gb: Graph, db: str, same_log: bool) -> str:
    if same_log and run_a == run_b:
        return "same_run"
    sa, sb = _counterfactual(ga), _counterfactual(gb)
    if sb is not None and sb.get("source_run_id") == run_a and sb.get("source_digest") == da:
        return "b_counterfactual_of_a"
    if sa is not None and sa.get("source_run_id") == run_b and sa.get("source_digest") == db:
        return "a_counterfactual_of_b"
    if sa is not None and sb is not None and sa.get("source_digest") == sb.get("source_digest"):
        return "counterfactuals_of_one_source"
    return "unrelated"


def _spec_ops(graph: Graph) -> dict[str, list[str]]:
    """Interventions a counterfactual's spec names by node id (covers nodes that carry no
    binding event, as in ``jepadag.log/1`` runs)."""
    spec = _counterfactual(graph) or {}
    out: dict[str, list[str]] = {}
    for op in ("remove", "resample"):
        for nid in spec.get(op, []) or []:
            out.setdefault(nid, []).append(op)
    for op in ("replace_outputs", "replace_executors", "replace_params"):
        for nid in (spec.get(op) or {}):
            out.setdefault(nid, []).append(op)
    inherited = spec.get("inherited") or {}
    for op in ("remove", "replace_outputs"):
        for nid in inherited.get(op, []) or []:
            out.setdefault(nid, []).append(f"inherited:{op}")
    return out


def run_diff(
    log: EventLog, run_a: str, run_b: str, *, log_b: EventLog | None = None, verify: bool = True
) -> dict:
    """Compare two runs node by node and say why each difference is there.

    Nodes are matched by id.  ``log_b`` is the log of ``run_b`` when it differs from
    ``log``.  Returns ``"view": "diff"`` and:

    * ``"run_a"``, ``"run_b"``, ``"digest_a"``, ``"digest_b"``, ``"identical"`` (equal
      chain digests), ``"relation"`` (``"same_run"``, ``"b_counterfactual_of_a"``,
      ``"a_counterfactual_of_b"``, ``"counterfactuals_of_one_source"`` or
      ``"unrelated"``; a counterfactual relation requires the logged source digest to
      match);
    * ``"status"``, ``"terminal"`` (ids, and whether the two terminal outputs are
      byte-identical) and ``"cost"`` (billed cost of each run and fresh calls);
    * ``"nodes"``: one row per node of either run with ``"id"``, ``"presence"``
      (``"both"``, ``"only_a"``, ``"only_b"``), ``"differs"`` (the subset of
      ``"creation"``, ``"state"``, ``"output"``, ``"error"`` that is not byte-identical),
      ``"creation_fields"`` (which creation fields differ), ``"state_a"``/``"state_b"``,
      ``"origin_a"``/``"origin_b"``, ``"interventions"`` (ops bound to the node in either
      run, prefixed ``a:`` / ``b:``), ``"reexecuted"`` and ``"why"``;
    * ``"counts"``: number of rows per ``why``; ``"changed"``: ids of the rows that differ
      or exist on one side only.

    ``why`` is one of, in this order of precedence:

    ``"only_in_a"`` / ``"only_in_b"``
        the node exists in one run only;
    ``"intervention"``
        an intervention is bound to the node (or names it by id) in either run;
    ``"downstream"``
        the node differs and at least one of its parents (inputs or creator) differs,
        was intervened on, or exists on one side only: the difference was propagated;
    ``"different_creation"``
        its creation record differs (params, inputs, kind, ...) with unchanged parents;
    ``"different_output"``
        same creation and unchanged parents, but another state, output or error: the node
        itself produced something else (a resample, another seed, another executor);
    ``"re-executed"``
        nothing differs, but in the counterfactual of the pair the node was executed
        afresh rather than reproduced from pins;
    ``"same"``
        nothing differs.

    ``reexecuted`` is defined only when one run is a counterfactual of the other: True
    when the counterfactual settled the node with origin ``"executed"``.  Otherwise it is
    ``None`` (in two independent runs every node was executed; the logs give no pairing).
    """
    log_b = log if log_b is None else log_b
    events_a, ga = _load(log, run_a, verify=verify)
    events_b, gb = _load(log_b, run_b, verify=verify)
    da, db = events_a[-1].hash, events_b[-1].hash
    relation = _relation(run_a, ga, da, run_b, gb, db, log_b is log)
    cf_side = {"b_counterfactual_of_a": "b", "a_counterfactual_of_b": "a"}.get(relation)
    ops_a, ops_b = _spec_ops(ga), _spec_ops(gb)
    ids = _ordered(ga) + [n for n in _ordered(gb) if n not in ga.nodes]
    ids.sort(key=lambda n: ((ga if n in ga.nodes else gb).nodes[n].generation,
                            (ga if n in ga.nodes else gb).natural_key(n)))
    rows: dict[str, dict] = {}
    for nid in ids:
        ra, rb = ga.nodes.get(nid), gb.nodes.get(nid)
        interventions = (
            [f"a:{p.get('op')}" for p in (ra.interventions if ra else [])] + [f"a:{op}" for op in ops_a.get(nid, [])]
            + [f"b:{p.get('op')}" for p in (rb.interventions if rb else [])] + [f"b:{op}" for op in ops_b.get(nid, [])]
        )
        row: dict[str, Any] = {
            "id": nid,
            "presence": "both" if ra and rb else ("only_a" if ra else "only_b"),
            "differs": [],
            "creation_fields": [],
            "state_a": ga.state_of(nid) if ra else None,
            "state_b": gb.state_of(nid) if rb else None,
            "origin_a": ra.origin if ra else None,
            "origin_b": rb.origin if rb else None,
            "interventions": list(dict.fromkeys(interventions)),
            "reexecuted": None,
            "why": "same",
        }
        if ra and rb:
            ca, cb = ra.creation_tree(), rb.creation_tree()
            row["creation_fields"] = sorted(k for k in set(ca) | set(cb) if not _same(ca.get(k), cb.get(k)))
            if row["creation_fields"]:
                row["differs"].append("creation")
            if ra.state != rb.state:
                row["differs"].append("state")
            if not _same(ra.output, rb.output):
                row["differs"].append("output")
            if not _same(ra.error, rb.error):
                row["differs"].append("error")
        if cf_side is not None:
            rec = rb if cf_side == "b" else ra
            row["reexecuted"] = bool(rec is not None and rec.origin == "executed")
        rows[nid] = row

    def touched(nid: str) -> bool:
        r = rows[nid]
        return r["presence"] != "both" or bool(r["differs"]) or bool(r["interventions"])

    for nid in ids:
        row = rows[nid]
        if row["presence"] != "both":
            row["why"] = "only_in_a" if row["presence"] == "only_a" else "only_in_b"
        elif row["interventions"]:
            row["why"] = "intervention"
        elif row["differs"]:
            parents = set(ga.parents(nid)) | set(gb.parents(nid))
            if any(touched(p) for p in parents if p in rows):
                row["why"] = "downstream"
            elif "creation" in row["differs"]:
                row["why"] = "different_creation"
            else:
                row["why"] = "different_output"
        elif row["reexecuted"]:
            row["why"] = "re-executed"
    counts: dict[str, int] = {}
    for row in rows.values():
        counts[row["why"]] = counts.get(row["why"], 0) + 1
    ta, tb = ga.terminal_id, gb.terminal_id
    out_a = ga.nodes[ta].output if ta in ga.nodes else None
    out_b = gb.nodes[tb].output if tb in gb.nodes else None
    return {
        "view": "diff",
        "run_a": run_a,
        "run_b": run_b,
        "digest_a": da,
        "digest_b": db,
        "identical": da == db,
        "relation": relation,
        "status": {"a": ga.status, "b": gb.status},
        "terminal": {"a": ta, "b": tb,
                     "same_output": out_a is not None and out_b is not None and _same(out_a, out_b)},
        "cost": {
            "billed_a": ga.billed_cost(), "billed_b": gb.billed_cost(),
            "fresh_calls_a": CallCounts.from_graph(ga).total_fresh,
            "fresh_calls_b": CallCounts.from_graph(gb).total_fresh,
        },
        "nodes": [rows[n] for n in ids],
        "counts": {k: counts[k] for k in sorted(counts)},
        "changed": [n for n in ids if rows[n]["presence"] != "both" or rows[n]["differs"]],
    }


# ====================================================================== merge decisions
def _decision(graph: Graph, nid: str) -> dict | None:
    rec = graph.nodes[nid]
    output = rec.output if isinstance(rec.output, dict) else {}
    phi = output.get("phi") if isinstance(output.get("phi"), dict) and "selector" in output["phi"] else None
    merge = output.get("merge") if isinstance(output.get("merge"), dict) and "merge" in output["merge"] else None
    declared = rec.params if isinstance(rec.params, dict) else {}
    declares = isinstance(declared.get("selector"), dict) or isinstance(declared.get("merge"), dict)
    if phi is None and merge is None and not declares:
        return None
    block = phi if phi is not None else (merge or {})
    policy = block.get("selector") if phi is not None else block.get("merge")
    if not isinstance(policy, dict):
        policy = declared.get("selector") if isinstance(declared.get("selector"), dict) else declared.get("merge")
    policy = policy if isinstance(policy, dict) else {}
    abstained = phi is not None and phi.get("outcome") == "abstained"
    basis = block.get("abstention") if abstained else block.get("basis")
    basis = basis if isinstance(basis, dict) else {}
    validity = block.get("validity") if isinstance(block.get("validity"), dict) else {}
    excluded = validity.get("excluded") if isinstance(validity.get("excluded"), dict) else {}
    answers = basis.get("answers") if isinstance(basis.get("answers"), dict) else {}
    energies = basis.get("energies") if isinstance(basis.get("energies"), dict) else None
    inputs = validity.get("inputs") if isinstance(validity.get("inputs"), list) else list(rec.inputs)
    considered = basis.get("candidate_ids") if isinstance(basis.get("candidate_ids"), list) else validity.get("valid", [])
    chosen: list = []
    if phi is not None:
        chosen = [basis["selected_from"]] if basis.get("selected_from") is not None else []
    else:
        for name in ("selected", "elites", "accepted"):
            if isinstance(basis.get(name), list):
                chosen = list(basis[name])
                break
            if isinstance(output.get(name), list):
                chosen = list(output[name])
                break
    candidates = [
        {
            "id": cid,
            "valid": cid in considered,
            "excluded": excluded.get(cid),
            "answer": answers.get(cid),
            "energy": None if energies is None else energies.get(cid),
            "chosen": cid in chosen,
        }
        for cid in inputs
    ]
    tied_ids = basis.get("tied_ids") if isinstance(basis.get("tied_ids"), list) else []
    tied = basis.get("tied") if isinstance(basis.get("tied"), list) else []
    tie_flags = [bool(basis.get(k)) for k in ("decided_by_tie", "count_tie", "cutoff_tie")]
    if graph.state_of(nid) == NodeState.COMPLETED:
        outcome = "abstained" if abstained else "selected"
    else:
        outcome = graph.state_of(nid)
    return {
        "node": nid,
        "kind": rec.kind,
        "family": "phi" if phi is not None or isinstance(declared.get("selector"), dict) else "merge",
        "outcome": outcome,
        "policy": policy.get("name"),
        "policy_identity": policy.get("identity"),
        "policy_params": as_tree(policy.get("params")),
        "tie_break": policy.get("tie_break", basis.get("tie_break")),
        "candidates": candidates,
        "n_candidates": len(candidates),
        "n_valid": sum(1 for c in candidates if c["valid"]),
        "votes": as_tree(basis.get("votes")) if isinstance(basis.get("votes"), dict) else None,
        "has_energies": energies is not None,
        "winner": basis.get("winner") if phi is not None else None,
        "chosen": chosen,
        "decided_by_tie": bool(basis.get("decided_by_tie")),
        "tied_answers": list(tied),
        "tied_ids": list(tied_ids),
        "tie_break_used": any(tie_flags) or len(tied_ids) > 1,
        "abstention_reason": basis.get("reason") if abstained else None,
        "error_reason": _reason(rec.error) if rec.state in NodeState.SETTLED_FAILURES else None,
        "details": {
            k: as_tree(basis[k])
            for k in ("anchor", "anchor_flagged", "overridden", "count_tie", "cutoff_tie", "short", "ranking",
                      "energy_sums", "score_sums", "tau", "accepted", "acceptable_ids", "fallback",
                      "fallback_used", "margin")
            if k in basis
        },
    }


def merge_decisions(log: EventLog, run_id: str, node: str | None = None, *, verify: bool = True) -> dict:
    """Report what every merge node of a run decided, from what it logged.

    A merge node is a node whose output carries a ``"phi"`` block
    (:class:`jepadag.hybrid.PhiExecutor`) or a ``"merge"`` block
    (:class:`jepadag.merges.MergeExecutor`), or whose params declare a selector or merge
    (so a merge that failed or never ran is listed too).  ``node`` (id or key) restricts
    the report to one node; :class:`ViewError` when it is not a merge node.

    Returns ``{"view": "decisions", "run_id", "decisions"}``.  Each decision has
    ``"node"``, ``"kind"``, ``"family"`` (``"phi"`` or ``"merge"``), ``"outcome"``
    (``"selected"``, ``"abstained"``, or the node's state when it did not complete, for
    example ``"failed"`` or ``"blocked"``), ``"policy"`` / ``"policy_identity"`` /
    ``"policy_params"``, ``"tie_break"`` (the declared rule), ``"candidates"`` (every
    input: ``id``, ``valid``, ``excluded`` reason, ``answer``, ``energy``, ``chosen``),
    ``"n_candidates"``, ``"n_valid"``, ``"votes"`` (answer -> count, when the policy
    counts votes), ``"has_energies"``, ``"winner"`` (the winning answer of a phi),
    ``"chosen"`` (the selected candidate ids), ``"decided_by_tie"``, ``"tied_answers"``,
    ``"tied_ids"``, ``"tie_break_used"`` (True when the logged basis reports any tie:
    tied answers, tied minimum energies, a vote-count tie or a cutoff tie),
    ``"abstention_reason"``, ``"error_reason"`` and ``"details"`` (other policy-specific
    basis fields, copied verbatim).

    Fields the node did not log are ``None`` or empty; nothing is recomputed.
    """
    _, graph = _load(log, run_id, verify=verify)
    if node is not None:
        nid = _resolve_node(graph, node)
        decision = _decision(graph, nid)
        if decision is None:
            raise ViewError(f"node {nid!r} is not a merge node (no phi or merge block, no declared policy)")
        decisions = [decision]
    else:
        decisions = [d for d in (_decision(graph, n) for n in _ordered(graph)) if d is not None]
    return {"view": "decisions", "run_id": run_id, "decisions": decisions}


# ====================================================================== timeline
def _event_detail(event: Event) -> dict:
    p = event.payload
    t = event.type
    if t == EventType.RUN_STARTED:
        spec = p.get("counterfactual") if isinstance(p.get("counterfactual"), dict) else None
        detail = {"mode": p.get("mode"), "format": p.get("format"), "seeds": len(p.get("seeds", []) or [])}
        if spec is not None:
            detail["source_run_id"] = spec.get("source_run_id")
        return detail
    if t == EventType.RUN_COMPLETED:
        return {"status": p.get("status"), "terminal_id": p.get("terminal_id")}
    if t == EventType.RUN_ABORTED:
        return {"reason": _reason(p.get("error"))}
    if t == EventType.RUN_RESUMED:
        return {"at_seq": p.get("at_seq")}
    if t == EventType.NODE_CREATED:
        return {"kind": p.get("kind"), "inputs": list(p.get("inputs", []) or []), "creator": p.get("creator")}
    if t == EventType.JOIN_DECLARED:
        return {"key": p.get("key"), "kind": p.get("kind"), "join_keys": list(p.get("join_keys", []) or [])}
    if t == EventType.NODE_STARTED:
        return {"attempt": p.get("attempt"), "origin": p.get("origin")}
    if t == EventType.NODE_COMPLETED:
        return {"origin": p.get("origin"), "added": len(p.get("added", []) or [])}
    if t == EventType.NODE_FAILED:
        error = p.get("error") if isinstance(p.get("error"), dict) else {}
        return {"origin": p.get("origin"), "retry": p.get("retry", False), "error_type": error.get("type"),
                "reason": error.get("reason")}
    if t == EventType.NODE_REMOVED:
        return {"origin": p.get("origin"), "reason": p.get("reason")}
    if t in (EventType.ACTIVITY_RECORDED, EventType.ACTIVITY_REPLAYED, EventType.ACTIVITY_PINNED):
        detail = {"kind": p.get("kind"), "key": str(p.get("key"))[:12]}
        for name in ("cost", "source_cost", "effect", "source_run_id"):
            if p.get(name) is not None:
                detail[name] = p[name]
        return detail
    if t == EventType.INTERVENTION_BOUND:
        return {"op": p.get("op"), "target": p.get("target")}
    return {"payload_keys": sorted(p)}


def timeline(
    log: EventLog,
    run_id: str,
    *,
    node: str | None = None,
    types: Sequence[str] | None = None,
    verify: bool = True,
) -> dict:
    """The events of a chain in order, one short row each.

    Works for any chain, also one that is not a run (an experiment record, a manifest).
    ``node`` keeps only the events of that node id; ``types`` only the listed event
    types.  Returns ``{"view": "timeline", "run_id", "events", "total"}`` where
    ``total`` counts the chain's events before filtering and each event row is
    ``{"seq", "type", "node_id", "hash"`` (first 12 hex digits)``, "detail"}``.
    ``detail`` is a small summary by type (kind and inputs of a created node, attempt of
    a start, origin of a settlement, kind/cost of an activity, the op of a bound
    intervention, the payload's keys for other types); the full payload stays in the log.
    No wall-clock time is shown: the log records none.

    ``KeyError`` for an unknown chain, :class:`~jepadag.log.ChainError` for a broken one.
    """
    if not isinstance(log, EventLog):
        raise TypeError("log must be an EventLog")
    events = log.read(run_id)
    if not events:
        raise KeyError(f"unknown run {run_id!r}")
    if verify:
        verify_events(events, run_id)
    wanted = None if types is None else set(types)
    rows = [
        {"seq": e.seq, "type": e.type, "node_id": e.node_id, "hash": e.hash[:12], "detail": _event_detail(e)}
        for e in events
        if (node is None or e.node_id == node) and (wanted is None or e.type in wanted)
    ]
    return {"view": "timeline", "run_id": run_id, "events": rows, "total": len(events)}


# ====================================================================== formatters
def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    cells = [[("" if v is None else str(v)) for v in row] for row in rows]
    widths = [max([len(h)] + [len(r[i]) for r in cells]) for i, h in enumerate(headers)]
    lines = ["  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)).rstrip()]
    lines.append("  ".join("-" * w for w in widths))
    lines.extend("  ".join(v.ljust(widths[i]) for i, v in enumerate(r)).rstrip() for r in cells)
    return lines


def _pairs(mapping: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in mapping.items()) or "-"


def _num(value: Any) -> str:
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def format_catalog(data: Mapping[str, Any]) -> str:
    """Text of :func:`catalog`: one line per chain."""
    rows = [
        [c["run_id"], c["kind"], c.get("status", "-"), c["events"], c.get("nodes"),
         "" if c.get("billed_cost") is None else _num(c["billed_cost"]), c.get("source_run_id"),
         "ok" if c["chain_ok"] else "BROKEN", str(c["digest"])[:12]]
        for c in data["chains"]
    ]
    return "\n".join(_table(["chain", "kind", "status", "events", "nodes", "billed", "source", "chain", "digest"], rows))


def format_summary(data: Mapping[str, Any]) -> str:
    """Text of :func:`run_summary`."""
    verify = data["verify"]
    verdict = "not applicable" if verify["ok"] is None else ("ok" if verify["ok"] else "FAILED")
    lines = [
        f"run        {data['run_id']}",
        f"mode       {data['mode']}  (format {data['format']}, written by {data['version']})",
        f"status     {data['status']}" + (f"  (abort reason: {data['abort_reason']})" if data["abort_reason"] else "")
        + (f"  (resumed {data['resumes']}x)" if data["resumes"] else ""),
        f"terminal   {data['terminal_id']}",
        f"events     {data['events']}  digest {data['digest'][:16]}...  chain "
        + ("ok" if data["chain_ok"] else f"BROKEN: {data['chain_problem']}"),
        f"verify     {verdict}",
    ]
    lines.extend(f"           - {p}" for p in verify["problems"])
    lines.append(f"nodes      {data['nodes']}  by state: {_pairs(data['nodes_by_state'])}")
    lines.append(f"           by kind: {_pairs(data['nodes_by_kind'])}")
    calls = data["calls"]
    lines.append(
        f"calls      executor {calls['executor']} (pinned replays {calls['pinned_executions']}); "
        f"activities fresh {calls['fresh']}, replayed {calls['replayed']}, pinned {calls['pinned']}"
    )
    lines.append(f"cost       billed {_num(data['cost']['billed'])}  world {_num(data['cost']['world'])}")
    for kind, row in data["activities_by_kind"].items():
        lines.append(f"           {kind}: recorded {row['recorded']}, pinned {row['pinned']}, cost {_num(row['cost'])}")
    cf = data["counterfactual"]
    if cf is not None:
        lines.append(f"source     {cf['source_run_id']}  cone {cf['cone_size']} node(s), affected {cf['affected']}")
        for record in cf["interventions"]:
            lines.append(f"           {record.get('op')} -> {record.get('bound_ids')} [{record.get('status')}]")
    return "\n".join(lines)


def format_node_table(data: Mapping[str, Any]) -> str:
    """Text of :func:`node_table`: an aligned table."""
    rows = [
        [r["id"], r["kind"], r["state"], r["origin"], r["attempts"], r["fresh_calls"], r["replayed_calls"],
         r["pinned_activities"], _num(r["cost"]), ",".join(r["inputs"]) or "-",
         ",".join(r["interventions"]) or (r["error_reason"] or "")]
        for r in data["rows"]
    ]
    headers = ["node", "kind", "state", "origin", "att", "fresh", "replay", "pinned", "cost", "inputs", "note"]
    return "\n".join([f"run {data['run_id']}"] + _table(headers, rows))


def format_graph(data: Mapping[str, Any]) -> str:
    """Text of :func:`graph_view`: one block per generation, each node with its state and
    the nodes it reads (``<-``) or was created by (``created by``).  ``*`` marks the
    terminal node and ``~`` a node of the logged counterfactual cone."""
    cone = set(data["cone"])
    lines = [f"run {data['run_id']}  [{data['status']}]"]
    for layer in data["layers"]:
        lines.append(f"generation {layer['generation']}")
        for n in layer["nodes"]:
            mark = ("*" if n["id"] == data["terminal_id"] else " ") + ("~" if n["id"] in cone else " ")
            line = f" {mark} {n['id']}  [{n['kind']}]  {n['state']}"
            if n["inputs"]:
                line += "  <- " + ", ".join(n["inputs"])
            if n["creator"] is not None:
                line += f"  created by {n['creator']}"
            lines.append(line)
    for join in data["pending_joins"]:
        lines.append(f"pending join {join['key']} [{join['kind']}] over {', '.join(join['join_keys'])}")
    return "\n".join(lines)


def format_lineage(data: Mapping[str, Any]) -> str:
    """Text of :func:`node_lineage`: the node, then its ancestors indented by distance."""
    n = data["node"]
    lines = [
        f"node       {n['id']}  [{n['kind']}]  {n['state']}  origin {n['origin']}",
        f"run        {data['run_id']}",
        f"lineage    " + ", ".join(f"{g['id']} ({g['state']})" for g in data["generations"]),
        f"inputs     {', '.join(n['inputs']) or '-'}" + (f"  created by {n['creator']}" if n["creator"] else ""),
        f"calls      attempts {n['attempts']}, fresh {n['fresh_calls']}, replayed {n['replayed_calls']}, "
        f"pinned {n['pinned_activities']}, cost {_num(n['cost'])}",
    ]
    cf = data["counterfactual"]
    if cf is not None:
        ops = ", ".join(str(p.get("op")) for p in cf["interventions"]) or "none"
        lines.append(f"source     {cf['source_run_id']}  in cone: {cf['in_cone']}  interventions: {ops}")
    lines.append(f"ancestors  {len(data['ancestors'])}")
    for a in data["ancestors"]:
        lines.append(f"  {'  ' * (a['depth'] - 1)}{a['id']}  [{a['kind']}]  {a['state']}  (via {a['via']})")
    lines.append(f"consumers  {', '.join(data['consumers']) or '-'}")
    lines.append(f"descendants {', '.join(data['descendants']) or '-'}")
    for act in data["activities"]:
        lines.append(f"activity   {act['kind']}  {act['origin']}  cost {_num(act['cost'])}  key {act['key'][:12]}")
    return "\n".join(lines)


def format_diff(data: Mapping[str, Any], *, all_nodes: bool = False) -> str:
    """Text of :func:`run_diff`.  Only nodes whose ``why`` is not ``"same"`` are listed
    unless ``all_nodes`` is True."""
    lines = [
        f"a          {data['run_a']}  [{data['status']['a']}]  digest {data['digest_a'][:16]}...",
        f"b          {data['run_b']}  [{data['status']['b']}]  digest {data['digest_b'][:16]}...",
        f"relation   {data['relation']}" + ("  (identical chains)" if data["identical"] else ""),
        f"terminal   a {data['terminal']['a']}, b {data['terminal']['b']}: "
        + ("same output" if data["terminal"]["same_output"] else "different output"),
        f"cost       a billed {_num(data['cost']['billed_a'])} ({data['cost']['fresh_calls_a']} fresh), "
        f"b billed {_num(data['cost']['billed_b'])} ({data['cost']['fresh_calls_b']} fresh)",
        f"nodes      {_pairs(data['counts'])}",
    ]
    rows = [
        [r["id"], r["why"], ",".join(r["differs"]) or "-", r["state_a"], r["state_b"], r["origin_a"], r["origin_b"],
         ",".join(r["interventions"])]
        for r in data["nodes"] if all_nodes or r["why"] != "same"
    ]
    if rows:
        lines.extend(_table(["node", "why", "differs", "state a", "state b", "origin a", "origin b", "interventions"],
                            rows))
    return "\n".join(lines)


def format_decisions(data: Mapping[str, Any]) -> str:
    """Text of :func:`merge_decisions`: per merge node the policy, the candidate table and
    the outcome."""
    lines = [f"run {data['run_id']}: {len(data['decisions'])} merge node(s)"]
    for d in data["decisions"]:
        lines.append("")
        lines.append(f"{d['node']}  [{d['family']}: {d['policy']}]  outcome {d['outcome']}")
        lines.append(f"  tie-break rule {d['tie_break']}; used: {'yes' if d['tie_break_used'] else 'no'}")
        rows = [
            [("> " if c["chosen"] else "  ") + c["id"], "valid" if c["valid"] else f"excluded: {c['excluded']}",
             c["answer"], "" if c["energy"] is None else _num(c["energy"])]
            for c in d["candidates"]
        ]
        lines.extend("  " + line for line in _table(["candidate", "validity", "answer", "energy"], rows))
        if d["votes"] is not None:
            lines.append("  votes: " + _pairs(d["votes"]))
        if d["outcome"] == "selected":
            if d["winner"] is not None:
                lines.append(f"  winner: {d['winner']!r} from {', '.join(d['chosen'])}")
            else:
                lines.append(f"  chosen: {', '.join(d['chosen']) or '-'}")
        elif d["outcome"] == "abstained":
            lines.append(f"  abstained: {d['abstention_reason']}")
        else:
            lines.append(f"  no decision: node is {d['outcome']}"
                         + (f" ({d['error_reason']})" if d["error_reason"] else ""))
        if d["tied_answers"] or d["tied_ids"]:
            lines.append(f"  tied: answers {d['tied_answers']}, candidates {d['tied_ids']}")
        if d["details"]:
            lines.append("  details: " + _pairs(d["details"]))
    return "\n".join(lines)


def format_timeline(data: Mapping[str, Any]) -> str:
    """Text of :func:`timeline`: one line per event."""
    lines = [f"run {data['run_id']}: {len(data['events'])} of {data['total']} event(s)"]
    for e in data["events"]:
        lines.append(f"{e['seq']:>5}  {e['hash']}  {e['type']:<19} {e['node_id'] or '-':<16} {_pairs(e['detail'])}")
    return "\n".join(lines)


_FORMATTERS = {
    "catalog": format_catalog,
    "summary": format_summary,
    "nodes": format_node_table,
    "graph": format_graph,
    "lineage": format_lineage,
    "diff": format_diff,
    "decisions": format_decisions,
    "timeline": format_timeline,
}


def format_view(data: Mapping[str, Any]) -> str:
    """Format any view of this module as text, choosing the formatter by ``data["view"]``.
    Raises :class:`ViewError` for data that is not a view."""
    name = data.get("view") if isinstance(data, Mapping) else None
    if name not in _FORMATTERS:
        raise ViewError(f"not a view: 'view' is {name!r}, expected one of {sorted(_FORMATTERS)}")
    return _FORMATTERS[name](data)

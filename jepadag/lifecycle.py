"""Run lifecycle: resuming an unfinished run (:func:`resume_run`).

A run that was cut short -- the process died, or an executor was interrupted
(``KeyboardInterrupt``/``SystemExit``, which the runner records as ``RUN_ABORTED`` with
error reason ``"interrupted"``) -- is continued *in place*: the same run id, the same hash
chain, with a ``RUN_RESUMED`` event marking the seam.  Because the runner writes activity
events through to the log before an executor sees their result
(:mod:`jepadag.activities`, "Write-through"), the attempt that is re-issued for an
interrupted node replays every sub-step that had finished from the node's store at cost 0
and calls an activity function only for the unfinished ones.

Standard library only; builds on runner-private entry points of :mod:`jepadag.runner`
(``_Session.attach``, ``Runner._drive``, ``Runner._complete``) without modifying them.
This module is not imported by ``jepadag/__init__.py``: use ``from jepadag.lifecycle
import resume_run``.
"""

from __future__ import annotations

from typing import Any

from ._version import LOG_FORMAT
from .canonical import as_tree, dumps_tree
from .graph import Graph, JoinSpec, NodeSpec, NodeState, spec_from_dict
from .log import Event, EventType, verify_events
from .runner import ConfigurationError, Runner, RunResult, _Session

__all__ = ["ResumeError", "resume_run"]


class ResumeError(ValueError):
    """The run cannot be resumed: it is unknown, already closed, not a plain run, or its
    log does not match what the runner would have written."""


def _same(a: Any, b: Any) -> bool:
    return dumps_tree(as_tree(a)) == dumps_tree(as_tree(b))


def _fold_with_pending(
    events: list[Event], seeds: list[NodeSpec | JoinSpec]
) -> tuple[Graph, list[tuple[str, str | None, dict]]]:
    """Fold ``events`` and return the graph together with the creation actions of the one
    batch the log ends in the middle of (empty when every batch is complete).

    A batch is what the runner emits contiguously for the seed specs (after
    ``RUN_STARTED``) or for the nodes a completed node added (after its
    ``NODE_COMPLETED``).  Each is recomputed with :meth:`Graph.plan_batch` against the fold
    prefix at which it was issued and compared, event by event, with what the log holds
    (``RUN_ABORTED``/``RUN_RESUMED``/``ext:`` events may interleave).  A logged event that
    differs from the recomputed action raises :class:`ResumeError`.
    """
    graph = Graph()
    expected: list[tuple[str, str | None, dict]] = []
    for e in events:
        if e.type in (EventType.RUN_ABORTED, EventType.RUN_RESUMED) or e.type.startswith(EventType.EXT_PREFIX):
            graph.apply(e)
            continue
        if expected:
            typ, nid, payload = expected[0]
            if e.type != typ or e.node_id != nid or dumps_tree(e.payload) != dumps_tree(as_tree(payload)):
                raise ResumeError(
                    f"event #{e.seq} ({e.type} {e.node_id}) is not the creation action the runner "
                    f"would have issued there ({typ} {nid}); the log was not written by this runner"
                )
            expected.pop(0)
            graph.apply(e)
            continue
        graph.apply(e)
        if e.type == EventType.RUN_STARTED:
            expected = list(graph.plan_batch(seeds, None))
        elif e.type == EventType.NODE_COMPLETED and e.payload.get("added"):
            specs = [spec_from_dict(d) for d in e.payload["added"]]
            expected = list(graph.plan_batch(specs, e.node_id))
    return graph, expected


def resume_run(runner: Runner, run_id: str) -> RunResult:
    """Continue the unfinished run ``run_id`` of ``runner.log`` to completion.

    Preconditions (nothing is written unless all hold):

    * the run exists (:class:`ResumeError`) and its hash chain verifies
      (:class:`~jepadag.log.ChainError`, a ``ValueError``);
    * it is open (no closing event) or was aborted with error reason ``"interrupted"``;
      a completed run and a run aborted for another reason raise :class:`ResumeError`;
    * it is a plain run (``mode == "run"``).  A counterfactual is not resumed -- its
      replacement executors and effect handlers are not in the log -- re-issue it instead;
    * it declares the log format this version writes;
    * the creation events in the log are the ones this runner would have issued
      (:class:`ResumeError` otherwise);
    * the runner matches the run: its ``run_seed`` and ``max_retries`` equal the logged
      ones, its effect table and declared executor descriptors equal the logged ones, and
      its registry has an executor for the kind of every unsettled or not yet created
      node (:class:`~jepadag.runner.ConfigurationError`).  Executors without a
      ``describe()`` descriptor are not identified: resuming with a different executor
      under the same kind is not detected.

    Procedure.  The events are folded; ``RUN_RESUMED {"at_seq": n}`` is appended (``n`` =
    number of events before it; it re-opens an interrupted run); every node left
    ``running`` gets ``NODE_FAILED {attempt, error: {type: "Interrupted", reason:
    "interrupted"}, terminal: False, retry: True, origin: "executed"}``; deterministic
    creation actions the interruption cut short are re-issued (the rest of the seed batch
    or of a completed node's added nodes, and the fail-closed settlement of a join that
    materialized with missing keys); then the runner drives the run to quiescence, closes
    it with ``RUN_COMPLETED`` and performs its usual strict replay verification.  An
    interrupt during the resumed part closes the run with ``RUN_ABORTED`` (reason
    ``"interrupted"``) again, and it can be resumed again.

    What is guaranteed.

    * Activities recorded before the interruption are never called again: the re-issued
      attempt finds them in the node's store (``ACTIVITY_REPLAYED``, cost 0).  An activity
      whose function had finished but whose event had not reached the log is called again
      (the write-through window of one activity).  An executor that puts ``ctx.attempt``
      into its requests issues different requests on the re-issued attempt, which are
      fresh calls.
    * If every executor is a function of its inputs, params, activity results and
      :meth:`~jepadag.activities.Context.rng` streams only, does not read
      ``ctx.attempt``, and every activity function is a deterministic function of its
      request, then the resumed run has the same nodes, node states and node outputs as an
      uninterrupted run.  The chain digest, the structural hash (attempt counts, the resume
      count) and the activity counters differ: the log shows the interruption.
    * An interruption consumes an attempt number.  The re-issued attempt always runs, even
      when the interrupted attempt was the node's last allowed one (``max_retries``): such
      a node gets one more attempt, and a failure of that attempt is final.

    Returns the :class:`~jepadag.runner.RunResult` of the completed run.
    """
    if not isinstance(runner, Runner):
        raise TypeError("runner must be a jepadag.runner.Runner")
    if not isinstance(run_id, str) or not run_id:
        raise ResumeError("run_id must be a non-empty str")
    events = runner.log.read(run_id)
    if not events:
        raise ResumeError(f"unknown run {run_id!r}")
    digest = verify_events(events, run_id)
    first = events[0]
    info = first.payload if first.type == EventType.RUN_STARTED and isinstance(first.payload, dict) else None
    if info is None:
        raise ResumeError(f"run {run_id!r} does not begin with RUN_STARTED")
    if info.get("mode") != "run":
        raise ResumeError(
            f"run {run_id!r} has mode {info.get('mode')!r}; only plain runs are resumed "
            "(re-issue a counterfactual instead)"
        )
    if info.get("format") != LOG_FORMAT:
        raise ResumeError(
            f"run {run_id!r} declares log format {info.get('format')!r}; this version resumes {LOG_FORMAT!r}"
        )
    last = events[-1]
    if last.type == EventType.RUN_COMPLETED or any(e.type == EventType.RUN_COMPLETED for e in events):
        raise ResumeError(f"run {run_id!r} is completed; there is nothing to resume")
    if last.type == EventType.RUN_ABORTED:
        error = last.payload.get("error") if isinstance(last.payload, dict) else None
        reason = error.get("reason") if isinstance(error, dict) else None
        if reason != "interrupted":
            raise ResumeError(
                f"run {run_id!r} was aborted with reason {reason!r}; only an 'interrupted' run is resumed"
            )
    try:
        seeds = [spec_from_dict(d) for d in info.get("seeds", [])]
    except Exception as exc:
        raise ResumeError(f"run {run_id!r}: unreadable seed specs: {exc}") from exc
    if not seeds:
        raise ResumeError(f"run {run_id!r} logged no seed specs")
    graph, pending = _fold_with_pending(events, seeds)
    if graph.completion is not None or graph.aborted is not None and last.type != EventType.RUN_ABORTED:
        raise ResumeError(f"run {run_id!r} is closed")

    # ---- the runner must be the one the run was started with -----------------------
    if not _same(runner.run_seed, info.get("run_seed")):
        raise ConfigurationError(
            f"run {run_id!r} was started with run_seed {info.get('run_seed')!r}, the runner has "
            f"{runner.run_seed!r}"
        )
    if info.get("max_retries") != runner.max_retries:
        raise ConfigurationError(
            f"run {run_id!r} was started with max_retries={info.get('max_retries')!r}, the runner has "
            f"{runner.max_retries}"
        )
    if not _same(info.get("effects") or {}, runner.effects):
        raise ConfigurationError(f"run {run_id!r} logged a different activity effect table than the runner's")
    if not _same(info.get("executors") or {}, runner._executor_identities()):
        raise ConfigurationError(
            f"run {run_id!r} logged executor descriptors that the runner's registry does not declare"
        )
    kinds = {
        rec.kind for rec in graph.nodes.values() if rec.state in (NodeState.CREATED, NodeState.RUNNING)
    }
    kinds |= {payload["kind"] for _, _, payload in pending}
    kinds |= {join.kind for join in graph.joins.values() if join.node_id is None}
    missing = sorted(k for k in kinds if k not in runner.registry)
    if missing:
        raise ConfigurationError(f"no executor registered for kinds {missing} of run {run_id!r}")

    # ---- continue ----------------------------------------------------------------
    session = _Session.attach(runner.log, run_id, as_tree(info.get("run_seed")), graph, len(events), digest)
    session.emit(EventType.RUN_RESUMED, None, {"at_seq": len(events)})
    with runner._aborting(session):
        for nid in sorted(graph.nodes, key=graph.natural_key):
            rec = graph.nodes[nid]
            if rec.state != NodeState.RUNNING:
                continue
            attempt = rec.last_attempt if rec.last_attempt is not None else rec.attempts
            session.emit(
                EventType.NODE_FAILED,
                nid,
                {
                    "attempt": attempt,
                    "error": {
                        "type": "Interrupted",
                        "message": f"attempt {attempt} was interrupted; re-issued by resume_run",
                        "reason": "interrupted",
                    },
                    "terminal": False,
                    "retry": True,
                    "origin": "executed",
                },
            )
        for typ, nid, payload in pending:
            session.emit(typ, nid, payload)
        for nid in sorted(graph.nodes, key=graph.natural_key):
            rec = graph.nodes[nid]
            lost = rec.join.get("missing") if isinstance(rec.join, dict) else None
            if lost and not rec.allow_failed_inputs and rec.state == NodeState.CREATED and rec.attempts == 0:
                session.emit(
                    EventType.NODE_FAILED,
                    nid,
                    {
                        "attempt": 0,
                        "error": {
                            "type": "JoinError",
                            "message": f"join keys without any node: {lost}",
                            "reason": "missing_inputs",
                        },
                        "terminal": True,
                        "retry": False,
                        "origin": "runner",
                    },
                )
        runner._drive(session)
    return runner._complete(session, info.get("terminal"))

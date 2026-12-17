"""Resuming unfinished runs (:func:`jepadag.lifecycle.resume_run`): exhaustive truncation
of a refinement run, a real ``KeyboardInterrupt``, repeated interruptions, and the
fail-closed preconditions."""

from __future__ import annotations

from collections import Counter

import pytest

from jepadag.graph import Graph, JoinSpec, NodeSpec
from jepadag.lifecycle import ResumeError, resume_run
from jepadag.log import ChainError, EventType, MemoryLog, SQLiteLog
from jepadag.runner import ConfigurationError, ExecutionResult, Runner, load_run, verify_run

RUN = "refine"


class Workload:
    """A refinement run: two multi-activity drafts (one fails its first attempt after two
    billed steps), a critic that adds a revision and a late join, a fan-in join and a join
    with a missing key.  ``calls`` counts every activity function call by (node, step);
    ``interrupt_at`` raises ``KeyboardInterrupt`` inside the named activity, once."""

    def __init__(self, interrupt_at=None):
        self.calls: Counter = Counter()
        self.interrupt_at = interrupt_at

    def _step(self, ctx, i):
        key = (ctx.node_id, i)

        def fn():
            if self.interrupt_at == key:
                self.interrupt_at = None
                raise KeyboardInterrupt
            self.calls[key] += 1
            return len(ctx.node_id) * 10 + i

        return ctx.record("step", {"i": i}, fn, cost=1.0)

    def draft(self, ctx):
        total = self._step(ctx, 0) + self._step(ctx, 1)
        if ctx.params.get("flaky") and ctx.attempt == 1:
            raise RuntimeError("transient")
        total += self._step(ctx, 2)
        base = sum(v["text"] for v in ctx.inputs.values() if "text" in v)
        return {"text": total + base + ctx.rng("jitter").randrange(1000)}

    def critic(self, ctx):
        note = self._step(ctx, 0)
        return ExecutionResult(
            {"note": note},
            (
                NodeSpec("a", "draft", inputs=("critic",), params={"rev": 1}),
                NodeSpec("extra", "draft", inputs=("a",)),
                JoinSpec("late", "merge", ("extra", "b")),
            ),
        )

    def merge(self, ctx):
        self._step(ctx, 0)
        return {"merged": sorted(ctx.inputs), "sum": sum(v.get("text", 0) for v in ctx.inputs.values())}

    def runner(self, log, **kw):
        registry = {"draft": self.draft, "critic": self.critic, "merge": self.merge}
        return Runner(log, registry, **{"max_retries": 1, "run_seed": 11, **kw})


SPECS = [
    NodeSpec("a", "draft"),
    NodeSpec("b", "draft", params={"flaky": True}),
    NodeSpec("critic", "critic", inputs=("a",)),
    JoinSpec("merge", "merge", ("a", "b", "late")),
    JoinSpec("orphan", "merge", ("a", "nowhere")),
]


def full_run(log=None):
    work = Workload()
    log = MemoryLog() if log is None else log
    result = work.runner(log).run(SPECS, RUN, terminal="merge")
    return work, log, result


def copy_prefix(events, k, log=None):
    log = MemoryLog() if log is None else log
    for e in events[:k]:
        stored = log.append(e.run_id, e.type, e.node_id, e.payload)
        assert stored.hash == e.hash
    return log


def states(graph):
    return {n: graph.state_of(n) for n in graph.nodes}


def test_the_reference_run_has_a_join_retries_and_multi_activity_nodes():
    work, log, result = full_run()
    assert set(result.graph.nodes) == {
        "a.g0", "b.g0", "critic.g1", "a.g2", "extra.g3", "late.g4", "merge.g5", "orphan.g3",
    }
    assert result.status == "partial" and result.graph.state_of("orphan.g3") == "failed"
    assert result.terminal_id == "merge.g5" and result.terminal_output["merged"] == ["a.g2", "b.g0", "late.g4"]
    assert result.graph.nodes["b.g0"].attempts == 2 and result.calls.replayed["b.g0"] == 2
    assert all(n == 1 for n in work.calls.values()) and len(work.calls) == 15


def test_resume_after_every_truncation_point_completes_without_rebilling():
    work, log, reference = full_run()
    events = log.read(RUN)
    assert events[-1].type == EventType.RUN_COMPLETED
    all_activities = set(work.calls)
    for k in range(1, len(events)):
        prefix_log = copy_prefix(events, k)
        recorded = {(e.node_id, e.payload["request"]["i"]) for e in events[:k]
                    if e.type == EventType.ACTIVITY_RECORDED}
        resumed = Workload()
        result = resume_run(resumed.runner(prefix_log), RUN)
        where = f"truncated after {k} events ({events[k - 1].type} {events[k - 1].node_id})"
        assert result.status == reference.status and result.replay.ok, where
        assert verify_run(prefix_log, RUN, strict=True).ok, where
        assert set(result.graph.nodes) == set(reference.graph.nodes), where
        assert states(result.graph) == states(reference.graph), where
        assert result.outputs == reference.outputs, where
        assert result.terminal_id == reference.terminal_id, where
        # every activity ran exactly once across the original prefix and the resume
        assert set(resumed.calls) == all_activities - recorded, where
        assert all(n == 1 for n in resumed.calls.values()), where
        assert result.graph.billed_cost() == reference.graph.billed_cost() == 15.0, where
        # the seam is in the log, exactly once, right after the prefix
        stored = prefix_log.read(RUN)
        assert stored[k].type == EventType.RUN_RESUMED and stored[k].payload == {"at_seq": k}, where
        assert [e.type for e in stored].count(EventType.RUN_RESUMED) == 1 and result.graph.resumes == 1
        assert [(e.type, e.node_id, e.payload) for e in stored[:k]] == [
            (e.type, e.node_id, e.payload) for e in events[:k]
        ]
        assert result.digest != reference.digest
        with pytest.raises(ResumeError, match="completed"):
            resume_run(resumed.runner(prefix_log), RUN)


def test_an_interrupted_attempt_is_failed_with_retry_and_replays_its_finished_steps():
    _, log, reference = full_run()
    events = log.read(RUN)
    # cut inside b.g0's second attempt, after it replayed its two recorded steps
    k = next(i for i, e in enumerate(events)
             if e.type == EventType.NODE_STARTED and e.node_id == "b.g0" and e.payload["attempt"] == 2) + 3
    assert [e.type for e in events[k - 2:k]] == [EventType.ACTIVITY_REPLAYED] * 2
    prefix_log = copy_prefix(events, k)
    assert load_run(prefix_log, RUN, require_closed=False).state_of("b.g0") == "running"
    resumed = Workload()
    result = resume_run(resumed.runner(prefix_log), RUN)
    tail = prefix_log.read(RUN)[k:]
    assert tail[0].type == EventType.RUN_RESUMED
    assert (tail[1].type, tail[1].node_id) == (EventType.NODE_FAILED, "b.g0")
    assert tail[1].payload == {
        "attempt": 2,
        "error": {"type": "Interrupted", "message": "attempt 2 was interrupted; re-issued by resume_run",
                  "reason": "interrupted"},
        "terminal": False, "retry": True, "origin": "executed",
    }
    # the interrupted attempt was b's last allowed one (max_retries=1): it gets one more
    assert tail[2].type == EventType.NODE_STARTED and tail[2].payload["attempt"] == 3
    assert result.graph.nodes["b.g0"].attempts == 3 and result.graph.state_of("b.g0") == "completed"
    assert resumed.calls[("b.g0", 0)] == 0 and resumed.calls[("b.g0", 1)] == 0 and resumed.calls[("b.g0", 2)] == 1
    assert result.outputs == reference.outputs


def test_cut_short_creation_batches_and_join_settlements_are_reissued():
    _, log, reference = full_run()
    events = log.read(RUN)
    types = [(e.type, e.node_id) for e in events]
    # (1) in the middle of the seed batch
    assert [t for t, _ in types[1:6]] == [EventType.NODE_CREATED] * 3 + [EventType.JOIN_DECLARED] * 2
    for k in (1, 2, 4, 5):
        prefix_log = copy_prefix(events, k)
        resume_run(Workload().runner(prefix_log), RUN)
        stored = prefix_log.read(RUN)
        reissued = stored[k + 1:k + 1 + (6 - k)]
        assert [(e.type, e.node_id, e.payload) for e in reissued] == [
            (e.type, e.node_id, e.payload) for e in events[k:6]
        ]
    # (2) in the middle of the nodes the critic added
    done = types.index((EventType.NODE_COMPLETED, "critic.g1"))
    assert types[done + 1:done + 4] == [
        (EventType.NODE_CREATED, "a.g2"), (EventType.NODE_CREATED, "extra.g3"), (EventType.JOIN_DECLARED, "critic.g1"),
    ]
    for k in (done + 1, done + 2, done + 3):
        prefix_log = copy_prefix(events, k)
        result = resume_run(Workload().runner(prefix_log), RUN)
        stored = prefix_log.read(RUN)
        assert [(e.type, e.node_id, e.payload) for e in stored[k + 1:done + 5]] == [
            (e.type, e.node_id, e.payload) for e in events[k:done + 4]
        ]
        assert result.outputs == reference.outputs and "late" in result.graph.joins
    # (3) between a fail-closed join's creation and its settlement
    made = types.index((EventType.NODE_CREATED, "orphan.g3"))
    assert types[made + 1] == (EventType.NODE_FAILED, "orphan.g3")
    prefix_log = copy_prefix(events, made + 1)
    resumed = Workload()
    result = resume_run(resumed.runner(prefix_log), RUN)
    stored = prefix_log.read(RUN)
    assert (stored[made + 2].type, stored[made + 2].node_id) == (EventType.NODE_FAILED, "orphan.g3")
    assert stored[made + 2].payload == events[made + 1].payload
    assert result.graph.nodes["orphan.g3"].attempts == 0 and ("orphan.g3", 0) not in resumed.calls


def interrupted_run(at, log=None):
    work = Workload(interrupt_at=at)
    log = MemoryLog() if log is None else log
    runner = work.runner(log)
    with pytest.raises(KeyboardInterrupt):
        runner.run(SPECS, RUN, terminal="merge")
    return work, log, runner


def test_resume_after_a_real_keyboard_interrupt_makes_no_call_for_recorded_activities():
    _, _, reference = full_run()
    work, log, runner = interrupted_run(("a.g2", 2))
    events = log.read(RUN)
    assert events[-1].type == EventType.RUN_ABORTED and events[-1].payload["error"]["reason"] == "interrupted"
    recorded = {(e.node_id, e.payload["request"]["i"]) for e in events if e.type == EventType.ACTIVITY_RECORDED}
    assert {("a.g2", 0), ("a.g2", 1)} <= recorded and ("a.g2", 2) not in recorded  # written through
    before = Counter(work.calls)
    result = resume_run(runner, RUN)
    assert result.status == reference.status and verify_run(log, RUN, strict=True).ok
    assert result.outputs == reference.outputs and states(result.graph) == states(reference.graph)
    added = work.calls - before
    assert not set(added) & recorded  # zero additional calls for what was already recorded
    assert all(n == 1 for n in work.calls.values()) and set(work.calls) == set(full_run()[0].calls)
    assert result.calls.replayed["a.g2"] == 2 and result.graph.nodes["a.g2"].attempts == 2
    stored = log.read(RUN)
    seam = len(events)
    assert stored[seam].type == EventType.RUN_RESUMED and stored[seam - 1].type == EventType.RUN_ABORTED
    assert stored[seam + 1].payload["error"]["reason"] == "interrupted" and stored[seam + 1].node_id == "a.g2"
    assert result.graph.aborted is None and result.graph.resumes == 1


def test_a_run_can_be_interrupted_and_resumed_repeatedly():
    _, _, reference = full_run()
    work, log, runner = interrupted_run(("a.g0", 1))
    work.interrupt_at = ("b.g0", 2)
    with pytest.raises(KeyboardInterrupt):
        resume_run(runner, RUN)
    assert log.read(RUN)[-1].type == EventType.RUN_ABORTED
    work.interrupt_at = ("merge.g5", 0)
    with pytest.raises(KeyboardInterrupt):
        resume_run(runner, RUN)
    result = resume_run(runner, RUN)
    assert result.graph.resumes == 3 and result.outputs == reference.outputs
    assert all(n == 1 for n in work.calls.values()) and len(work.calls) == 15
    assert verify_run(log, RUN, strict=True).ok
    # a cut in the middle of a batch that an earlier resume had re-issued in part
    events = log.read(RUN)
    again = copy_prefix(events, 3)
    with pytest.raises(KeyboardInterrupt):
        resume_run(Workload(interrupt_at=("a.g0", 0)).runner(again), RUN)
    assert [e.type for e in again.read(RUN)[3:5]] == [EventType.RUN_RESUMED, EventType.NODE_CREATED]
    final = resume_run(Workload().runner(again), RUN)
    assert final.outputs == reference.outputs and final.graph.resumes == 2


def test_resume_works_on_a_sqlite_log(tmp_path):
    _, _, reference = full_run()
    path = str(tmp_path / "runs.sqlite")
    with SQLiteLog(path) as log:
        interrupted_run(("extra.g3", 1), log)
    with SQLiteLog(path) as log:  # a new process: nothing but the file survives
        work = Workload()
        result = resume_run(work.runner(log), RUN)
        assert result.outputs == reference.outputs and verify_run(log, RUN, strict=True).ok
        assert ("extra.g3", 0) not in work.calls and work.calls[("extra.g3", 1)] == 1


# ------------------------------------------------------------------ preconditions


def test_resume_refuses_what_it_must_and_writes_nothing():
    work, log, result = full_run()
    runner = work.runner(log)

    def unchanged(target_log, run_id, fn, exc, match=None):
        before = [e.hash for e in target_log.read(run_id)]
        with pytest.raises(exc, match=match):
            fn()
        assert [e.hash for e in target_log.read(run_id)] == before

    unchanged(log, RUN, lambda: resume_run(runner, RUN), ResumeError, "completed")
    unchanged(log, "nope", lambda: resume_run(runner, "nope"), ResumeError, "unknown run")
    with pytest.raises(TypeError):
        resume_run(object(), RUN)

    # an abort for another reason is final
    aborted_log = copy_prefix(log.read(RUN), 6)
    aborted_log.append(RUN, EventType.RUN_ABORTED, None, {"error": {"type": "X", "message": "", "reason": "failed"}})
    unchanged(aborted_log, RUN, lambda: resume_run(work.runner(aborted_log), RUN), ResumeError, "only an 'interrupted'")

    # a counterfactual is re-issued, not resumed
    cf = runner.counterfactual(RUN, resample=("a.g0",), pinned_mode="copy")
    cut = copy_prefix(log.read(cf.run_id), 5)
    unchanged(cut, cf.run_id, lambda: resume_run(work.runner(cut), cf.run_id), ResumeError, "only plain runs")

    # a tampered chain
    events = log.read(RUN)
    tampered = copy_prefix(events, 9)
    row = tampered._rows[RUN][4]
    tampered._rows[RUN][4] = row[:3] + (row[3].replace("merge", "mErge", 1),) + row[4:]
    with pytest.raises(ChainError):
        resume_run(work.runner(tampered), RUN)
    assert len(tampered.read(RUN)) == 9

    # a runner that is not the one the run was started with
    open_log = copy_prefix(events, 9)
    unchanged(open_log, RUN, lambda: resume_run(work.runner(open_log, run_seed=12), RUN), ConfigurationError, "run_seed")
    unchanged(open_log, RUN, lambda: resume_run(work.runner(open_log, max_retries=2), RUN),
              ConfigurationError, "max_retries")
    unchanged(open_log, RUN, lambda: resume_run(work.runner(open_log, effects={"step": "pure"}), RUN),
              ConfigurationError, "effect table")
    partial = Runner(open_log, {"draft": work.draft, "critic": work.critic}, max_retries=1, run_seed=11)
    unchanged(open_log, RUN, lambda: resume_run(partial, RUN), ConfigurationError, "merge")

    class Described:
        def __call__(self, ctx):
            return work.merge(ctx)

        def describe(self):
            return {"name": "merge", "version": 2}

    described = Runner(open_log, {"draft": work.draft, "critic": work.critic, "merge": Described()},
                       max_retries=1, run_seed=11)
    unchanged(open_log, RUN, lambda: resume_run(described, RUN), ConfigurationError, "descriptors")

    # a log this runner did not write: the seed batch does not match the logged seeds
    forged = MemoryLog()
    forged.append(RUN, events[0].type, None, events[0].payload)
    forged.append(RUN, events[2].type, events[2].node_id, events[2].payload)  # b before a
    unchanged(forged, RUN, lambda: resume_run(work.runner(forged), RUN), ResumeError, "creation action")
    headless = MemoryLog()
    headless.append(RUN, "ext:note", None, {})
    unchanged(headless, RUN, lambda: resume_run(work.runner(headless), RUN), ResumeError, "RUN_STARTED")
    # after all those refusals the good prefix still resumes
    assert resume_run(work.runner(open_log), RUN).outputs == result.outputs


def test_a_failure_while_resuming_is_recorded_like_in_a_run():
    """An executor error during the resumed part is a node failure (retried), as in a run."""
    _, log, reference = full_run()
    events = log.read(RUN)
    k = next(i for i, e in enumerate(events) if e.type == EventType.NODE_STARTED and e.node_id == "a.g0") + 1
    prefix_log = copy_prefix(events, k)
    work = Workload()
    fails = {"n": 0}
    original = work.draft

    def draft(ctx):
        if ctx.node_id == "a.g0" and fails["n"] == 0:
            fails["n"] = 1
            raise RuntimeError("still down")
        return original(ctx)

    runner = Runner(prefix_log, {"draft": draft, "critic": work.critic, "merge": work.merge},
                    max_retries=1, run_seed=11)
    result = resume_run(runner, RUN)
    # attempt 1 interrupted, attempt 2 failed for good (2 > max_retries): fail-closed downstream
    assert result.graph.state_of("a.g0") == "failed" and result.graph.nodes["a.g0"].attempts == 2
    assert result.graph.state_of("critic.g1") == "blocked" and result.status == "partial"
    assert verify_run(prefix_log, RUN, strict=True).ok
    assert isinstance(Graph.replay(prefix_log.read(RUN)), Graph) and reference.status == "partial"

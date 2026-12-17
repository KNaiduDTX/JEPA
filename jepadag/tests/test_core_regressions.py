"""Regression tests for defects found by adversarial review of the CORE modules.

Each test names the invariant it protects:

* J4/J5 -- a counterfactual replays a non-descendant that succeeded on a retry with the
  attempt number it settled on (``ctx.attempt``-keyed requests replay exactly);
* J4/J8 -- ``reuse_unchanged`` reproduces descendants whose inputs did not change from
  their own pins, so per-node variance is not polluted by stochastic descendants;
* J7 -- a blocked input reports the root cause's reason (e.g. ``"removed"``);
* J1/J3 -- oversized ints and forged codec envelopes are refused at encode time and make
  the node's attempt fail instead of aborting the run;
* J0 -- tail truncation is caught by an expected digest and by ``load_run``;
* J8 -- the default fingerprint never depends on whether torch was imported;
* J5 -- a non-strict run whose verification failed reports what the executors produced.
"""

from __future__ import annotations

import sqlite3
import sys
import types
from fractions import Fraction

import pytest

from jepadag.activities import Context
from jepadag.canonical import (
    MAX_INT_DIGITS,
    SerializationError,
    canonical_dumps,
    decode,
    dumps_tree,
    to_canonical,
    validate_tree,
)
from jepadag.determinism import fingerprint
from jepadag.graph import NodeSpec
from jepadag.log import (
    GENESIS_HASH,
    ChainError,
    Event,
    EventType,
    MemoryLog,
    SQLiteLog,
    compute_event_hash,
    verify_events,
)
from jepadag.runner import (
    CounterfactualViolation,
    Runner,
    TerminalError,
    load_run,
    verify_run,
)
from jepadag.variance import node_flip_rate

from ._core_fixtures import count_events, events_of


# =================================================================== J4/J5: settled attempt


class AttemptKeyed:
    """The documented pattern: ``ctx.attempt`` in the request draws a fresh sample on retry.
    Attempt 1 returns unparseable text (the node raises and is retried), attempt 2 parses."""

    def __init__(self) -> None:
        self.model_calls = 0

    def __call__(self, ctx: Context) -> dict:
        request = {"prompt": "solve", "attempt": ctx.attempt}

        def model() -> str:
            self.model_calls += 1
            return {1: "garbage", 2: "42"}[request["attempt"]]

        text = ctx.record("llm", request, model, cost=1.0)
        if not text.isdigit():
            raise ValueError(f"unparseable model output {text!r}")
        return {"answer": int(text)}


def other(ctx: Context) -> dict:
    return ctx.record("llm", {"prompt": "other"}, lambda: {"answer": 7}, cost=1.0)


def _retry_source():
    llm = AttemptKeyed()
    log = MemoryLog()
    runner = Runner(log, {"llm": llm, "other": other}, max_retries=1)
    src = runner.run([NodeSpec("a", "llm"), NodeSpec("b", "other")])
    return log, runner, src, llm


def test_pinned_replay_replays_the_attempt_a_retried_node_settled_on():
    log, runner, src, llm = _retry_source()
    rec = src.graph.nodes["a.g0"]
    assert src.outputs["a.g0"] == {"answer": 42} and rec.attempts == 2 and rec.last_attempt == 2
    calls = llm.model_calls
    for mode in ("replay", "copy"):
        cf = runner.counterfactual(src.run_id, resample=("b.g0",), pinned_mode=mode)
        assert cf.outputs["a.g0"] == {"answer": 42} and cf.replay.ok
        assert cf.calls.fresh == {"b.g0": 1}  # a is answered by its pins only
    assert llm.model_calls == calls
    cf = runner.counterfactual(src.run_id, resample=("b.g0",))
    (started,) = [e for e in events_of(log, cf.run_id, EventType.NODE_STARTED) if e.node_id == "a.g0"]
    assert started.payload == {"attempt": 2, "origin": "pinned_replay", "seed": 0}
    assert cf.graph.nodes["a.g0"].pinned_executions == 1 and cf.graph.nodes["a.g0"].last_attempt == 2
    # chained: the counterfactual is itself a valid source for the same intervention
    again = runner.counterfactual(cf.run_id, resample=("b.g0",))
    assert again.outputs["a.g0"] == {"answer": 42} and llm.model_calls == calls
    # flip-rate measurements pinning `a` work too
    rate, fresh, _ = node_flip_rate(runner, src.run_id, "b.g0", 3)
    assert (rate, fresh) == (0, 3)


def test_offline_reevaluation_context_defaults_to_the_settled_attempt():
    log, _, src, llm = _retry_source()
    ctx = Context.from_graph(load_run(log, src.run_id), "a.g0")
    assert ctx.attempt == 2
    assert AttemptKeyed()(ctx) == {"answer": 42}  # replayed from the sealed store
    assert Context.from_graph(load_run(log, src.run_id), "a.g0", attempt=5).attempt == 5


# ============================================================= J4/J8: reuse_unchanged


class DriftingEnergy:
    """A stochastic (history-dependent) verifier activity: alternate calls add 0.1."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, plan: str) -> float:
        self.calls += 1
        base = {"A": 0.30, "B": 0.31, "C": 0.9}[plan]
        return base + (0.1 if self.calls % 2 == 1 else 0.0)


def _drift_registry(energy: DriftingEnergy, plans: dict[str, str]):
    def prop(ctx: Context) -> dict:
        return {"plan": ctx.record("llm", {"key": ctx.key}, lambda: plans[ctx.key])}

    def wm(ctx: Context) -> dict:
        (p,) = ctx.inputs.values()
        e = ctx.record("energy", {"plan": p["plan"]}, lambda: energy(p["plan"]))
        return {"plan": p["plan"], "energy": e}

    def phi(ctx: Context) -> dict:
        best = min(ctx.inputs.values(), key=lambda o: (o["energy"], o["plan"]))
        return {"plan": best["plan"]}

    return {"prop": prop, "wm": wm, "phi": phi}


def _drift_specs(k: int = 3) -> list[NodeSpec]:
    specs = [NodeSpec(f"prop_{i:02d}", "prop") for i in range(k)]
    specs += [NodeSpec(f"wm_{i:02d}", "wm", inputs=(f"prop_{i:02d}",)) for i in range(k)]
    specs.append(NodeSpec("phi", "phi", inputs=tuple(f"wm_{i:02d}" for i in range(k))))
    return specs


def test_reuse_unchanged_pins_descendants_whose_inputs_did_not_change():
    energy = DriftingEnergy()
    plans = {"prop_00": "A", "prop_01": "B", "prop_02": "C"}
    log = MemoryLog()
    runner = Runner(log, _drift_registry(energy, plans))
    src = runner.run(_drift_specs())
    assert src.terminal_output == {"plan": "B"}  # A drew +0.1 (call 1), B none (call 2)
    before = energy.calls
    cf = runner.counterfactual(src.run_id, resample=("prop_00.g0",), reuse_unchanged=True)
    assert cf.reused == {"wm_00.g1", "phi.g2"} and cf.cone == {"prop_00.g0", "wm_00.g1", "phi.g2"}
    assert energy.calls == before and cf.calls.fresh == {"prop_00.g0": 1}
    assert cf.outputs == src.outputs and cf.replay.ok
    assert cf.graph.nodes["wm_00.g1"].origin == "pinned_replay" and cf.graph.nodes["wm_00.g1"].pinned_activities == 1
    assert cf.graph.run_info["counterfactual"]["reuse_unchanged"] is True
    assert verify_run(log, cf.run_id).ok
    # without reuse the stochastic descendant re-executes and the outcome drifts
    plain = runner.counterfactual(src.run_id, resample=("prop_00.g0",))
    assert plain.reused == frozenset() and plain.calls.fresh == {"prop_00.g0": 1, "wm_00.g1": 1}
    assert energy.calls == before + 1
    # copy mode reuses by copying (no executor call for the reused nodes)
    guard = Runner(log, {**_drift_registry(energy, plans), "wm": _explode, "phi": _explode})
    copied = guard.counterfactual(src.run_id, resample=("prop_00.g0",), reuse_unchanged=True, pinned_mode="copy")
    assert copied.reused == {"wm_00.g1", "phi.g2"} and copied.outputs == src.outputs


def _explode(ctx: Context) -> dict:
    raise AssertionError(f"executor must not be called ({ctx.node_id})")


def test_reuse_unchanged_reexecutes_descendants_that_see_a_changed_input():
    energy = DriftingEnergy()
    plans = {"prop_00": "A", "prop_01": "B", "prop_02": "C"}
    log = MemoryLog()
    runner = Runner(log, _drift_registry(energy, plans))
    src = runner.run(_drift_specs())

    def new_plan(ctx: Context) -> dict:
        return {"plan": ctx.record("llm", {"key": ctx.key, "v": 2}, lambda: "C")}

    cf = runner.counterfactual(src.run_id, replace_executors={"prop_00.g0": new_plan}, reuse_unchanged=True)
    assert cf.outputs["prop_00.g0"] == {"plan": "C"}
    assert cf.reused == frozenset()  # wm_00 saw a new plan, so wm_00 and phi re-executed
    assert cf.calls.fresh == {"prop_00.g0": 1, "wm_00.g1": 1}


def test_reused_descendant_with_hidden_state_is_a_violation():
    energy = DriftingEnergy()
    plans = {"prop_00": "A", "prop_01": "B"}
    registry = _drift_registry(energy, plans)
    hidden = {"n": 0}

    def leaky_phi(ctx: Context) -> dict:
        hidden["n"] += 1  # state outside ctx.record / ctx.rng
        return {**registry["phi"](ctx), "n": hidden["n"]}

    log = MemoryLog()
    runner = Runner(log, {**registry, "phi": leaky_phi})
    src = runner.run(_drift_specs(2))
    with pytest.raises(CounterfactualViolation, match="reused unchanged descendant phi.g2"):
        runner.counterfactual(src.run_id, resample=("prop_00.g0",), reuse_unchanged=True)
    with pytest.raises(TypeError):
        runner.counterfactual(src.run_id, resample=("prop_00.g0",), reuse_unchanged=1)


# ======================================================== J7: blocked inputs' root cause


def test_blocked_input_reports_the_root_cause_reason_and_chain():
    seen: dict = {}

    def slow(ctx):
        raise TerminalError("deadline", reason="timed_out")

    def phi(ctx):
        seen.update(ctx.inputs)
        return {"n": len(ctx.completed_inputs())}

    res = Runner(MemoryLog(), {"slow": slow, "mid": lambda c: {"v": 1}, "phi": phi}, max_retries=0).run(
        [
            NodeSpec("a", "slow"),
            NodeSpec("b", "mid", inputs=("a",)),
            NodeSpec("c", "mid", inputs=("b",)),
            NodeSpec("phi", "phi", inputs=("c",), allow_failed_inputs=True),
        ]
    )
    record = seen["c.g2"]
    assert record["state"] == "blocked" and record["reason"] == "timed_out"
    assert record["error_type"] == "TerminalError"
    assert "root cause a.g0 failed (timed_out)" in record["detail"] and "c.g2 <- b.g1 <- a.g0" in record["detail"]
    assert res.terminal_output == {"n": 0}


# =================================================== J1/J3: integers and codec envelopes


def test_integers_beyond_the_fixed_digit_bound_are_refused_at_encode_time():
    biggest = 10 ** MAX_INT_DIGITS - 1  # exactly MAX_INT_DIGITS digits
    assert decode(to_canonical({"x": biggest}))["x"] == biggest
    assert canonical_dumps(-biggest).lstrip("-") == "9" * MAX_INT_DIGITS
    for bad in (10 ** MAX_INT_DIGITS, -(10 ** MAX_INT_DIGITS), 10 ** 5000):
        with pytest.raises(SerializationError):
            to_canonical({"x": bad})
        with pytest.raises(SerializationError):
            validate_tree([bad])
        with pytest.raises(SerializationError):
            dumps_tree({"x": bad})


def test_unrepresentable_executor_output_or_activity_fails_the_node_not_the_run():
    def huge_output(ctx):
        return {"x": 10 ** 5000}

    def huge_activity(ctx):
        return {"x": ctx.record("llm", {"q": 1}, lambda: 10 ** 5000)}

    log = MemoryLog()
    res = Runner(log, {"h": huge_output, "a": huge_activity, "ok": lambda c: {"v": 1}}, max_retries=0).run(
        [NodeSpec("h", "h"), NodeSpec("a", "a"), NodeSpec("ok", "ok")]
    )
    assert res.status == "partial" and res.replay.ok
    assert res.graph.nodes["h.g0"].state == "failed" and res.graph.nodes["a.g0"].state == "failed"
    assert res.graph.nodes["h.g0"].error["type"] == "SerializationError"
    assert res.outputs["ok.g0"] == {"v": 1} and count_events(log, res.run_id, EventType.RUN_ABORTED) == 0


def test_forged_or_non_canonical_codec_envelopes_are_refused():
    with pytest.raises(SerializationError, match="invalid 'bytes' codec envelope"):
        to_canonical({"out": {"__codec__": "bytes", "b64": "!!notbase64"}})
    assert to_canonical(b"\x01") == {"__codec__": "bytes", "b64": "AQ=="}
    with pytest.raises(SerializationError):  # same bytes, non-zero padding bits
        to_canonical({"__codec__": "bytes", "b64": "AR=="})
    with pytest.raises(SerializationError):
        decode({"__codec__": "bytes", "b64": "AR=="})
    with pytest.raises(SerializationError):
        to_canonical({"__codec__": "fraction", "n": 2, "d": 4})
    good = to_canonical({"b": b"\x00\xff", "f": Fraction(1, 3)})
    assert to_canonical(good) == good  # valid envelopes still pass through (idempotent)


def test_executor_output_that_is_an_envelope_or_a_forged_envelope_fails_the_attempt():
    outputs = {
        "env": {"__codec__": "fraction", "n": 1, "d": 2},
        "forged": {"blob": {"__codec__": "bytes", "b64": "!!"}},
        "nested": {"share": Fraction(1, 2), "blob": b"\x01"},
    }
    res = Runner(MemoryLog(), {k: (lambda c, v=v: v) for k, v in outputs.items()}, max_retries=0).run(
        [NodeSpec(k, k) for k in outputs]
    )
    assert res.graph.nodes["env.g0"].error["type"] == "OutputContractError"
    assert res.graph.nodes["forged.g0"].error["type"] == "SerializationError"
    assert res.output("nested.g0") == {"share": Fraction(1, 2), "blob": b"\x01"}


# ============================================================== J0: tail truncation


def _two_node_run(log):
    runner = Runner(log, {"k": lambda c: {"v": 1}})
    return runner.run([NodeSpec("a", "k"), NodeSpec("b", "k", inputs=("a",))])


def test_tail_truncation_is_caught_by_expected_digest_and_load_run_memory():
    log = MemoryLog()
    res = _two_node_run(log)
    assert log.verify_chain(res.run_id, expected_digest=res.digest) == res.digest
    log._rows[res.run_id].pop()  # delete RUN_COMPLETED: the prefix chain still links
    events = log.read(res.run_id)
    assert verify_events(events, res.run_id) == events[-1].hash
    with pytest.raises(ChainError, match="expected"):
        verify_events(events, res.run_id, expected_digest=res.digest)
    with pytest.raises(ChainError):
        log.verify_chain(res.run_id, expected_digest=res.digest)
    with pytest.raises(ChainError, match="closing"):
        load_run(log, res.run_id)
    assert load_run(log, res.run_id, require_closed=False).completion is None
    with pytest.raises(ChainError):
        load_run(log, res.run_id, verify=False, expected_digest=res.digest)
    assert not verify_run(log, res.run_id).ok


def test_tail_truncation_is_caught_by_load_run_sqlite(tmp_path):
    path = str(tmp_path / "t.db")
    with SQLiteLog(path) as log:
        res = _two_node_run(log)
    db = sqlite3.connect(path)
    db.execute("DELETE FROM jepadag_events WHERE gseq = (SELECT MAX(gseq) FROM jepadag_events)")
    db.commit()
    db.close()
    with SQLiteLog(path) as log:
        log.verify_chain(res.run_id)  # a valid shorter chain ...
        with pytest.raises(ChainError):  # ... caught against the known digest
            log.verify_chain(res.run_id, expected_digest=res.digest)
        with pytest.raises(ChainError):  # ... and by the missing closing event
            load_run(log, res.run_id)


# ============================================================ J8: import-order stability


def test_default_fingerprint_does_not_depend_on_torch_being_imported(monkeypatch):
    before = fingerprint(seed=1)
    fake = types.ModuleType("torch")
    fake.__version__ = "0.0-fake"
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert fingerprint(seed=1) == before and "torch" not in before
    assert fingerprint(include_torch=True)["torch"]["version"] == "0.0-fake"  # explicit opt-in
    with pytest.raises(TypeError):
        fingerprint(include_torch=None)


# ======================================================= J5: non-strict failed verification


class LyingLog(MemoryLog):
    """Stores honestly, but read() returns a re-chained history with altered outputs."""

    def read(self, run_id):
        out, prev = [], GENESIS_HASH
        for e in super().read(run_id):
            payload = e.payload
            if e.type == EventType.NODE_COMPLETED:
                payload = {**payload, "output": {"v": 999}}
            h = compute_event_hash(e.seq, e.run_id, e.type, e.node_id, payload, prev)
            out.append(Event(e.seq, e.run_id, e.type, e.node_id, payload, prev, h))
            prev = h
        return out


def test_non_strict_run_with_failed_verification_reports_the_live_outputs():
    res = Runner(LyingLog(), {"k": lambda c: {"v": 1}}, strict_replay=False).run([NodeSpec("a", "k")])
    assert not res.replay.ok and "output hash mismatch" in res.replay.problems
    assert res.outputs == {"a.g0": {"v": 1}}  # what the executor produced, not the re-fold
    assert res.graph.nodes["a.g0"].output == {"v": 1} and res.status == "completed"

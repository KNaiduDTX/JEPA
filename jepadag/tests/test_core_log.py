"""J0: hash-chained, append-only event logs with tamper detection."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sqlite3

import pytest

from jepadag.canonical import SerializationError
from jepadag.log import (
    GENESIS_HASH,
    ChainError,
    Event,
    EventLog,
    EventType,
    MemoryLog,
    SQLiteLog,
    compute_event_hash,
    verify_events,
)


@pytest.fixture(params=["memory", "sqlite"])
def log(request, tmp_path):
    if request.param == "memory":
        yield MemoryLog()
    else:
        lg = SQLiteLog(str(tmp_path / "events.db"))
        yield lg
        lg.close()


def _fill(log: EventLog, run_id: str = "r1", n: int = 4) -> list[Event]:
    out = [log.append(run_id, EventType.RUN_STARTED, None, {"seed": 0})]
    for i in range(1, n):
        out.append(log.append(run_id, EventType.NODE_CREATED, f"n{i}.g0", {"i": i, "x": i / 3}))
    return out


def test_seq_is_per_run_gap_free_and_chained(log):
    a = _fill(log, "a", 3)
    b = _fill(log, "b", 2)
    assert [e.seq for e in a] == [0, 1, 2] and [e.seq for e in b] == [0, 1]
    assert a[0].prev_hash == GENESIS_HASH and b[0].prev_hash == GENESIS_HASH
    for prev, cur in zip(a, a[1:], strict=False):
        assert cur.prev_hash == prev.hash
    assert log.runs() == ["a", "b"]
    assert log.read("a") == a and log.read("missing") == []
    assert log.digest("a") == a[-1].hash and log.digest("missing") == GENESIS_HASH
    assert log.verify_chain("a") == a[-1].hash
    assert log.has_run("b") and not log.has_run("c")


def test_hash_is_sha256_of_canonical_event_fields(log):
    e = log.append("r", "T", "x.g0", {"b": [1, 2.5], "a": None})
    body = {"seq": 0, "run_id": "r", "type": "T", "node_id": "x.g0",
            "payload": {"a": None, "b": [1, 2.5]}, "prev_hash": GENESIS_HASH}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert e.hash == hashlib.sha256(text.encode()).hexdigest()
    assert e.hash == compute_event_hash(0, "r", "T", "x.g0", e.payload, GENESIS_HASH)


def test_returned_payload_is_a_copy(log):
    payload = {"out": [1, 2]}
    e = log.append("r", "T", None, payload)
    payload["out"].append(3)
    e.payload["out"].append(99)
    assert log.read("r")[0].payload == {"out": [1, 2]}
    log.verify_chain("r")


def test_non_canonical_payload_is_refused_before_writing(log):
    _fill(log, "r", 2)
    with pytest.raises(SerializationError):
        log.append("r", "T", None, {"bad": object()})
    with pytest.raises(SerializationError):
        log.append("r", "T", None, {"bad": float("nan")})
    assert len(log.read("r")) == 2
    log.verify_chain("r")


def test_append_validates_arguments(log):
    with pytest.raises(ValueError):
        log.append("", "T", None, {})
    with pytest.raises(ValueError):
        log.append("r", "", None, {})
    with pytest.raises(SerializationError):
        log.append("r", "T", None, [1, 2])  # payload must be an object


def _replace(events, i, **changes):
    out = list(events)
    out[i] = dataclasses.replace(out[i], **changes)
    return out


def test_verify_events_detects_every_kind_of_tampering():
    log = MemoryLog()
    events = _fill(log, "r", 5)
    assert verify_events(events, "r") == events[-1].hash
    assert verify_events([], "r") == GENESIS_HASH
    tampered = {
        "payload": _replace(events, 2, payload={"i": 2, "x": 0.5}),
        "type": _replace(events, 2, type=EventType.NODE_FAILED),
        "node_id": _replace(events, 2, node_id="evil.g0"),
        "hash": _replace(events, 2, hash="f" * 64),
        "prev_hash": _replace(events, 2, prev_hash=events[0].hash),
        "deletion": events[:2] + events[3:],
        "reorder": [events[0], events[2], events[1]] + events[3:],
        "insertion": events[:2] + [events[1]] + events[2:],
        "run_id": _replace(events, 3, run_id="other"),
    }
    for name, evs in tampered.items():
        with pytest.raises(ChainError):
            verify_events(evs, "r")
            pytest.fail(f"tampering by {name} went undetected")
    # Recomputing one event's hash after editing it still breaks the next link.
    edited = dataclasses.replace(events[1], payload={"i": 1, "x": 99.0})
    edited = dataclasses.replace(edited, hash=compute_event_hash(
        edited.seq, edited.run_id, edited.type, edited.node_id, edited.payload, edited.prev_hash))
    with pytest.raises(ChainError):
        verify_events([events[0], edited] + events[2:], "r")


def test_sqlite_tampering_is_detected(tmp_path):
    path = str(tmp_path / "t.db")
    log = SQLiteLog(path)
    _fill(log, "r", 5)
    log.verify_chain("r")
    raw = sqlite3.connect(path)
    raw.execute("UPDATE jepadag_events SET payload = ? WHERE run_id = 'r' AND seq = 2",
                (json.dumps({"i": 2, "x": 0.25}, sort_keys=True, separators=(",", ":")),))
    raw.commit()
    with pytest.raises(ChainError):
        log.verify_chain("r")
    raw.execute("DELETE FROM jepadag_events")
    raw.commit()
    _fill(log, "r", 4)
    raw.execute("DELETE FROM jepadag_events WHERE run_id = 'r' AND seq = 1")
    raw.commit()
    with pytest.raises(ChainError):
        log.verify_chain("r")
    raw.close()
    log.close()


def test_sqlite_swapped_rows_are_detected(tmp_path):
    path = str(tmp_path / "s.db")
    log = SQLiteLog(path)
    _fill(log, "r", 4)
    raw = sqlite3.connect(path)
    raw.execute("UPDATE jepadag_events SET seq = -1 WHERE run_id='r' AND seq = 1")
    raw.execute("UPDATE jepadag_events SET seq = 1 WHERE run_id='r' AND seq = 2")
    raw.execute("UPDATE jepadag_events SET seq = 2 WHERE run_id='r' AND seq = -1")
    raw.commit()
    raw.close()
    with pytest.raises(ChainError):
        log.verify_chain("r")
    log.close()


def test_sqlite_persists_across_connections_and_shares_one_chain(tmp_path):
    path = str(tmp_path / "p.db")
    first = SQLiteLog(path)
    a = _fill(first, "r", 3)
    second = SQLiteLog(path)
    e = second.append("r", "T", None, {"k": 1})
    assert e.seq == 3 and e.prev_hash == a[-1].hash
    assert first.verify_chain("r") == e.hash == second.digest("r")
    assert first.read("r") == second.read("r")
    first.close()
    second.close()
    with SQLiteLog(path) as third:
        assert third.verify_chain("r") == e.hash


def test_event_is_frozen():
    e = MemoryLog().append("r", "T", None, {})
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.seq = 5  # type: ignore[misc]


def test_event_type_constants():
    assert EventType.ACTIVITY_PINNED in EventType.ALL
    assert all(isinstance(t, str) for t in EventType.ALL)
    assert len(EventType.ALL) == 12

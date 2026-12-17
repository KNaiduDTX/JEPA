"""Golden event logs written by jepadag 0.1.0 (log format ``jepadag.log/1``); not collected.

``data/golden_v1.json`` holds the raw events of three runs produced by the unmodified
0.1.0 code: ``"hybrid"`` (a 5-branch S1/S2 run with an ``EnergyAnchored`` phi and one
verifier that failed closed), ``"counterfactual"`` (that run with ``prop_02.g0`` removed,
``pinned_mode="replay"``) and ``"refinement"`` (a refinement run joined by a ``JoinSpec``).
The file is never regenerated: every later version must fold and verify these bytes.

:func:`golden_log` re-appends the events to a fresh :class:`~jepadag.log.MemoryLog` and
asserts that the log recomputes exactly the stored hashes and digests.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from jepadag.hybrid import PhiExecutor, ValidityFilter
from jepadag.log import MemoryLog
from jepadag.runner import Runner
from jepadag.selectors import EnergyAnchored

GOLDEN_PATH = Path(__file__).resolve().parent / "data" / "golden_v1.json"
GOLDEN_SHA256 = "8745393895cffa7e5eb620dfe2282ab4a6560134cd9238db91e7c4be63fb8349"
GOLDEN_RUNS = ("hybrid", "counterfactual", "refinement")
GOLDEN_FORMAT = "jepadag.log/1"


def golden_bytes() -> bytes:
    return GOLDEN_PATH.read_bytes()


def load_golden() -> dict:
    """Return the parsed golden document (after checking the file is byte-identical to the
    one generated from 0.1.0)."""
    raw = golden_bytes()
    assert hashlib.sha256(raw).hexdigest() == GOLDEN_SHA256, "golden_v1.json was modified"
    return json.loads(raw.decode("utf-8"))


def golden_log(names: Iterable[str] = GOLDEN_RUNS) -> tuple[MemoryLog, dict[str, str]]:
    """Re-append the named golden runs to a fresh log; return ``(log, {name: run_id})``.

    Asserts, event by event, that the log assigns the stored ``seq``/``prev_hash``/``hash``
    and that each run's digest equals the stored digest.
    """
    doc = load_golden()
    log = MemoryLog()
    run_ids: dict[str, str] = {}
    for name in names:
        run = doc["runs"][name]
        for stored in run["events"]:
            e = log.append(stored["run_id"], stored["type"], stored["node_id"], stored["payload"])
            assert (e.seq, e.run_id, e.type, e.node_id) == (
                stored["seq"], stored["run_id"], stored["type"], stored["node_id"])
            assert e.prev_hash == stored["prev_hash"], (name, stored["seq"])
            assert e.hash == stored["hash"], (name, stored["seq"])
        assert log.digest(run["run_id"]) == run["digest"], name
        run_ids[name] = run["run_id"]
    return log, run_ids


def _must_not_run(ctx: Any) -> Any:
    raise AssertionError(f"executor must not be called (node {ctx.node_id})")


def hybrid_phi() -> PhiExecutor:
    """The phi policy the golden hybrid run was produced with."""
    validity = ValidityFilter(required_fields=("final_answer",), finite_fields=("energy",))
    return PhiExecutor(EnergyAnchored(margin=0.5), validity, min_valid=1)


def hybrid_runner(log: MemoryLog) -> Runner:
    """A runner able to re-execute only the pure phi of the golden hybrid run: the planted
    proposer and verifier of 0.1.0 are deliberately absent (they must never be called)."""
    return Runner(log, {"prop": _must_not_run, "wm": _must_not_run, "phi": hybrid_phi()})


__all__ = [
    "GOLDEN_PATH",
    "GOLDEN_SHA256",
    "GOLDEN_RUNS",
    "GOLDEN_FORMAT",
    "golden_bytes",
    "load_golden",
    "golden_log",
    "hybrid_phi",
    "hybrid_runner",
]

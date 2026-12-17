"""Shared, dependency-free fixtures for the HYBRID test modules (not collected by pytest).

Mock System-1 proposers and System-2 verifiers: plain callables wrapped by
:class:`jepadag.hybrid.ProposerExecutor` / :class:`jepadag.hybrid.VerifierExecutor`.  They
count every real ("model") call, so tests can prove what was recomputed and what replayed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from jepadag.hybrid import PhiExecutor, ProposerExecutor, ValidityFilter, VerifierExecutor, build_s1s2
from jepadag.log import EventLog, MemoryLog
from jepadag.runner import Runner, RunResult, TerminalError

PROPOSAL_COST = 0.002
CHECKPOINT = "ckpt-A"


class PlantedProposer:
    """A planted 'LLM': answer ``plans[index]``; counts real calls per index.

    ``timeouts`` -- indices that raise ``TerminalError(reason="timed_out")`` (never retried).
    """

    def __init__(self, plans: Sequence[Any], *, timeouts: Sequence[int] = ()) -> None:
        self.plans = list(plans)
        self.timeouts = frozenset(timeouts)
        self.calls: Counter[int] = Counter()

    def __call__(self, request: Mapping[str, Any]) -> Any:
        index = request["params"]["index"]
        self.calls[index] += 1
        if index in self.timeouts:
            raise TerminalError(f"proposal {index} timed out", reason="timed_out")
        return self.plans[index]

    @property
    def total(self) -> int:
        return sum(self.calls.values())


class EnergyTable:
    """A deterministic 'JEPA verifier': energy by plan (``by="plan"``) or by lineage index
    (``by="index"``); counts real calls per plan/index."""

    def __init__(self, table: Mapping[Any, float], *, by: str = "plan") -> None:
        assert by in ("plan", "index")
        self.table = dict(table)
        self.by = by
        self.calls: Counter[Any] = Counter()

    def __call__(self, request: Mapping[str, Any]) -> float:
        key = request["plan"] if self.by == "plan" else request["params"]["index"]
        self.calls[key] += 1
        return self.table[key]

    @property
    def total(self) -> int:
        return sum(self.calls.values())


@dataclass
class S1S2:
    """A finished hybrid run plus the mocks that produced it."""

    log: EventLog
    runner: Runner
    result: RunResult
    proposer: PlantedProposer
    verifier: Callable[[Mapping[str, Any]], float] | None
    phi: PhiExecutor

    @property
    def run_id(self) -> str:
        return self.result.run_id

    @property
    def phi_id(self) -> str:
        return self.result.terminal_id or self.result.graph.latest("phi")


def standard_validity() -> ValidityFilter:
    return ValidityFilter(required_fields=("final_answer",), finite_fields=("energy",))


def run_s1s2(
    plans: Sequence[Any],
    energy: Callable[[Mapping[str, Any]], float] | Mapping[Any, float] | None,
    selector,
    *,
    validity: ValidityFilter | None = None,
    min_valid: int = 1,
    per_lineage: bool = True,
    anchor_index: int | None = 0,
    timeouts: Sequence[int] = (),
    log: EventLog | None = None,
    max_retries: int = 1,
    verifier_kwargs: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | None = None,
    run_seed: Any = 0,
) -> S1S2:
    """Build and run a K-branch S1/S2 graph.  ``energy=None`` gives a verifier-free
    (self-consistency) graph; a mapping is wrapped in :class:`EnergyTable` (by plan)."""
    log = log if log is not None else MemoryLog()
    proposer = PlantedProposer(plans, timeouts=timeouts)
    phi = PhiExecutor(selector, validity, min_valid=min_valid)
    registry: dict[str, Any] = {"prop": ProposerExecutor(proposer, cost=PROPOSAL_COST), "phi": phi}
    verifier = None
    if energy is not None:
        verifier = EnergyTable(energy) if isinstance(energy, Mapping) else energy
        registry["wm"] = VerifierExecutor(verifier, checkpoint=CHECKPOINT, **dict(verifier_kwargs or {}))
    registry.update(overrides or {})
    runner = Runner(log, registry, max_retries=max_retries, run_seed=run_seed)
    specs = build_s1s2(
        len(plans), proposer_kind="prop", verifier_kind=None if energy is None else "wm",
        selector=phi, anchor_index=anchor_index, per_lineage=per_lineage,
    )
    result = runner.run(specs)
    return S1S2(log, runner, result, proposer, verifier, phi)


def ids(prefix: str, k: int, gen: int) -> list[str]:
    """Zero-padded node ids, e.g. ``ids("wm", 5, 1) == ["wm_00.g1", ..., "wm_04.g1"]``."""
    return [f"{prefix}_{i:02d}.g{gen}" for i in range(k)]


def count_events(log: EventLog, run_id: str, type_: str, node_id: str | None = None) -> int:
    return sum(1 for e in log.read(run_id) if e.type == type_ and (node_id is None or e.node_id == node_id))


def events_of(log: EventLog, run_id: str, type_: str) -> list:
    return [e for e in log.read(run_id) if e.type == type_]


def exploding(ctx) -> Any:
    raise AssertionError(f"executor must not be called (node {ctx.node_id})")


__all__ = [
    "PROPOSAL_COST",
    "CHECKPOINT",
    "PlantedProposer",
    "EnergyTable",
    "S1S2",
    "standard_validity",
    "run_s1s2",
    "ids",
    "count_events",
    "events_of",
    "exploding",
]

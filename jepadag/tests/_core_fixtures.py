"""Shared, dependency-free fixtures for the CORE test modules (not collected by pytest)."""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Iterable, Mapping

from jepadag.activities import Context, is_failed_input
from jepadag.graph import JoinSpec, NodeSpec
from jepadag.runner import ExecutionResult
from jepadag.log import EventType, MemoryLog

Q = {"question": "Compute 1 plus 1.", "problem_id": 0}
LLM_COST = 0.25


class Chat:
    """A planted 'model': returns a fixed answer per branch key and counts real calls."""

    def __init__(self, answers: Mapping[str, Any]) -> None:
        self.answers = dict(answers)
        self.calls: Counter[str] = Counter()

    def __call__(self, branch: str) -> Any:
        self.calls[branch] += 1
        return self.answers[branch]

    @property
    def total(self) -> int:
        return sum(self.calls.values())


class Counted:
    """Wrap an executor and count invocations per node id."""

    def __init__(self, fn: Callable[[Context], Any]) -> None:
        self.fn = fn
        self.calls: Counter[str] = Counter()
        self.__qualname__ = getattr(fn, "__qualname__", "Counted")

    def __call__(self, ctx: Context) -> Any:
        self.calls[ctx.node_id] += 1
        return self.fn(ctx)

    @property
    def total(self) -> int:
        return sum(self.calls.values())


def exploding(ctx: Context) -> Any:
    raise AssertionError(f"executor must not be called (node {ctx.node_id})")


def proposer(chat: Chat) -> Counted:
    """LLM-style proposer: one recorded, billed activity per branch."""

    def run(ctx: Context) -> dict:
        answer = ctx.record(
            "llm",
            {"question": ctx.params["question"], "branch": ctx.key},
            lambda: chat(ctx.key),
            cost=LLM_COST,
        )
        return {"answer": answer}

    return Counted(run)


def majority_phi(ctx: Context) -> dict:
    """Pure merge: majority over completed inputs; ties -> first in declared input order.

    Failed-input records are excluded and reported with their reason (validity filter).
    """
    votes: dict[Any, int] = {}
    first: dict[Any, int] = {}
    excluded = {}
    for position, (nid, out) in enumerate(ctx.inputs.items()):
        if is_failed_input(out):
            excluded[nid] = out["reason"]
            continue
        a = out["answer"]
        votes[a] = votes.get(a, 0) + 1
        first.setdefault(a, position)
    if not votes:
        return {"answer": None, "n_valid": 0, "excluded": excluded}
    winner = min(votes, key=lambda a: (-votes[a], first[a]))
    return {"answer": winner, "n_valid": sum(votes.values()), "excluded": excluded}


def sc_specs(k: int, *, allow_failed: bool = True) -> list[NodeSpec]:
    """K zero-padded proposers feeding one phi (self-consistency)."""
    props = [NodeSpec(f"prop_{i:02d}", "prop", params=dict(Q)) for i in range(k)]
    phi = NodeSpec(
        "phi",
        "phi",
        inputs=tuple(p.key for p in props),
        allow_failed_inputs=allow_failed,
    )
    return props + [phi]


def answers_for(values: Iterable[Any]) -> dict[str, Any]:
    return {f"prop_{i:02d}": v for i, v in enumerate(values)}


def count_events(log: MemoryLog, run_id: str, type_: str) -> int:
    return sum(1 for e in log.read(run_id) if e.type == type_)


def events_of(log: MemoryLog, run_id: str, type_: str) -> list:
    return [e for e in log.read(run_id) if e.type == type_]


def refinement_registry(depth_by_lineage, chat_calls):
    """solver -> checker; the checker rejects until the lineage reached its planted depth,
    then accepts.  Rejection adds a new solver (input: the checker id) and a new checker."""

    def solver(ctx):
        rev = ctx.params["rev"]
        ans = ctx.record("llm", {"lineage": ctx.params["lineage"], "rev": rev},
                         lambda: chat_calls.append((ctx.params["lineage"], rev)) or rev * 10)
        return {"answer": ans, "rev": rev}

    def checker(ctx):
        (sol,) = ctx.inputs.values()
        lineage = ctx.params["lineage"]
        if sol["rev"] < depth_by_lineage[lineage]:
            nxt = sol["rev"] + 1
            return ExecutionResult(
                output={"verdict": "reject", "answer": sol["answer"]},
                add_nodes=(
                    NodeSpec(f"solver_{lineage}", "solver", inputs=(ctx.node_id,),
                             params={"lineage": lineage, "rev": nxt}),
                    NodeSpec(f"checker_{lineage}", "checker", inputs=(f"solver_{lineage}",),
                             params={"lineage": lineage}),
                ),
            )
        return {"verdict": "accept", "answer": sol["answer"]}

    def phi(ctx):
        return {"answers": {k: v["answer"] for k, v in ctx.inputs.items()}}

    return {"solver": solver, "checker": checker, "phi": phi}


def refinement_seeds(n):
    specs = []
    for i in range(n):
        specs.append(NodeSpec(f"solver_{i}", "solver", params={"lineage": i, "rev": 0}))
        specs.append(NodeSpec(f"checker_{i}", "checker", inputs=(f"solver_{i}",), params={"lineage": i}))
    specs.append(JoinSpec("phi", "phi", join_keys=tuple(f"checker_{i}" for i in range(n))))
    return specs


__all__ = [
    "Q",
    "LLM_COST",
    "Chat",
    "Counted",
    "exploding",
    "proposer",
    "majority_phi",
    "sc_specs",
    "answers_for",
    "count_events",
    "events_of",
    "refinement_registry",
    "refinement_seeds",
    "EventType",
]

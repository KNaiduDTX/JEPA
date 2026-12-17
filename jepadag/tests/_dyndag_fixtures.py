"""A writer for synthetic DYNDAG SQLite stores (not collected by pytest).

It reproduces DYNDAG's exact table (``dyndag/store.py``) and the event shapes its Scheduler
writes (``dyndag/scheduler.py``, ``graph.py``, ``phi.py``, ``tasks_gsm8k.py``).  The merge
policies are re-implemented from ``dyndag/phi.py`` (read, never imported or run).
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import datetime, timedelta, timezone

# The exact DDL of dyndag/store.py SQLiteEventStore.
DYNDAG_DDL = """
CREATE TABLE IF NOT EXISTS events (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     TEXT NOT NULL,
    type       TEXT NOT NULL,
    node_id    TEXT,
    payload    TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""


# ------------------------------------------------------------------ DYNDAG policy mirrors
# Re-implemented from dyndag/phi.py (read, not imported): candidates are (id, output, score)
# in id-sorted order; ties resolve by first-seen value.


def dyndag_majority_vote(cands, key="final_answer"):
    kv = lambda c: str(c[1].get(key))  # noqa: E731
    counts = Counter(kv(c) for c in cands)
    winner = max(counts, key=lambda v: (counts[v], sum((c[2] or 0.0) for c in cands if kv(c) == v)))
    rep = next(c for c in cands if kv(c) == winner)
    return rep[1], {"policy": "majority_vote", "key": key, "votes": dict(counts), "winner": winner,
                    "selected_from": rep[0]}


def dyndag_confidence_weighted_vote(cands, key="final_answer"):
    kv = lambda c: str(c[1].get(key))  # noqa: E731
    weight, votes = {}, {}
    for c in cands:
        v = kv(c)
        weight[v] = weight.get(v, 0.0) + (c[2] if c[2] is not None else 1.0)
        votes[v] = votes.get(v, 0) + 1
    winner = max(weight, key=lambda v: (weight[v], votes[v]))
    rep = next(c for c in cands if kv(c) == winner)
    return rep[1], {"policy": "confidence_weighted_vote", "key": key,
                    "weights": {k: round(w, 4) for k, w in weight.items()}, "votes": votes,
                    "winner": winner, "selected_from": rep[0]}


def dyndag_greedy_anchored_select(cands, key="final_answer", margin=1.0):
    kv = lambda c: str(c[1].get(key))  # noqa: E731
    anchor = next((c for c in cands if c[1].get("anchor")), cands[0])
    gval, corrob, reps = kv(anchor), {}, {}
    for c in cands:
        v = kv(c)
        corrob[v] = corrob.get(v, 0.0) + (c[2] if c[2] is not None else 1.0)
        reps.setdefault(v, c)
    best = max(corrob, key=lambda v: corrob[v])
    if best != gval and corrob[best] > corrob[gval] + margin:
        winner, rep = best, reps[best]
    else:
        winner, rep = gval, anchor
    return rep[1], {"policy": "greedy_anchored_select", "key": key, "anchor": gval,
                    "corroboration": {k: round(w, 4) for k, w in corrob.items()}, "margin": margin,
                    "winner": winner, "selected_from": rep[0]}


POLICIES = {
    "majority_vote": dyndag_majority_vote,
    "confidence_weighted_vote": dyndag_confidence_weighted_vote,
    "greedy_anchored_select": dyndag_greedy_anchored_select,
}


class DyndagStoreWriter:
    """Writes events exactly as DYNDAG's Scheduler would, into DYNDAG's table."""

    def __init__(self, path: str) -> None:
        self.db = sqlite3.connect(path)
        self.db.execute(DYNDAG_DDL)
        self.t0 = datetime(2026, 5, 1, tzinfo=timezone.utc)
        self.tick = 0

    def now(self) -> str:
        self.tick += 1
        return (self.t0 + timedelta(milliseconds=self.tick)).isoformat()

    def emit(self, run_id, type_, node_id, payload) -> None:
        self.db.execute(
            "INSERT INTO events (run_id, type, node_id, payload, created_at) VALUES (?, ?, ?, ?, ?)",
            (run_id, type_, node_id, json.dumps(payload), self.now()),
        )

    def prov(self, run_id, gen, parents, expander):
        return {"run_id": run_id, "batch_id": f"{run_id}:b{gen}", "generation": gen, "created_at": self.now(),
                "expander_id": expander, "parent_ids": list(parents)}

    def node(self, run_id, node_id, node_type, gen, parents, params, expander=None, extra=None):
        payload = {"node_type": node_type, "input_ids": list(parents), "params": params,
                   "provenance": self.prov(run_id, gen, parents, expander), **(extra or {})}
        self.emit(run_id, "node_created", node_id, payload)
        for p in parents:
            self.emit(run_id, "edge_created", f"{p}->{node_id}",
                      {"producer": p, "consumer": node_id, "provenance": self.prov(run_id, gen, (p,), expander)})

    def complete(self, run_id, node_id, output, *, score=None, signal="continue", activity=None):
        self.emit(run_id, "node_started", node_id, {"tier": "local", "model": "mock", "cost": 1.0})
        if activity is not None:
            self.emit(run_id, "activity_recorded", node_id, {"key": activity, "result": {"content": output}})
        self.emit(run_id, "node_completed", node_id,
                  {"output": output, "score": score, "signal": signal, "usage": None, "cost_usd": None})

    def start(self, run_id, problem_id):
        goal = {"question": f"question {problem_id}", "problem_id": problem_id}
        self.emit(run_id, "run_started", None, {"goal": goal})
        self.node(run_id, "goal.g0", "goal", 0, (), {"goal": goal})
        self.node(run_id, "orchestrator.g1", "orchestrator", 1, ("goal.g0",), {})
        self.complete(run_id, "goal.g0", {"goal": goal})
        return goal

    def sc_run(self, run_id, problem_id, answers, *, policy="majority_vote", scores=None, anchor=None,
               margin=1.0, terminate=True):
        goal = self.start(run_id, problem_id)
        k = len(answers)
        solvers = [f"solver_{i}.g2" for i in range(k)]
        self.complete(run_id, "orchestrator.g1", {"mode": "sc", "plan": [s.split(".")[0] for s in solvers] + ["phi"]})
        for i, sid in enumerate(solvers):
            self.node(run_id, sid, "engineer", 2, ("orchestrator.g1",),
                      {"question": goal["question"], "revision": 0, "sample": i}, expander="orchestrator.g1")
        self.node(run_id, "phi.g3", "phi", 3, tuple(solvers), {}, expander="orchestrator.g1")
        self.emit(run_id, "subgraph_emitted", "orchestrator.g1", {"added_nodes": solvers + ["phi.g3"]})
        outputs = {}
        for i, sid in enumerate(solvers):
            out = {"kind": "solution", "question": goal["question"], "revision": 0,
                   "reasoning": f"step-by-step {i}", "final_answer": str(answers[i])}
            if scores is not None:
                out["score"] = scores[i]
            if anchor == i:
                out["anchor"] = True
            outputs[sid] = out
            self.complete(run_id, sid, out, activity="solve_rev0")
        cands = [(nid, out, out.get("score")) for nid, out in sorted(outputs.items())]
        fn = POLICIES[policy]
        chosen, basis = fn(cands, margin=margin) if policy == "greedy_anchored_select" else fn(cands)
        phi_out = dict(chosen)
        phi_out["kind"] = "solution"
        phi_out["phi"] = {"candidates": [c[0] for c in cands], **basis}
        self.complete(run_id, "phi.g3", phi_out, signal="goal")
        if terminate:
            self.emit(run_id, "goal_satisfied", "phi.g3", {"output": phi_out})
            self.emit(run_id, "run_terminated", None, {"reason": "goal_satisfied"})
        return phi_out

    def single_run(self, run_id, problem_id, answer):
        goal = self.start(run_id, problem_id)
        self.complete(run_id, "orchestrator.g1", {"mode": "single", "plan": ["solver", "answer"]})
        self.node(run_id, "solver.g2", "engineer", 2, ("orchestrator.g1",),
                  {"question": goal["question"], "revision": 0}, expander="orchestrator.g1")
        self.node(run_id, "answer.g3", "synthesizer", 3, ("solver.g2",), {}, expander="orchestrator.g1")
        sol = {"kind": "solution", "question": goal["question"], "revision": 0, "reasoning": "r",
               "final_answer": answer}
        self.complete(run_id, "solver.g2", sol, activity="solve_rev0")
        self.complete(run_id, "answer.g3", sol, signal="goal")
        self.emit(run_id, "goal_satisfied", "answer.g3", {"output": sol})
        self.emit(run_id, "run_terminated", None, {"reason": "goal_satisfied"})

    def close(self) -> None:
        self.db.commit()
        self.db.close()


FOUR_RUNS = {  # run_id: (problem_id, answers, gold)
    "run-tie": (0, [5, 5, 13, 13, 7], "13"),
    "run-strict": (1, [17, 17, 17, 42, 42], "42"),
    "run-clean": (2, [42, 42, 42, 17, 9], "42"),
    "run-normart": (3, ["18.9", "18.90", "7", "7", "x"], "18.9"),
}


__all__ = [
    "DYNDAG_DDL",
    "POLICIES",
    "DyndagStoreWriter",
    "FOUR_RUNS",
    "dyndag_majority_vote",
    "dyndag_confidence_weighted_vote",
    "dyndag_greedy_anchored_select",
]

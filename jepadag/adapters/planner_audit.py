"""Exact audits of planner changes on recorded solves.

A sampling planner over a latent world model (INTACT's Guarded A, LeWM-style CEM) is a
deterministic function of three things: the observation it is given, the model weights and
the state of its random generator.  This module records those three things for every solve
of a run and then answers, without the environment:

* **Is the recording reproducible?**  :func:`reproducibility_probe` re-runs the same planner
  on the recorded observations and compares actions and costs byte for byte.
* **What would a different planner have decided?**  :func:`replay_audit` feeds the recorded
  observations to another planner configuration and reports, per episode, the first solve at
  which its executed action differs.  An episode with no difference is *certified
  identical*: by induction the other planner would have seen exactly the recorded
  observations and produced exactly the recorded trajectory, so its outcome is the recorded
  outcome and it does not need to be re-run.  Only the remaining episodes do.
* **What would stopping early have decided, at zero model calls?**  :func:`early_stop_audit`
  reads the recorded per-round scores.  It is exact only for runs recorded with keyed noise
  (see below) and refuses any other.
* **How often did the search override the reference plan, and by how much?**
  :func:`override_summary`.
* **Rescues and harms between two recorded runs of the same episodes.**
  :func:`paired_outcomes`, with an exact McNemar test.

What the certificate assumes (each is recorded in the report, none is checked here):

1. the environment and the evaluation loop are deterministic given the seed and the executed
   actions;
2. the planner reads nothing but the recorded ``info`` dict, the model and its generator;
3. under a shared noise stream, the set of environments planned at each solve is the
   recorded one.  The ``stable_worldmodel`` evaluation loop drops terminated environments
   from the batch, so one episode that ends at a different time shifts the noise of every
   other.  A ``"stream"`` recording therefore certifies either the whole run or nothing;
   per-episode certificates need ``"keyed"`` noise, which removes the coupling;
4. the comparison covers every action the loop executes (``executed=`` if it executes only a
   prefix of the plan).

Noise layouts.  ``noise="stream"`` leaves the planner's generator alone: one stream shared
by all solves, as in the released INTACT evaluation.  A planner that draws fewer numbers
then shifts the noise of every later solve, so nothing about it can be read off the
recording; it must be replayed.  ``noise="keyed"`` plans each environment of a batch on
its own and reseeds the generator before each such solve from ``(seed, episode,
environment, that environment's solve index)``.  Rounds inside a solve are then a prefix
of each other, a change in one solve or one environment cannot move the noise of another,
and stopping after round ``r`` is decided exactly from the recorded scores.  Keyed noise is a different (equally
valid) random layout from the released one: results under it are not the published numbers.

Needs torch; imported lazily so that ``import jepadag`` stays torch-free.  The solver is any
object with ``solve(info, init_action)``, ``model.get_cost`` and ``torch_gen`` (every
``stable_worldmodel`` CEM solver, including INTACT's unmodified ``GuardedCEMSolver``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from math import comb
from typing import Any, Callable, Mapping, Sequence

from ..canonical import canonical_dumps

__all__ = [
    "SolveLog", "SolveRecorder", "AuditReport", "AuditError", "replay_audit",
    "reproducibility_probe", "early_stop_audit", "override_summary", "paired_outcomes",
    "keyed_seed", "ASSUMPTIONS",
]

ASSUMPTIONS = (
    "environment and evaluation loop deterministic given seed and executed actions",
    "planner reads only the recorded info, the model and its generator",
    "shared stream: same environments planned at every solve (else whole-run certificate only)",
    "comparison covers every executed action",
)

_CONFIG_FIELDS = ("num_samples", "n_steps", "topk", "var_scale", "batch_size", "update_alpha",
                  "std_floor", "std_cap", "horizon", "action_dim")


class AuditError(RuntimeError):
    """The recording cannot support the requested audit (the message says why)."""


def _torch():
    import torch
    return torch


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tensor_key(t: Any) -> str:
    """sha256 over dtype, shape and raw bytes of a tensor (CPU, contiguous)."""
    t = t.detach().cpu().contiguous()
    head = f"{t.dtype}|{tuple(t.shape)}|".encode()
    return _sha(head + t.numpy().tobytes())


def keyed_seed(seed: int, episode: int, env: int, solve: int) -> int:
    """The generator seed of one environment's solve under ``noise="keyed"``."""
    return int(_sha(f"jepadag.planner_audit/2|{seed}|{episode}|{env}|{solve}".encode())[:15], 16)


def _row(value: Any, j: int) -> Any:
    """Row ``j`` of one info entry, keeping the batch dimension (as the policy slices)."""
    torch = _torch()
    if torch.is_tensor(value) or hasattr(value, "shape"):
        return value[j:j + 1]
    if isinstance(value, list):
        return [value[j]]
    return value


def _describe(solver: Any) -> dict:
    out: dict[str, Any] = {"class": type(solver).__name__}
    for name in _CONFIG_FIELDS:
        try:
            value = getattr(solver, name)
        except Exception:  # noqa: BLE001 - an unconfigured solver has no horizon yet
            continue
        if isinstance(value, (int, float, bool)):
            out[name] = value
    return out


def _model_digest(model: Any) -> str:
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(_tensor_key(t).encode())
    return h.hexdigest()


class SolveLog:
    """An append-only, hash-chained list of solve records plus the tensors they name.

    Records are canonical-JSON dicts; tensors are held once per content hash.  ``verify()``
    recomputes the chain and every tensor hash.  ``save``/``load`` use one ``torch`` file.
    """

    def __init__(self) -> None:
        self.records: list[dict] = []
        self.hashes: list[str] = []
        self.tensors: dict[str, Any] = {}

    def put(self, tensor: Any) -> str:
        key = _tensor_key(tensor)
        if key not in self.tensors:
            self.tensors[key] = tensor.detach().cpu().clone()
        return key

    def get(self, key: str) -> Any:
        if key not in self.tensors:
            raise AuditError(f"tensor {key[:12]} named by the log is missing")
        return self.tensors[key]

    def append(self, record: Mapping[str, Any]) -> str:
        body = json.loads(canonical_dumps(dict(record)))
        prev = self.hashes[-1] if self.hashes else ""
        digest = _sha((prev + "|" + canonical_dumps(body)).encode())
        self.records.append(body)
        self.hashes.append(digest)
        return digest

    @property
    def digest(self) -> str:
        return self.hashes[-1] if self.hashes else ""

    def verify(self) -> list[str]:
        """Problems found (empty list = chain and tensors intact)."""
        problems, prev = [], ""
        for i, (rec, stored) in enumerate(zip(self.records, self.hashes)):
            if _sha((prev + "|" + canonical_dumps(rec)).encode()) != stored:
                problems.append(f"record {i}: chain hash mismatch")
            prev = stored
        if len(self.records) != len(self.hashes):
            problems.append("records and hashes differ in length")
        for key, t in self.tensors.items():
            if _tensor_key(t) != key:
                problems.append(f"tensor {key[:12]}: content does not match its hash")
        for i, rec in enumerate(self.records):
            for key in _named_tensors(rec):
                if key not in self.tensors:
                    problems.append(f"record {i}: tensor {key[:12]} missing")
        return problems

    def solves(self) -> list[dict]:
        return [r for r in self.records if r.get("type") == "solve"]

    def outcomes(self) -> dict[tuple[int, int], bool]:
        out: dict[tuple[int, int], bool] = {}
        for r in self.records:
            if r.get("type") == "outcome":
                for env, ok in zip(r.get("env_ids") or range(len(r["success"])), r["success"]):
                    out[(r["episode"], env)] = bool(ok)
        return out

    def save(self, path: str) -> None:
        _torch().save({"records": canonical_dumps(self.records), "hashes": list(self.hashes),
                       "tensors": dict(self.tensors)}, path)

    @classmethod
    def load(cls, path: str) -> "SolveLog":
        data = _torch().load(path, weights_only=True)
        log = cls()
        log.records = json.loads(data["records"])
        log.hashes = list(data["hashes"])
        log.tensors = dict(data["tensors"])
        problems = log.verify()
        if problems:
            raise AuditError("loaded log does not verify: " + "; ".join(problems[:3]))
        return log


def _named_tensors(rec: Mapping[str, Any]) -> list[str]:
    if rec.get("type") != "solve":
        return []
    keys = list(rec["info"].values()) + [rec["actions"], rec["costs"]]
    if rec.get("init_action"):
        keys.append(rec["init_action"])
    for rnd in rec["rounds"]:
        keys += [rnd["costs"], rnd["best_plan"]]
    return keys


class _Spy:
    """Captures every ``model.get_cost`` call made during one solve."""

    def __init__(self, model: Any) -> None:
        self.model, self.calls = model, []
        self._orig = model.get_cost

    def __enter__(self) -> "_Spy":
        def spy(info: Any, candidates: Any) -> Any:
            costs = self._orig(info, candidates)
            self.calls.append((candidates.detach(), costs.detach().float()))
            return costs
        self.model.__dict__["get_cost"] = spy
        return self

    def __exit__(self, *exc: Any) -> None:
        self.model.__dict__.pop("get_cost", None)

    @property
    def sequences(self) -> int:
        return sum(int(c.shape[0]) * int(c.shape[1]) for c, _ in self.calls)


def _info_tensors(info: Mapping[str, Any]) -> tuple[dict, dict, list]:
    """Split an info dict into tensors, plain JSON values, and names that are neither."""
    torch = _torch()
    tensors, other, dropped = {}, {}, []
    for key, value in info.items():
        if torch.is_tensor(value):
            tensors[key] = value
            continue
        try:
            array = torch.as_tensor(value)
            if array.dtype == torch.bool or array.is_floating_point() or not array.is_complex():
                tensors[key] = array
                continue
        except Exception:  # noqa: BLE001 - not numeric: try plain data below
            pass
        try:
            other[key] = json.loads(canonical_dumps(value.tolist() if hasattr(value, "tolist") else value))
        except Exception:  # noqa: BLE001
            dropped.append(key)
    return tensors, other, sorted(dropped)


def _info_of(log: "SolveLog", rec: Mapping[str, Any]) -> dict:
    """The info dict a recorded solve was given (entries that could not be recorded are absent)."""
    info = {k: log.get(v) for k, v in rec["info"].items()}
    info.update(rec.get("info_other") or {})
    return info


class SolveRecorder:
    """Wraps a planner; every ``solve`` is recorded in ``log``.  The planner is not modified.

    Use it wherever the solver is used (it forwards every other attribute).  Call
    :meth:`begin_episode` when the environments reset and :meth:`set_outcomes` when their
    episodes end.  Set :attr:`next_env_ids` before a solve whose batch is a subset of the
    environments (the evaluation loop drops terminated ones); without it rows are taken to
    be environments ``0..n-1``.

    ``noise="stream"`` leaves the generator alone and writes one record per call.
    ``noise="keyed"`` plans each row on its own, reseeding ``solver.torch_gen`` from
    ``(seed, episode, environment, solve index of that environment)``, and writes one record
    per row.  ``reference_index`` is the candidate slot that holds the reference (Direct)
    plan in the first scoring call (0 for Guarded A; ``None`` for planners without one).
    """

    def __init__(self, solver: Any, log: SolveLog | None = None, *, noise: str = "stream",
                 seed: int = 0, reference_index: int | None = 0) -> None:
        if noise not in ("stream", "keyed"):
            raise ValueError("noise must be 'stream' or 'keyed'")
        self.solver, self.log = solver, log if log is not None else SolveLog()
        self.noise, self.seed, self.reference_index = noise, int(seed), reference_index
        self.episode, self._t, self._per_env = -1, 0, {}
        self.next_env_ids: Sequence[int] | None = None
        self._model = _model_digest(solver.model)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.solver, name)

    # The stable_worldmodel ``Solver`` protocol is checked structurally, so these four must
    # exist on the wrapper itself; they forward to the planner.
    def configure(self, **kwargs: Any) -> None:
        return self.solver.configure(**kwargs)

    @property
    def action_dim(self) -> int:
        return self.solver.action_dim

    @property
    def n_envs(self) -> int:
        return self.solver.n_envs

    @property
    def horizon(self) -> int:
        return self.solver.horizon

    def begin_episode(self) -> int:
        self.episode += 1
        self._t, self._per_env = 0, {}
        return self.episode

    def set_outcomes(self, success: Sequence[bool], env_ids: Sequence[int] | None = None) -> None:
        record = {"type": "outcome", "episode": self.episode, "success": [bool(s) for s in success]}
        if env_ids is not None:
            record["env_ids"] = [int(e) for e in env_ids]
        self.log.append(record)

    def __call__(self, info: Mapping[str, Any], init_action: Any = None) -> dict:
        return self.solve(info, init_action)

    def _one(self, info: Mapping[str, Any], init_action: Any, env_ids: list[int], t: int) -> dict:
        rng = _tensor_key(self.solver.torch_gen.get_state())
        tensors, other, dropped = _info_tensors(info)
        with _Spy(self.solver.model) as spy:
            out = self.solver.solve(info, init_action)
        self.log.append(_solve_record(self.log, spy, out, tensors, init_action, info_other=other,
                                      info_unrecorded=dropped, episode=self.episode,
                                      t=t, env_ids=env_ids, rng=rng, noise=self.noise, seed=self.seed,
                                      config=_describe(self.solver), model=self._model,
                                      reference_index=self.reference_index))
        return out

    def solve(self, info: Mapping[str, Any], init_action: Any = None) -> dict:
        torch = _torch()
        if self.episode < 0:
            self.begin_episode()
        n = len(next(iter(info.values())))
        env_ids = [int(e) for e in (self.next_env_ids if self.next_env_ids is not None else range(n))]
        self.next_env_ids = None
        if len(env_ids) != n:
            raise AuditError(f"next_env_ids names {len(env_ids)} environments for a batch of {n}")
        if self.noise == "stream":
            out = self._one(info, init_action, env_ids, self._t)
            self._t += 1
            return out
        outs = []
        for j, env in enumerate(env_ids):
            k = self._per_env.get(env, 0)
            self.solver.torch_gen.manual_seed(keyed_seed(self.seed, self.episode, env, k))
            row = {key: _row(value, j) for key, value in info.items()}
            outs.append(self._one(row, None if init_action is None else init_action[j:j + 1], [env], k))
            self._per_env[env] = k + 1
        merged = dict(outs[-1])
        merged["actions"] = torch.cat([o["actions"] for o in outs])
        merged["costs"] = [c for o in outs for c in o["costs"]]
        merged["mean"], merged["var"] = [merged["actions"]], [torch.zeros_like(merged["actions"])]
        return merged


def _by_round(calls: list, n: int) -> list:
    """Regroup scoring calls into one (candidates, costs) pair per round over all ``n`` rows.

    A solver with ``batch_size < n`` scores sub-batch after sub-batch, each with the same
    number of rounds; the calls of round ``r`` are concatenated in sub-batch order.
    """
    torch = _torch()
    if not calls or calls[0][0].shape[0] == n:
        return list(calls)
    sizes, total = [], 0
    first = calls[0][0].shape[0]
    while total < n:
        sizes.append(min(first, n - total))
        total += sizes[-1]
    per = len(calls) // len(sizes)
    if per * len(sizes) != len(calls):
        raise AuditError("scoring calls do not divide evenly over the solver's sub-batches")
    rounds = []
    for r in range(per):
        part = [calls[i * per + r] for i in range(len(sizes))]
        if [int(c.shape[0]) for c, _ in part] != sizes:
            raise AuditError("scoring calls do not match the solver's sub-batch sizes")
        rounds.append((torch.cat([c for c, _ in part]), torch.cat([k for _, k in part])))
    return rounds


def _solve_record(log: SolveLog, spy: _Spy, out: Mapping[str, Any], tensors: Mapping[str, Any],
                  init_action: Any, **meta: Any) -> dict:
    torch = _torch()
    ref = meta.pop("reference_index")
    rounds = []
    for candidates, costs in _by_round(spy.calls, int(out["actions"].shape[0])):
        index = costs.argmin(dim=1)
        best = candidates[torch.arange(candidates.shape[0]), index]
        rounds.append({"n": int(candidates.shape[1]), "costs": log.put(costs), "best_plan": log.put(best)})
    actions = out["actions"]
    record = {"type": "solve", **meta, "info": {k: log.put(v) for k, v in sorted(tensors.items())},
              "init_action": log.put(init_action) if init_action is not None else None,
              "rounds": rounds, "actions": log.put(actions),
              "costs": log.put(torch.as_tensor(out["costs"], dtype=torch.float32)),
              "sequences": spy.sequences, "envs": int(actions.shape[0])}
    if ref is not None and spy.calls:
        candidates, costs = _by_round(spy.calls, int(actions.shape[0]))[0]
        record["reference"] = {"plan": log.put(candidates[:, ref]), "cost": log.put(costs[:, ref])}
    return record


@dataclass
class AuditReport:
    """Result of an audit.  ``episodes`` maps ``(episode, env)`` to the index of the first solve
    whose decision differs, or ``None`` when the whole episode is certified identical."""

    kind: str
    regime: str
    recorded_config: dict
    audited_config: dict
    episodes: dict[tuple[int, int], int | None]
    decisions_checked: int
    decisions_identical: int
    sequences_recorded: int
    sequences_audit: int
    cost_mismatches: int = 0
    assumptions: tuple[str, ...] = ASSUMPTIONS
    notes: list[str] = field(default_factory=list)

    @property
    def certified_identical(self) -> list[tuple[int, int]]:
        return sorted(k for k, v in self.episodes.items() if v is None)

    @property
    def must_rerun(self) -> list[tuple[int, int]]:
        return sorted(k for k, v in self.episodes.items() if v is not None)

    @property
    def ok(self) -> bool:
        """True when nothing differs (the meaning of a passed reproducibility probe)."""
        return not self.must_rerun and self.cost_mismatches == 0

    def summary(self) -> dict:
        n = len(self.episodes)
        return {"kind": self.kind, "regime": self.regime, "episodes": n,
                "certified_identical": len(self.certified_identical), "must_rerun": len(self.must_rerun),
                "decisions_checked": self.decisions_checked, "decisions_identical": self.decisions_identical,
                "sequences_recorded": self.sequences_recorded, "sequences_audit": self.sequences_audit,
                "cost_mismatches": self.cost_mismatches}


def _check_log(log: SolveLog) -> list[dict]:
    problems = log.verify()
    if problems:
        raise AuditError("log does not verify: " + "; ".join(problems[:3]))
    solves = log.solves()
    if not solves:
        raise AuditError("log holds no solves")
    return solves


def replay_audit(log: SolveLog, make_solver: Callable[[], Any], *, executed: int | None = None,
                 compare_costs: bool = False, kind: str = "replay") -> AuditReport:
    """Feed the recorded observations to another planner and find where its decisions differ.

    ``make_solver()`` returns a fresh, configured planner (fresh generator).  Under a
    ``"stream"`` recording it runs through the solves in recorded order with its own
    generator, exactly as it would in a real run; under ``"keyed"`` its generator is reseeded
    per solve with the recorded key.  ``executed`` limits the comparison to the first
    ``executed`` plan steps (default: the whole plan).  A decision after an episode's first
    difference is not counted: from there on the recorded observations are not the ones the
    other planner would have seen.
    """
    torch = _torch()
    solves = _check_log(log)
    solver = make_solver()
    noise = {s["noise"] for s in solves}
    if len(noise) != 1:
        raise AuditError("log mixes noise layouts")
    regime = noise.pop()
    episodes: dict[tuple[int, int], int | None] = {}
    checked = identical = seq_audit = mismatched_costs = 0
    for rec in solves:
        info = _info_of(log, rec)
        init = log.get(rec["init_action"]) if rec["init_action"] else None
        ids = rec.get("env_ids") or list(range(rec["envs"]))
        if regime == "keyed":
            solver.torch_gen.manual_seed(keyed_seed(rec["seed"], rec["episode"], ids[0], rec["t"]))
        with _Spy(solver.model) as spy:
            out = solver.solve(info, init)
        seq_audit += spy.sequences
        got, want = out["actions"], log.get(rec["actions"])
        if got.shape[0] != want.shape[0]:
            raise AuditError(f"solve {rec['t']}: batch shape differs from the recording")
        steps = executed if executed is not None else min(got.shape[1], want.shape[1])
        got_costs = torch.as_tensor(out["costs"], dtype=torch.float32)
        want_costs = log.get(rec["costs"])
        for j, env in enumerate(ids):
            key = (rec["episode"], env)
            if episodes.setdefault(key, None) is not None:
                continue
            checked += 1
            same = (got.shape[1] >= steps and want.shape[1] >= steps
                    and _tensor_key(got[j, :steps]) == _tensor_key(want[j, :steps]))
            if same:
                identical += 1
                if compare_costs and _tensor_key(got_costs[j]) != _tensor_key(want_costs[j]):
                    mismatched_costs += 1
            else:
                episodes[key] = rec["t"]
    notes = []
    if regime == "stream" and any(v is not None for v in episodes.values()):
        # one diverging episode can end at a different time and shift every other's noise
        first = min(v for v in episodes.values() if v is not None)
        kept = sum(v is None for v in episodes.values())
        episodes = {k: (first if v is None else v) for k, v in episodes.items()}
        notes.append(f"shared stream: a decision differs, so no episode is certified ({kept} had no "
                     "differing decision of their own); record with noise='keyed' for per-episode certificates")
    report = AuditReport(kind, regime, solves[0]["config"], _describe(solver), episodes, checked, identical,
                         sum(s["sequences"] for s in solves), seq_audit, mismatched_costs)
    report.notes.extend(notes)
    return report


def reproducibility_probe(log: SolveLog, make_solver: Callable[[], Any]) -> AuditReport:
    """Re-run the recorded planner on the recorded observations.  ``report.ok`` iff every
    action and every reported cost is byte-identical.  A failure means the deterministic
    regime does not hold for this model, hardware and software, and no other audit of this
    log is exact."""
    solves = _check_log(log)
    report = replay_audit(log, make_solver, compare_costs=True, kind="reproducibility")
    same = {k: v for k, v in report.audited_config.items()} == solves[0]["config"]
    if not same:
        report.notes.append("the probe planner's configuration differs from the recorded one")
    model = _model_digest(make_solver().model)
    if model != solves[0]["model"]:
        report.notes.append("the probe model's weights differ from the recorded ones")
    return report


def early_stop_audit(log: SolveLog, stop: int | Callable[[list[dict]], bool]) -> AuditReport:
    """What the planner would have decided had it stopped early, at zero model calls.

    ``stop`` is a round count (stop after that many scoring rounds) or a rule called after
    each round with the list of that solve's round statistics so far for one environment
    (``best_cost``, ``global_best_cost``, ``reference_cost``, ``mean_cost``, ``n``); it returns
    True to stop.  The early decision is the lowest-cost candidate over the rounds scored so
    far (first round wins ties, as in Guarded A's strict-improvement rule); the final
    rescoring of the refitted mean is not part of it, so the audited planner is "the
    recorded planner, stopped at that round, returning its best scored candidate".

    Exact only for ``noise="keyed"`` recordings: with a shared stream, stopping early shifts
    the noise of every later solve and the recording says nothing about them.  Raises
    :class:`AuditError` otherwise.
    """
    solves = _check_log(log)
    if any(s["noise"] != "keyed" for s in solves):
        raise AuditError("early_stop_audit needs a recording made with noise='keyed'; a shared "
                         "stream is shifted by stopping early, use replay_audit instead")
    rule = stop if callable(stop) else (lambda rounds, r=int(stop): len(rounds) >= r)
    if not callable(stop) and int(stop) < 1:
        raise ValueError("stop must be at least 1 round")
    episodes: dict[tuple[int, int], int | None] = {}
    checked = identical = used = 0
    for rec in solves:
        want = log.get(rec["actions"])
        search = [r for r in rec["rounds"] if r["n"] > 1] or rec["rounds"]
        costs = [log.get(r["costs"]) for r in search]
        plans = [log.get(r["best_plan"]) for r in search]
        ref = log.get(rec["reference"]["cost"]) if "reference" in rec else None
        ids = rec.get("env_ids") or list(range(rec["envs"]))
        for env, eid in enumerate(ids):
            key = (rec["episode"], eid)
            best_cost, best_round, stats = float("inf"), 0, []
            for r, c in enumerate(costs):
                row = c[env]
                low = float(row.min())
                if low < best_cost:
                    best_cost, best_round = low, r
                stats.append({"best_cost": low, "global_best_cost": best_cost, "mean_cost": float(row.mean()),
                              "reference_cost": float(ref[env]) if ref is not None else None,
                              "n": int(row.shape[0])})
                used += int(row.shape[0])
                if rule(list(stats)):
                    break
            if episodes.setdefault(key, None) is not None:
                continue
            checked += 1
            if _tensor_key(plans[best_round][env]) == _tensor_key(want[env]):
                identical += 1
            else:
                episodes[key] = rec["t"]
    audited = dict(solves[0]["config"], early_stop=("rule" if callable(stop) else int(stop)))
    report = AuditReport("early_stop", "keyed", solves[0]["config"], audited, episodes, checked, identical,
                         sum(s["sequences"] for s in solves), 0)
    report.notes.append(f"sequences the early-stopping planner would have scored: {used}")
    report.notes.append("zero model calls were made by this audit")
    return report


def override_summary(log: SolveLog) -> dict:
    """How often the planner's decision differs from its reference plan, and the cost margin.

    Per solve and environment: ``overridden`` iff the chosen plan's bytes differ from the
    reference plan's; ``margin`` = reference cost − chosen cost (the model's own estimate of
    the improvement; it says nothing about the real outcome); ``displacement`` = root mean
    square difference between the chosen and the reference plan, in the planner's action
    units (compare with ``initial_std``, the search's starting noise scale).
    """
    solves = _check_log(log)
    rows = []
    for rec in solves:
        if "reference" not in rec:
            raise AuditError("the recording has no reference plan (reference_index=None)")
        plan, cost = log.get(rec["reference"]["plan"]), log.get(rec["reference"]["cost"])
        actions, chosen = log.get(rec["actions"]), log.get(rec["costs"])
        ids = rec.get("env_ids") or list(range(rec["envs"]))
        for env, eid in enumerate(ids):
            over = _tensor_key(plan[env].to(actions.dtype)) != _tensor_key(actions[env])
            moved = (actions[env].double() - plan[env].double().cpu()).pow(2).mean().sqrt()
            rows.append({"episode": rec["episode"], "t": rec["t"], "env": eid, "overridden": over,
                         "margin": float(cost[env]) - float(chosen[env]),
                         "reference_cost": float(cost[env]), "displacement": float(moved)})
    n, k = len(rows), sum(r["overridden"] for r in rows)
    by_episode: dict[tuple[int, int], int] = {}
    for r in rows:
        by_episode[(r["episode"], r["env"])] = by_episode.get((r["episode"], r["env"]), 0) + r["overridden"]
    moved = sorted(r["displacement"] for r in rows)
    sigma = solves[0]["config"].get("var_scale")
    return {"decisions": n, "overridden": k, "override_rate": (k / n if n else None),
            "displacement_median": moved[len(moved) // 2] if moved else None, "initial_std": sigma,
            "episodes": len(by_episode), "episodes_never_overridden": sum(v == 0 for v in by_episode.values()),
            "rows": rows}


def paired_outcomes(base: SolveLog, other: SolveLog) -> dict:
    """Rescues and harms of ``other`` relative to ``base`` over the episodes both recorded.

    ``rescued``: base failed, other succeeded; ``harmed``: the reverse.  ``p_value`` is the
    exact two-sided McNemar (sign) test on the discordant pairs.
    """
    a, b = base.outcomes(), other.outcomes()
    keys = sorted(set(a) & set(b))
    if not keys:
        raise AuditError("the two logs share no episode outcomes")
    rescued = [k for k in keys if not a[k] and b[k]]
    harmed = [k for k in keys if a[k] and not b[k]]
    d, low = len(rescued) + len(harmed), min(len(rescued), len(harmed))
    p = min(1.0, 2 * sum(comb(d, i) for i in range(low + 1)) / 2 ** d) if d else 1.0
    return {"pairs": len(keys), "both_succeed": sum(a[k] and b[k] for k in keys),
            "both_fail": sum(not a[k] and not b[k] for k in keys), "rescued": rescued, "harmed": harmed,
            "p_value": p, "unpaired": len(set(a) ^ set(b))}

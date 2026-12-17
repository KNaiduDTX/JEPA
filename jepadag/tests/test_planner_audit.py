"""Exact audits of planner changes, against INTACT's unmodified Guarded A solver.

The closed loop is a deterministic toy environment over the untrained ``tiny_intact`` model:
these tests certify the audit machinery (and its induction argument), not planning quality.
"""

from __future__ import annotations

import sys
import types
import warnings
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    pytest.importorskip("stable_worldmodel")
    pytest.importorskip("gymnasium")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from abcd_solvers import GuardedCEMSolver  # noqa: E402  (INTACT's own file, unmodified)
    from gymnasium.spaces import Box  # noqa: E402

from jepadag.adapters.intact import tiny_info, tiny_intact  # noqa: E402
from jepadag.adapters.planner_audit import (  # noqa: E402
    AuditError,
    SolveLog,
    SolveRecorder,
    early_stop_audit,
    override_summary,
    paired_outcomes,
    replay_audit,
    reproducibility_probe,
)

N_ENVS, HORIZON, ACTION, SOLVES = 6, 3, 4, 5
MODEL = tiny_intact(7).eval()
FULL = dict(num_samples=16, n_steps=3, topk=4)


def make(seed=5, **overrides):
    cfg = dict(FULL, **overrides)

    def factory():
        solver = GuardedCEMSolver(MODEL, batch_size=N_ENVS, var_scale=0.25, seed=seed, **cfg)
        solver.configure(action_space=Box(-1, 1, shape=(N_ENVS, ACTION)), n_envs=N_ENVS,
                         config=types.SimpleNamespace(horizon=HORIZON, action_block=1))
        return solver
    return factory


class ToyEnv:
    """Deterministic: pixels move by a fixed linear map of the executed plan."""

    def __init__(self, seed: int) -> None:
        start = tiny_info(seed, batch=N_ENVS)
        self.pixels, self.goal = start["pixels"].clone(), start["goal"].clone()
        self.last = start["action"].clone()
        g = torch.Generator().manual_seed(99)
        self.w = torch.randn(ACTION, self.pixels[0].numel(), generator=g) * 0.05

    def info(self) -> dict:
        return {"pixels": self.pixels.clone(), "goal": self.goal.clone(), "action": self.last.clone()}

    def step(self, plan: torch.Tensor) -> None:
        self.pixels = self.pixels + (plan.sum(dim=1) @ self.w).reshape(self.pixels.shape)
        self.last = plan[:, -1:].clone()

    def success(self) -> list[bool]:
        dist = (self.pixels - self.goal).flatten(1).norm(dim=1)
        return [bool(d < dist.median()) for d in dist]


def run(factory, *, noise="stream", episodes=2, seed=0, dropout=False):
    """A closed-loop run; returns the log and the executed plans per (episode, env, solve).

    With ``dropout`` an environment stops being planned once its last executed plan has a
    positive first entry: which environments are in the batch then depends on the
    trajectories, as in an evaluation loop that drops terminated environments.
    """
    recorder = SolveRecorder(factory(), noise=noise, seed=seed)
    executed = {}
    for episode in range(episodes):
        env = ToyEnv(100 + episode)
        recorder.begin_episode()
        alive = list(range(N_ENVS))
        for t in range(SOLVES):
            if not alive:
                break
            info = {k: v[alive] for k, v in env.info().items()}
            recorder.next_env_ids = alive
            plan = recorder.solve(info)["actions"]
            full = torch.zeros(N_ENVS, HORIZON, ACTION)
            for j, e in enumerate(alive):
                executed[(episode, e, t)] = plan[j].clone()
                full[e] = plan[j]
            env.step(full)
            if dropout:
                alive = [e for j, e in enumerate(alive) if not plan[j, 0, 0] > 0]
        recorder.set_outcomes(env.success())
    return recorder.log, executed


@pytest.mark.parametrize("noise", ["stream", "keyed"])
def test_a_recording_verifies_and_reproduces_byte_for_byte(noise):
    log, _ = run(make(), noise=noise)
    assert log.verify() == [] and len(log.solves()) == 2 * SOLVES * (N_ENVS if noise == "keyed" else 1)
    probe = reproducibility_probe(log, make())
    assert probe.ok and probe.notes == []
    assert probe.decisions_checked == probe.decisions_identical == 2 * SOLVES * N_ENVS
    assert probe.sequences_audit == probe.sequences_recorded == 2 * SOLVES * N_ENVS * (16 * 3 + 1)


def test_the_probe_reports_other_weights_and_a_wrong_seed():
    log, _ = run(make())
    other = reproducibility_probe(log, make(seed=6))
    assert not other.ok and other.must_rerun
    solver = make()()
    solver.model = tiny_intact(8).eval()
    assert any("weights differ" in n for n in reproducibility_probe(log, lambda: solver).notes)


@pytest.mark.parametrize("dropout", [False, True])
@pytest.mark.parametrize("noise", ["stream", "keyed"])
@pytest.mark.parametrize("change", [dict(n_steps=1), dict(num_samples=8), dict(topk=2), dict(std_cap=5.0)])
def test_certified_episodes_are_byte_identical_when_the_other_planner_really_runs(noise, change, dropout):
    """The induction argument, checked against a real closed-loop run of the other planner,
    with and without environments dropping out of the batch."""
    log, executed = run(make(), noise=noise, dropout=dropout)
    report = replay_audit(log, make(**change))
    other_log, other_executed = run(make(**change), noise=noise, dropout=dropout)
    planned = {(ep, e) for (ep, e, _t) in executed}
    assert set(report.episodes) == planned
    for (episode, env), first in report.episodes.items():
        mine = {t: p for (ep, e, t), p in executed.items() if (ep, e) == (episode, env)}
        theirs = {t: p for (ep, e, t), p in other_executed.items() if (ep, e) == (episode, env)}
        if first is None:  # certified: the real run has the same solves and the same bytes
            assert mine.keys() == theirs.keys()
            assert all(torch.equal(mine[t], theirs[t]) for t in mine)
        elif noise == "keyed":  # the audit names exactly the first solve the real run departs at
            assert all(torch.equal(mine[t], theirs[t]) for t in range(first))
            assert first not in theirs or not torch.equal(mine[first], theirs[first])
    if noise == "stream" and report.must_rerun:  # a shared stream certifies all or nothing
        assert report.certified_identical == [] and report.notes
    if change == dict(std_cap=5.0):  # a parameter that never binds: everything is certified
        assert report.must_rerun == [] and log.outcomes() == other_log.outcomes()


def test_a_shared_stream_couples_episodes_and_keyed_noise_does_not():
    """Under the shared stream, dropping one environment from the batch changes the plans
    of the others; under keyed noise it does not."""
    def plans(noise, alive):
        recorder = SolveRecorder(make()(), noise=noise)
        info = {k: v[alive] for k, v in ToyEnv(100).info().items()}
        recorder.next_env_ids = alive
        out = recorder.solve(info)["actions"]
        return {e: out[j] for j, e in enumerate(alive)}
    everyone, without_zero = list(range(N_ENVS)), list(range(1, N_ENVS))
    stream_all, stream_less = plans("stream", everyone), plans("stream", without_zero)
    keyed_all, keyed_less = plans("keyed", everyone), plans("keyed", without_zero)
    assert all(torch.equal(keyed_all[e], keyed_less[e]) for e in without_zero)
    assert not any(torch.equal(stream_all[e], stream_less[e]) for e in without_zero)


def test_the_audit_separates_certified_from_diverging_episodes():
    """On this untrained toy the search overrides the reference at every solve, so a changed
    sample set changes every plan: budget changes certify nothing.  Stopping after the last
    round differs from the recording only where the rescored mean won."""
    log, _ = run(make(), noise="keyed", episodes=3)
    assert override_summary(log)["override_rate"] == 1.0
    assert replay_audit(log, make(num_samples=8)).summary()["certified_identical"] == 0
    summary = early_stop_audit(log, 3).summary()
    assert summary["episodes"] == 3 * N_ENVS
    assert 0 < summary["certified_identical"] < summary["episodes"], summary
    assert summary["certified_identical"] + summary["must_rerun"] == summary["episodes"]


def test_early_stop_is_exact_from_the_recorded_scores_and_costs_no_model_call():
    log, _ = run(make(), noise="keyed")
    calls = []
    original = MODEL.get_cost
    MODEL.__dict__["get_cost"] = lambda *a: calls.append(1) or original(*a)
    try:
        report = early_stop_audit(log, 1)
    finally:
        MODEL.__dict__.pop("get_cost")
    assert calls == [] and report.sequences_audit == 0 and report.regime == "keyed"
    # ground truth: really run the 1-round planner on the recorded observations (keyed replay);
    # where it returned a scored candidate (not its rescored mean) the decisions must agree
    truth = replay_audit(log, make(n_steps=1))
    solver = make(n_steps=1)()
    from jepadag.adapters.planner_audit import keyed_seed
    agree = compared = 0
    for rec in log.solves():
        solver.torch_gen.manual_seed(keyed_seed(rec["seed"], rec["episode"], rec["env_ids"][0], rec["t"]))
        out = solver.solve({k: log.get(v) for k, v in rec["info"].items()})
        round_one = log.get(rec["rounds"][0]["costs"])
        best = log.get(rec["rounds"][0]["best_plan"])
        for env in range(rec["envs"]):
            if abs(out["costs"][env] - float(round_one[env].min())) == 0.0:
                compared += 1
                agree += int(torch.equal(out["actions"][env], best[env]))
    assert compared > 0 and agree == compared
    assert set(report.episodes) == set(truth.episodes)
    full = early_stop_audit(log, 3)  # all rounds: differs only where the rescored mean won
    assert full.decisions_identical <= full.decisions_checked


def test_early_stop_rules_and_refusals():
    keyed, _ = run(make(), noise="keyed")
    never = early_stop_audit(keyed, lambda rounds: False)
    always = early_stop_audit(keyed, lambda rounds: True)
    assert always.summary() == early_stop_audit(keyed, 1).summary()
    assert never.summary() == early_stop_audit(keyed, 3).summary()
    stream, _ = run(make(), noise="stream")
    with pytest.raises(AuditError, match="keyed"):
        early_stop_audit(stream, 1)
    with pytest.raises(ValueError):
        early_stop_audit(keyed, 0)


def test_override_summary_matches_the_solvers_own_count():
    factory = make()
    recorder = SolveRecorder(factory())
    env = ToyEnv(100)
    kept = 0.0
    for _ in range(SOLVES):
        out = recorder.solve(env.info())
        kept += out["timing"]["selected_reference"]
        env.step(out["actions"])
    summary = override_summary(recorder.log)
    assert summary["decisions"] == SOLVES * N_ENVS
    assert summary["overridden"] == SOLVES * N_ENVS - int(kept)
    assert all(row["margin"] >= 0 for row in summary["rows"])  # the reference is always a candidate
    assert all((row["margin"] > 0) == row["overridden"] for row in summary["rows"])


def test_tampering_is_detected_and_a_log_round_trips(tmp_path):
    log, _ = run(make(), episodes=1)
    path = tmp_path / "solves.pt"
    log.save(str(path))
    loaded = SolveLog.load(str(path))
    assert loaded.digest == log.digest and reproducibility_probe(loaded, make()).ok
    key = log.solves()[0]["actions"]
    log.tensors[key] = log.tensors[key] + 1
    assert any("does not match" in p for p in log.verify())
    with pytest.raises(AuditError):
        replay_audit(log, make())
    other, _ = run(make(), episodes=1)
    other.records[1]["t"] = 7
    assert any("chain" in p for p in other.verify())


def test_paired_outcomes_counts_rescues_and_harms_with_an_exact_test():
    base, other = SolveLog(), SolveLog()
    base.append({"type": "outcome", "episode": 0, "success": [0, 0, 0, 0, 0, 0, 1, 1]})
    other.append({"type": "outcome", "episode": 0, "success": [1, 1, 1, 1, 1, 1, 0, 1]})
    result = paired_outcomes(base, other)
    assert len(result["rescued"]) == 6 and len(result["harmed"]) == 1 and result["both_succeed"] == 1
    assert result["p_value"] == pytest.approx(2 * (1 + 7) / 2 ** 7)
    with pytest.raises(AuditError):
        paired_outcomes(base, SolveLog())


def test_a_solver_that_plans_one_environment_per_sub_batch_is_regrouped_by_round():
    """The released Guarded A configuration uses batch_size=1: scoring calls arrive per
    environment and must be regrouped into rounds over the whole batch."""
    def one_by_one():
        solver = GuardedCEMSolver(MODEL, batch_size=1, var_scale=0.25, seed=5, **FULL)
        solver.configure(action_space=Box(-1, 1, shape=(N_ENVS, ACTION)), n_envs=N_ENVS,
                         config=types.SimpleNamespace(horizon=HORIZON, action_block=1))
        return solver
    recorder = SolveRecorder(one_by_one())
    out = recorder.solve(ToyEnv(100).info())
    rec = recorder.log.solves()[0]
    assert [r["n"] for r in rec["rounds"]] == [16, 16, 16, 1]
    assert recorder.log.get(rec["rounds"][0]["costs"]).shape == (N_ENVS, 16)
    summary = override_summary(recorder.log)
    assert summary["decisions"] == N_ENVS
    assert summary["overridden"] == N_ENVS - int(out["timing"]["selected_reference"])
    assert reproducibility_probe(recorder.log, one_by_one).ok

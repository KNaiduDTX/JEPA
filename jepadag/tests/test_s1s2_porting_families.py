"""Family probes behind ``docs/S1S2_PORTING.md``: what jepadag does today for four S1/S2
families that have no dedicated builder (search, closed-loop control, stateful memory, model
checkpoints as dataflow is covered in ``test_intact_ext``).

Each probe hand-writes the family with plain executors. The point is to pin down exactly which
guarantees hold (and which refusals fire) so the support table in the document is checked
against code, not against the plan."""

from __future__ import annotations

from fractions import Fraction as F

import pytest

from jepadag import (
    CounterfactualViolation,
    ExecutionResult,
    InterventionAddressMismatch,
    MemoryLog,
    NodeSpec,
    Runner,
    Target,
    UnappliedIntervention,
    node_variance,
    verify_run,
)
from jepadag.games import Absent, CounterfactualGame

# ------------------------------------------------------------------ F3: search with addresses

#: Value of each tree node, by path from the root.  The best root child is 1; under it the
#: best leaf is [1, 0].  Without child 1 the search descends into child 0.
VALUES = {(0,): 3, (1,): 5, (0, 0): 4, (0, 1): 2, (1, 0): 9, (1, 1): 1}


def _search():
    """A two-level best-first search.  Root children are keyed by path; the second level is
    expanded into two reusable *beam slots* (keys ``leaf_0`` / ``leaf_1``), so the same SSA id
    holds a different tree node when the search descends elsewhere."""
    calls = []

    def root(ctx):
        kids = tuple(NodeSpec(f"c{i}", "eval", params={"path": [i]}, address=["node", [i]]) for i in (0, 1))
        pick = NodeSpec("pick", "pick", inputs=("c0", "c1"), allow_failed_inputs=True, address=["pick"])
        return ExecutionResult({"expanded": 2}, kids + (pick,))

    def evaluate(ctx):
        path = tuple(ctx.params["path"])

        def value():
            calls.append(path)
            return VALUES[path]

        return {"path": list(path), "value": ctx.record("value", {"path": list(path)}, value, cost=1.0,
                                                        effect="deterministic")}

    def pick(ctx):
        scored = [o for o in ctx.inputs.values() if "value" in o]
        if not scored:
            return {"best": None}
        best = max(scored, key=lambda o: o["value"])["path"]
        leaves = tuple(NodeSpec(f"leaf_{j}", "eval", inputs=(ctx.node_id,), params={"path": best + [j]},
                                address=["node", best + [j]]) for j in (0, 1))
        decide = NodeSpec("decide", "decide", inputs=("leaf_0", "leaf_1"), allow_failed_inputs=True,
                          address=["decide"])
        return ExecutionResult({"best": best}, leaves + (decide,))

    def decide(ctx):
        scored = [o for o in ctx.inputs.values() if "value" in o]
        best = max(scored, key=lambda o: o["value"])
        return {"plan": best["path"], "value": best["value"]}

    log = MemoryLog()
    runner = Runner(log, {"root": root, "eval": evaluate, "pick": pick, "decide": decide})
    src = runner.run([NodeSpec("root", "root")], run_id="src")
    return log, runner, src, calls


def _terminal_value(result):
    decided = [n for n, r in result.graph.nodes.items() if r.kind == "decide" and r.state == "completed"]
    return result.output(decided[0])["value"] if decided else 0


def test_f3_a_hand_written_search_is_recorded_replayed_and_resolved_by_address():
    log, runner, src, calls = _search()
    assert src.status == "completed" and verify_run(log, "src", strict=True).ok
    assert _terminal_value(src) == 9
    assert src.graph.by_address(["node", [1, 0]]) == "leaf_0.g3"
    assert sorted(calls) == [(0,), (1,), (1, 0), (1, 1)]


def test_f3_an_id_target_on_a_reused_beam_slot_is_refused_and_an_address_target_says_not_created():
    log, runner, src, calls = _search()
    remove_best_child = Target.address(["node", [1]])
    # Without root child 1 the search descends into child 0: slot leaf_0.g3 now holds [0, 0].
    with pytest.raises(InterventionAddressMismatch):
        runner.counterfactual("src", remove=[remove_best_child],
                              replace_outputs={"leaf_0.g3": {"path": [1, 0], "value": 100}}, run_id="by_id")
    assert log.read("by_id")[-1].type == "RUN_ABORTED"
    # The same intervention by address: the node [1, 0] does not exist in that world.
    cf = runner.counterfactual("src", remove=[remove_best_child],
                               replace_outputs={Target.address(["node", [1, 0]]): {"path": [1, 0], "value": 100}},
                               run_id="by_address")
    statuses = {r["target"]["by"] + ":" + r["op"]: r["status"] for r in cf.interventions}
    assert statuses == {"address:remove": "applied", "address:replace_outputs": "not_created"}
    assert _terminal_value(cf) == 4 and cf.graph.by_address(["node", [0, 0]]) == "leaf_0.g3"
    with pytest.raises(UnappliedIntervention):  # the strict reading of the same call
        runner.counterfactual("src", remove=[remove_best_child], strict_targets=True,
                              replace_outputs={Target.address(["node", [1, 0]]): {"path": [1, 0], "value": 100}})


def test_f3_root_children_as_players_of_a_reexecution_game():
    log, runner, src, calls = _search()
    before = len(calls)
    game = CounterfactualGame(runner, "src",
                              {f"c{i}": Absent.remove(Target.address(["node", [i]])) for i in (0, 1)},
                              value=_terminal_value, on_failure=0)
    # v({}) = 0, v({c0}) = 4, v({c1}) = 9, v(N) = 9
    assert game.shapley() == {"c0": F(2), "c1": F(7)}
    report = game.report()
    assert report["regime"] == "exact" and report["efficiency"]
    # only the subtree the source never visited was computed: leaves [0, 0] and [0, 1]
    assert sorted(calls[before:]) == [(0, 0), (0, 1)] and report["fresh_calls"] == 2


# ------------------------------------------------------------------ F10: closed-loop control


def _control(steps=3):
    """policy -> env.step -> policy ...: each env node adds the next policy and env step."""
    fired = []

    def simulate(state, action):
        return state * 2 + action

    def policy(ctx):
        (obs,) = ctx.inputs.values() or [{"state": ctx.params.get("state", 1)}]
        action = ctx.record("actor", {"state": obs["state"], "gain": ctx.params["gain"]},
                            lambda: obs["state"] % 3 + ctx.params["gain"], effect="deterministic")
        return {"state": obs["state"], "action": action}

    def env(ctx):
        (cmd,) = ctx.inputs.values()

        def step():
            fired.append((cmd["state"], cmd["action"]))
            return simulate(cmd["state"], cmd["action"])

        state = ctx.record("env_step", {"state": cmd["state"], "action": cmd["action"]}, step,
                           cost=1.0, effect="actuating")
        t = ctx.params["t"]
        if t + 1 >= steps:
            return {"state": state, "t": t}
        nxt = (NodeSpec("policy", "policy", inputs=(ctx.node_id,), params={"gain": 0}, address=["policy", t + 1]),
               NodeSpec("env", "env", inputs=("policy",), params={"t": t + 1}, address=["env", t + 1]))
        return ExecutionResult({"state": state, "t": t}, nxt)

    log = MemoryLog()
    runner = Runner(log, {"policy": policy, "env": env})
    src = runner.run([NodeSpec("policy", "policy", params={"gain": 0, "state": 1}, address=["policy", 0]),
                      NodeSpec("env", "env", inputs=("policy",), params={"t": 0}, address=["env", 0])], run_id="src")
    return log, runner, src, fired, simulate


def test_f10_changing_an_early_action_refuses_to_refire_the_actuator():
    log, runner, src, fired, simulate = _control()
    assert src.status == "completed" and len(fired) == 3
    do_gain = {Target.address(["policy", 0]): {"gain": 1, "state": 1}}
    with pytest.raises(CounterfactualViolation, match="actuating"):
        runner.counterfactual("src", replace_params=do_gain, run_id="refused")
    assert not log.has_run("refused") and len(fired) == 3  # nothing fired, nothing logged


def test_f10_a_declared_simulator_handler_answers_every_reexecuted_step():
    log, runner, src, fired, simulate = _control()
    served = []

    def fork(request):
        served.append((request["state"], request["action"]))
        return simulate(request["state"], request["action"])

    cf = runner.counterfactual("src", replace_params={Target.address(["policy", 0]): {"gain": 1, "state": 1}},
                               effect_handlers={"env_step": fork})
    assert len(fired) == 3 and len(served) == 3  # the real actuator was never called again
    final = cf.output(cf.graph.by_address(["env", 2]))["state"]
    # hand roll-out under gain 1 at step 0: 1 -> 1*2+2 = 4 -> 4*2+1 = 9 -> 9*2+0 = 18
    assert final == 18 and src.output(src.graph.by_address(["env", 2]))["state"] != 18
    assert verify_run(log, cf.run_id, strict=True).ok
    assert list(cf.graph.run_info["counterfactual"]["effect_handlers"]) == ["env_step"]  # the opt-in is logged


def test_f10_a_node_whose_output_did_not_change_keeps_its_recorded_environment_step():
    log, runner, src, fired, simulate = _control()
    last_policy = src.graph.by_address(["policy", 2])
    # The policy is deterministic: re-running it reproduces its output, so the actuating step
    # below it is byte-identical and is reused from the log instead of being fired or refused.
    report = node_variance(runner, "src", last_policy, 2)
    assert report.rate == 0 and len(fired) == 3
    with pytest.raises(CounterfactualViolation, match="actuating"):  # without reuse: refused
        node_variance(runner, "src", last_policy, 2, localize=False)
    assert len(fired) == 3


# ------------------------------------------------------------------ F14: a mutable store


def _memory_episode(store):
    def retrieve(ctx):
        hits = ctx.record("memory.read", {"query": ctx.params["query"]},
                          lambda: sorted(store.get(ctx.params["query"], [])), effect="stateful")
        return {"hits": hits}

    def s1(ctx):
        (mem,) = ctx.inputs.values()
        return {"answer": ctx.record("llm", {"hits": mem["hits"], "style": ctx.params["style"]},
                                     lambda: f"{ctx.params['style']}:{'+'.join(mem['hits'])}")}

    def write(ctx):
        (prop,) = ctx.inputs.values()
        ctx.record("memory.write", {"entry": prop["answer"]},
                   lambda: store.setdefault("q", []).append(prop["answer"]) or {"ok": True}, effect="stateful")
        return {"written": prop["answer"]}

    return {"retrieve": retrieve, "s1": s1, "write": write}


def _episode_specs():
    return [NodeSpec("retrieve", "retrieve", params={"query": "q"}),
            NodeSpec("s1", "s1", inputs=("retrieve",), params={"style": "plain"}),
            NodeSpec("write", "write", inputs=("s1",))]


def test_f14_a_store_read_is_pinned_and_a_cone_that_would_read_or_write_again_is_refused():
    store = {"q": ["a"]}
    log = MemoryLog()
    runner = Runner(log, _memory_episode(store))
    src = runner.run(_episode_specs(), run_id="ep0")
    assert store == {"q": ["a", "plain:a"]}  # the episode wrote back
    # The store has moved on; the recorded read still answers a replay of episode 0.
    assert verify_run(log, "ep0", strict=True).ok
    # do(S1 style): S1 is downstream of the read (pinned) but upstream of the write (stateful).
    with pytest.raises(CounterfactualViolation, match="stateful"):
        runner.counterfactual("ep0", replace_params={"s1.g1": {"style": "terse"}})
    with pytest.raises(CounterfactualViolation, match="stateful"):  # re-reading is refused too
        runner.counterfactual("ep0", resample=["retrieve.g0"])
    assert store == {"q": ["a", "plain:a"]}  # no refused call touched the store
    # A caller-supplied resolver for the write (a scratch copy) makes the question answerable.
    scratch = []
    cf = runner.counterfactual("ep0", replace_params={"s1.g1": {"style": "terse"}},
                               effect_handlers={"memory.write": lambda r: scratch.append(r["entry"]) or {"ok": True}})
    assert cf.output("write.g2") == {"written": "terse:a"} and scratch == ["terse:a"]
    assert store == {"q": ["a", "plain:a"]}


def test_f14_nothing_links_the_next_episode_to_the_entry_it_read():
    """The limit: episode 1 reads what episode 0 wrote, but its log holds only the value.
    No event names the store version or the run that produced the entry."""
    store = {"q": ["a"]}
    log = MemoryLog()
    runner = Runner(log, _memory_episode(store))
    runner.run(_episode_specs(), run_id="ep0")
    ep1 = runner.run(_episode_specs(), run_id="ep1")
    assert ep1.output("retrieve.g0") == {"hits": ["a", "plain:a"]}
    payloads = [e.payload for e in log.read("ep1")]
    assert not any("ep0" in repr(p) for p in payloads)


# ------------------------------------------------------------------ F2: refine / critique loops


def _refine(depths, answers):
    """K lineages, each solver -> critic; the critic rejects until the planted depth, then
    accepts.  A majority-vote merge joins the lineages' final critics."""
    from jepadag import JoinSpec, MajorityVote, PhiExecutor, ValidityFilter

    calls = []

    def solver(ctx):
        lineage, rev = ctx.params["lineage"], ctx.params["rev"]
        text = ctx.record("llm", {"lineage": lineage, "rev": rev},
                          lambda: calls.append((lineage, rev)) or answers[lineage][rev], effect="deterministic")
        return {"draft": text, "rev": rev}

    def critic(ctx):
        (sol,) = ctx.inputs.values()
        lineage = ctx.params["lineage"]
        if sol["rev"] < depths[lineage]:
            nxt = (NodeSpec(f"solver_{lineage}", "solver", inputs=(ctx.node_id,),
                            params={"lineage": lineage, "rev": sol["rev"] + 1}),
                   NodeSpec(f"critic_{lineage}", "critic", inputs=(f"solver_{lineage}",), params={"lineage": lineage}))
            return ExecutionResult({"verdict": "reject", "final_answer": sol["draft"]}, nxt)
        return {"verdict": "accept", "final_answer": sol["draft"]}

    phi = PhiExecutor(MajorityVote(), ValidityFilter(required_fields=("final_answer",)))
    seeds = []
    for i in depths:
        seeds.append(NodeSpec(f"solver_{i}", "solver", params={"lineage": i, "rev": 0}))
        seeds.append(NodeSpec(f"critic_{i}", "critic", inputs=(f"solver_{i}",), params={"lineage": i}))
    seeds.append(JoinSpec("phi", "phi", join_keys=tuple(f"critic_{i}" for i in depths), params=phi.node_params,
                          allow_failed_inputs=True))
    log = MemoryLog()
    runner = Runner(log, {"solver": solver, "critic": critic, "phi": phi})
    src = runner.run(seeds, run_id="src")
    return log, runner, src, calls


def test_f2_the_final_merge_is_attributed_per_lineage_and_the_critic_by_reexecution():
    from jepadag import phi_game

    # Lineages 0 and 1 are wrong at first and right after one critique; lineage 2 stays wrong.
    answers = {0: [5, 13], 1: [5, 13], 2: [5, 5]}
    log, runner, src, calls = _refine({0: 1, 1: 1, 2: 0}, answers)
    assert src.terminal_output["final_answer"] == 13 and len(calls) == 5
    # Zero-call game at the merge: players are the lineages' FINAL outputs, not their rounds.
    game = phi_game(log, "src", src.terminal_id, 13)
    assert game.report()["separable"] is True
    assert sorted(game.players) == ["critic_0.g3", "critic_1.g3", "critic_2.g1"]
    assert game.shapley() == {"critic_0.g3": F(1, 2), "critic_1.g3": F(1, 2), "critic_2.g1": F(0)}
    assert len(calls) == 5
    # The critic as one kind-level player: absent = every critic accepts the first draft.
    accept_all = lambda ctx: {"verdict": "accept", "final_answer": next(iter(ctx.inputs.values()))["draft"]}
    critic_game = CounterfactualGame(
        runner, "src", {"critic": Absent.replace_executor(Target.kind("critic"), accept_all)},
        value=lambda r: int(r.terminal_output["final_answer"] == 13), empty_value=None)
    assert critic_game.shapley() == {"critic": F(1)}  # without critiques the vote is 5, 5, 5
    assert critic_game.report()["regime"] == "exact" and len(calls) == 5  # first drafts were pinned


# ------------------------------------------------------------------ F8: draft / verify chain


def _draft_verify(target="abca"):
    """Per block: a cheap drafter proposes one token, the verifier keeps it or corrects it,
    and the verifier node adds the next block."""
    draft_table = "abxa"  # the drafter is wrong at block 2
    calls = {"draft": 0, "verify": 0}

    def draft(ctx):
        t = ctx.params["t"]

        def call():
            calls["draft"] += 1
            return draft_table[t]

        return {"token": ctx.record("small_model", {"t": t}, call, cost=1.0, effect="deterministic"), "t": t}

    def verify(ctx):
        outs = list(ctx.inputs.values())
        proposal = next(o for o in outs if "token" in o)
        prefix = next((o["text"] for o in outs if "text" in o), "")
        t = proposal["t"]

        def call():
            calls["verify"] += 1
            return target[t]

        truth = ctx.record("large_model", {"prefix": prefix, "t": t}, call, cost=10.0, effect="deterministic")
        out = {"text": prefix + truth, "accepted": proposal["token"] == truth}
        if t + 1 == len(target):
            return out
        nxt = (NodeSpec("draft", "draft", inputs=(ctx.node_id,), params={"t": t + 1}, address=["draft", t + 1]),
               NodeSpec("verify", "verify", inputs=("draft", ctx.node_id), address=["verify", t + 1]))
        return ExecutionResult(out, nxt)

    log = MemoryLog()
    runner = Runner(log, {"draft": draft, "verify": verify})
    src = runner.run([NodeSpec("draft", "draft", params={"t": 0}, address=["draft", 0]),
                      NodeSpec("verify", "verify", inputs=("draft",), address=["verify", 0])], run_id="src")
    return log, runner, src, calls


def test_f8_a_draft_verify_chain_replays_and_a_drafter_swap_reaches_every_block():
    log, runner, src, calls = _draft_verify()
    last = src.graph.by_address(["verify", 3])
    assert src.output(last)["text"] == "abca" and verify_run(log, "src", strict=True).ok
    accepted = [src.output(src.graph.by_address(["verify", t]))["accepted"] for t in range(4)]
    assert accepted == [True, True, False, True]
    # do(drafter := a perfect drafter) at every block, as one kind-level intervention.
    perfect = lambda ctx: {"token": "abca"[ctx.params["t"]], "t": ctx.params["t"]}
    cf = runner.counterfactual("src", replace_executors={Target.kind("draft"): perfect})
    assert [cf.output(cf.graph.by_address(["verify", t]))["accepted"] for t in range(4)] == [True] * 4
    # The verifier decides the text here, so the drafter is a null player in content:
    assert cf.output(cf.graph.by_address(["verify", 3]))["text"] == "abca"
    (record,) = cf.interventions
    assert record["status"] == "applied" and len(record["bound_ids"]) == 4
    # Limit: reuse is per node, not per activity.  Every verifier node is in the cone, so
    # without reuse all four large-model calls are made again although no request changed.
    assert calls == {"draft": 4, "verify": 8} and cf.graph.billed_cost() == 40.0
    # With reuse_unchanged, a node whose inputs are byte-identical is served from the log
    # (blocks 0 and 1).  From the first changed input on (block 2: the draft token differs),
    # the node runs again and its identical request is billed again.
    again = runner.counterfactual("src", replace_executors={Target.kind("draft"): perfect},
                                  reuse_unchanged=True, run_id="reuse")
    assert again.reused == {"verify.g1", "verify.g3"} and dict(again.calls.fresh) == {"verify.g5": 1, "verify.g7": 1}
    assert calls["verify"] == 10 and again.graph.billed_cost() == 20.0 and again.graph.world_cost() == 40.0

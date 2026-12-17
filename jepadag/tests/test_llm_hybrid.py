"""End to end: LLM proposers (System 1) and a verifier (System 2) through
``jepadag.hybrid.build_s1s2``, with exact Shapley over the proposers -- offline, with
scripted LLMs, a fake JEPA verifier, and an LLM judge in the reversed-role variant."""

from __future__ import annotations

from fractions import Fraction

import pytest

from jepadag.adapters.llm import (
    CHAT_KIND,
    FakeLLM,
    LLMJudgeExecutor,
    LLMProposerExecutor,
    LLMTerminalError,
    OpenAIChatClient,
    PriceTable,
    PromptTemplate,
    ScriptedClient,
    regex_extractor,
)
from jepadag.hybrid import PhiExecutor, ValidityFilter, VerifierExecutor, build_s1s2, phi_game, verifier_ledger
from jepadag.log import EventType, MemoryLog
from jepadag.runner import CounterfactualViolation, Runner, verify_run
from jepadag.selectors import ArgminEnergy, EnergyAnchored, MajorityVote

from ._llm_fixtures import FAKE_KEY, KEY_ENV, StubServer, count_events, log_text, openai_body

PROPOSE = PromptTemplate(
    "propose", system="You plan moves.", user="Task: {{params.task}}\nSample {{params.index}}.\nEnd with 'ANSWER: <n>'.",
)
JUDGE = PromptTemplate("judge", user="Task: {{params.task}}\nProposed: {{answer}}\nReply with 'SCORE: <0-10>'.")
ANSWER = regex_extractor(r"^ANSWER:\s*(\d+)\s*$", name="answer_line")
MODEL = "scripted-1"
PLANS = ["5", "5", "13", "13", "7"]  # majority is a 5/13 tie; the verifier prefers 13
ENERGY = {"5": 0.9, "13": 0.2, "7": 0.8}
K = len(PLANS)
PROP = [f"prop_{i:02d}.g0" for i in range(K)]
WM = [f"wm_{i:02d}.g1" for i in range(K)]


def scripted_proposers(plans=PLANS, fail=()):
    def reply(request):
        index = int(request["messages"][-1]["content"].split("Sample ")[1].split(".")[0])
        if index in fail:
            raise LLMTerminalError(f"sample {index} timed out", reason="timed_out")
        return {"text": f"Let me think about it.\nANSWER: {plans[index]}", "finish_reason": "stop",
                "usage": {"input_tokens": 100, "output_tokens": 20}, "model": MODEL}

    return ScriptedClient(reply)


class FakeVerifier:
    """A deterministic stand-in for a JEPA energy head; counts its calls."""

    def __init__(self, table):
        self.table, self.calls = dict(table), 0

    def __call__(self, request):
        self.calls += 1
        return self.table[request["plan"]]


def s1s2(selector, *, fail=(), prices=None, min_valid=1):
    llm = scripted_proposers(fail=fail)
    verifier = FakeVerifier(ENERGY)
    validity = ValidityFilter(required_fields=("final_answer",), finite_fields=("energy",))
    phi = PhiExecutor(selector, validity, min_valid=min_valid)
    registry = {
        "prop": LLMProposerExecutor(llm, model=MODEL, template=PROPOSE, extractor=ANSWER,
                                    params={"temperature": 1.0, "max_tokens": 64}, prices=prices),
        "wm": VerifierExecutor(verifier, checkpoint="jepa-ckpt-A"),
        "phi": phi,
    }
    log = MemoryLog()
    runner = Runner(log, registry, run_seed=7)
    specs = build_s1s2(K, proposer_kind="prop", verifier_kind="wm", selector=phi, params={"task": "reach the goal"})
    return runner, llm, verifier, runner.run(specs)


def test_s1_llm_s2_verifier_end_to_end_with_shapley_over_proposers():
    prices = PriceTable({MODEL: (1.0, 5.0)})
    runner, llm, verifier, res = s1s2(EnergyAnchored(margin=0.5), prices=prices)
    assert res.status == "completed" and res.terminal_output["final_answer"] == "13"
    assert llm.calls == K and verifier.calls == K
    assert res.graph.billed_cost() == pytest.approx(K * (100 * 1.0 + 20 * 5.0) / 1e6)
    for i, pid in enumerate(PROP):
        out = res.output(pid)
        assert out["final_answer"] == PLANS[i] and out["text"].endswith(f"ANSWER: {PLANS[i]}")
        assert (out.get("anchor") is True) is (i == 0)
        assert count_events(runner.log, res.run_id, EventType.ACTIVITY_RECORDED, pid, CHAT_KIND) == 1
    # distinct lineages issue distinct seeded requests
    assert len({r["seed"] for r in llm.requests}) == K
    assert verify_run(runner.log, res.run_id, strict=True).ok

    # --- attribution: exact Shapley over the proposer lineages, zero model calls -----
    game = phi_game(runner.log, res.run_id, res.terminal_id, gold="13")
    report = game.report()
    assert report["players"] == WM and report["v_full"] == 1 and report["efficiency"] is True
    shapley = report["shapley"]
    assert sum(shapley.values()) == Fraction(1)
    assert shapley[WM[2]] == shapley[WM[3]] > 0  # the two lineages that proposed 13 are symmetric
    assert all(isinstance(v, Fraction) for v in shapley.values())
    assert shapley[WM[2]] > shapley[WM[4]]
    ledger = verifier_ledger(runner.log, res.run_id, res.terminal_id, "13", MajorityVote())
    assert ledger["verdict"] == "rescued" and ledger["delta_v"] == 1  # majority alone picks 5
    assert llm.calls == K and verifier.calls == K  # attribution re-evaluated the merge only

    # --- counterfactual: remove one proposal; only its own cone re-executes ----------
    cf = runner.counterfactual(res.run_id, remove=[PROP[2]])
    assert llm.calls == K and verifier.calls == K  # pins: zero LLM calls, zero verifier calls
    assert cf.calls.total_fresh == 0 and cf.graph.billed_cost() == 0.0
    assert cf.terminal_output["final_answer"] == "13"  # prop_03 still carries 13
    assert cf.terminal_output["phi"]["validity"]["excluded"] == {WM[2]: "removed"}
    cf2 = runner.counterfactual(res.run_id, remove=[PROP[2], PROP[3]])
    assert cf2.terminal_output["final_answer"] == "5" and llm.calls == K

    # --- do(prop_00 = 7): only that lineage's verifier is re-scored; no LLM call ------
    forced = dict(res.output(PROP[0]), final_answer="7", text="ANSWER: 7")
    cf3 = runner.counterfactual(res.run_id, replace_outputs={PROP[0]: forced})
    assert llm.calls == K and verifier.calls == K + 1
    assert cf3.calls.fresh == {"wm_00.g1": 1}


def test_timed_out_llm_proposer_is_excluded_at_the_phi_and_from_the_game():
    runner, llm, verifier, res = s1s2(ArgminEnergy(), fail=(3,))
    assert res.terminal_output["final_answer"] == "13"
    validity = res.terminal_output["phi"]["validity"]
    assert validity["excluded"] == {WM[3]: "timed_out"} and validity["n_valid"] == 4
    assert res.graph.nodes[PROP[3]].error["reason"] == "timed_out"
    game = phi_game(runner.log, res.run_id, res.terminal_id, gold="13")
    assert WM[3] not in game.players and game.n_excluded == 1
    shapley = game.shapley()
    assert shapley[WM[2]] == 1 and sum(shapley.values()) == 1  # the only remaining 13 carries the result
    assert verifier.calls == 4 and llm.calls == K


def test_self_consistency_without_a_verifier():
    llm = scripted_proposers(["5", "13", "13", "13", "7"])
    phi = PhiExecutor(MajorityVote())
    runner = Runner(MemoryLog(), {
        "prop": LLMProposerExecutor(llm, model=MODEL, template=PROPOSE, extractor=ANSWER), "phi": phi})
    res = runner.run(build_s1s2(K, proposer_kind="prop", verifier_kind=None, selector=phi,
                                params={"task": "reach the goal"}))
    assert res.terminal_output["final_answer"] == "13"
    shapley = phi_game(runner.log, res.run_id, res.terminal_id, gold="13").shapley()
    assert shapley[PROP[1]] == shapley[PROP[2]] == shapley[PROP[3]] > max(shapley[PROP[0]], shapley[PROP[4]])
    assert sum(shapley.values()) == Fraction(1) and llm.calls == K


def test_reversed_roles_llm_judge_as_system_2():
    proposer = scripted_proposers()
    scores = {"5": "4", "13": "9.5", "7": "6", "bad": "about seven"}

    def judge_reply(request):
        answer = request["messages"][-1]["content"].split("Proposed: ")[1].split("\n")[0]
        return f"Considering the plan.\nSCORE: {scores[answer]}" if answer != "7" else "It is decent, maybe 6?"

    judge_llm = ScriptedClient(judge_reply)
    validity = ValidityFilter(required_fields=("final_answer",), finite_fields=("energy",))
    phi = PhiExecutor(ArgminEnergy(), validity)
    runner = Runner(MemoryLog(), {
        "prop": LLMProposerExecutor(proposer, model=MODEL, template=PROPOSE, extractor=ANSWER),
        "judge": LLMJudgeExecutor(judge_llm, model="judge-1", template=JUDGE),
        "phi": phi,
    })
    res = runner.run(build_s1s2(K, proposer_kind="prop", verifier_kind="judge", selector=phi,
                                params={"task": "reach the goal"}))
    out = res.terminal_output
    assert out["final_answer"] == "13" and out["selected_output"]["score"] == 9.5
    assert out["selected_output"]["energy"] == -9.5
    # the judge's unparseable reply for plan 7 failed closed: excluded, never given a default score
    assert out["phi"]["validity"]["excluded"] == {WM[4]: "bad_score"}
    assert out["phi"]["basis"]["energies"] == {WM[0]: -4.0, WM[1]: -4.0, WM[2]: -9.5, WM[3]: -9.5}
    assert proposer.calls == K and judge_llm.calls == K

    game = phi_game(runner.log, res.run_id, res.terminal_id, gold="13")
    shapley = game.shapley()
    assert shapley[WM[2]] == shapley[WM[3]] == Fraction(1, 2) and shapley[WM[0]] == 0
    # the judges of the removed proposals are in the cone, and they recorded an irreproducible
    # call, so the core wants an opt-in; with it, still no model is called (their input is gone)
    cf = runner.counterfactual(res.run_id, remove=[PROP[2], PROP[3]], allow_effects=("irreproducible",))
    assert cf.terminal_output["final_answer"] == "5"
    assert proposer.calls == K and judge_llm.calls == K and cf.calls.total_fresh == 0
    # resampling one proposal re-runs that proposer and its judge only: two new model calls
    # (an explicit opt-in: the calls are declared irreproducible, so the default is to refuse)
    with pytest.raises(CounterfactualViolation):
        runner.counterfactual(res.run_id, resample=[PROP[0]], run_seed=99)
    assert proposer.calls == K and judge_llm.calls == K
    cf = runner.counterfactual(res.run_id, resample=[PROP[0]], run_seed=99, allow_effects=("irreproducible",))
    assert proposer.calls == K + 1 and judge_llm.calls == K + 1
    assert cf.calls.fresh == {PROP[0]: 1, WM[0]: 1}


def test_fake_llm_demo_is_reproducible_end_to_end():
    def run_once():
        llm = FakeLLM(lambda r: "ANSWER: " + ("5", "13", "7")[r["seed"] % 3])
        phi = PhiExecutor(MajorityVote())
        runner = Runner(MemoryLog(), {
            "prop": LLMProposerExecutor(llm, model=MODEL, template=PROPOSE, extractor=ANSWER), "phi": phi},
            run_seed=3)
        res = runner.run(build_s1s2(7, proposer_kind="prop", verifier_kind=None, selector=phi,
                                    params={"task": "t"}))
        return res.digest, res.terminal_output["final_answer"]

    assert run_once() == run_once()


def test_s1s2_over_http_stub_records_once_and_replays_for_attribution(monkeypatch):
    monkeypatch.setenv(KEY_ENV, FAKE_KEY)

    def responder(r):
        index = int(r["body"]["messages"][-1]["content"].split("Sample ")[1].split(".")[0])
        return openai_body(f"ANSWER: {PLANS[index]}", model="served-model-0613")

    with StubServer(responder) as srv:
        client = OpenAIChatClient(srv.url + "/v1", api_key_env=KEY_ENV)
        verifier = FakeVerifier(ENERGY)
        phi = PhiExecutor(ArgminEnergy(), ValidityFilter(required_fields=("final_answer",),
                                                         finite_fields=("energy",)))
        runner = Runner(MemoryLog(), {
            "prop": LLMProposerExecutor(client, model=MODEL, template=PROPOSE, extractor=ANSWER,
                                        params={"temperature": 0.8}),
            "wm": VerifierExecutor(verifier, checkpoint="jepa-ckpt-A"), "phi": phi})
        res = runner.run(build_s1s2(K, proposer_kind="prop", verifier_kind="wm", selector=phi,
                                    params={"task": "reach the goal"}))
        assert res.terminal_output["final_answer"] == "13" and srv.count == K
        assert res.output(PROP[0])["llm"]["served_model"] == "served-model-0613"
        shapley = phi_game(runner.log, res.run_id, res.terminal_id, gold="13").shapley()
        cf = runner.counterfactual(res.run_id, remove=[PROP[4]])
        assert srv.count == K and client.http_calls == K  # Shapley + counterfactual: zero HTTP calls
    assert sum(shapley.values()) == 1 and cf.terminal_output["final_answer"] == "13"
    assert all(req["headers"]["authorization"] == f"Bearer {FAKE_KEY}" for req in srv.requests)
    for rid in (res.run_id, cf.run_id):
        assert FAKE_KEY not in log_text(runner.log, rid)

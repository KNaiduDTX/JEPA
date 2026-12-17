"""LLM executors through the Runner: record once / replay with zero calls, counterfactual
pins, key hygiene in the log, recorded failures, billing, strict judge parsing."""

from __future__ import annotations

import pytest

from jepadag.activities import Context, activity_key
from jepadag.adapters.llm import (
    BILLING_KIND,
    CHAT_KIND,
    EXTRACT_LAST_LINE,
    EXTRACT_LAST_NUMBER,
    EXTRACT_STRIP,
    LLM_EFFECT,
    SCORE_JSON,
    SCORE_LINE,
    AnswerExtractor,
    AnthropicMessagesClient,
    FakeLLM,
    LLMJudgeExecutor,
    LLMProposerExecutor,
    LLMTerminalError,
    OllamaChatClient,
    OpenAIChatClient,
    PriceTable,
    PromptTemplate,
    ScriptedClient,
    json_field_extractor,
    regex_extractor,
)
from jepadag.canonical import canonical_dumps
from jepadag.graph import NodeSpec, NodeState
from jepadag.log import EventType, MemoryLog
from jepadag.runner import CounterfactualViolation, Runner, TerminalError, verify_run

from ._llm_fixtures import (
    FAKE_KEY,
    KEY_ENV,
    StubServer,
    anthropic_body,
    count_events,
    log_text,
    no_sleep,
    openai_body,
)

ASK = PromptTemplate("ask", user="Q: {{params.question}}\nAnswer with a number.", system="You are terse.")
JUDGE = PromptTemplate("judge", user="Question: {{params.question}}\nAnswer: {{answer}}\nReply 'SCORE: n' (0-10).")
MODEL = "stub-model"


def passthrough(ctx: Context) -> dict:
    (value,) = ctx.inputs.values()
    return {"final_answer": value["final_answer"], "seen": True}


def other(ctx: Context) -> dict:
    return {"final_answer": ctx.params.get("v", 0)}


def specs(question="2+2?"):
    return [
        NodeSpec("ask", "llm", params={"question": question}),
        NodeSpec("down", "pass", inputs=("ask",)),
        NodeSpec("side", "other", params={"v": 1}),
    ]


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv(KEY_ENV, FAKE_KEY)
    return FAKE_KEY


def openai_runner(srv, log=None, **kw):
    client = OpenAIChatClient(srv.url + "/v1", api_key_env=KEY_ENV, sleep=no_sleep)
    exe = LLMProposerExecutor(client, model=MODEL, template=ASK, extractor=EXTRACT_LAST_NUMBER,
                              params={"temperature": 0.7, "max_tokens": 32}, **kw)
    log = log if log is not None else MemoryLog()
    return Runner(log, {"llm": exe, "pass": passthrough, "other": other}), exe, client


# ----------------------------------------------------------------- record once / replay


def test_record_once_then_replay_makes_zero_http_calls(key):
    with StubServer(lambda r: openai_body("I think 4")) as srv:
        runner, exe, client = openai_runner(srv)
        res = runner.run(specs())
        assert res.status == "completed" and srv.count == 1
        out = res.output("ask.g0")
        assert out["final_answer"] == 4 and out["text"] == "I think 4" and out["finish_reason"] == "stop"
        assert out["usage"] == {"input_tokens": 11, "output_tokens": 7}
        assert out["llm"]["fingerprint"] == exe.fingerprint_sha256 and out["llm"]["served_model"] == MODEL
        assert res.output("down.g1")["final_answer"] == 4
        assert count_events(runner.log, res.run_id, EventType.ACTIVITY_RECORDED, "ask.g0", CHAT_KIND) == 1

        # verification, loading and an offline re-evaluation never call out
        assert verify_run(runner.log, res.run_id, strict=True).ok
        ctx = Context.from_graph(runner.load(res.run_id), "ask.g0")
        assert ctx.store.sealed and exe(ctx) == out and ctx.replayed_calls == 1 and ctx.fresh_calls == 0
        assert srv.count == 1 and client.http_calls == 1


def test_recorded_request_is_the_content_address(key):
    with StubServer(lambda r: openai_body("4")) as srv:
        runner, exe, _ = openai_runner(srv)
        res = runner.run(specs())
    (event,) = [e for e in runner.log.read(res.run_id) if e.type == EventType.ACTIVITY_RECORDED]
    request = event.payload["request"]
    assert set(request) == {"provider", "model", "messages", "params", "seed", "template"}
    assert request["provider"] == "openai-compatible" and request["model"] == MODEL
    assert request["messages"] == [{"role": "system", "content": "You are terse."},
                                   {"role": "user", "content": "Q: 2+2?\nAnswer with a number."}]
    assert request["params"] == {"max_tokens": 32, "temperature": 0.7}
    assert request["template"] == ASK.describe() and request["template"]["sha256"] == ASK.sha256
    assert isinstance(request["seed"], int) and request["seed"] == srv.requests[0]["body"]["seed"]
    assert event.payload["fingerprint"] == exe.call_fingerprint
    assert event.payload["key"] == activity_key(CHAT_KIND, request, exe.call_fingerprint)
    assert event.payload["result"]["ok"] is True and event.payload["result"]["text"] == "4"


def test_retry_after_a_post_record_failure_replays_without_a_second_call(key):
    with StubServer(lambda r: openai_body("4")) as srv:
        runner, exe, _ = openai_runner(srv)

        def flaky(ctx: Context) -> dict:
            out = exe(ctx)
            if ctx.attempt == 1:
                raise RuntimeError("crash after the completion was recorded")
            return out

        runner.registry["llm"] = flaky
        res = runner.run(specs())
    assert res.status == "completed" and res.graph.nodes["ask.g0"].attempts == 2
    assert srv.count == 1
    assert count_events(runner.log, res.run_id, EventType.ACTIVITY_REPLAYED, "ask.g0") == 1


def test_seed_comes_from_ctx_rng_and_is_stable_per_run_seed(key):
    with StubServer(lambda r: openai_body("4")) as srv:
        log = MemoryLog()
        client = OpenAIChatClient(srv.url, api_key_env=KEY_ENV)
        reg = {"llm": LLMProposerExecutor(client, model=MODEL, template=ASK), "pass": passthrough, "other": other}
        Runner(log, reg, run_seed=1).run(specs(), run_id="a")
        Runner(log, reg, run_seed=1).run(specs(), run_id="b")
        Runner(log, reg, run_seed=2).run(specs(), run_id="c")
        reg["llm"] = LLMProposerExecutor(client, model=MODEL, template=ASK, seed=77)
        Runner(log, reg, run_seed=2).run(specs(), run_id="d")
        reg["llm"] = LLMProposerExecutor(client, model=MODEL, template=ASK, seed=None)
        Runner(log, reg, run_seed=2).run(specs(), run_id="e")
    seeds = [r["body"].get("seed") for r in srv.requests]
    assert seeds[0] == seeds[1] != seeds[2] and seeds[3] == 77 and seeds[4] is None
    assert all(0 <= s < 2**31 for s in seeds[:3])


# -------------------------------------------------------------------- counterfactuals


def test_counterfactual_pins_make_zero_http_calls(key):
    with StubServer(lambda r: openai_body("4")) as srv:
        runner, exe, client = openai_runner(srv)
        base = runner.run(specs())
        assert srv.count == 1
        for mode in ("replay", "copy"):
            cf = runner.counterfactual(base.run_id, replace_outputs={"side.g0": {"final_answer": 9}},
                                       pinned_mode=mode)
            assert cf.status == "completed" and cf.output("ask.g0") == base.output("ask.g0")
            assert cf.calls.total_fresh == 0
            assert count_events(runner.log, cf.run_id, EventType.ACTIVITY_PINNED, "ask.g0") == 1
        assert cf.graph.billed_cost() == 0.0
        # downstream-of-the-intervention reuse: the LLM node is unchanged, so it is reused
        cf = runner.counterfactual(base.run_id, replace_outputs={"side.g0": {"final_answer": 9}},
                                   reuse_unchanged=True)
        assert srv.count == 1 and client.http_calls == 1


def test_resample_is_a_new_sample_and_a_new_call(key):
    replies = iter(["4", "5"])
    with StubServer(lambda r: openai_body(next(replies))) as srv:
        runner, exe, _ = openai_runner(srv)
        base = runner.run(specs())
        # a hosted model call is declared irreproducible: the core refuses to re-execute it
        # in a counterfactual unless the caller opts in (it would be a new, billed sample)
        with pytest.raises(CounterfactualViolation):
            runner.counterfactual(base.run_id, resample=["ask.g0"])
        assert srv.count == 1
        cf = runner.counterfactual(base.run_id, resample=["ask.g0"], allow_effects=("irreproducible",))
        assert srv.count == 2
    assert exe.irreproducible is True and exe.effect == LLM_EFFECT == "irreproducible"
    assert base.output("ask.g0")["final_answer"] == 4 and cf.output("ask.g0")["final_answer"] == 5
    assert cf.output("down.g1")["final_answer"] == 5
    assert cf.calls.fresh == {"ask.g0": 1}


def test_changed_template_under_pins_refuses_instead_of_calling_out(key):
    with StubServer(lambda r: openai_body("4")) as srv:
        runner, exe, client = openai_runner(srv)
        base = runner.run(specs())
        changed = PromptTemplate("ask", user="Q: {{params.question}} Think first.", system="You are terse.")
        assert changed.sha256 != ASK.sha256
        runner.registry["llm"] = LLMProposerExecutor(client, model=MODEL, template=changed,
                                                     extractor=EXTRACT_LAST_NUMBER,
                                                     params={"temperature": 0.7, "max_tokens": 32})
        with pytest.raises(CounterfactualViolation):
            runner.counterfactual(base.run_id, replace_outputs={"side.g0": {"final_answer": 9}})
        runner.registry["llm"] = LLMProposerExecutor(client, model="another-model", template=ASK,
                                                     extractor=EXTRACT_LAST_NUMBER,
                                                     params={"temperature": 0.7, "max_tokens": 32})
        with pytest.raises(CounterfactualViolation):
            runner.counterfactual(base.run_id, replace_outputs={"side.g0": {"final_answer": 9}})
        assert srv.count == 1


def test_changed_extractor_under_pins_is_refused_without_a_call(key):
    with StubServer(lambda r: openai_body("4")) as srv:
        runner, exe, client = openai_runner(srv)
        base = runner.run(specs())
        sneaky = AnswerExtractor("last_number", lambda text: 4, version="2")  # same answer, other identity
        other_exe = LLMProposerExecutor(client, model=MODEL, template=ASK, extractor=sneaky,
                                        params={"temperature": 0.7, "max_tokens": 32})
        assert other_exe.fingerprint_sha256 != exe.fingerprint_sha256
        assert other_exe.call_fingerprint == exe.call_fingerprint
        runner.registry["llm"] = other_exe
        with pytest.raises(CounterfactualViolation):
            runner.counterfactual(base.run_id, replace_outputs={"side.g0": {"final_answer": 9}})
        assert srv.count == 1


# -------------------------------------------------------------------------- key hygiene


def test_key_never_reaches_the_log_the_hash_inputs_or_the_outputs(key):
    def echo(r):
        # a hostile/buggy server that echoes the credential into its reply metadata
        if r["n"] == 1:
            return openai_body("4")
        return 401, {"error": {"message": f"bad key {r['headers']['authorization']}"}}

    with StubServer(echo) as srv:
        runner, exe, client = openai_runner(srv)
        ok = runner.run(specs(), run_id="ok")
        bad = runner.run(specs("3+3?"), run_id="bad")
        assert srv.requests[0]["headers"]["authorization"] == f"Bearer {FAKE_KEY}"
    assert bad.graph.nodes["ask.g0"].state == NodeState.FAILED
    assert bad.graph.nodes["ask.g0"].error["reason"] == "auth"
    for rid in ("ok", "bad"):
        text = log_text(runner.log, rid)
        assert FAKE_KEY not in text and FAKE_KEY[8:] not in text
    assert "[redacted]" in log_text(runner.log, "bad")  # the echoed credential was scrubbed, not logged
    hashed = canonical_dumps([exe.fingerprint, exe.call_fingerprint, client.describe(), ASK.describe()])
    assert FAKE_KEY not in hashed and FAKE_KEY not in repr(exe.__dict__) + repr(client.__dict__)
    assert KEY_ENV not in canonical_dumps(exe.call_fingerprint)  # not even the variable name is hashed
    for nid, out in ok.outputs.items():
        assert FAKE_KEY not in canonical_dumps(out)


def test_anthropic_key_hygiene_through_the_runner(key):
    with StubServer(lambda r: anthropic_body("4")) as srv:
        client = AnthropicMessagesClient(srv.url, api_key_env=KEY_ENV)
        exe = LLMProposerExecutor(client, model="claude-stub", template=ASK, params={"max_tokens": 64})
        runner = Runner(MemoryLog(), {"llm": exe, "pass": passthrough, "other": other})
        res = runner.run(specs())
    assert srv.requests[0]["headers"]["x-api-key"] == FAKE_KEY
    assert "seed" not in srv.requests[0]["body"] and "temperature" not in srv.requests[0]["body"]
    assert FAKE_KEY not in log_text(runner.log, res.run_id)
    (event,) = [e for e in runner.log.read(res.run_id) if e.type == EventType.ACTIVITY_RECORDED]
    assert event.payload["request"]["seed"] is None


def test_unsupported_parameters_are_refused_at_construction():
    with pytest.raises(ValueError, match="does not accept"):
        LLMProposerExecutor(AnthropicMessagesClient(), model="m", template=ASK, params={"temperature": 0.2})
    with pytest.raises(ValueError, match="accepts no seed"):
        LLMProposerExecutor(AnthropicMessagesClient(), model="m", template=ASK, seed=5)
    with pytest.raises(ValueError, match="does not accept"):
        LLMProposerExecutor(OpenAIChatClient(), model="m", template=ASK, params={"top_k": 5})
    LLMProposerExecutor(OllamaChatClient(), model="m", template=ASK, params={"top_k": 5})
    LLMProposerExecutor(AnthropicMessagesClient(sampling_params=True), model="m", template=ASK,
                        params={"temperature": 0.2})
    for bad in ({"temp": 1}, {"max_tokens": 0}, {"temperature": float("nan")}, {"stop": []}):
        with pytest.raises(ValueError):
            LLMProposerExecutor(FakeLLM(), model="m", template=ASK, params=bad)
    with pytest.raises(TypeError):
        LLMProposerExecutor(FakeLLM(), model="m", template=ASK, extractor=str.strip)
    with pytest.raises(TypeError):
        LLMProposerExecutor(object(), model="m", template=ASK)


# ----------------------------------------------------------------- failures are recorded


def run_one(client, **kw):
    exe = LLMProposerExecutor(client, model=MODEL, template=ASK, **kw)
    runner = Runner(MemoryLog(), {"llm": exe, "pass": passthrough, "other": other}, max_retries=3)
    return runner, exe, runner.run(specs())


def test_timeout_fails_the_node_once_and_is_replayed_from_the_log(key):
    with StubServer(lambda r: (200, openai_body("late"), {}, {"sleep": 1.0})) as srv:
        client = OpenAIChatClient(srv.url, api_key_env=KEY_ENV, timeout=0.15, max_retries=3, sleep=no_sleep)
        runner, exe, res = run_one(client)
        rec = res.graph.nodes["ask.g0"]
        assert rec.state == NodeState.FAILED and rec.error["reason"] == "timed_out" and rec.attempts == 1
        assert client.http_calls == 1  # neither the client nor the runner retried a timeout
        ctx = Context.from_graph(runner.load(res.run_id), "ask.g0")
        with pytest.raises(Exception) as err:
            exe(ctx)
        assert getattr(err.value, "reason", None) == "timed_out" and client.http_calls == 1
    (event,) = [e for e in runner.log.read(res.run_id) if e.type == EventType.ACTIVITY_RECORDED]
    assert event.payload["result"]["ok"] is False and event.payload["result"]["reason"] == "timed_out"


def test_timeout_flag_mode_follows_the_timed_out_convention(key):
    with StubServer(lambda r: (200, openai_body("late"), {}, {"sleep": 1.0})) as srv:
        client = OpenAIChatClient(srv.url, api_key_env=KEY_ENV, timeout=0.15, sleep=no_sleep)
        runner, exe, res = run_one(client, on_timeout="flag")
        out = res.output("ask.g0")
        assert out["timed_out"] is True and out["final_answer"] is None and out["text"] is None
        cf = runner.counterfactual(res.run_id, replace_outputs={"side.g0": {"final_answer": 9}})
        assert cf.output("ask.g0") == out and client.http_calls == 1


@pytest.mark.parametrize("reply,reason,calls", [
    ((400, {"error": "bad"}), "bad_request", 1),
    ((401, {"error": "who"}), "auth", 1),
    ((200, "not json"), "bad_response", 1),
    ((200, {"choices": []}), "bad_response", 1),
    ((503, "busy"), "unavailable", 3),
    ((429, "slow"), "rate_limited", 3),
])
def test_http_failures_fail_closed_with_a_reason_and_bounded_calls(key, reply, reason, calls):
    with StubServer(lambda r: reply) as srv:
        client = OpenAIChatClient(srv.url, api_key_env=KEY_ENV, max_retries=2, sleep=no_sleep)
        runner, exe, res = run_one(client)
    rec = res.graph.nodes["ask.g0"]
    assert rec.state == NodeState.FAILED and rec.error["reason"] == reason and rec.attempts == 1
    assert srv.count == calls  # runner max_retries=3 does not multiply the client's bound
    assert res.graph.nodes["down.g1"].state != NodeState.COMPLETED


def test_refusal_and_content_filter_fail_closed_after_being_recorded(key):
    with StubServer(lambda r: openai_body("", finish="content_filter")) as srv:
        runner, exe, res = run_one(OpenAIChatClient(srv.url, api_key_env=KEY_ENV))
    assert res.graph.nodes["ask.g0"].error["reason"] == "refused"
    assert count_events(runner.log, res.run_id, EventType.ACTIVITY_RECORDED, "ask.g0", CHAT_KIND) == 1
    with StubServer(lambda r: anthropic_body(None, blocks=[], stop_reason="refusal")) as srv:
        runner, exe, res = run_one(AnthropicMessagesClient(srv.url, api_key_env=KEY_ENV))
    assert res.graph.nodes["ask.g0"].error["reason"] == "refused"


def test_non_terminal_client_exceptions_propagate_and_record_nothing():
    client = ScriptedClient([RuntimeError("boom"), "7"])
    runner, exe, res = run_one(client, extractor=EXTRACT_LAST_NUMBER)
    assert res.status == "completed" and res.output("ask.g0")["final_answer"] == 7
    assert res.graph.nodes["ask.g0"].attempts == 2 and client.calls == 2
    assert count_events(runner.log, res.run_id, EventType.ACTIVITY_RECORDED, "ask.g0") == 1


@pytest.mark.parametrize("reply", [{"text": 5}, {"finish_reason": "stop"}, 42, None,
                                   {"text": "x", "usage": "many"}, {"text": "x", "finish_reason": 3}])
def test_malformed_client_return_values_fail_closed(reply):
    client = ScriptedClient(lambda r: reply) if not isinstance(reply, dict) else ScriptedClient(lambda r: dict(reply))
    client.complete = lambda request, _r=reply: _r  # bypass the script normalisation
    runner, exe, res = run_one(client)
    assert res.graph.nodes["ask.g0"].error["reason"] == "bad_response"


def test_extractor_without_an_answer_fails_closed():
    for extractor, text in ((EXTRACT_LAST_NUMBER, "no digits here"), (EXTRACT_STRIP, "   "),
                            (json_field_extractor("answer"), "not json"),
                            (regex_extractor(r"ANSWER: (\w+)"), "I refuse"),
                            (AnswerExtractor("boom", lambda t: 1 / 0), "x")):
        runner, exe, res = run_one(ScriptedClient(lambda r, t=text: t), extractor=extractor)
        assert res.graph.nodes["ask.g0"].error["reason"] == "no_answer", extractor.name


def test_builtin_extractors():
    assert EXTRACT_LAST_LINE("a\n\n b \n") == "b" and EXTRACT_LAST_LINE("\n") is None
    assert EXTRACT_LAST_NUMBER("x 3 then -4.5") == -4.5 and EXTRACT_LAST_NUMBER("12") == 12
    assert json_field_extractor("answer")('{"answer": [1, 2]}') == [1, 2]
    rx = regex_extractor(r"^ANSWER: (.+)$")
    assert rx("ANSWER: a\nblah\nANSWER: b ") == "b"
    assert rx.name == regex_extractor(r"^ANSWER: (.+)$").name != regex_extractor(r"^ANS: (.+)$").name


def test_template_rendering_is_strict_and_pure():
    t = PromptTemplate("t", user="{{ params.q }} | {{inputs.prop_00.final_answer}} | {{params.obj}} | {{key}}")
    ctx = {"params": {"q": "why", "obj": {"b": 1, "a": [2]}}, "inputs": {"prop_00": {"final_answer": 5}}, "key": "k"}
    assert t.messages(ctx) == [{"role": "user", "content": 'why | 5 | {"a":[2],"b":1} | k'}]
    assert PromptTemplate("t", user="{not} a {placeholder}").messages({})[0]["content"] == "{not} a {placeholder}"
    with pytest.raises(TerminalError):  # a malformed placeholder is refused at construction
        PromptTemplate("t", user="{not} {{ a placeholder }}")
    runner, exe, res = run_one(FakeLLM(), )
    assert res.status == "completed"
    bad = LLMProposerExecutor(FakeLLM(), model=MODEL, template=PromptTemplate("t", user="{{params.missing}}"))
    client = bad.client
    res = Runner(MemoryLog(), {"llm": bad, "pass": passthrough, "other": other}).run(specs())
    assert res.graph.nodes["ask.g0"].error["reason"] == "bad_template" and client.calls == 0
    assert PromptTemplate("t", user="a").sha256 != PromptTemplate("t", user="b").sha256
    assert PromptTemplate("t", user="a").sha256 != PromptTemplate("t", user="a", version="2").sha256
    assert PromptTemplate("t", user="a").sha256 != PromptTemplate("t", user="a", system="s").sha256


# ------------------------------------------------------------------------------ billing


def test_cost_from_usage_is_billed_once_and_never_on_replay(key):
    prices = PriceTable({MODEL: (2.0, 10.0)})
    expected = (11 * 2.0 + 7 * 10.0) / 1e6
    with StubServer(lambda r: openai_body("4")) as srv:
        runner, exe, _ = openai_runner(srv, prices=prices)
        res = runner.run(specs())
        assert res.graph.billed_cost("ask.g0") == pytest.approx(expected)
        assert res.graph.billed_cost() == pytest.approx(expected)
        assert count_events(runner.log, res.run_id, EventType.ACTIVITY_RECORDED, "ask.g0", BILLING_KIND) == 1
        cf = runner.counterfactual(res.run_id, replace_outputs={"side.g0": {"final_answer": 9}})
        assert cf.graph.billed_cost() == 0.0 and srv.count == 1
        # a changed price table does not disturb pins (the bill is keyed by the chat call)
        runner.registry["llm"] = LLMProposerExecutor(
            exe.client, model=MODEL, template=ASK, extractor=EXTRACT_LAST_NUMBER,
            params={"temperature": 0.7, "max_tokens": 32}, prices=PriceTable({MODEL: (99.0, 99.0)}))
        cf = runner.counterfactual(res.run_id, replace_outputs={"side.g0": {"final_answer": 9}})
        assert cf.graph.billed_cost() == 0.0 and srv.count == 1


def test_crash_between_chat_and_billing_still_bills_exactly_once(key):
    prices = PriceTable({MODEL: (2.0, 10.0)})
    with StubServer(lambda r: openai_body("4")) as srv:
        runner, exe, _ = openai_runner(srv, prices=prices)
        real_cost = prices.cost
        state = {"n": 0}

        def crash_once(model, usage):
            state["n"] += 1
            if state["n"] == 1:
                raise RuntimeError("crash before the bill was written")
            return real_cost(model, usage)

        prices.cost = crash_once
        res = runner.run(specs())
    assert res.status == "completed" and srv.count == 1 and res.graph.nodes["ask.g0"].attempts == 2
    assert res.graph.billed_cost() == pytest.approx((11 * 2.0 + 7 * 10.0) / 1e6)


def test_provider_cost_and_price_table_validation(key):
    def responder(r):
        body = openai_body("4")
        body["usage"]["cost"] = 0.0125
        return body

    with StubServer(responder) as srv:
        runner, exe, _ = openai_runner(srv, use_provider_cost=True)
        res = runner.run(specs())
    assert res.graph.billed_cost() == pytest.approx(0.0125)
    with pytest.raises(KeyError):
        LLMProposerExecutor(FakeLLM(), model="unpriced", template=ASK, prices=PriceTable({MODEL: (1, 1)}))
    with pytest.raises(ValueError):
        PriceTable({MODEL: (-1, 1)})
    with pytest.raises(ValueError):
        LLMProposerExecutor(FakeLLM(), model=MODEL, template=ASK, prices=PriceTable({MODEL: (1, 1)}),
                            use_provider_cost=True)
    no_price = Runner(MemoryLog(), {"llm": LLMProposerExecutor(FakeLLM(), model=MODEL, template=ASK),
                                    "pass": passthrough, "other": other}).run(specs())
    assert no_price.graph.billed_cost() == 0.0


# -------------------------------------------------------------------------------- judge


def judge_run(reply, **kw):
    client = ScriptedClient(lambda r: reply)
    judge = LLMJudgeExecutor(client, model=MODEL, template=JUDGE, **kw)
    runner = Runner(MemoryLog(), {"prop": lambda ctx: {"final_answer": 4, "text": "4"}, "judge": judge})
    res = runner.run([NodeSpec("prop_00", "prop", params={"question": "2+2?"}),
                      NodeSpec("wm_00", "judge", inputs=("prop_00",), params={"question": "2+2?"})])
    return runner, judge, client, res


def test_judge_emits_score_and_energy_and_replays():
    runner, judge, client, res = judge_run("Looks right.\nSCORE: 8.5\n")
    out = res.output("wm_00.g1")
    assert out["final_answer"] == 4 and out["score"] == 8.5 and out["energy"] == -8.5
    assert out["judge"]["text"].startswith("Looks right") and out["judge"]["llm"]["parser"] == SCORE_LINE.describe()
    assert client.requests[0]["messages"][0]["content"] == "Question: 2+2?\nAnswer: 4\nReply 'SCORE: n' (0-10)."
    ctx = Context.from_graph(runner.load(res.run_id), "wm_00.g1")
    assert judge(ctx) == out and client.calls == 1
    assert judge.irreproducible is True


def test_judge_zero_score_has_positive_zero_energy():
    _, _, _, res = judge_run("SCORE: 0")
    assert canonical_dumps(res.output("wm_00.g1")["energy"]) == canonical_dumps(0.0)


@pytest.mark.parametrize("reply", [
    "I would give this an 8 out of 10.",
    "SCORE: 8\nSCORE: 3",
    "SCORE: 8 because it is right",
    "The SCORE: 8",
    "SCORE: eight",
    "SCORE: 11",
    "SCORE: -1",
    "SCORE: nan",
    "SCORE: 1e3",
    "SCORE:",
    "score: 8",
    "",
    "SCORE: 8\nBut maybe SCORE: is not meaningful",
])
def test_judge_parsing_fails_closed(reply):
    runner, judge, client, res = judge_run(reply)
    rec = res.graph.nodes["wm_00.g1"]
    assert rec.state == NodeState.FAILED and rec.error["reason"] == "bad_score" and rec.attempts == 1
    assert "energy" not in (res.outputs.get("wm_00.g1") or {})


@pytest.mark.parametrize("reply,ok", [
    ('{"score": 7}', True),
    ('{"score": 7.5, "reason": "fine"}', True),
    ('{"score": true}', False),
    ('{"score": "7"}', False),
    ('{"score": NaN}', False),
    ('{"score": 7, "other": 1}', False),
    ('{"rating": 7}', False),
    ('Sure! {"score": 7}', False),
    ('[7]', False),
    ('{"score": 70}', False),
    ('{"score": 1, "score": 10}', False),
    ('{"score": 0, "reason": "wrong", "score": 10}', False),
    ('{"score": 7, "reason": "a", "reason": "b"}', False),
])
def test_judge_json_parser_is_strict(reply, ok):
    _, _, _, res = judge_run(reply, parser=SCORE_JSON)
    rec = res.graph.nodes["wm_00.g1"]
    assert (rec.state == NodeState.COMPLETED) is ok
    if not ok:
        assert rec.error["reason"] == "bad_score"


def test_judge_failures_and_configuration():
    client = ScriptedClient([LLMTerminalError("slow", reason="timed_out")])
    judge = LLMJudgeExecutor(client, model=MODEL, template=JUDGE)
    runner = Runner(MemoryLog(), {"prop": lambda ctx: {"final_answer": None, "timed_out": True}, "judge": judge})
    res = runner.run([NodeSpec("prop_00", "prop"), NodeSpec("wm_00", "judge", inputs=("prop_00",))])
    assert res.graph.nodes["wm_00.g1"].error["reason"] == "malformed_proposal" and client.calls == 0
    _, _, _, res = judge_run(LLMTerminalError("slow", reason="timed_out"))
    assert res.graph.nodes["wm_00.g1"].error["reason"] == "timed_out"
    with pytest.raises(ValueError):
        LLMJudgeExecutor(client, model=MODEL, template=JUDGE, score_range=(5, 5))
    with pytest.raises(ValueError):
        LLMJudgeExecutor(client, model=MODEL, template=JUDGE, energy_field="score")
    with pytest.raises(TypeError):
        LLMJudgeExecutor(client, model=MODEL, template=JUDGE, parser=float)
    a = LLMJudgeExecutor(client, model=MODEL, template=JUDGE)
    b = LLMJudgeExecutor(client, model=MODEL, template=JUDGE, score_range=(0, 5))
    assert a.fingerprint_sha256 != b.fingerprint_sha256 and a.fingerprint["role"] == "judge"


def test_fingerprint_covers_provider_model_template_and_extractor():
    base = dict(model=MODEL, template=ASK, extractor=EXTRACT_STRIP)
    ref = LLMProposerExecutor(FakeLLM(), **base)
    fp = ref.fingerprint
    assert fp["provider"] == "fake" and fp["model"] == MODEL and fp["template"]["sha256"] == ASK.sha256
    assert fp["extractor"] == {"name": "strip", "version": "1"}
    variants = [
        LLMProposerExecutor(FakeLLM(provider="other"), **base),
        LLMProposerExecutor(FakeLLM(), **{**base, "model": "m2"}),
        LLMProposerExecutor(FakeLLM(), **{**base, "template": PromptTemplate("ask", user="other")}),
        LLMProposerExecutor(FakeLLM(), **{**base, "extractor": EXTRACT_LAST_LINE}),
        LLMProposerExecutor(FakeLLM(), params={"temperature": 0.1}, **base),
        LLMProposerExecutor(FakeLLM(), seed=3, **base),
        LLMProposerExecutor(OpenAIChatClient("http://127.0.0.1:9/v1"), **base),
        LLMProposerExecutor(OpenAIChatClient("http://127.0.0.1:9/v2"), **base),
    ]
    hashes = {v.fingerprint_sha256 for v in variants} | {ref.fingerprint_sha256}
    assert len(hashes) == len(variants) + 1
    assert LLMProposerExecutor(FakeLLM(), **base).fingerprint_sha256 == ref.fingerprint_sha256


# ------------------------------------------------------------------- effect declaration


def test_effect_is_declared_logged_and_seen_by_a_guard(key):
    activities = pytest.importorskip("jepadag.activities")
    if not hasattr(activities, "EffectRefused"):
        pytest.skip("this jepadag core has no effect declarations")
    assert LLMProposerExecutor(FakeLLM(), model=MODEL, template=ASK).effect == "deterministic"
    assert LLMProposerExecutor(FakeLLM(), model=MODEL, template=ASK).irreproducible is False
    assert LLMProposerExecutor(ScriptedClient(["x"]), model=MODEL, template=ASK).effect == "irreproducible"
    assert LLMProposerExecutor(OllamaChatClient(), model=MODEL, template=ASK, effect="stochastic").effect == "stochastic"
    with pytest.raises(ValueError):
        LLMProposerExecutor(FakeLLM(), model=MODEL, template=ASK, effect="harmless")

    with StubServer(lambda r: openai_body("4")) as srv:
        runner, exe, client = openai_runner(srv, prices=PriceTable({MODEL: (1.0, 1.0)}))
        res = runner.run(specs())
        recorded = {e.payload["kind"]: e.payload.get("effect") for e in runner.log.read(res.run_id)
                    if e.type == EventType.ACTIVITY_RECORDED}
        assert recorded == {CHAT_KIND: "irreproducible", BILLING_KIND: "pure"}

        seen = []

        def guard(kind, effect, node_id):
            seen.append((kind, effect))
            if effect in activities.NON_REEXECUTABLE_EFFECTS:
                raise activities.EffectRefused(node_id, kind, effect)

        def ctx_for(store):
            return Context(run_id="r", node_id="ask.g0", key="ask", kind="llm", generation=0,
                           params={"question": "2+2?"}, inputs={}, run_seed=0, attempt=1, store=store, guard=guard)

        # a miss under a refusing guard never reaches the network ...
        with pytest.raises(activities.EffectRefused):
            exe(ctx_for(None))
        assert seen == [(CHAT_KIND, "irreproducible")] and srv.count == 1
        # ... and a replay is never guarded
        replay = Context.from_graph(runner.load(res.run_id), "ask.g0")
        replay.guard = guard
        assert exe(replay) == res.output("ask.g0") and len(seen) == 1 and srv.count == 1

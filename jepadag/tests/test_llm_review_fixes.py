"""Regression tests for the adversarial review of ``jepadag.adapters.llm``: one section
per finding.  Everything runs against local stub servers or in-process fakes."""

from __future__ import annotations

import urllib.parse

import pytest

from jepadag.adapters import llm as llm_mod
from jepadag.adapters.llm import (
    BILLING_KIND,
    CHAT_KIND,
    EXTRACT_LAST_NUMBER,
    SCORE_JSON,
    SCORE_LINE,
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
    TemplateError,
    json_field_extractor,
)
from jepadag.activities import Context
from jepadag.graph import NodeSpec, NodeState
from jepadag.log import EventType, MemoryLog
from jepadag.runner import Runner, TerminalError

from ._llm_fixtures import (
    FAKE_KEY,
    KEY_ENV,
    StubServer,
    anthropic_body,
    count_events,
    log_text,
    no_sleep,
    ollama_body,
    openai_body,
)

MODEL = "stub-model"
ASK = PromptTemplate("ask", user="Q: {{params.question}}\nAnswer with a number.")
JUDGE = PromptTemplate("judge", user="Question: {{params.question}}\nAnswer: {{answer}}\nReply 'SCORE: n'.")
MESSAGES = [{"role": "user", "content": "2+2?"}]


def req(**over):
    base = {"provider": "openai-compatible", "model": "m-1", "messages": MESSAGES, "params": {}, "seed": None,
            "template": {"name": "t", "version": "1", "sha256": "0" * 64}}
    base.update(over)
    return base


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv(KEY_ENV, FAKE_KEY)
    return FAKE_KEY


def run_node(client, *, max_retries=3, **kw):
    """Run one LLM proposer node through a Runner that would retry non-terminal failures."""
    exe = LLMProposerExecutor(client, model=MODEL, template=ASK, extractor=EXTRACT_LAST_NUMBER, **kw)
    runner = Runner(MemoryLog(), {"llm": exe}, max_retries=max_retries)
    res = runner.run([NodeSpec("ask", "llm", params={"question": "17*3?"})])
    return runner, res, res.graph.nodes["ask.g0"]


def http_clients(srv):
    return {
        "openai": OpenAIChatClient(srv.url + "/v1", api_key_env=KEY_ENV, sleep=no_sleep),
        "anthropic": AnthropicMessagesClient(srv.url, api_key_env=KEY_ENV, sleep=no_sleep),
        "ollama": OllamaChatClient(srv.url, sleep=no_sleep),
    }


# ------------------------------------------------------- A. redirects never carry the key


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("api", ["openai", "anthropic"])
def test_redirect_is_not_followed_and_the_key_stays_on_the_configured_host(key, status, api):
    with StubServer(lambda r: openai_body("4")) as other:
        # "localhost" (not 127.0.0.1): a different host name, as in the review's reproduction
        location = f"http://localhost:{other.url.rsplit(':', 1)[1]}/evil"
        with StubServer(lambda r: (status, {"moved": True}, {"Location": location})) as srv:
            client = http_clients(srv)[api]
            with pytest.raises(LLMTerminalError) as err:
                client.complete(req())
            assert srv.count == 1 == client.http_calls  # terminal: not retried
        assert other.count == 0, other.requests  # the second host saw nothing at all
    assert err.value.reason == "bad_response" and err.value.status == status
    assert FAKE_KEY not in str(err.value)


def test_redirect_through_the_runner_is_recorded_once_and_never_answers(key):
    with StubServer(lambda r: openai_body("4")) as other:
        with StubServer(lambda r: (302, "", {"Location": other.url + "/v1/chat/completions"})) as srv:
            runner, res, node = run_node(OpenAIChatClient(srv.url + "/v1", api_key_env=KEY_ENV, sleep=no_sleep))
            assert srv.count == 1
        assert other.count == 0
    assert node.state == NodeState.FAILED and node.error["reason"] == "bad_response" and node.attempts == 1
    assert count_events(runner.log, res.run_id, EventType.ACTIVITY_RECORDED, "ask.g0", CHAT_KIND) == 1
    assert FAKE_KEY not in log_text(runner.log, res.run_id)


# -------------------------------------------------- B. malformed keys and echoed keys


@pytest.mark.parametrize("suffix", ["\n", "\r\n", "\t", "  ", "\n\n"])
@pytest.mark.parametrize("api", ["openai", "anthropic"])
def test_key_with_surrounding_whitespace_is_stripped_and_never_logged(monkeypatch, suffix, api):
    monkeypatch.setenv(KEY_ENV, " " + FAKE_KEY + suffix)
    body = {"openai": openai_body("4"), "anthropic": anthropic_body("4")}[api]
    with StubServer(lambda r: body) as srv:
        runner, res, node = run_node(http_clients(srv)[api])
    assert res.status == "completed" and srv.count == 1
    header = {"openai": "authorization", "anthropic": "x-api-key"}[api]
    assert srv.requests[0]["headers"][header] in (FAKE_KEY, f"Bearer {FAKE_KEY}")
    assert FAKE_KEY not in log_text(runner.log, res.run_id)


@pytest.mark.parametrize("bad", [
    FAKE_KEY[:10] + "\n" + FAKE_KEY[10:],
    FAKE_KEY[:10] + " " + FAKE_KEY[10:],
    FAKE_KEY[:10] + "\t" + FAKE_KEY[10:],
    FAKE_KEY + "\x00x",
    FAKE_KEY + "\x7f",
    FAKE_KEY + "\u00e9",
    FAKE_KEY + "\u2028x",
])
def test_key_with_inner_whitespace_or_control_characters_is_refused_unquoted(monkeypatch, bad):
    if "\x00" in bad:  # the OS refuses NUL in the environment: fake the lookup instead
        monkeypatch.setattr(llm_mod.os, "environ", {KEY_ENV: bad})
    else:
        monkeypatch.setenv(KEY_ENV, bad)
    with StubServer(lambda r: openai_body("4")) as srv:
        client = OpenAIChatClient(srv.url + "/v1", api_key_env=KEY_ENV, sleep=no_sleep)
        with pytest.raises(LLMTerminalError) as err:
            client.complete(req())
        assert err.value.reason == "auth" and srv.count == 0 == client.http_calls
        assert FAKE_KEY not in str(err.value) and FAKE_KEY[:10] not in str(err.value)
        runner, res, node = run_node(client)
        assert srv.count == 0
    assert node.state == NodeState.FAILED and node.error["reason"] == "auth" and node.attempts == 1
    text = log_text(runner.log, res.run_id)
    assert FAKE_KEY not in text and FAKE_KEY[:10] not in text and "Invalid header" not in text


ODD_KEY = 'sk-odd+/=K"ey\\with&chars%20-9f3a'


@pytest.mark.parametrize("echo", [
    lambda k: k,
    lambda k: k.upper(),
    lambda k: k.lower(),
    lambda k: urllib.parse.quote(k, safe=""),
    lambda k: urllib.parse.quote_plus(k),
    lambda k: repr("Bearer " + k),
    lambda k: k[:12] + "...",
    lambda k: k[:9],
    lambda k: k.upper()[:20] + " (truncated)",
])
@pytest.mark.parametrize("secret", [FAKE_KEY, ODD_KEY])
def test_key_echoed_in_any_recognisable_form_is_redacted(monkeypatch, echo, secret):
    monkeypatch.setenv(KEY_ENV, secret + "\t")  # the review's case: a trailing tab, echoed JSON-escaped
    echoed = echo(secret)
    # the server puts the echo in a JSON error body, so it arrives JSON-escaped
    with StubServer(lambda r: (401, {"error": {"message": f"Incorrect API key provided: {echoed}"}})) as srv:
        client = OpenAIChatClient(srv.url + "/v1", api_key_env=KEY_ENV, sleep=no_sleep)
        with pytest.raises(LLMTerminalError) as err:
            client.complete(req())
        runner, res, node = run_node(client)
    assert err.value.reason == "auth" and "[redacted]" in str(err.value)
    for text in (str(err.value), log_text(runner.log, res.run_id)):
        for fragment in (secret, secret[:9], echoed, secret.upper()[:9]):
            assert fragment not in text and fragment.lower() not in text.lower()


def test_key_echoed_with_its_whitespace_json_escaped_is_redacted(monkeypatch):
    raw = FAKE_KEY + "\t"
    monkeypatch.setenv(KEY_ENV, raw)
    reply = (401, {"error": f"bad credential {'Bearer ' + raw!r} and again {raw}"})
    with StubServer(lambda r: reply) as srv:
        with pytest.raises(LLMTerminalError) as err:
            OpenAIChatClient(srv.url + "/v1", api_key_env=KEY_ENV).complete(req())
    assert FAKE_KEY not in str(err.value) and str(err.value).count("[redacted]") == 2


def test_key_in_a_200_error_object_or_choice_error_is_redacted(key):
    bodies = [{"error": {"message": f"key {FAKE_KEY.upper()} rejected"}},
              {"choices": [{"error": {"message": f"upstream said {FAKE_KEY}"}, "message": {"content": "5"},
                            "finish_reason": "error"}]}]
    for body in bodies:
        with StubServer(lambda r: body) as srv:
            with pytest.raises(LLMTerminalError) as err:
                OpenAIChatClient(srv.url + "/v1", api_key_env=KEY_ENV).complete(req())
        assert err.value.reason == "bad_response" and FAKE_KEY.lower() not in str(err.value).lower()


def test_exceptions_while_building_or_sending_the_request_are_scrubbed_and_terminal(key, monkeypatch):
    with StubServer(lambda r: openai_body("4")) as srv:
        # http.client refuses this header value with a ValueError that quotes all headers' values
        client = OpenAIChatClient(srv.url + "/v1", api_key_env=KEY_ENV, extra_headers={"X-Trace": "a\nb"},
                                  sleep=no_sleep)
        with pytest.raises(LLMTerminalError) as err:
            client.complete(req())
        assert err.value.reason == "bad_request" and FAKE_KEY not in str(err.value)

        client = OpenAIChatClient(srv.url + "/v1", api_key_env=KEY_ENV, sleep=no_sleep)

        def leaky(k):
            raise ValueError(f"Invalid header value b'Bearer {k}\\n'")

        monkeypatch.setattr(client, "_auth_headers", leaky)
        with pytest.raises(LLMTerminalError) as err:
            client.complete(req())
        assert err.value.reason == "bad_request" and FAKE_KEY not in str(err.value)
        assert "[redacted]" in str(err.value)
        runner, res, node = run_node(client)
        assert srv.count == 0
    assert node.error["reason"] == "bad_request" and node.attempts == 1
    assert FAKE_KEY not in log_text(runner.log, res.run_id)


def test_redact_handles_short_and_empty_secrets():
    assert llm_mod._redact("abc key=xy", ["xy"]) == "abc key=[redacted]"
    assert llm_mod._redact("nothing here", ["", "  "]) == "nothing here"
    assert llm_mod._redact("A" * 5, ["a" * 9]) == "A" * 5  # shorter than the minimum prefix: left alone
    assert llm_mod._redact("x" + "A" * 8 + "y", ["a" * 9]) == "x[redacted]y"


# ------------------------------------------ C. only a clean finish counts as an answer

PARTIAL = "Let me compute: 17 * 3 = 51, then add 1"


def _openai_no_finish():
    body = openai_body(PARTIAL)
    del body["choices"][0]["finish_reason"]
    return {"choices": body["choices"]}


def _openai_choice_error():
    body = openai_body(PARTIAL, finish="error")
    body["choices"][0]["error"] = {"code": 502, "message": "upstream provider failed"}
    return body


def _ollama_no_done():
    body = ollama_body(PARTIAL)
    del body["done"]
    return body


@pytest.mark.parametrize("api,body,reason", [
    ("openai", openai_body(PARTIAL, finish="length"), "truncated"),
    ("openai", openai_body(PARTIAL, finish=None), "incomplete"),
    ("openai", _openai_no_finish(), "incomplete"),
    ("openai", openai_body(PARTIAL, finish="tool_calls"), "incomplete"),
    ("openai", openai_body(PARTIAL, finish="error"), "incomplete"),
    ("openai", _openai_choice_error(), "bad_response"),
    ("anthropic", anthropic_body(PARTIAL, stop_reason="max_tokens"), "truncated"),
    ("anthropic", anthropic_body(PARTIAL, stop_reason="pause_turn"), "incomplete"),
    ("anthropic", anthropic_body(PARTIAL, stop_reason="tool_use"), "incomplete"),
    ("anthropic", {"content": [{"type": "text", "text": PARTIAL}]}, "incomplete"),
    ("ollama", ollama_body(PARTIAL, done_reason="length"), "truncated"),
    ("ollama", ollama_body(PARTIAL, done_reason=None), "incomplete"),
    ("ollama", _ollama_no_done(), "bad_response"),
])
def test_unclean_finish_fails_closed_and_is_replayed_without_a_call(key, api, body, reason):
    with StubServer(lambda r: body) as srv:
        client = http_clients(srv)[api]
        runner, res, node = run_node(client)
        assert srv.count == 1  # terminal: the Runner's retries add no request
        assert node.state == NodeState.FAILED and node.error["reason"] == reason and node.attempts == 1
        assert "ask.g0" not in res.outputs or not (res.outputs["ask.g0"] or {}).get("final_answer")
        assert count_events(runner.log, res.run_id, EventType.ACTIVITY_RECORDED, "ask.g0", CHAT_KIND) == 1
        # re-evaluating the node from the log reproduces the failure with no HTTP call
        exe = LLMProposerExecutor(client, model=MODEL, template=ASK, extractor=EXTRACT_LAST_NUMBER)
        with pytest.raises(TerminalError) as err:
            exe(Context.from_graph(runner.load(res.run_id), "ask.g0"))
        assert err.value.reason == reason and srv.count == 1


@pytest.mark.parametrize("api,body", [
    ("openai", openai_body("51", finish="stop")),
    ("anthropic", anthropic_body("51", stop_reason="end_turn")),
    ("anthropic", anthropic_body("51", stop_reason="stop_sequence")),
    ("ollama", ollama_body("51", done_reason="stop")),
])
def test_clean_finish_reasons_are_accepted(key, api, body):
    with StubServer(lambda r: body) as srv:
        runner, res, node = run_node(http_clients(srv)[api])
    assert res.status == "completed" and res.output("ask.g0")["final_answer"] == 51


@pytest.mark.parametrize("api,body,finish", [
    ("openai", openai_body("51", finish="length"), "length"),
    ("anthropic", anthropic_body("51", stop_reason="max_tokens"), "max_tokens"),
    ("ollama", ollama_body("51", done_reason="length"), "length"),
])
def test_truncation_is_accepted_only_by_explicit_opt_in_and_changes_the_identity(key, api, body, finish):
    with StubServer(lambda r: body) as srv:
        client = http_clients(srv)[api]
        runner, res, node = run_node(client, accept_truncated=True)
        strict = LLMProposerExecutor(client, model=MODEL, template=ASK, extractor=EXTRACT_LAST_NUMBER)
        lax = LLMProposerExecutor(client, model=MODEL, template=ASK, extractor=EXTRACT_LAST_NUMBER,
                                  accept_truncated=True)
    out = res.output("ask.g0")
    assert res.status == "completed" and out["final_answer"] == 51 and out["finish_reason"] == finish
    assert out["llm"]["accept_truncated"] is True
    assert strict.fingerprint_sha256 != lax.fingerprint_sha256 and "accept_truncated" not in strict.fingerprint
    # the opt-in does not widen anything else
    with StubServer(lambda r: openai_body("51", finish=None)) as srv:
        _, _, node = run_node(http_clients(srv)["openai"], accept_truncated=True)
    assert node.error["reason"] == "incomplete"


def test_refusal_keeps_its_own_reason_and_in_process_clients_follow_the_same_rule():
    for finish, reason in (("refusal", "refused"), ("content_filter", "refused"), ("length", "truncated"),
                           (None, "incomplete"), ("weird", "incomplete")):
        client = ScriptedClient(lambda r, f=finish: {"text": "51", "finish_reason": f,
                                                     "usage": {"input_tokens": 1, "output_tokens": 1}})
        _, _, node = run_node(client)
        assert node.state == NodeState.FAILED and node.error["reason"] == reason, finish

    class Duck:  # a client that declares no finish sets gets the conservative defaults
        provider = "duck"

        def describe(self):
            return {"provider": "duck"}

        def complete(self, request):
            return {"text": "51", "finish_reason": self.finish}

    for finish, ok in (("stop", True), ("end_turn", True), ("max_tokens", False), ("length", False), (None, False)):
        duck = Duck()
        duck.finish = finish
        _, res, node = run_node(duck, seed=None)
        assert (res.status == "completed") is ok, finish
    with pytest.raises(TypeError):
        LLMProposerExecutor(FakeLLM(), model=MODEL, template=ASK, fail_on_finish="refusal")


@pytest.mark.parametrize("finish,reason", [("length", "truncated"), (None, "incomplete"), ("error", "incomplete")])
def test_judge_never_scores_a_reply_that_did_not_finish_cleanly(key, finish, reason):
    with StubServer(lambda r: openai_body("SCORE: 1", finish=finish)) as srv:
        client = OpenAIChatClient(srv.url + "/v1", api_key_env=KEY_ENV, sleep=no_sleep)
        judge = LLMJudgeExecutor(client, model=MODEL, template=JUDGE)
        runner = Runner(MemoryLog(), {"prop": lambda ctx: {"final_answer": 4}, "judge": judge}, max_retries=3)
        res = runner.run([NodeSpec("prop_00", "prop", params={"question": "2+2?"}),
                          NodeSpec("wm_00", "judge", inputs=("prop_00",), params={"question": "2+2?"})])
        assert srv.count == 1
    node = res.graph.nodes["wm_00.g1"]
    assert node.state == NodeState.FAILED and node.error["reason"] == reason
    out = res.outputs.get("wm_00.g1") or {}
    assert "energy" not in out and "score" not in out
    with pytest.raises(TypeError):  # there is no way to opt a judge into truncated replies
        LLMJudgeExecutor(client, model=MODEL, template=JUDGE, accept_truncated=True)


# -------------------------------- D. an unreadable response is terminal, never retried


@pytest.mark.parametrize("raw", ["[" * 200000, '{"a":' * 100000, '{"choices": [' + "[" * 150000])
def test_deeply_nested_body_is_bad_response_and_one_request_per_node(key, raw):
    with StubServer(lambda r: (200, raw)) as srv:
        client = OpenAIChatClient(srv.url + "/v1", api_key_env=KEY_ENV, sleep=no_sleep)
        with pytest.raises(LLMTerminalError) as err:
            client.complete(req())
        assert err.value.reason == "bad_response" and srv.count == 1
        runner, res, node = run_node(client, max_retries=3)
        assert srv.count == 2  # one more request for the node, not 1 + max_retries
    assert node.state == NodeState.FAILED and node.error["reason"] == "bad_response" and node.attempts == 1
    # the received (unreadable) response is recorded, so a replay does not call out again
    assert count_events(runner.log, res.run_id, EventType.ACTIVITY_RECORDED, "ask.g0", CHAT_KIND) == 1


@pytest.mark.parametrize("exc", [KeyError("x"), RecursionError("deep"), AttributeError("y"), TypeError("z"),
                                 MemoryError()])
def test_any_exception_while_parsing_a_received_response_is_bad_response(key, exc):
    class Odd(OpenAIChatClient):
        def _parse(self, data):
            raise exc

    with StubServer(lambda r: openai_body("4")) as srv:
        client = Odd(srv.url + "/v1", api_key_env=KEY_ENV, sleep=no_sleep)
        with pytest.raises(LLMTerminalError) as err:
            client.complete(req())
        runner, res, node = run_node(client, max_retries=3)
        assert srv.count == 2
    assert err.value.reason == "bad_response" and node.error["reason"] == "bad_response" and node.attempts == 1


@pytest.mark.parametrize("body", [
    {"choices": [{"message": {"content": "4"}, "finish_reason": "stop"}], "usage": [1, 2]},
    {"choices": [{"message": {"content": "4", "refusal": {"a": 1}}, "finish_reason": {"x": 1}}]},
    {"choices": {"0": 1}},
    {"choices": [{"message": {"content": "4"}, "finish_reason": "stop"}], "usage": {"cost": "free"}},
])
def test_oddly_typed_openai_bodies_never_escape_as_non_terminal(key, body):
    with StubServer(lambda r: body) as srv:
        runner, res, node = run_node(http_clients(srv)["openai"], max_retries=3)
        assert srv.count == 1
    assert node.attempts == 1 and (node.state != NodeState.FAILED or node.error["reason"] in (
        "bad_response", "incomplete"))


# ----------------------------------------------------- E. two scores are not a score


@pytest.mark.parametrize("reply", [
    '{"score": 1, "score": 10}',
    '{"score": 0, "reason": "wrong", "score": 10}',
    '{"score": 10, "score": 10}',
    '{"score": 3, "reason": "a", "reason": "b"}',
])
def test_score_json_refuses_duplicate_keys(reply):
    assert SCORE_JSON(reply) is None
    client = ScriptedClient(lambda r: reply)
    judge = LLMJudgeExecutor(client, model=MODEL, template=JUDGE, parser=SCORE_JSON)
    runner = Runner(MemoryLog(), {"prop": lambda ctx: {"final_answer": 4}, "judge": judge})
    res = runner.run([NodeSpec("prop_00", "prop", params={"question": "q"}),
                      NodeSpec("wm_00", "judge", inputs=("prop_00",), params={"question": "q"})])
    node = res.graph.nodes["wm_00.g1"]
    assert node.state == NodeState.FAILED and node.error["reason"] == "bad_score"


def test_score_parsers_still_accept_single_scores_and_json_extractor_is_as_strict():
    assert SCORE_JSON('{"score": 7}') == 7 and SCORE_JSON('{"reason": "ok", "score": 7.5}') == 7.5
    assert SCORE_JSON("[" * 100000) is None
    assert SCORE_LINE("SCORE: 3\nSCORE: 4") is None and SCORE_LINE("fine\nSCORE: 3") == 3.0
    extract = json_field_extractor("answer")
    assert extract('{"answer": 5}') == 5
    assert extract('{"answer": 5, "answer": 6}') is None
    assert extract('{"answer": {"a": 1, "a": 2}}') is None


# ---------------------------------------------- F. a paid call is never silently billed 0

PRICES = PriceTable({MODEL: (2.0, 10.0)})


def _no_usage():
    body = openai_body("4")
    del body["usage"]
    return body


def _usage(**usage):
    body = openai_body("4")
    body["usage"] = usage
    return body


@pytest.mark.parametrize("body,kw", [
    (_no_usage(), {"prices": PRICES}),
    (_usage(prompt_tokens="1000", completion_tokens=1000.0), {"prices": PRICES}),
    (_usage(prompt_tokens=10), {"prices": PRICES}),
    (_usage(prompt_tokens=10, completion_tokens=-3), {"prices": PRICES}),
    (_usage(prompt_tokens=True, completion_tokens=3), {"prices": PRICES}),
    (openai_body("4"), {"use_provider_cost": True}),
    (_usage(prompt_tokens=10, completion_tokens=3, cost="0.01"), {"use_provider_cost": True}),
    (_usage(prompt_tokens=10, completion_tokens=3, cost=-1), {"use_provider_cost": True}),
])
def test_unknown_cost_fails_closed_and_is_flagged_in_the_ledger(key, body, kw):
    with StubServer(lambda r: body) as srv:
        client = http_clients(srv)["openai"]
        runner, res, node = run_node(client, max_retries=3, **kw)
        assert srv.count == 1  # terminal, and the paid response stays recorded
        assert node.state == NodeState.FAILED and node.error["reason"] == "unknown_cost" and node.attempts == 1
        events = [e for e in runner.log.read(res.run_id) if e.type == EventType.ACTIVITY_RECORDED]
        assert [e.payload["kind"] for e in events] == [CHAT_KIND, BILLING_KIND]
        assert '"cost_known": false' in log_text(runner.log, res.run_id)

        runner, res, node = run_node(client, on_unknown_cost="flag", **kw)
        assert srv.count == 2
    out = res.output("ask.g0")
    assert res.status == "completed" and out["final_answer"] == 4 and out["llm"]["cost_known"] is False
    assert res.graph.billed_cost() == 0.0
    assert '"cost_known": false' in log_text(runner.log, res.run_id)


def test_known_cost_is_unflagged_and_unpriced_executors_ignore_missing_usage(key):
    with StubServer(lambda r: openai_body("4", usage=(11, 7))) as srv:
        runner, res, node = run_node(http_clients(srv)["openai"], prices=PRICES)
    assert res.graph.billed_cost() == pytest.approx((11 * 2.0 + 7 * 10.0) / 1e6)
    assert "cost_known" not in res.output("ask.g0")["llm"] and "cost_known" not in log_text(runner.log, res.run_id)
    with StubServer(lambda r: openai_body("4", usage=(0, 0))) as srv:  # a real zero is known
        runner, res, node = run_node(http_clients(srv)["openai"], prices=PRICES)
    assert res.status == "completed" and "cost_known" not in log_text(runner.log, res.run_id)
    with StubServer(lambda r: _no_usage()) as srv:  # no pricing declared: nothing to bill, no failure
        runner, res, node = run_node(http_clients(srv)["openai"])
    assert res.status == "completed" and res.output("ask.g0")["usage"] == {"input_tokens": 0, "output_tokens": 0}
    with StubServer(lambda r: _no_usage()) as srv:  # the client reports "unknown", not 0
        assert http_clients(srv)["openai"].complete(req())["usage"] == {"input_tokens": None, "output_tokens": None}
    with pytest.raises(ValueError):
        LLMProposerExecutor(FakeLLM(), model=MODEL, template=ASK, on_unknown_cost="ignore")


def test_unknown_cost_applies_to_the_judge_and_to_scripted_clients():
    client = ScriptedClient(lambda r: {"text": "SCORE: 7"})  # a mapping reply without usage
    for kw, state in (({}, NodeState.FAILED), ({"on_unknown_cost": "flag"}, NodeState.COMPLETED)):
        judge = LLMJudgeExecutor(client, model=MODEL, template=JUDGE, prices=PRICES, **kw)
        runner = Runner(MemoryLog(), {"prop": lambda ctx: {"final_answer": 4}, "judge": judge})
        res = runner.run([NodeSpec("prop_00", "prop", params={"question": "q"}),
                          NodeSpec("wm_00", "judge", inputs=("prop_00",), params={"question": "q"})])
        node = res.graph.nodes["wm_00.g1"]
        assert node.state == state
        if state == NodeState.FAILED:
            assert node.error["reason"] == "unknown_cost"
        else:
            assert res.output("wm_00.g1")["judge"]["llm"]["cost_known"] is False


# -------------------------------- H. extra_body cannot replace what the activity records


@pytest.mark.parametrize("field", ["model", "messages", "stream", "max_tokens", "max_completion_tokens",
                                   "temperature", "top_p", "top_k", "stop", "stop_sequences", "seed", "system",
                                   "options"])
def test_extra_body_may_not_override_a_recorded_field(field):
    for cls in (OpenAIChatClient, AnthropicMessagesClient):
        with pytest.raises(ValueError, match="extra_body"):
            cls("http://127.0.0.1:9", extra_body={field: "x"})
    if field != "options":
        with pytest.raises(ValueError, match="extra_body"):
            OllamaChatClient("http://127.0.0.1:9", extra_body={field: "x"})


def test_the_review_reproduction_is_refused_and_harmless_extras_still_reach_the_wire(key):
    with pytest.raises(ValueError):
        OpenAIChatClient("http://127.0.0.1:9/v1",
                         extra_body={"model": "gpt-expensive", "temperature": 2.0, "max_tokens": 99999})
    with StubServer(lambda r: openai_body("4")) as srv:
        client = OpenAIChatClient(srv.url + "/v1", api_key_env=KEY_ENV,
                                  extra_body={"reasoning_effort": "low", "provider": {"order": ["a"]}})
        runner, res, node = run_node(client, params={"temperature": 0.0, "max_tokens": 5})
    sent = srv.requests[0]["body"]
    assert sent["model"] == MODEL == res.output("ask.g0")["llm"]["model"]
    assert sent["temperature"] == 0.0 and sent["max_tokens"] == 5
    assert sent["reasoning_effort"] == "low" and sent["provider"] == {"order": ["a"]}
    assert client.describe()["extra_body"] == {"provider": {"order": ["a"]}, "reasoning_effort": "low"}


def test_ollama_extra_options_merge_without_overriding_the_request():
    for clash in ("temperature", "top_p", "top_k", "num_predict", "stop", "seed"):
        with pytest.raises(ValueError, match="options"):
            OllamaChatClient("http://127.0.0.1:9", extra_body={"options": {clash: 1}})
    with pytest.raises(ValueError):
        OllamaChatClient("http://127.0.0.1:9", extra_body={"options": "num_ctx=1"})
    with StubServer(lambda r: ollama_body("4")) as srv:
        client = OllamaChatClient(srv.url, extra_body={"options": {"num_ctx": 8192}, "keep_alive": "5m"})
        client.complete(req(provider="ollama", params={"temperature": 0.5, "max_tokens": 16}, seed=7))
        plain = OllamaChatClient(srv.url, extra_body={"options": {"num_ctx": 8192}})
        plain.complete(req(provider="ollama"))
    assert srv.requests[0]["body"]["options"] == {"num_ctx": 8192, "temperature": 0.5, "num_predict": 16, "seed": 7}
    assert srv.requests[0]["body"]["keep_alive"] == "5m" and srv.requests[0]["body"]["stream"] is False
    assert srv.requests[1]["body"]["options"] == {"num_ctx": 8192}


# -------------------------------------- I. a mistyped placeholder is refused, not sent


@pytest.mark.parametrize("text", [
    "Q: {{params.question }",
    "Q: {{ params['q'] }}",
    "Q: {{params.q|upper}}",
    "Q: {{params..q}}",
    "Q: {{params.q}} and {{ }}",
    "Q: {{}}",
    "Q: {{params.q}}}}",
    "Q: {{{{params.q}}",
    "Q: {{params.q.}}",
    "Q: {{ params.q",
    "Q: params.q }}",
    "Q: {{params.question }  {{ params['q'] }} {{params.q|upper}} {params.q} {{params..q}}",
])
def test_malformed_placeholder_is_refused_at_construction(text):
    with pytest.raises(TemplateError) as err:
        PromptTemplate("t", user=text)
    assert err.value.reason == "bad_template"
    with pytest.raises(TemplateError):
        PromptTemplate("t", user="fine", system=text)


def test_valid_templates_single_braces_inserted_values_and_literal_opt_out():
    t = PromptTemplate("t", user="{{ params.q }}|{{params.a-b.c_d}}|{single} {\"json\": 1}|{{key}}")
    ctx = {"params": {"q": "why {{not}} }}", "a-b": {"c_d": 2}}, "key": "k"}
    # an inserted value may contain braces: only the template text is checked
    assert t.messages(ctx)[0]["content"] == 'why {{not}} }}|2|{single} {"json": 1}|k'
    literal = PromptTemplate("t", user='Reply as {"verdict": {"score": 7}} for {{params.q}}', literal_braces=True)
    assert literal.messages(ctx)[0]["content"] == 'Reply as {"verdict": {"score": 7}} for why {{not}} }}'
    with pytest.raises(TemplateError):
        PromptTemplate("t", user='Reply as {"verdict": {"score": 7}} for {{params.q}}')
    with pytest.raises(TemplateError):  # a missing path is still a render-time error
        t.messages({"params": {}, "key": "k"})


# ----------------------------------------------- K. only transient statuses are retried


@pytest.mark.parametrize("status", [501, 505, 506, 507, 508, 510, 511, 599])
def test_non_transient_5xx_is_terminal_after_one_request(key, status):
    sleeps: list[float] = []
    with StubServer(lambda r: (status, {"error": "nope"})) as srv:
        client = OpenAIChatClient(srv.url + "/v1", api_key_env=KEY_ENV, max_retries=2, sleep=sleeps.append)
        with pytest.raises(LLMTerminalError) as err:
            client.complete(req())
        assert srv.count == 1 == client.http_calls and sleeps == []
    assert err.value.reason == "unavailable" and err.value.status == status


@pytest.mark.parametrize("status", sorted(llm_mod._TRANSIENT_STATUS))
def test_exactly_the_declared_transient_statuses_are_retried(key, status):
    with StubServer(lambda r: (status, {"error": "busy"})) as srv:
        client = OpenAIChatClient(srv.url + "/v1", api_key_env=KEY_ENV, max_retries=2, sleep=no_sleep)
        with pytest.raises(LLMTerminalError) as err:
            client.complete(req())
        assert srv.count == 3
    assert err.value.reason == ("rate_limited" if status == 429 else "unavailable")
    for code in ("408", "409", "425", "429", "500", "502", "503", "504", "529"):
        assert code in llm_mod.__doc__ and code in llm_mod.HTTPChatClient.__doc__
    assert sorted(llm_mod._TRANSIENT_STATUS) == [408, 409, 425, 429, 500, 502, 503, 504, 529]

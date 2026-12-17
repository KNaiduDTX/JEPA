"""LLM clients against a local stub HTTP server: wire shapes, bounded retries, terminal
reasons, fail-closed parsing and key hygiene.  No real network."""

from __future__ import annotations

import subprocess
import sys

import pytest

from jepadag.adapters.llm import (
    TERMINAL_REASONS,
    AnthropicMessagesClient,
    FakeLLM,
    LLMTerminalError,
    OllamaChatClient,
    OpenAIChatClient,
    ScriptedClient,
)
from jepadag.canonical import canonical_dumps

from ._llm_fixtures import FAKE_KEY, KEY_ENV, StubServer, anthropic_body, no_sleep, ollama_body, openai_body

MESSAGES = [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "2+2?"}]


def req(provider="openai-compatible", **over):
    base = {"provider": provider, "model": "m-1", "messages": MESSAGES,
            "params": {"max_tokens": 16, "temperature": 0.5, "stop": ["\n\n"]}, "seed": 1234,
            "template": {"name": "t", "version": "1", "sha256": "0" * 64}}
    base.update(over)
    return base


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv(KEY_ENV, FAKE_KEY)
    return FAKE_KEY


# ------------------------------------------------------------------------- wire shapes


def test_openai_request_and_response_shape(key):
    with StubServer(lambda r: openai_body("4", system_fingerprint="fp_1")) as srv:
        client = OpenAIChatClient(srv.url + "/v1", api_key_env=KEY_ENV)
        out = client.complete(req())
    (sent,) = srv.requests
    assert sent["path"] == "/v1/chat/completions"
    assert sent["headers"]["authorization"] == f"Bearer {FAKE_KEY}"
    assert sent["body"] == {"model": "m-1", "messages": MESSAGES, "stream": False, "max_tokens": 16,
                            "temperature": 0.5, "stop": ["\n\n"], "seed": 1234}
    assert out == {"text": "4", "finish_reason": "stop", "usage": {"input_tokens": 11, "output_tokens": 7},
                   "model": "stub-model", "extra": {"system_fingerprint": "fp_1"}}
    assert client.http_calls == 1


def test_openai_max_completion_tokens_field_and_provider_cost(key):
    def responder(r):
        body = openai_body("ok")
        body["usage"]["cost"] = 0.00042
        return body

    with StubServer(responder) as srv:
        client = OpenAIChatClient(srv.url, api_key_env=KEY_ENV, provider="openrouter",
                                  max_tokens_field="max_completion_tokens", extra_body={"usage": {"include": True}})
        out = client.complete(req(provider="openrouter", seed=None))
    body = srv.requests[0]["body"]
    assert body["max_completion_tokens"] == 16 and "max_tokens" not in body and "seed" not in body
    assert body["usage"] == {"include": True}
    assert out["provider_cost"] == 0.00042
    assert client.describe()["provider"] == "openrouter"


def test_openai_without_key_sends_no_auth_header(monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    with StubServer(lambda r: openai_body("local")) as srv:
        out = OpenAIChatClient(srv.url, api_key_env=KEY_ENV).complete(req())
    assert "authorization" not in srv.requests[0]["headers"] and out["text"] == "local"


def test_ollama_request_and_response_shape():
    with StubServer(lambda r: ollama_body("4")) as srv:
        client = OllamaChatClient(srv.url)
        out = client.complete(req(provider="ollama", params={"max_tokens": 16, "temperature": 0.5, "top_k": 40}))
    (sent,) = srv.requests
    assert sent["path"] == "/api/chat"
    assert sent["body"] == {"model": "m-1", "messages": MESSAGES, "stream": False,
                            "options": {"temperature": 0.5, "top_k": 40, "num_predict": 16, "seed": 1234}}
    assert "authorization" not in sent["headers"]
    assert out == {"text": "4", "finish_reason": "stop", "usage": {"input_tokens": 11, "output_tokens": 7},
                   "model": "stub-model"}


def test_anthropic_request_and_response_shape(key):
    blocks = [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": "The answer "},
              {"type": "text", "text": "is 4"}]
    with StubServer(lambda r: anthropic_body(None, blocks=blocks)) as srv:
        client = AnthropicMessagesClient(srv.url, api_key_env=KEY_ENV)
        out = client.complete(req(provider="anthropic", params={"stop": ["END"]}, seed=None))
    (sent,) = srv.requests
    assert sent["path"] == "/v1/messages"
    assert sent["headers"]["x-api-key"] == FAKE_KEY and "authorization" not in sent["headers"]
    assert sent["headers"]["anthropic-version"] == "2023-06-01"
    assert sent["body"] == {"model": "m-1", "max_tokens": 4096, "system": "Be terse.",
                            "messages": [{"role": "user", "content": "2+2?"}], "stop_sequences": ["END"]}
    assert out == {"text": "The answer is 4", "finish_reason": "end_turn",
                   "usage": {"input_tokens": 11, "output_tokens": 7}, "model": "stub-model"}


def test_anthropic_declares_no_seed_and_no_sampling_by_default():
    client = AnthropicMessagesClient()
    assert client.accepts_seed is False
    assert client.supported_params == frozenset({"max_tokens", "stop"})
    assert AnthropicMessagesClient(sampling_params=True).supported_params >= {"temperature", "top_p", "top_k"}
    before = canonical_dumps(client.describe())
    assert "anthropic_version" in client.describe() and canonical_dumps(client.describe()) == before


def test_anthropic_refusal_is_reported_not_an_error(key):
    with StubServer(lambda r: anthropic_body(None, blocks=[], stop_reason="refusal")) as srv:
        out = AnthropicMessagesClient(srv.url, api_key_env=KEY_ENV).complete(req(provider="anthropic", params={}))
    assert out["finish_reason"] == "refusal" and out["text"] == ""


# ------------------------------------------------------------------------------ retries


@pytest.mark.parametrize("status,reason", [(503, "unavailable"), (500, "unavailable"), (429, "rate_limited"),
                                           (529, "unavailable")])
def test_transient_errors_are_retried_a_bounded_number_of_times(key, status, reason):
    sleeps: list[float] = []
    with StubServer(lambda r: (status, {"error": {"message": "busy"}})) as srv:
        client = OpenAIChatClient(srv.url, api_key_env=KEY_ENV, max_retries=3, sleep=sleeps.append)
        with pytest.raises(LLMTerminalError) as err:
            client.complete(req())
    assert err.value.reason == reason and err.value.status == status
    assert srv.count == 4 == client.http_calls  # 1 + max_retries, never more
    assert sleeps == [0.5, 1.0, 2.0]


def test_max_retries_zero_means_one_request(key):
    with StubServer(lambda r: (503, "busy")) as srv:
        with pytest.raises(LLMTerminalError):
            OpenAIChatClient(srv.url, api_key_env=KEY_ENV, max_retries=0, sleep=no_sleep).complete(req())
    assert srv.count == 1


def test_transient_then_success(key):
    with StubServer(lambda r: (502, "bad gateway") if r["n"] < 3 else openai_body("fine")) as srv:
        out = OpenAIChatClient(srv.url, api_key_env=KEY_ENV, max_retries=2, sleep=no_sleep).complete(req())
    assert out["text"] == "fine" and srv.count == 3


def test_retry_after_is_honoured_and_capped(key):
    sleeps: list[float] = []
    with StubServer(lambda r: (429, "slow down", {"Retry-After": "120" if r["n"] == 1 else "0.25"})) as srv:
        client = OpenAIChatClient(srv.url, api_key_env=KEY_ENV, max_retries=2, max_backoff=3.0, sleep=sleeps.append)
        with pytest.raises(LLMTerminalError):
            client.complete(req())
    assert sleeps == [3.0, 0.25]


def test_connection_refused_is_transient_and_bounded():
    with StubServer(lambda r: openai_body("x")) as srv:
        url = srv.url
    client = OpenAIChatClient(url, api_key_env=None, max_retries=2, sleep=no_sleep)
    with pytest.raises(LLMTerminalError) as err:
        client.complete(req())
    assert err.value.reason == "unavailable" and client.http_calls == 3


@pytest.mark.parametrize("status,reason", [(400, "bad_request"), (404, "bad_request"), (422, "bad_request"),
                                           (401, "auth"), (403, "auth")])
def test_client_errors_are_terminal_and_not_retried(key, status, reason):
    with StubServer(lambda r: (status, {"error": {"message": "no"}})) as srv:
        with pytest.raises(LLMTerminalError) as err:
            OpenAIChatClient(srv.url, api_key_env=KEY_ENV, max_retries=5, sleep=no_sleep).complete(req())
    assert err.value.reason == reason and err.value.status == status and srv.count == 1
    assert reason in TERMINAL_REASONS


def test_timeout_is_terminal_and_not_retried(key):
    with StubServer(lambda r: (200, openai_body("late"), {}, {"sleep": 1.0})) as srv:
        client = OpenAIChatClient(srv.url, api_key_env=KEY_ENV, timeout=0.15, max_retries=4, sleep=no_sleep)
        with pytest.raises(LLMTerminalError) as err:
            client.complete(req())
    assert err.value.reason == "timed_out" and client.http_calls == 1


# ------------------------------------------------------------------- malformed responses


@pytest.mark.parametrize("reply", [
    "this is not json",
    "[1, 2, 3]",
    {"choices": []},
    {"choices": [{"finish_reason": "stop"}]},
    {"choices": [{"message": {"role": "assistant", "content": None}, "finish_reason": "tool_calls"}]},
    {"choices": [{"message": {"role": "assistant", "content": ["4"]}, "finish_reason": "stop"}]},
    {"error": {"message": "upstream exploded", "code": 502}},
    {"object": "chat.completion"},
])
def test_openai_malformed_200_fails_closed_without_retry(key, reply):
    with StubServer(lambda r: (200, reply)) as srv:
        client = OpenAIChatClient(srv.url, api_key_env=KEY_ENV, max_retries=3, sleep=no_sleep)
        with pytest.raises(LLMTerminalError) as err:
            client.complete(req())
    assert err.value.reason == "bad_response" and srv.count == 1


@pytest.mark.parametrize("reply", [
    {"done": True},
    {"message": {"role": "assistant", "content": "partial"}, "done": False},
    "<html>502</html>",
])
def test_ollama_malformed_200_fails_closed(reply):
    with StubServer(lambda r: (200, reply)) as srv:
        with pytest.raises(LLMTerminalError) as err:
            OllamaChatClient(srv.url, sleep=no_sleep).complete(req(provider="ollama"))
    assert err.value.reason == "bad_response" and srv.count == 1


@pytest.mark.parametrize("reply", [
    {"content": "text", "stop_reason": "end_turn"},
    {"content": [], "stop_reason": "end_turn"},
    {"content": [{"type": "text"}], "stop_reason": "end_turn"},
    {"content": ["text"], "stop_reason": "end_turn"},
    {"content": [{"type": "tool_use", "id": "t", "name": "x", "input": {}}], "stop_reason": "tool_use"},
    {"type": "error", "error": {"type": "overloaded_error", "message": "x"}},
])
def test_anthropic_malformed_200_fails_closed(key, reply):
    with StubServer(lambda r: (200, reply)) as srv:
        with pytest.raises(LLMTerminalError) as err:
            AnthropicMessagesClient(srv.url, api_key_env=KEY_ENV, sleep=no_sleep).complete(
                req(provider="anthropic", params={}, seed=None))
    assert err.value.reason == "bad_response" and srv.count == 1


def test_oversized_response_fails_closed(key):
    with StubServer(lambda r: openai_body("x" * 5000)) as srv:
        with pytest.raises(LLMTerminalError) as err:
            OpenAIChatClient(srv.url, api_key_env=KEY_ENV, max_response_bytes=1024).complete(req())
    assert err.value.reason == "bad_response"


def test_anthropic_rejects_conversation_not_starting_with_user(key):
    with StubServer(lambda r: anthropic_body("x")) as srv:
        with pytest.raises(LLMTerminalError) as err:
            AnthropicMessagesClient(srv.url, api_key_env=KEY_ENV).complete(
                req(provider="anthropic", params={}, messages=[{"role": "system", "content": "only"}]))
    assert err.value.reason == "bad_request" and srv.count == 0


# -------------------------------------------------------------------------- key hygiene


def test_missing_required_key_is_auth_error_before_any_request(monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    with StubServer(lambda r: anthropic_body("x")) as srv:
        client = AnthropicMessagesClient(srv.url, api_key_env=KEY_ENV)
        with pytest.raises(LLMTerminalError) as err:
            client.complete(req(provider="anthropic", params={}))
    assert err.value.reason == "auth" and srv.count == 0 and client.http_calls == 0
    assert KEY_ENV in str(err.value)


def test_key_is_read_at_call_time_and_never_stored(monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    with StubServer(lambda r: openai_body("x")) as srv:
        client = OpenAIChatClient(srv.url, api_key_env=KEY_ENV)
        monkeypatch.setenv(KEY_ENV, FAKE_KEY)
        client.complete(req())
        monkeypatch.setenv(KEY_ENV, "rotated-key-2")
        client.complete(req())
    assert [r["headers"]["authorization"] for r in srv.requests] == [f"Bearer {FAKE_KEY}", "Bearer rotated-key-2"]
    state = repr(client) + repr(vars(client)) + canonical_dumps(client.describe())
    assert FAKE_KEY not in state and "rotated-key-2" not in state


def test_key_echoed_by_the_server_is_scrubbed_from_errors(key):
    def echo(r):
        return 401, {"error": {"message": f"Incorrect API key provided: {r['headers']['authorization']}"}}

    with StubServer(echo) as srv:
        with pytest.raises(LLMTerminalError) as err:
            OpenAIChatClient(srv.url, api_key_env=KEY_ENV).complete(req())
    assert FAKE_KEY not in str(err.value) and "[redacted]" in str(err.value)

    def echo_200(r):
        return {"error": {"message": f"bad key {r['headers']['authorization']}"}}

    with StubServer(echo_200) as srv:
        with pytest.raises(LLMTerminalError) as err:
            OpenAIChatClient(srv.url, api_key_env=KEY_ENV).complete(req())
    assert FAKE_KEY not in str(err.value)


@pytest.mark.parametrize("url", ["https://user:pw@host/v1", "https://host/v1?api_key=abc", "ftp://host", "host/v1",
                                 "https://host/v1#frag"])
def test_base_url_with_credentials_or_query_is_rejected(url):
    with pytest.raises(ValueError):
        OpenAIChatClient(url)


@pytest.mark.parametrize("header", ["Authorization", "x-api-key", "Cookie", "api-key"])
def test_credential_headers_are_rejected(header):
    with pytest.raises(ValueError):
        OpenAIChatClient("http://127.0.0.1:1", extra_headers={header: "secret"})


def test_bad_client_configuration_is_rejected():
    for kwargs in ({"timeout": 0}, {"max_retries": -1}, {"max_retries": 1.5}, {"backoff": -1},
                   {"max_tokens_field": "tokens"}, {"require_key": True, "api_key_env": None}):
        with pytest.raises((ValueError, TypeError)):
            OpenAIChatClient("http://127.0.0.1:1", **kwargs)


# ----------------------------------------------------------------------- offline fakes


def test_scripted_client_modes():
    seq = ScriptedClient(["a", {"text": "b", "finish_reason": "length"}, LLMTerminalError("x", reason="timed_out")])
    assert seq.complete(req())["text"] == "a"
    assert seq.complete(req())["finish_reason"] == "length"
    with pytest.raises(LLMTerminalError):
        seq.complete(req())
    with pytest.raises(LLMTerminalError):
        seq.complete(req())  # exhausted
    assert seq.calls == 4

    by_name = ScriptedClient({"t": "by template", "*": "fallback"})
    assert by_name.complete(req())["text"] == "by template"
    assert ScriptedClient({"2+2?": "by prompt"}).complete(req())["text"] == "by prompt"
    assert ScriptedClient({"*": "fallback"}).complete(req())["text"] == "fallback"
    assert ScriptedClient(lambda r: str(r["seed"])).complete(req())["text"] == "1234"
    with pytest.raises(TypeError):
        ScriptedClient("just a string")


def test_fake_llm_is_a_pure_function_of_the_request():
    fake = FakeLLM(choices=("A", "B", "C", "D"))
    first = [fake.complete(req(seed=s))["text"] for s in range(40)]
    again = [FakeLLM(choices=("A", "B", "C", "D")).complete(req(seed=s))["text"] for s in range(40)]
    assert first == again and len(set(first)) > 1 and fake.reproducible is True
    assert fake.calls == 40


def test_module_is_stdlib_only_and_does_not_import_torch():
    code = (
        "import sys; import jepadag.adapters.llm as m; "
        "bad = [n for n in ('torch', 'numpy', 'requests', 'httpx', 'openai', 'anthropic', 'ollama') "
        "if n in sys.modules]; print(bad); sys.exit(1 if bad else 0)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr

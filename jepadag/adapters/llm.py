"""LLM executors for jepadag: an LLM as System-1 proposer or as System-2 judge.

The module gives jepadag a built-in way to run a language model as a graph node without
hand-writing an executor:

* **Clients** (:class:`OpenAIChatClient`, :class:`OllamaChatClient`,
  :class:`AnthropicMessagesClient`) speak one small protocol,
  ``client.complete(request) -> response``, over ``urllib`` (standard library only, no
  provider SDK, no ``torch``).  :class:`ScriptedClient` and :class:`FakeLLM` are in-process
  stand-ins for offline tests and demos.
* :class:`LLMProposerExecutor` renders a declared :class:`PromptTemplate` from the node's
  params/inputs, performs the call inside ``ctx.record`` (activity kind ``"llm.chat"``) and
  returns an output compatible with :mod:`jepadag.hybrid` proposers (``final_answer`` plus
  the raw text).
* :class:`LLMJudgeExecutor` reverses the roles: the LLM scores one candidate and the node
  emits a numeric ``score`` and ``energy = -score`` usable by the energy selectors.  The
  score is parsed strictly and the node fails closed on anything else.

The recorded activity
  The *request* is the content address: ``{"provider", "model", "messages", "params",
  "seed", "template"}`` (``template`` is the template's identity; ``seed`` is derived from
  ``ctx.rng`` when the client accepts one, else ``None``).  The activity *fingerprint* is
  the client's secret-free description (wire API, base URL, defaults).  The *result* is
  ``{"ok": True, "text", "finish_reason", "usage", "model", ...}`` or, for a call that ended
  in a terminal error, ``{"ok": False, "reason", "detail", "status"}``.  Terminal outcomes
  are recorded on purpose: a replay or a counterfactual pin reproduces the same failure
  with zero HTTP calls.  Exceptions that are not :class:`LLMTerminalError` propagate and
  nothing is recorded.

Cost
  ``ctx.record`` takes the cost before the call, but an LLM's cost is known only from the
  usage it returns.  When a :class:`PriceTable` (or ``use_provider_cost=True``) is
  declared, the executor therefore writes a second activity of kind ``"llm.billing"``,
  keyed by the chat activity's content address, whose ``cost`` is the price of the
  recorded usage.  It is fresh exactly when the chat call was fresh (or when an attempt
  failed between the two records), so a call is billed once and a replay costs 0.
  A chat activity answered by a counterfactual ``effect_handlers["llm.chat"]`` handler
  (:meth:`jepadag.runner.Runner.counterfactual`) never reaches the client: its billing
  record has ``cost`` 0 and ``"source": "effect_handler"``.  This is detected in the
  attempt that made the call; if that attempt fails between the two records, the retry
  cannot tell and bills the handler-served completion at the table price (it over-bills,
  never under-bills).  Handlers are keyed by activity kind only, so one ``"llm.chat"``
  handler answers proposer and judge calls alike: dispatch on ``request["template"]``
  (or ``request["model"]``) inside the handler.  A handler's result is not validated
  like a provider response; it must have the result shape described above.
  When the cost cannot be computed -- the response has no usage, a token count is not
  a non-negative int, or ``use_provider_cost`` finds no provider cost -- the billing
  activity is written with ``cost`` 0 and ``"cost_known": False`` and the node fails
  with reason ``"unknown_cost"`` (``on_unknown_cost="fail"``, the default) or completes
  with ``llm.cost_known == False`` in its output (``on_unknown_cost="flag"``).  A paid
  call is never silently billed 0.

Reproducibility (read this before attributing anything to an LLM node)
  A hosted model is **not** reproducible on re-execution: the same request can return a
  different completion, also with a fixed ``seed`` (providers document seeds as best
  effort) and also at temperature 0.  The executors declare this: ``executor.effect`` is
  ``"irreproducible"`` (:data:`LLM_EFFECT`, one of :data:`jepadag.activities.EFFECTS`)
  unless the client declares otherwise (``client.effect``; :class:`FakeLLM` is
  ``"deterministic"``) or ``effect=`` is passed, ``executor.irreproducible`` is the
  matching bool, and the effect is passed to ``ctx.record(..., effect=...)`` so it is
  logged on the activity and visible to a context ``guard``.  The billing activity is
  declared ``"pure"``.  What jepadag guarantees is narrower and exact:

  * *replay* (a retry, ``pinned_mode="replay"``, ``reuse_unchanged``, offline
    re-evaluation) always returns the **recorded** result and makes no HTTP call;
  * a *fresh* re-execution inside a counterfactual cone (``resample``, or a node downstream
    of an intervention whose prompt changed) would be a **new sample** from the model,
    billed again.  Because the call is declared ``"irreproducible"``, a jepadag core
    with effect enforcement refuses it (``CounterfactualViolation``) unless the caller
    opts in with ``Runner.counterfactual(..., allow_effects=("irreproducible",))`` or
    supplies an ``effect_handlers`` entry for ``"llm.chat"``.  Pass a different
    ``run_seed`` as well if the provider honours seeds and a different draw is wanted.

  A context ``guard`` that refuses ``"irreproducible"`` activities therefore refuses a
  fresh LLM call (:class:`jepadag.activities.EffectRefused` propagates; nothing is
  recorded), and never a replay.  On a jepadag core whose ``ctx.record`` has no
  ``effect`` parameter the declaration is kept on the executor only.

Secrets
  API keys are read from an environment variable at call time (``api_key_env``), sent only
  as an HTTP header, and never stored on a client, put in a request, a fingerprint, an
  output or an error message.  The value is stripped of surrounding whitespace; a key
  that still contains whitespace, a control character or a non-ASCII character is
  refused (``"auth"``) before any request, with a message that does not quote it.
  Error details are scrubbed of the key: its raw, stripped, JSON-escaped, ``repr`` and
  URL-encoded forms, in any letter case, and any echoed prefix of 8 or more characters
  (a shorter fragment, or a transformed form such as base64, is not recognised).
  HTTP redirects are never followed (a 3xx is a terminal ``"bad_response"``), so the
  key header is sent to the configured host only.  Base URLs with embedded credentials
  or a query string are rejected.  ``extra_headers`` and ``extra_body`` are part of the
  logged fingerprint: do not put secrets in them.  ``extra_body`` may not name a field
  the client itself writes (model, messages, sampling parameters, ...), so the wire
  request cannot differ from the recorded one.

Errors
  :class:`LLMTerminalError` (a :class:`~jepadag.runner.TerminalError`, never retried by the
  runner) carries one of the reasons in :data:`TERMINAL_REASONS`: ``"timed_out"``,
  ``"bad_request"``, ``"auth"``, ``"bad_response"``, ``"rate_limited"``, ``"unavailable"``.
  The HTTP clients retry only transient failures (HTTP 408/409/425/429/500/502/503/504/
  529 and connection errors), at most ``max_retries`` times with capped backoff; a
  timeout is not retried, and neither is any other 5xx (501, 505, ...: terminal
  ``"unavailable"`` after one request).  A response that was received but cannot be
  decoded or parsed -- whatever exception that raises -- is ``"bad_response"``.
  Executors add ``"refused"``, ``"truncated"``, ``"incomplete"``, ``"unknown_cost"``,
  ``"no_answer"``, ``"bad_score"`` and ``"bad_template"``.

Finish reasons (fail closed)
  A completion counts as an answer only when the model stopped *cleanly*: the finish
  reason must be in the client's ``clean_finish`` allowlist (OpenAI ``stop``; Anthropic
  ``end_turn`` / ``stop_sequence``; Ollama ``stop``).  A reply cut off by the output cap
  (``truncated_finish``: ``length`` / ``max_tokens``) fails the node with reason
  ``"truncated"`` unless the proposer was built with ``accept_truncated=True``; every
  other finish reason, and a missing one, fails with ``"incomplete"``.  A judge never
  accepts a non-clean finish.  The call is recorded (and billed) before this check, so
  a replay reproduces the failure without an HTTP call.

What was verified, and what was not
  Request/response shapes were checked against the vendors' published API references
  (OpenAI ``POST /chat/completions``; Ollama ``POST /api/chat``; Anthropic
  ``POST /v1/messages``) in December 2026 and exercised against local stub servers.
  **No request was ever sent to a real provider from this code.**  Not verified live:
  authentication, rate-limit headers (``Retry-After`` handling follows the HTTP
  standard), vendor-specific error bodies, vLLM / llama.cpp / OpenRouter quirks beyond
  the OpenAI wire format (OpenRouter's ``usage.cost`` is read when present), and
  streaming (not implemented; requests are non-streaming, so very long generations can
  hit ``timeout``).  ``timeout`` is urllib's per-socket-operation timeout, not a deadline
  for the whole call.  The Anthropic client does not send sampling parameters by default
  because current Claude models reject them; it sends no ``seed`` (the API has none), and
  it does not opt into server-side refusal fallbacks (a silent model switch would change
  the model identity of a recorded activity; opt in through ``extra_body`` /
  ``extra_headers`` if wanted -- the served model is recorded either way).

Standard library only.
"""

from __future__ import annotations

import http.client
import inspect
import json
import math
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..activities import Context, activity_key
from ..canonical import canonical_dumps, sha256_hex, to_canonical
from ..graph import split_id
from ..runner import TerminalError

__all__ = [
    "TERMINAL_REASONS",
    "LLM_EFFECT",
    "CHAT_KIND",
    "BILLING_KIND",
    "LLMTerminalError",
    "LLMTransientError",
    "LLMClient",
    "HTTPChatClient",
    "OpenAIChatClient",
    "OllamaChatClient",
    "AnthropicMessagesClient",
    "ScriptedClient",
    "FakeLLM",
    "PromptTemplate",
    "AnswerExtractor",
    "ScoreParser",
    "PriceTable",
    "EXTRACT_STRIP",
    "EXTRACT_LAST_LINE",
    "EXTRACT_LAST_NUMBER",
    "regex_extractor",
    "json_field_extractor",
    "SCORE_LINE",
    "SCORE_JSON",
    "LLMProposerExecutor",
    "LLMJudgeExecutor",
]

#: Reasons an :class:`LLMTerminalError` raised by a client can carry.
TERMINAL_REASONS = ("timed_out", "bad_request", "auth", "bad_response", "rate_limited", "unavailable")

#: Default effect declared for an LLM call (``executor.effect``): the call leaves the
#: process, is billed, and re-executing it is a new sample from a model that may have
#: changed, not a reproduction.
LLM_EFFECT = "irreproducible"

try:  # the effect vocabulary of the jepadag core, when it has one
    from ..activities import EFFECTS as _EFFECTS
except ImportError:  # pragma: no cover - older core
    _EFFECTS = ("pure", "deterministic", "stochastic", "stateful", "actuating", "irreproducible")

_RECORD_TAKES_EFFECT = "effect" in inspect.signature(Context.record).parameters

CHAT_KIND = "llm.chat"
BILLING_KIND = "llm.billing"

_ROLES = ("system", "user", "assistant")
_SAMPLING = ("temperature", "top_p", "top_k")
_PARAMS = ("max_tokens", "stop") + _SAMPLING
_TRANSIENT_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
_MAX_DETAIL = 300


# ================================================================================ errors


class LLMTerminalError(TerminalError):
    """An LLM call failed in a way a retry cannot fix (or retries are exhausted).

    ``reason`` is one of :data:`TERMINAL_REASONS` when raised by a client; ``status`` is
    the HTTP status when there was one.  The message never contains the API key.
    """

    def __init__(self, message: str, *, reason: str, status: int | None = None) -> None:
        super().__init__(message, reason=reason)
        self.status = status


class LLMTransientError(RuntimeError):
    """One HTTP attempt failed transiently.  Internal to the retry loop of
    :class:`HTTPChatClient`; callers see an :class:`LLMTerminalError` once the bounded
    retries are exhausted."""

    def __init__(self, message: str, *, status: int | None = None, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


# ====================================================================== request helpers


def _nonempty(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a non-empty str")
    return value


def _check_messages(messages: Any) -> list[dict]:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence) or not messages:
        raise ValueError("messages must be a non-empty sequence of {'role', 'content'} mappings")
    out = []
    for m in messages:
        if not isinstance(m, Mapping) or set(m) != {"role", "content"}:
            raise ValueError(f"message must have exactly the keys 'role' and 'content', got {m!r}")
        if m["role"] not in _ROLES or not isinstance(m["content"], str):
            raise ValueError(f"message role must be one of {_ROLES} and content a str")
        out.append({"role": m["role"], "content": m["content"]})
    return out


def _check_params(params: Mapping[str, Any] | None) -> dict:
    out: dict[str, Any] = {}
    for name, value in dict(params or {}).items():
        if name not in _PARAMS:
            raise ValueError(f"unknown sampling parameter {name!r}; known: {_PARAMS}")
        if value is None:
            continue
        if name == "stop":
            if isinstance(value, str):
                value = [value]
            value = list(value)
            if not value or not all(isinstance(s, str) and s for s in value):
                raise ValueError("stop must be a non-empty str or a list of them")
        elif name in ("max_tokens", "top_k"):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be an int >= 1")
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            value = float(value)
        out[name] = value
    return {name: out[name] for name in _PARAMS if name in out}


def _token_count(value: Any) -> int:
    return value if type(value) is int and value >= 0 else 0


def _usage(input_tokens: Any, output_tokens: Any) -> dict:
    return {"input_tokens": _token_count(input_tokens), "output_tokens": _token_count(output_tokens)}


def _is_count(value: Any) -> bool:
    return type(value) is int and value >= 0


def _raw_usage(input_tokens: Any, output_tokens: Any) -> dict:
    """Token counts as the provider sent them: a valid count, else ``None`` (unknown)."""
    return {"input_tokens": input_tokens if _is_count(input_tokens) else None,
            "output_tokens": output_tokens if _is_count(output_tokens) else None}


def _bad_response(provider: str, why: str) -> LLMTerminalError:
    return LLMTerminalError(f"{provider}: malformed response: {why}", reason="bad_response")


def _check_response(response: Any, provider: str) -> dict:
    """Validate a client response and return the canonical activity result."""
    if not isinstance(response, Mapping):
        raise _bad_response(provider, f"complete() returned {type(response).__name__}, not a mapping")
    text = response.get("text")
    if not isinstance(text, str):
        raise _bad_response(provider, "no text in the completion")
    finish = response.get("finish_reason")
    if finish is not None and not isinstance(finish, str):
        raise _bad_response(provider, "finish_reason is not a string")
    usage = response.get("usage") or {}
    if not isinstance(usage, Mapping):
        raise _bad_response(provider, "usage is not an object")
    result: dict[str, Any] = {
        "ok": True,
        "text": text,
        "finish_reason": finish,
        "usage": _usage(usage.get("input_tokens"), usage.get("output_tokens")),
        "model": response.get("model") if isinstance(response.get("model"), str) else None,
    }
    if not (_is_count(usage.get("input_tokens")) and _is_count(usage.get("output_tokens"))):
        # the zeros above are placeholders, not a measurement: say so in the record
        result["usage_known"] = False
    cost = response.get("provider_cost")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool) and math.isfinite(cost) and cost >= 0:
        result["provider_cost"] = float(cost)
    extra = response.get("extra")
    if isinstance(extra, Mapping) and extra:
        try:
            result["extra"] = to_canonical(dict(extra))
        except (TypeError, ValueError):
            raise _bad_response(provider, "extra is not canonical") from None
    return result


# =============================================================================== clients


class LLMClient:
    """The client protocol.  Subclass it or provide the same attributes and methods.

    ``provider`` -- short provider label (part of every request);
    ``accepts_seed`` -- whether a ``seed`` in the request reaches the model;
    ``supported_params`` -- the names of ``params`` the provider accepts (a request with
    any other parameter is refused when the executor is built, never silently dropped);
    ``reproducible`` -- ``True`` only for in-process fakes that are pure functions of the
    request; ``effect`` -- the effect an executor declares for a call through this client
    (one of :data:`jepadag.activities.EFFECTS`; ``"irreproducible"`` unless stated).

    ``describe()`` returns a canonical, secret-free description (it becomes the activity
    fingerprint).  ``complete(request)`` receives ``{"provider", "model", "messages",
    "params", "seed", "template"}`` and returns ``{"text": str, "finish_reason": str |
    None, "usage": {"input_tokens": int, "output_tokens": int}, "model": served model or
    None}`` plus optionally ``"provider_cost"`` (a number, in the provider's currency) and
    ``"extra"`` (canonical).  It raises :class:`LLMTerminalError` for terminal failures.
    A token count the provider did not report is ``None`` (or absent), never a made-up 0.

    ``clean_finish`` / ``truncated_finish`` classify ``finish_reason`` for the executors
    (see "Finish reasons" in the module docstring).
    """

    provider: str = ""
    accepts_seed: bool = False
    supported_params: frozenset = frozenset(_PARAMS)
    reproducible: bool = False
    effect: str = LLM_EFFECT
    #: Finish reasons that mean "the model finished its answer" (an allowlist).
    clean_finish: frozenset = frozenset({"stop"})
    #: Finish reasons that mean "cut off by the output cap".
    truncated_finish: frozenset = frozenset({"length"})

    def describe(self) -> dict:
        raise NotImplementedError

    def complete(self, request: Mapping[str, Any]) -> dict:
        raise NotImplementedError


def _check_base_url(base_url: str) -> str:
    _nonempty(base_url, "base_url")
    parts = urllib.parse.urlsplit(base_url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("base_url must be an http(s) URL")
    if parts.username or parts.password or "@" in parts.netloc:
        raise ValueError("base_url must not embed credentials; use api_key_env")
    if parts.query or parts.fragment:
        raise ValueError("base_url must not carry a query string or fragment")
    return base_url.rstrip("/")


def _retry_after(headers: Any) -> float | None:
    try:
        value = float(headers.get("Retry-After"))
    except (TypeError, ValueError, AttributeError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect.  urllib's default handler re-issues a redirected POST as a
    GET *with the original headers*, which would hand the API key to the ``Location``
    host and accept that host's reply for a request it never received."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102, ANN001
        return None


_MIN_SECRET_PREFIX = 8


def _secret_forms(secret: str) -> list[str]:
    forms = set()
    for base in (secret, secret.strip()):
        if not base:
            continue
        forms.update((base, json.dumps(base)[1:-1], json.dumps(base, ensure_ascii=False)[1:-1], repr(base)[1:-1],
                      urllib.parse.quote(base, safe=""), urllib.parse.quote_plus(base)))
    return sorted((f for f in forms if f), key=len, reverse=True)


def _redact(text: str, secrets: Iterable[str]) -> str:
    """Remove every recognisable form of each secret from ``text`` (see "Secrets")."""
    for secret in secrets:
        if not secret:
            continue
        for form in _secret_forms(secret):
            text = re.sub(re.escape(form), lambda _m: "[redacted]", text, flags=re.IGNORECASE)
        core = secret.strip()
        if len(core) < _MIN_SECRET_PREFIX:
            continue
        # an echoed prefix (a truncated body, "key sk-abc... is invalid"), in any case
        out, pos = [], 0
        for match in re.finditer(re.escape(core[:_MIN_SECRET_PREFIX]), text, flags=re.IGNORECASE):
            if match.start() < pos:
                continue
            end = match.end()
            while (end < len(text) and end - match.start() < len(core)
                   and text[end].lower() == core[end - match.start()].lower()):
                end += 1
            out.append(text[pos:match.start()])
            out.append("[redacted]")
            pos = end
        out.append(text[pos:])
        text = "".join(out)
    return text


#: Body fields a client writes itself; ``extra_body`` may not replace them.
_RESERVED_BODY = frozenset({
    "model", "messages", "stream", "max_tokens", "max_completion_tokens", "temperature", "top_p", "top_k",
    "stop", "stop_sequences", "seed", "system", "options",
})


class HTTPChatClient(LLMClient):
    """Shared ``urllib`` transport: one JSON POST per attempt, bounded retries.

    ``timeout`` (seconds, per socket operation) -- a timeout is terminal
    (``"timed_out"``) and not retried.  ``max_retries`` (>= 0) bounds the re-attempts
    after a *transient* failure (HTTP 408/409/425/429/500/502/503/504/529, connection
    errors), so one ``complete`` makes at most ``1 + max_retries`` HTTP requests; when
    they are exhausted the error is ``"rate_limited"`` (last status 429) or
    ``"unavailable"``.  Any other 5xx (501, 505, ...) is ``"unavailable"`` after a single
    request.  HTTP 401/403 are ``"auth"``; other 4xx are ``"bad_request"``.  A redirect
    (3xx) is never followed and is ``"bad_response"``.  A body that is not the expected
    JSON -- including one whose decoding raises something other than ``ValueError``, such
    as ``RecursionError`` on deep nesting -- is ``"bad_response"``: every failure to read
    a received response is terminal, so an outer retry loop (the Runner's) never
    multiplies the bound above.  Between attempts the client sleeps ``min(max_backoff,
    Retry-After or backoff * 2**n)`` seconds (``sleep`` is injectable for tests).

    ``api_key_env`` names the environment variable holding the key; it is read at call
    time on every attempt and never stored.  With ``require_key=True`` a missing key is an
    ``"auth"`` error raised before any request is sent; so is a key containing
    whitespace, control or non-ASCII characters (after stripping the ends).

    ``extra_body`` adds provider-specific fields to the request body.  It may not name a
    field in ``reserved_body`` (the fields the client writes from the recorded request);
    that is refused at construction.
    """

    api_name = ""
    path = ""
    reserved_body: frozenset = _RESERVED_BODY

    def __init__(
        self,
        base_url: str,
        *,
        api_key_env: str | None = None,
        require_key: bool = False,
        timeout: float = 60.0,
        max_retries: int = 2,
        backoff: float = 0.5,
        max_backoff: float = 8.0,
        extra_headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        max_response_bytes: int = 8 * 1024 * 1024,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = _check_base_url(base_url)
        if api_key_env is not None:
            _nonempty(api_key_env, "api_key_env")
        if require_key and api_key_env is None:
            raise ValueError("require_key needs api_key_env")
        for name, value in (("timeout", timeout), ("backoff", backoff), ("max_backoff", max_backoff)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite number >= 0")
        if timeout <= 0:
            raise ValueError("timeout must be > 0")
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be an int >= 0")
        if type(max_response_bytes) is not int or max_response_bytes < 1:
            raise ValueError("max_response_bytes must be an int >= 1")
        headers = dict(extra_headers or {})
        for name, value in headers.items():
            if not isinstance(name, str) or not isinstance(value, str):
                raise TypeError("extra_headers must map str to str")
            if name.lower() in ("authorization", "x-api-key", "api-key", "cookie", "proxy-authorization"):
                raise ValueError(f"extra_headers may not carry credentials ({name}); use api_key_env")
        self.api_key_env = api_key_env
        self.require_key = bool(require_key)
        self.timeout = float(timeout)
        self.max_retries = max_retries
        self.backoff = float(backoff)
        self.max_backoff = float(max_backoff)
        self.extra_headers = headers
        self.extra_body = to_canonical(dict(extra_body or {}))
        self._extra_body_wire = json.loads(json.dumps(dict(extra_body or {})))
        self._check_extra_body(self._extra_body_wire)
        self._opener = urllib.request.build_opener(_NoRedirect())
        self.max_response_bytes = max_response_bytes
        self._sleep = sleep
        #: Number of HTTP requests actually sent by this client object.
        self.http_calls = 0

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.base_url!r}, api_key_env={self.api_key_env!r})"

    # ---------------------------------------------------------------- identity
    def describe(self) -> dict:
        """Canonical, secret-free identity of the endpoint (the activity fingerprint)."""
        return {
            "provider": self.provider,
            "api": self.api_name,
            "base_url": self.base_url,
            "extra_headers": dict(sorted(self.extra_headers.items())),
            "extra_body": self.extra_body,
            **self._describe_extra(),
        }

    def _describe_extra(self) -> dict:
        return {}

    # ---------------------------------------------------------------- provider hooks
    def _auth_headers(self, key: str) -> dict:
        return {"Authorization": f"Bearer {key}"}

    def _static_headers(self) -> dict:
        return {}

    def _body(self, request: Mapping[str, Any]) -> dict:
        raise NotImplementedError

    def _parse(self, data: Any) -> dict:
        raise NotImplementedError

    def _check_extra_body(self, extra: Mapping[str, Any]) -> None:
        clash = sorted(set(extra) & self.reserved_body)
        if clash:
            raise ValueError(
                f"extra_body may not set {clash}: the client writes these fields from the recorded request, "
                "and an override would make the wire request differ from the logged one"
            )

    def _merge_extra_body(self, body: dict) -> dict:
        body.update(self._extra_body_wire)
        return body

    # ---------------------------------------------------------------- transport
    def _secrets(self) -> tuple[str, ...]:
        """The raw environment value of the key (if any), for scrubbing only."""
        raw = os.environ.get(self.api_key_env) if self.api_key_env is not None else None
        return (raw,) if raw else ()

    def _key(self) -> str | None:
        """The key to send: the environment value stripped of surrounding whitespace, or
        ``None``.  A value that cannot be an HTTP header value is refused without being
        quoted (``http.client`` would otherwise raise an error that contains it)."""
        if self.api_key_env is None:
            return None
        key = (os.environ.get(self.api_key_env) or "").strip()
        if not key:
            return None
        if any(not 0x21 <= ord(ch) <= 0x7E for ch in key):
            raise LLMTerminalError(
                f"{self.provider}: the API key in the environment variable {self.api_key_env} contains "
                "whitespace, a control character or a non-ASCII character; nothing was sent",
                reason="auth",
            )
        return key

    def _scrub(self, text: str, key: str | None = None) -> str:
        return _redact(text, self._secrets() + ((key,) if key else ()))[:_MAX_DETAIL]

    def _attempt(self, payload: bytes) -> Any:
        key = self._key()
        if key is None and self.require_key:
            raise LLMTerminalError(
                f"{self.provider}: no API key; set the environment variable {self.api_key_env}", reason="auth"
            )
        try:
            headers = {"Content-Type": "application/json", "Accept": "application/json",
                       **self._static_headers(), **self.extra_headers}
            if key is not None:
                headers.update(self._auth_headers(key))
            req = urllib.request.Request(self.base_url + self.path, data=payload, headers=headers, method="POST")
        except Exception as exc:  # noqa: BLE001 - nothing may propagate unscrubbed
            raise LLMTerminalError(
                f"{self.provider}: could not build the request: {type(exc).__name__}: {self._scrub(str(exc), key)}",
                reason="bad_request",
            ) from None
        self.http_calls += 1
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read(self.max_response_bytes + 1)
        except urllib.error.HTTPError as exc:
            status = exc.code
            if 300 <= status < 400:
                raise LLMTerminalError(
                    f"{self.provider}: HTTP {status}: the endpoint answered with a redirect, which is not "
                    "followed (the API key is sent to the configured host only); fix base_url",
                    reason="bad_response", status=status,
                ) from None
            try:
                detail = self._scrub(exc.read(2048).decode("utf-8", "replace"), key)
            except Exception:  # noqa: BLE001 - the body is only diagnostic
                detail = ""
            message = f"{self.provider}: HTTP {status}: {detail}"
            if status in _TRANSIENT_STATUS:
                raise LLMTransientError(message, status=status, retry_after=_retry_after(exc.headers)) from None
            if status in (401, 403):
                raise LLMTerminalError(message, reason="auth", status=status) from None
            if status >= 500:  # 501, 505, ...: a retry cannot succeed
                raise LLMTerminalError(message, reason="unavailable", status=status) from None
            raise LLMTerminalError(message, reason="bad_request", status=status) from None
        except (socket.timeout, TimeoutError):
            raise LLMTerminalError(
                f"{self.provider}: no response within {self.timeout:g}s", reason="timed_out"
            ) from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise LLMTerminalError(
                    f"{self.provider}: no response within {self.timeout:g}s", reason="timed_out"
                ) from None
            raise LLMTransientError(f"{self.provider}: connection error: {self._scrub(str(exc.reason), key)}") from None
        except (OSError, http.client.HTTPException) as exc:
            raise LLMTransientError(f"{self.provider}: connection error: {self._scrub(str(exc), key)}") from None
        except Exception as exc:  # noqa: BLE001 - e.g. http.client's ValueError for a bad header value
            raise LLMTerminalError(
                f"{self.provider}: the request could not be sent: {type(exc).__name__}: "
                f"{self._scrub(str(exc), key)}",
                reason="bad_request",
            ) from None
        if len(raw) > self.max_response_bytes:
            raise _bad_response(self.provider, f"body exceeds {self.max_response_bytes} bytes")
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise _bad_response(self.provider, "body is not JSON") from None
        except (RecursionError, MemoryError) as exc:
            raise _bad_response(self.provider, f"body cannot be decoded ({type(exc).__name__})") from None

    def complete(self, request: Mapping[str, Any]) -> dict:
        """Send ``request`` and return the normalized response (see :class:`LLMClient`)."""
        body = self._merge_extra_body(self._body(request))
        payload = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
        last: LLMTransientError | None = None
        for attempt in range(self.max_retries + 1):
            if attempt:
                assert last is not None
                wait = last.retry_after if last.retry_after is not None else self.backoff * 2 ** (attempt - 1)
                self._sleep(min(self.max_backoff, wait))
            try:
                data = self._attempt(payload)
            except LLMTransientError as exc:
                last = exc
                continue
            # A response was received: whatever goes wrong reading it is terminal.
            try:
                if not isinstance(data, dict):
                    raise _bad_response(self.provider, "body is not a JSON object")
                if data.get("error"):
                    detail = self._scrub(json.dumps(data["error"], sort_keys=True, default=str))
                    raise _bad_response(self.provider, f"error object in a 200 response: {detail}")
                out = self._parse(data)
                if not isinstance(out.get("text"), str):
                    raise _bad_response(self.provider, "the completion has no text")
                return out
            except LLMTerminalError:
                raise
            except Exception as exc:  # noqa: BLE001 - fail closed, never retried
                raise _bad_response(self.provider, f"could not be parsed ({type(exc).__name__})") from None
        assert last is not None
        reason = "rate_limited" if last.status == 429 else "unavailable"
        raise LLMTerminalError(
            f"{last} (gave up after {self.max_retries + 1} attempt(s))", reason=reason, status=last.status
        )


class OpenAIChatClient(HTTPChatClient):
    """OpenAI-compatible ``POST {base_url}/chat/completions``.

    Point ``base_url`` at OpenAI (``https://api.openai.com/v1``), OpenRouter
    (``https://openrouter.ai/api/v1``), vLLM, llama.cpp's server or Ollama's ``/v1``.
    ``max_tokens_field`` is the wire name of the output cap: ``"max_tokens"`` (understood
    by the compatible servers) or ``"max_completion_tokens"`` (OpenAI's current name).
    ``top_k`` is not part of the OpenAI format and is not supported here.  ``seed`` is
    sent when the request carries one (best effort on every server that honours it).
    """

    provider = "openai-compatible"
    api_name = "openai.chat.completions"
    path = "/chat/completions"
    accepts_seed = True
    supported_params = frozenset({"max_tokens", "stop", "temperature", "top_p"})

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        *,
        api_key_env: str | None = "OPENAI_API_KEY",
        provider: str | None = None,
        max_tokens_field: str = "max_tokens",
        **kwargs: Any,
    ) -> None:
        super().__init__(base_url, api_key_env=api_key_env, **kwargs)
        if provider is not None:
            self.provider = _nonempty(provider, "provider")
        if max_tokens_field not in ("max_tokens", "max_completion_tokens"):
            raise ValueError("max_tokens_field must be 'max_tokens' or 'max_completion_tokens'")
        self.max_tokens_field = max_tokens_field

    def _describe_extra(self) -> dict:
        return {"max_tokens_field": self.max_tokens_field}

    def _body(self, request: Mapping[str, Any]) -> dict:
        params = request["params"]
        body: dict[str, Any] = {"model": request["model"], "messages": request["messages"], "stream": False}
        if "max_tokens" in params:
            body[self.max_tokens_field] = params["max_tokens"]
        for name in ("temperature", "top_p", "stop"):
            if name in params:
                body[name] = params[name]
        if request.get("seed") is not None:
            body["seed"] = request["seed"]
        return body

    def _parse(self, data: dict) -> dict:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise _bad_response(self.provider, "no choices")
        if choices[0].get("error"):  # a mid-generation upstream failure (OpenRouter's shape)
            detail = self._scrub(json.dumps(choices[0]["error"], sort_keys=True, default=str))
            raise _bad_response(self.provider, f"error object in the choice: {detail}")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise _bad_response(self.provider, "choice has no message")
        finish = choices[0].get("finish_reason")
        text = message.get("content")
        if message.get("refusal") and not text:
            text, finish = "", "refusal"
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        out = {
            "text": text,
            "finish_reason": finish,
            "usage": _raw_usage(usage.get("prompt_tokens"), usage.get("completion_tokens")),
            "model": data.get("model"),
        }
        if "cost" in usage:
            out["provider_cost"] = usage["cost"]
        if isinstance(data.get("system_fingerprint"), str):
            out["extra"] = {"system_fingerprint": data["system_fingerprint"]}
        return out


class OllamaChatClient(HTTPChatClient):
    """Ollama's native ``POST {base_url}/api/chat`` (non-streaming).

    Sampling parameters go into ``options`` (``max_tokens`` as ``num_predict``); the seed
    is ``options.seed``.  No API key by default (a local server).  ``extra_body`` may
    carry further ``options`` (e.g. ``{"options": {"num_ctx": 8192}}``) as long as they
    are not the ones written from the request (``temperature``, ``top_p``, ``top_k``,
    ``num_predict``, ``stop``, ``seed``).  A reply is accepted only with ``done: true``.
    """

    provider = "ollama"
    api_name = "ollama.api.chat"
    path = "/api/chat"
    accepts_seed = True
    supported_params = frozenset(_PARAMS)
    reserved_body = _RESERVED_BODY - {"options"}
    _reserved_options = frozenset({"temperature", "top_p", "top_k", "num_predict", "stop", "seed"})

    def __init__(self, base_url: str = "http://127.0.0.1:11434", *, api_key_env: str | None = None,
                 **kwargs: Any) -> None:
        super().__init__(base_url, api_key_env=api_key_env, **kwargs)

    def _check_extra_body(self, extra: Mapping[str, Any]) -> None:
        super()._check_extra_body(extra)
        if "options" in extra:
            options = extra["options"]
            if not isinstance(options, dict):
                raise ValueError("extra_body['options'] must be a mapping")
            clash = sorted(set(options) & self._reserved_options)
            if clash:
                raise ValueError(f"extra_body['options'] may not set {clash}: the client writes them "
                                 "from the recorded request")

    def _merge_extra_body(self, body: dict) -> dict:
        extra = dict(self._extra_body_wire)
        options = extra.pop("options", None)
        body.update(extra)
        if options:
            body["options"] = {**options, **body.get("options", {})}
        return body

    def _body(self, request: Mapping[str, Any]) -> dict:
        params = request["params"]
        options: dict[str, Any] = {}
        for name, wire in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"),
                           ("max_tokens", "num_predict"), ("stop", "stop")):
            if name in params:
                options[wire] = params[name]
        if request.get("seed") is not None:
            options["seed"] = request["seed"]
        body: dict[str, Any] = {"model": request["model"], "messages": request["messages"], "stream": False}
        if options:
            body["options"] = options
        return body

    def _parse(self, data: dict) -> dict:
        message = data.get("message")
        if not isinstance(message, dict):
            raise _bad_response(self.provider, "no message")
        if data.get("done") is not True:
            raise _bad_response(self.provider, "response is not done (streaming chunk?)")
        return {
            "text": message.get("content"),
            "finish_reason": data.get("done_reason"),
            "usage": _raw_usage(data.get("prompt_eval_count"), data.get("eval_count")),
            "model": data.get("model"),
        }


class AnthropicMessagesClient(HTTPChatClient):
    """The Anthropic Messages API, ``POST {base_url}/v1/messages`` (non-streaming).

    System messages of the request are joined into the top-level ``system`` field;
    ``max_tokens`` is required by the API and defaults to ``default_max_tokens``; ``stop``
    is sent as ``stop_sequences``.  The key is sent as ``x-api-key`` with the
    ``anthropic-version`` header.  The text of the reply is the concatenation of the
    ``text`` content blocks (thinking and other blocks are ignored); ``stop_reason`` is
    reported as ``finish_reason`` (``"refusal"`` makes the executors fail closed).

    The API has no ``seed``.  Current Claude models reject ``temperature``/``top_p``/
    ``top_k``, so they are *unsupported* unless ``sampling_params=True`` (for older models
    that still accept them): an executor configured with a sampling parameter this client
    would not send refuses at construction instead of logging a temperature that never
    reached the model.
    """

    provider = "anthropic"
    api_name = "anthropic.messages"
    path = "/v1/messages"
    accepts_seed = False
    clean_finish = frozenset({"end_turn", "stop_sequence"})
    truncated_finish = frozenset({"max_tokens"})

    def __init__(
        self,
        base_url: str = "https://api.anthropic.com",
        *,
        api_key_env: str | None = "ANTHROPIC_API_KEY",
        anthropic_version: str = "2023-06-01",
        default_max_tokens: int = 4096,
        sampling_params: bool = False,
        require_key: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(base_url, api_key_env=api_key_env, require_key=require_key, **kwargs)
        self.anthropic_version = _nonempty(anthropic_version, "anthropic_version")
        if type(default_max_tokens) is not int or default_max_tokens < 1:
            raise ValueError("default_max_tokens must be an int >= 1")
        self.default_max_tokens = default_max_tokens
        self.sampling_params = bool(sampling_params)
        self.supported_params = frozenset(
            {"max_tokens", "stop"} | (set(_SAMPLING) if self.sampling_params else set())
        )

    def _describe_extra(self) -> dict:
        return {"anthropic_version": self.anthropic_version, "default_max_tokens": self.default_max_tokens}

    def _auth_headers(self, key: str) -> dict:
        return {"x-api-key": key}

    def _static_headers(self) -> dict:
        return {"anthropic-version": self.anthropic_version}

    def _body(self, request: Mapping[str, Any]) -> dict:
        params = request["params"]
        system = [m["content"] for m in request["messages"] if m["role"] == "system"]
        messages = [m for m in request["messages"] if m["role"] != "system"]
        if not messages or messages[0]["role"] != "user":
            raise LLMTerminalError("anthropic: the first non-system message must be a user message",
                                   reason="bad_request")
        body: dict[str, Any] = {
            "model": request["model"],
            "max_tokens": params.get("max_tokens", self.default_max_tokens),
            "messages": messages,
        }
        if system:
            body["system"] = "\n\n".join(system)
        if "stop" in params:
            body["stop_sequences"] = params["stop"]
        for name in _SAMPLING:
            if name in params:
                body[name] = params[name]
        return body

    def _parse(self, data: dict) -> dict:
        content = data.get("content")
        if not isinstance(content, list):
            raise _bad_response(self.provider, "no content blocks")
        parts = []
        for block in content:
            if not isinstance(block, dict):
                raise _bad_response(self.provider, "content block is not an object")
            if block.get("type") == "text":
                if not isinstance(block.get("text"), str):
                    raise _bad_response(self.provider, "text block without text")
                parts.append(block["text"])
        stop = data.get("stop_reason")
        if not parts and stop != "refusal":
            raise _bad_response(self.provider, "no text block in the reply")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        out: dict[str, Any] = {
            "text": "".join(parts),
            "finish_reason": stop,
            "usage": _raw_usage(usage.get("input_tokens"), usage.get("output_tokens")),
            "model": data.get("model"),
        }
        cache = {k: usage[k] for k in ("cache_creation_input_tokens", "cache_read_input_tokens")
                 if type(usage.get(k)) is int and usage[k] > 0}
        if cache:
            out["extra"] = cache
        return out


# ------------------------------------------------------------------- offline stand-ins


def _as_response(value: Any) -> dict:
    if isinstance(value, BaseException):
        raise value
    if isinstance(value, Mapping):
        out = dict(value)
        out.setdefault("finish_reason", "stop")
        out.setdefault("usage", {})
        return out
    if isinstance(value, str):
        return {"text": value, "finish_reason": "stop", "usage": _usage(0, len(value.split())), "model": None}
    raise TypeError(f"scripted reply must be a str, a mapping or an exception, got {type(value).__name__}")


class ScriptedClient(LLMClient):
    """An in-process client that answers from a script.  No network, no key.

    ``script`` is one of

    * a callable ``script(request) -> reply``;
    * a mapping looked up, in this order, by the template name, by the last user
      message, and by ``"*"``;
    * a sequence consumed one reply per call (order-dependent: use it only where the
      call order is fixed).

    A reply is a ``str`` (the completion text), a response mapping (see
    :class:`LLMClient`) or an exception instance, which is raised.  Every request is
    appended to :attr:`requests`; :attr:`calls` counts them -- the number tests assert to
    be zero on replay.
    """

    accepts_seed = True
    reproducible = False

    def __init__(self, script: Any, *, provider: str = "scripted", name: str = "scripted") -> None:
        if not (callable(script) or isinstance(script, Mapping)
                or (isinstance(script, Sequence) and not isinstance(script, (str, bytes)))):
            raise TypeError("script must be a callable, a mapping or a sequence of replies")
        self.provider = _nonempty(provider, "provider")
        self.name = _nonempty(name, "name")
        self._script = script
        self._cursor = 0
        self.requests: list[dict] = []

    @property
    def calls(self) -> int:
        """Number of ``complete`` calls made so far."""
        return len(self.requests)

    def describe(self) -> dict:
        return {"provider": self.provider, "api": "in-process", "name": self.name}

    def _reply(self, request: Mapping[str, Any]) -> Any:
        script = self._script
        if callable(script):
            return script(request)
        if isinstance(script, Mapping):
            users = [m["content"] for m in request["messages"] if m["role"] == "user"]
            for probe in ((request.get("template") or {}).get("name"), users[-1] if users else None, "*"):
                if probe in script:
                    return script[probe]
            raise LLMTerminalError(f"{self.provider}: no scripted reply for this request", reason="bad_request")
        if self._cursor >= len(script):
            raise LLMTerminalError(f"{self.provider}: script exhausted", reason="bad_request")
        self._cursor += 1
        return script[self._cursor - 1]

    def complete(self, request: Mapping[str, Any]) -> dict:
        self.requests.append(json.loads(json.dumps(dict(request))))
        return _as_response(self._reply(request))


class FakeLLM(ScriptedClient):
    """A deterministic fake model: a pure function of the request.

    With ``fn`` the reply is ``fn(request)``.  Without it the fake picks one of
    ``choices`` by hashing the canonical request (so different seeds, prompts or models
    give different but repeatable picks) -- enough to demo sampling diversity, replay and
    resampling offline.  ``reproducible`` is ``True``: unlike a hosted model, re-executing
    the same request returns the same completion.
    """

    reproducible = True
    effect = "deterministic"

    def __init__(self, fn: Callable[[Mapping[str, Any]], Any] | None = None, *,
                 choices: Sequence[str] = ("A", "B", "C"), provider: str = "fake", name: str = "fake") -> None:
        choices = tuple(choices)
        if fn is None and (not choices or not all(isinstance(c, str) for c in choices)):
            raise ValueError("choices must be a non-empty sequence of str")
        self.choices = choices

        def pick(request: Mapping[str, Any]) -> str:
            return choices[int(sha256_hex(dict(request))[:12], 16) % len(choices)]

        super().__init__(fn if fn is not None else pick, provider=provider, name=name)

    def describe(self) -> dict:
        out = super().describe()
        out["choices"] = list(self.choices)
        return out


# ============================================================== declared pure components

_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z0-9_\-]+(?:\.[A-Za-z0-9_\-]+)*)\s*\}\}")


class TemplateError(TerminalError):
    """A prompt template referenced a value the node does not have (reason
    ``"bad_template"``; terminal: a pure rendering cannot succeed on retry)."""

    def __init__(self, message: str) -> None:
        super().__init__(message, reason="bad_template")


@dataclass(frozen=True)
class PromptTemplate:
    """A declared prompt: ``system`` (optional) and ``user`` texts with ``{{path}}``
    placeholders.

    A path is dot-separated keys into the render context, e.g. ``{{params.question}}``,
    ``{{inputs.prop_00.final_answer}}`` (inputs are addressed by node *key*, without the
    generation suffix), ``{{key}}``; a judge additionally sees ``{{candidate.<field>}}``
    and ``{{answer}}``.  Strings are inserted verbatim, every other value as canonical
    JSON.  A missing path raises :class:`TemplateError`.  No other syntax exists (no
    expressions, no attribute access), so rendering is a pure function of the context.

    A template whose text still contains ``{{`` or ``}}`` once the well-formed
    placeholders are taken out (``{{params.q }``, ``{{ params['q'] }}``, ``{{a|upper}}``,
    ``{{a..b}}``) is refused with :class:`TemplateError` when it is constructed: a
    mistyped placeholder is never sent to the model verbatim.  Only the template text
    is checked, never an inserted value.  A prompt that needs literal double braces
    (nested JSON in an example, say) declares ``literal_braces=True``, which turns the
    check off and leaves unmatched braces as they are.  Single braces are always literal.

    Identity: :attr:`sha256` hashes ``name``, ``version`` and both texts; a changed
    template is a different request and can never replay a stale completion.
    """

    name: str
    user: str
    system: str | None = None
    version: str = "1"
    literal_braces: bool = False

    def __post_init__(self) -> None:
        _nonempty(self.name, "template name")
        _nonempty(self.user, "template user text")
        _nonempty(self.version, "template version")
        if self.system is not None and not isinstance(self.system, str):
            raise TypeError("template system text must be a str or None")
        if not self.literal_braces:
            for label, text in (("user", self.user), ("system", self.system or "")):
                rest = _PLACEHOLDER.sub("", text)
                if "{{" in rest or "}}" in rest:
                    at = min(i for i in (rest.find("{{"), rest.find("}}")) if i >= 0)
                    raise TemplateError(
                        f"template {self.name!r}: malformed placeholder in the {label} text near "
                        f"{rest[max(0, at - 10):at + 30]!r}; a placeholder is {{{{dotted.path}}}} "
                        "(pass literal_braces=True if the double braces are meant literally)"
                    )

    @property
    def sha256(self) -> str:
        """Content hash of the template."""
        return sha256_hex({"name": self.name, "version": self.version, "system": self.system, "user": self.user})

    def describe(self) -> dict:
        """Identity logged in every request: ``{"name", "version", "sha256"}``."""
        return {"name": self.name, "version": self.version, "sha256": self.sha256}

    def _render(self, text: str, context: Mapping[str, Any]) -> str:
        def substitute(match: re.Match) -> str:
            value: Any = context
            for part in match.group(1).split("."):
                if not isinstance(value, Mapping) or part not in value:
                    raise TemplateError(f"template {self.name!r}: no value for {{{{{match.group(1)}}}}}")
                value = value[part]
            return value if isinstance(value, str) else canonical_dumps(value)

        return _PLACEHOLDER.sub(substitute, text)

    def messages(self, context: Mapping[str, Any]) -> list[dict]:
        """Render the chat messages for ``context``."""
        out = []
        if self.system is not None:
            out.append({"role": "system", "content": self._render(self.system, context)})
        out.append({"role": "user", "content": self._render(self.user, context)})
        return out


@dataclass(frozen=True)
class AnswerExtractor:
    """A declared, named, pure function ``fn(text) -> answer`` (``None`` = no answer).

    Identity is ``name`` and ``version`` (the code itself is not hashed: bump ``version``
    when ``fn`` changes).  The extractor runs on the *recorded* text, outside the
    activity, so changing it never triggers a new model call; because its identity is
    part of the node output, a pinned replay with a different extractor is refused
    instead of silently re-reading old completions.
    """

    name: str
    fn: Callable[[str], Any]
    version: str = "1"

    def __post_init__(self) -> None:
        _nonempty(self.name, "extractor name")
        _nonempty(self.version, "extractor version")
        if not callable(self.fn):
            raise TypeError("extractor fn must be callable")

    def describe(self) -> dict:
        return {"name": self.name, "version": self.version}

    def __call__(self, text: str) -> Any:
        return self.fn(text)


def _last_line(text: str) -> str | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else None


_NUMBER = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")  # ASCII digits only


def _last_number(text: str) -> Any:
    found = _NUMBER.findall(text)
    if not found:
        return None
    return float(found[-1]) if "." in found[-1] else int(found[-1])


EXTRACT_STRIP = AnswerExtractor("strip", lambda text: text.strip() or None)
EXTRACT_LAST_LINE = AnswerExtractor("last_line", _last_line)
EXTRACT_LAST_NUMBER = AnswerExtractor("last_number", _last_number)


def _unique_object(pairs: list) -> dict:
    """``object_pairs_hook`` refusing duplicate keys (``json`` would keep the last one)."""
    out: dict = {}
    for name, value in pairs:
        if name in out:
            raise ValueError(f"duplicate key {name!r}")
        out[name] = value
    return out


def regex_extractor(pattern: str, *, group: int = 1, name: str | None = None) -> AnswerExtractor:
    """Return an extractor yielding ``group`` of the *last* match of ``pattern``
    (``re.MULTILINE``), or ``None``.  Its default name embeds a hash of the pattern."""
    compiled = re.compile(pattern, re.MULTILINE)
    if not 0 <= group <= compiled.groups:
        raise ValueError(f"pattern has no group {group}")

    def extract(text: str) -> str | None:
        matches = list(compiled.finditer(text))
        return matches[-1].group(group).strip() if matches else None

    return AnswerExtractor(name or f"regex:{sha256_hex({'pattern': pattern, 'group': group})[:16]}", extract)


def json_field_extractor(field: str = "answer") -> AnswerExtractor:
    """Return an extractor for completions that are exactly one JSON object: the value of
    ``field``, or ``None`` when the text is not such an object or any object in it
    repeats a key (two answers are no answer)."""
    _nonempty(field, "field")

    def extract(text: str) -> Any:
        try:
            data = json.loads(text, object_pairs_hook=_unique_object)
        except (ValueError, RecursionError):
            return None
        return data.get(field) if isinstance(data, dict) else None

    return AnswerExtractor(f"json_field:{field}", extract)


@dataclass(frozen=True)
class ScoreParser:
    """A declared, named, pure function ``fn(text) -> number`` for judge replies.

    ``fn`` returns the score or ``None`` when the reply does not have the required form.
    :class:`LLMJudgeExecutor` additionally requires a finite non-bool number inside its
    declared range; everything else fails the node closed (reason ``"bad_score"``).
    """

    name: str
    fn: Callable[[str], Any]
    version: str = "1"

    def __post_init__(self) -> None:
        _nonempty(self.name, "score parser name")
        _nonempty(self.version, "score parser version")
        if not callable(self.fn):
            raise TypeError("score parser fn must be callable")

    def describe(self) -> dict:
        return {"name": self.name, "version": self.version}

    def __call__(self, text: str) -> Any:
        return self.fn(text)


_SCORE_LINE = re.compile(r"[ \t]*SCORE:[ \t]*(-?[0-9]+(?:\.[0-9]+)?)[ \t]*")  # ASCII digits only
_NEWLINE = re.compile(r"\r\n|\r|\n")


def _score_line(text: str) -> float | None:
    # Lines end at CR/LF only: str.splitlines() would also break at \x0b, \x0c, \x1c-\x1e,
    # \x85, U+2028 and U+2029, and str.strip() would drop them (and other Unicode spaces).
    hits = [m for m in (_SCORE_LINE.fullmatch(line) for line in _NEWLINE.split(text)) if m]
    if len(hits) != 1 or text.count("SCORE:") != 1:
        return None
    return float(hits[0].group(1))


def _score_json(text: str) -> Any:
    try:
        data = json.loads(text, parse_constant=lambda _name: None, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or set(data) - {"score", "reason"} or "score" not in data:
        return None
    return data["score"]


#: Exactly one line of the form ``SCORE: <decimal>`` (and no other ``SCORE:`` anywhere).
SCORE_LINE = ScoreParser("score_line", _score_line)
#: The whole reply is one JSON object ``{"score": <number>}`` (optionally with ``"reason"``);
#: a repeated key (two scores) is refused.
SCORE_JSON = ScoreParser("score_json", _score_json)


class PriceTable:
    """Prices per million tokens by model id: ``{model: (input, output)}``.

    ``cost(model, usage)`` is ``(input_tokens * input + output_tokens * output) / 1e6``.
    An unknown model raises ``KeyError`` (when the executor is built), never a silent 0;
    usage the provider did not report is handled by the executor (``on_unknown_cost``),
    also never as a silent 0.  Prices are caller-supplied; this module ships none.
    """

    def __init__(self, prices: Mapping[str, Sequence[float]], *, currency: str = "USD") -> None:
        self.currency = _nonempty(currency, "currency")
        self._prices: dict[str, tuple[float, float]] = {}
        for model, pair in prices.items():
            _nonempty(model, "model id")
            pair = tuple(pair)
            if len(pair) != 2 or any(
                isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or p < 0 for p in pair
            ):
                raise ValueError(f"price of {model!r} must be (input, output) per million tokens, both >= 0")
            self._prices[model] = (float(pair[0]), float(pair[1]))

    def price(self, model: str) -> tuple[float, float]:
        """Return ``(input, output)`` per million tokens, or raise ``KeyError``."""
        if model not in self._prices:
            raise KeyError(f"no price for model {model!r}")
        return self._prices[model]

    def cost(self, model: str, usage: Mapping[str, Any]) -> float:
        """Return the cost of ``usage`` (``input_tokens``/``output_tokens``) for ``model``."""
        price_in, price_out = self.price(model)
        return (_token_count(usage.get("input_tokens")) * price_in
                + _token_count(usage.get("output_tokens")) * price_out) / 1e6


# ============================================================================ executors


# For a duck-typed client that declares no finish-reason sets.
_CLEAN_FINISH = frozenset({"stop", "end_turn", "stop_sequence"})
_TRUNCATED_FINISH = frozenset({"length", "max_tokens"})


class _LLMExecutor:
    """Shared machinery of the LLM executors: one recorded ``llm.chat`` activity."""

    role = ""

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        template: PromptTemplate,
        params: Mapping[str, Any] | None,
        seed: Any,
        prices: PriceTable | None,
        use_provider_cost: bool,
        fail_on_finish: Iterable[str],
        on_timeout: str,
        effect: str | None,
        accept_truncated: bool = False,
        on_unknown_cost: str = "fail",
    ) -> None:
        for attr in ("provider", "describe", "complete"):
            if not hasattr(client, attr):
                raise TypeError(f"client lacks {attr!r}; see jepadag.adapters.llm.LLMClient")
        if not isinstance(template, PromptTemplate):
            raise TypeError("template must be a PromptTemplate")
        self.client = client
        self.model = _nonempty(model, "model")
        self.template = template
        self.params = _check_params(params)
        supported = frozenset(getattr(client, "supported_params", _PARAMS))
        unsupported = sorted(set(self.params) - supported)
        if unsupported:
            raise ValueError(
                f"client {client.provider!r} does not accept {unsupported}; a parameter that would not "
                "reach the model may not be part of a recorded request"
            )
        if seed != "rng" and seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
            raise ValueError("seed must be 'rng' (derive from ctx.rng), None, or an int in [0, 2**63)")
        if type(seed) is int and not getattr(client, "accepts_seed", False):
            raise ValueError(f"client {client.provider!r} accepts no seed")
        self.seed = seed
        if prices is not None and not isinstance(prices, PriceTable):
            raise TypeError("prices must be a PriceTable")
        if prices is not None and use_provider_cost:
            raise ValueError("declare either prices or use_provider_cost, not both")
        if prices is not None:
            prices.price(self.model)
        self.prices = prices
        self.use_provider_cost = bool(use_provider_cost)
        if isinstance(fail_on_finish, str):
            raise TypeError("fail_on_finish must be an iterable of finish reasons, not a str")
        self.fail_on_finish = tuple(fail_on_finish)
        if on_timeout not in ("fail", "flag"):
            raise ValueError("on_timeout must be 'fail' or 'flag'")
        self.on_timeout = on_timeout
        if on_unknown_cost not in ("fail", "flag"):
            raise ValueError("on_unknown_cost must be 'fail' or 'flag'")
        self.on_unknown_cost = on_unknown_cost
        self.accept_truncated = bool(accept_truncated)
        #: Finish reasons accepted as a finished answer / as a cut-off one (from the client).
        self.clean_finish = frozenset(getattr(client, "clean_finish", _CLEAN_FINISH))
        self.truncated_finish = frozenset(getattr(client, "truncated_finish", _TRUNCATED_FINISH))
        if not self.clean_finish or not all(isinstance(f, str) and f for f in self.clean_finish):
            raise ValueError("client.clean_finish must be a non-empty set of finish-reason strings")
        if effect is None:
            effect = getattr(client, "effect", LLM_EFFECT)
        if effect not in _EFFECTS:
            raise ValueError(f"effect must be one of {_EFFECTS}, got {effect!r}")
        #: Declared effect of the model call (see the module docstring).
        self.effect = effect
        #: The activity fingerprint: the client's secret-free description.
        self.call_fingerprint = to_canonical(client.describe())

    @property
    def irreproducible(self) -> bool:
        """True iff re-executing the node is a new sample, not a reproduction."""
        return self.effect == "irreproducible"

    def _record(self, ctx: Context, kind: str, request: Any, fn: Callable[[], Any], *, effect: str,
                **kwargs: Any) -> Any:
        if _RECORD_TAKES_EFFECT:
            kwargs["effect"] = effect
        return ctx.record(kind, request, fn, **kwargs)

    # ---------------------------------------------------------------- identity
    def _components(self) -> dict:
        return {}

    @property
    def fingerprint(self) -> dict:
        """Identity of this executor: provider, endpoint, model, template hash, sampling
        parameters, seed policy and the declared pure components (extractor / score
        parser).  Its hash is logged in every output (``llm.fingerprint``)."""
        return {
            "role": self.role,
            "provider": self.client.provider,
            "client": self.call_fingerprint,
            "model": self.model,
            "template": self.template.describe(),
            "params": dict(self.params),
            "seed": self.seed if self.seed in ("rng", None) else int(self.seed),
            **self._components(),
        }

    @property
    def fingerprint_sha256(self) -> str:
        """``sha256`` of :attr:`fingerprint`."""
        return sha256_hex(self.fingerprint)

    # ---------------------------------------------------------------- the activity
    def _seed(self, ctx: Context) -> int | None:
        if not getattr(self.client, "accepts_seed", False) or self.seed is None:
            return None
        if self.seed == "rng":
            return ctx.rng("llm.seed").getrandbits(31)
        return self.seed

    def request_for(self, ctx: Context, messages: Sequence[Mapping[str, str]]) -> dict:
        """The activity request (and exactly what the client receives)."""
        return {
            "provider": self.client.provider,
            "model": self.model,
            "messages": _check_messages(messages),
            "params": dict(self.params),
            "seed": self._seed(ctx),
            "template": self.template.describe(),
        }

    def _complete(self, request: dict) -> dict:
        try:
            return _check_response(self.client.complete(request), self.client.provider)
        except LLMTerminalError as exc:
            return {"ok": False, "reason": exc.reason or "bad_response", "detail": str(exc)[:_MAX_DETAIL * 2],
                    "status": exc.status}

    def _chat(self, ctx: Context, messages: Sequence[Mapping[str, str]]) -> dict:
        """Record (or replay) the call; bill it; return the result, raising
        :class:`~jepadag.runner.TerminalError` for recorded failures and refusals.  A
        timeout under ``on_timeout="flag"`` is returned (``ok`` False) instead."""
        request = self.request_for(ctx, messages)
        client_calls: list[int] = []

        def call() -> dict:
            client_calls.append(1)
            return self._complete(request)

        fresh_before = ctx.fresh_calls
        result = self._record(ctx, CHAT_KIND, request, call,
                              effect=self.effect, fingerprint=self.call_fingerprint)
        # Fresh in this attempt, yet the client was not called: a counterfactual
        # ``effect_handlers["llm.chat"]`` handler answered instead of the provider.
        handled = ctx.fresh_calls > fresh_before and not client_calls
        if not result["ok"]:
            if result["reason"] == "timed_out" and self.on_timeout == "flag":
                return result
            raise TerminalError(f"{ctx.node_id}: {result['detail']}", reason=result["reason"])
        if self.prices is not None or self.use_provider_cost:
            if self.prices is not None:
                known, source = result.get("usage_known", True), "price_table"
                cost = self.prices.cost(self.model, result["usage"]) if known else 0.0
            else:
                known, source = "provider_cost" in result, "provider"
                cost = float(result.get("provider_cost", 0.0))
            key = activity_key(CHAT_KIND, request, self.call_fingerprint)
            if handled:  # nothing was sent to the provider: nothing is billed
                known, source, cost = True, "effect_handler", 0.0
            bill = {"cost": cost, "source": source, "usage": result.get("usage"),
                    "currency": self.prices.currency if self.prices is not None else None}
            if not known:  # the 0 is a placeholder, not a price: flagged in the ledger
                bill["cost_known"] = False
            self._record(ctx, BILLING_KIND, {"chat": key}, lambda: bill, effect="pure", cost=cost)
            if not known:
                if self.on_unknown_cost == "fail":
                    what = ("token usage (both counts as non-negative ints)" if source == "price_table"
                            else "a provider cost (usage.cost)")
                    raise TerminalError(
                        f"{ctx.node_id}: the response carries no {what}, so the call cannot be billed; "
                        "it was recorded with cost_known=False (on_unknown_cost='flag' accepts that)",
                        reason="unknown_cost",
                    )
                result = {**result, "cost_known": False}
        finish = result["finish_reason"]
        if finish in self.fail_on_finish:
            raise TerminalError(f"{ctx.node_id}: the model stopped with finish_reason={finish!r}", reason="refused")
        if finish not in self.clean_finish:
            if finish in self.truncated_finish:
                if not self.accept_truncated:
                    raise TerminalError(
                        f"{ctx.node_id}: the completion was cut off (finish_reason={finish!r}); a partial "
                        "reply is not an answer", reason="truncated",
                    )
            else:
                raise TerminalError(
                    f"{ctx.node_id}: the model did not finish cleanly (finish_reason={finish!r}; accepted: "
                    f"{sorted(self.clean_finish)})", reason="incomplete",
                )
        return result

    def _meta(self, result: Mapping[str, Any]) -> dict:
        meta = {
            "provider": self.client.provider,
            "model": self.model,
            "served_model": result.get("model"),
            "template": self.template.describe(),
            "fingerprint": self.fingerprint_sha256,
            **self._components(),
        }
        if result.get("cost_known") is False:
            meta["cost_known"] = False
        return meta

    @staticmethod
    def _inputs_by_key(ctx: Context) -> dict:
        return {split_id(nid)[0]: value for nid, value in ctx.inputs.items()}


class LLMProposerExecutor(_LLMExecutor):
    """System 1: an LLM proposal as one recorded, content-addressed activity.

    The prompt is ``template`` rendered with ``{"params": ctx.params, "inputs": {input
    key: output}, "key": ctx.key}``.  The output is::

        {answer_field: extractor(text),      # "final_answer" by default
         "text": raw completion text,
         "finish_reason": ..., "usage": {"input_tokens", "output_tokens"},
         "llm": {"provider", "model", "served_model", "template", "extractor", "fingerprint"},
         "anchor": True}                     # only when ctx.params["anchor"] is True

    which is what :class:`jepadag.hybrid.PhiExecutor`, the selectors and
    :class:`jepadag.hybrid.VerifierExecutor` read.

    Fail-closed behaviour (all :class:`~jepadag.runner.TerminalError`, never retried, and
    all reproduced from the log on replay without an HTTP call): a client failure keeps
    its reason (``"timed_out"``, ``"auth"``, ``"bad_request"``, ``"bad_response"``,
    ``"rate_limited"``, ``"unavailable"``); a ``finish_reason`` in ``fail_on_finish``
    (default: refusals and content filters) is ``"refused"``; a reply cut off by the
    output cap is ``"truncated"`` (accepted only with ``accept_truncated=True``, which
    is then part of the fingerprint) and any other non-clean or missing finish reason is
    ``"incomplete"``; a priced call whose cost cannot be computed is ``"unknown_cost"``
    (``on_unknown_cost="flag"`` completes with ``llm.cost_known == False`` instead); an
    extractor returning ``None`` or raising is ``"no_answer"``.  With ``on_timeout="flag"`` a timeout instead
    completes the node with ``{answer_field: None, "timed_out": True, ...}``, the
    convention the default phi validity filter excludes as ``"timed_out"``.

    ``params`` are the sampling parameters (``max_tokens``, ``stop``, ``temperature``,
    ``top_p``, ``top_k``; only those the client supports).  ``seed`` is ``"rng"`` (default:
    a 31-bit seed from ``ctx.rng("llm.seed")``, sent only when the client accepts seeds),
    a fixed int, or ``None``.  ``prices`` / ``use_provider_cost`` enable billing and
    ``effect`` overrides the declared effect (see the module docstring for both).
    """

    role = "proposer"

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        template: PromptTemplate,
        extractor: AnswerExtractor = EXTRACT_STRIP,
        answer_field: str = "final_answer",
        params: Mapping[str, Any] | None = None,
        seed: Any = "rng",
        prices: PriceTable | None = None,
        use_provider_cost: bool = False,
        fail_on_finish: Iterable[str] = ("refusal", "content_filter"),
        on_timeout: str = "fail",
        effect: str | None = None,
        accept_truncated: bool = False,
        on_unknown_cost: str = "fail",
    ) -> None:
        if not isinstance(extractor, AnswerExtractor):
            raise TypeError("extractor must be an AnswerExtractor (a declared, named, pure function)")
        self.extractor = extractor
        self.answer_field = _nonempty(answer_field, "answer_field")
        if self.answer_field in ("text", "finish_reason", "usage", "llm", "anchor", "timed_out"):
            raise ValueError(f"answer_field {answer_field!r} collides with a reserved output key")
        super().__init__(client, model=model, template=template, params=params, seed=seed, prices=prices,
                         use_provider_cost=use_provider_cost, fail_on_finish=fail_on_finish, on_timeout=on_timeout,
                         effect=effect, accept_truncated=accept_truncated, on_unknown_cost=on_unknown_cost)

    def _components(self) -> dict:
        out: dict[str, Any] = {"extractor": self.extractor.describe()}
        if self.accept_truncated:  # changes what counts as an answer: part of the identity
            out["accept_truncated"] = True
        return out

    def messages(self, ctx: Context) -> list[dict]:
        """The rendered chat messages for one execution."""
        return self.template.messages({"params": ctx.params, "inputs": self._inputs_by_key(ctx), "key": ctx.key})

    def request(self, ctx: Context) -> dict:
        """The activity request for one execution."""
        return self.request_for(ctx, self.messages(ctx))

    def __call__(self, ctx: Context) -> dict:
        result = self._chat(ctx, self.messages(ctx))
        if not result["ok"]:  # a flagged timeout
            output: dict[str, Any] = {self.answer_field: None, "timed_out": True, "text": None,
                                      "finish_reason": None, "usage": _usage(0, 0), "llm": self._meta(result)}
        else:
            try:
                answer = self.extractor(result["text"])
                answer = None if answer is None else to_canonical(answer)
            except Exception as exc:  # noqa: BLE001 - a pure function failing is terminal
                raise TerminalError(
                    f"{ctx.node_id}: extractor {self.extractor.name!r} failed: {type(exc).__name__}",
                    reason="no_answer",
                ) from exc
            if answer is None:
                raise TerminalError(
                    f"{ctx.node_id}: extractor {self.extractor.name!r} found no answer", reason="no_answer"
                )
            output = {self.answer_field: answer, "text": result["text"], "finish_reason": result["finish_reason"],
                      "usage": result["usage"], "llm": self._meta(result)}
        if ctx.params.get("anchor") is True:
            output["anchor"] = True
        return output


class LLMJudgeExecutor(_LLMExecutor):
    """System 2 (reversed roles): an LLM scores one candidate; the node emits an energy.

    The judge reads one proposal, chosen like :class:`jepadag.hybrid.VerifierExecutor`
    does: its only input, or the input whose key equals ``ctx.params["proposal"]``.  The
    prompt is ``template`` rendered with ``{"candidate": proposal output, "answer":
    proposal[answer_field], "params": ctx.params, "key": ctx.key}``; the recorded request
    contains nothing else, so a pin is valid exactly for the prompt it scored.

    The reply is parsed by the declared ``parser`` (:data:`SCORE_LINE` by default) and
    must be a finite, non-bool number within ``score_range`` (inclusive).  Anything else
    -- prose without a score, two scores, ``NaN``, an out-of-range value -- raises
    :class:`~jepadag.runner.TerminalError` with reason ``"bad_score"``: the lineage is
    excluded at the phi, it is never given a default score.  Higher score = better.
    ("Two scores" includes a :data:`SCORE_JSON` reply that repeats the ``score`` key.)
    A judge never scores from a reply that did not finish cleanly: a cut-off verdict is
    ``"truncated"`` and there is no option to accept it.

    Output: the proposal's fields plus ``score_field`` (the score), ``energy_field``
    (``-score``, so ``ArgminEnergy`` and the other energy selectors prefer the best
    scored candidate) and ``"judge": {"text", "finish_reason", "usage", "llm"}``.
    """

    role = "judge"

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        template: PromptTemplate,
        parser: ScoreParser = SCORE_LINE,
        score_range: tuple[float, float] = (0.0, 10.0),
        answer_field: str = "final_answer",
        energy_field: str = "energy",
        score_field: str = "score",
        params: Mapping[str, Any] | None = None,
        seed: Any = "rng",
        prices: PriceTable | None = None,
        use_provider_cost: bool = False,
        fail_on_finish: Iterable[str] = ("refusal", "content_filter"),
        effect: str | None = None,
        on_unknown_cost: str = "fail",
    ) -> None:
        if not isinstance(parser, ScoreParser):
            raise TypeError("parser must be a ScoreParser (a declared, named, pure function)")
        low, high = (float(v) for v in score_range)
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError("score_range must be finite (low, high) with low < high")
        self.parser = parser
        self.score_range = (low, high)
        self.answer_field = _nonempty(answer_field, "answer_field")
        self.energy_field = _nonempty(energy_field, "energy_field")
        self.score_field = _nonempty(score_field, "score_field")
        if len({self.answer_field, self.energy_field, self.score_field, "judge"}) != 4:
            raise ValueError("answer_field, energy_field, score_field and 'judge' must be distinct")
        super().__init__(client, model=model, template=template, params=params, seed=seed, prices=prices,
                         use_provider_cost=use_provider_cost, fail_on_finish=fail_on_finish, on_timeout="fail",
                         effect=effect, accept_truncated=False, on_unknown_cost=on_unknown_cost)

    def _components(self) -> dict:
        return {"parser": self.parser.describe(), "score_range": list(self.score_range)}

    def proposal(self, ctx: Context) -> tuple[str, dict]:
        """Return ``(input_id, proposal_output)`` of the candidate this node scores."""
        inputs = ctx.inputs
        if len(inputs) == 1:
            ((pid, prop),) = inputs.items()
        else:
            wanted = ctx.params.get("proposal")
            matches = [(i, o) for i, o in inputs.items() if split_id(i)[0] == wanted]
            if len(matches) != 1:
                raise TerminalError(
                    f"judge {ctx.node_id} cannot identify its proposal (params.proposal={wanted!r})",
                    reason="no_proposal",
                )
            ((pid, prop),) = matches
        if not isinstance(prop, dict) or prop.get(self.answer_field) is None:
            raise TerminalError(f"proposal {pid} has no {self.answer_field!r}", reason="malformed_proposal")
        return pid, prop

    def messages(self, ctx: Context) -> list[dict]:
        """The rendered chat messages for one execution."""
        _, prop = self.proposal(ctx)
        return self.template.messages(
            {"candidate": prop, "answer": prop[self.answer_field], "params": ctx.params, "key": ctx.key}
        )

    def request(self, ctx: Context) -> dict:
        """The activity request for one execution."""
        return self.request_for(ctx, self.messages(ctx))

    def parse_score(self, text: str) -> float:
        """Strictly parse a judge reply; raise ``ValueError`` unless it is one finite score
        inside ``score_range``."""
        value = self.parser(text)
        if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"reply has no score in the form required by parser {self.parser.name!r}")
        value = float(value)
        low, high = self.score_range
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"score {value!r} is outside [{low:g}, {high:g}]")
        return value

    def __call__(self, ctx: Context) -> dict:
        _, prop = self.proposal(ctx)
        result = self._chat(ctx, self.messages(ctx))
        try:
            score = self.parse_score(result["text"])
        except Exception as exc:  # noqa: BLE001 - fail closed on any parser error
            raise TerminalError(f"judge {ctx.node_id}: {exc}", reason="bad_score") from exc
        output = dict(prop)
        output[self.score_field] = score
        output[self.energy_field] = 0.0 - score if score else 0.0
        output["judge"] = {"text": result["text"], "finish_reason": result["finish_reason"],
                           "usage": result["usage"], "llm": self._meta(result)}
        return output

"""One thin client over OpenAI, Anthropic and Gemini that records every billed call.

Each call is recorded separately with its step name, token counts (uncached,
cached and cache-write input, output), latency and dollar cost, so a run can be
broken down by step instead of reported as one lump.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import threading
import time
from dataclasses import asdict, dataclass

# USD per million tokens: (input, cached read, cache write, output).
# Models missing here are reported with cost None.
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-haiku-4-5": (1.00, 0.10, 1.25, 5.00),
    "claude-sonnet-4-5": (3.00, 0.30, 3.75, 15.00),
    "claude-haiku-5-5": (0.10, 0.01, 0.125, 0.50),
    "claude-sonnet-5-5": (2.00, 0.10, 2.50, 10.00),
    "claude-opus-5-5": (4.00, 0.20, 5.00, 20.00),
    "gpt-4o": (2.50, 1.25, 2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.075, 0.15, 0.60),
    "gpt-4.1": (2.00, 0.50, 2.00, 8.00),
    "gpt-4.1-mini": (0.40, 0.10, 0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.025, 0.10, 0.40),
    # Gemini paid-tier list prices, so a free-tier run still reports what it
    # would cost. Implicit caching has no write charge. The 3.6 and 3.8 Flash
    # prices double on 2027-01-01.
    "gemini-2.5-flash-lite": (0.10, 0.01, 0.0, 0.40),
    "gemini-3.1-flash-lite": (0.25, 0.025, 0.0, 1.50),
    "gemini-3.5-flash-lite": (0.30, 0.03, 0.0, 2.50),
    "gemini-3.6-flash": (0.75, 0.075, 0.0, 3.75),
    "gemini-3.8-flash": (0.75, 0.075, 0.0, 3.75),
}

DEFAULT_MODELS = {
    "openai": {"engine": "gpt-4.1-mini", "judge": "gpt-4.1"},
    "anthropic": {"engine": "claude-haiku-5-5", "judge": "claude-sonnet-5-5"},
    # 3.8 Flash would be the stronger judge, but its free tier allows only a
    # few requests a minute; 3.5 Flash-Lite with thinking is newer than the
    # engine's model and is validated by judge_check like any other judge.
    "gemini": {"engine": "gemini-3.1-flash-lite", "judge": "gemini-3.5-flash-lite"},
}

# Checked in this order when PROVIDER is not set.
PROVIDER_KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}


@dataclass
class Call:
    step: str
    model: str
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float | None = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


def cost_of(call: Call) -> float | None:
    if call.model == "mock":
        return 0.0
    price = PRICES.get(call.model)
    if price is None:
        matches = [p for p in PRICES if call.model.startswith(p + "-")]
        if matches:
            price = PRICES[max(matches, key=len)]
    if price is None:
        return None
    p_in, p_cached, p_write, p_out = price
    return (
        call.input_tokens * p_in
        + call.cached_input_tokens * p_cached
        + call.cache_write_tokens * p_write
        + call.output_tokens * p_out
    ) / 1_000_000


def load_dotenv(path: str = ".env") -> None:
    """Read KEY=value lines into the environment without overriding it."""
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            if value.strip():
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def pick_provider() -> str:
    requested = os.environ.get("PROVIDER", "").strip().lower()
    if requested in PROVIDER_KEYS:
        return requested
    for provider, key in PROVIDER_KEYS.items():
        if os.environ.get(key):
            return provider
    sys.exit("No provider key found. Set OPENAI_API_KEY, ANTHROPIC_API_KEY or GEMINI_API_KEY in .env, or use --mock.")


class LLM:
    def __init__(self, provider: str, model: str):
        self.provider, self.model = provider, model
        if provider == "openai":
            from openai import OpenAI

            self._client = OpenAI(timeout=60)
        elif provider == "anthropic":
            import anthropic

            self._client = anthropic.Anthropic(timeout=60)
        elif provider == "gemini":
            self._client = GeminiPool(os.environ.get("GEMINI_API_KEY", "").split(","))
        elif provider != "mock":
            raise ValueError(f"unknown provider {provider!r}")

    @classmethod
    def for_role(cls, role: str, mock: bool = False) -> "LLM":
        if mock:
            return cls("mock", "mock")
        provider = pick_provider()
        env_model = os.environ.get(f"{role.upper()}_MODEL")
        return cls(provider, env_model or DEFAULT_MODELS[provider][role])

    def complete(
        self,
        step: str,
        system: str,
        user: str,
        max_tokens: int,
        schema: dict | None = None,
        effort: str | None = None,
        temperature: float | None = None,
    ) -> tuple[str, Call]:
        """Run one completion. With a schema, the text returned is JSON that matches it.

        temperature is only used on Gemini, where the baseline adapter needs to
        send baseline.py's own value; the other paths keep their fixed settings.
        """
        call = Call(step=step, model=self.model)
        t0 = time.perf_counter()
        if self.provider == "mock":
            text = _mock_text(user, schema)
            call.input_tokens = (len(system) + len(user)) // 4
            call.output_tokens = len(text) // 4
        elif self.provider == "openai":
            text = self._openai(system, user, max_tokens, schema, call)
        elif self.provider == "gemini":
            text = self._gemini(system, user, max_tokens, schema, effort, temperature, call)
        else:
            text = self._anthropic(system, user, max_tokens, schema, effort, call)
        call.latency_s = round(time.perf_counter() - t0, 3)
        call.cost_usd = cost_of(call)
        return text, call

    def _openai(self, system, user, max_tokens, schema, call) -> str:
        kwargs = {}
        if schema:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": schema, "strict": True},
            }
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=0,
            max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **kwargs,
        )
        usage = resp.usage
        cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        call.input_tokens = usage.prompt_tokens - cached
        call.cached_input_tokens = cached
        call.output_tokens = usage.completion_tokens
        return (resp.choices[0].message.content or "").strip()

    def _anthropic(self, system, user, max_tokens, schema, effort, call) -> str:
        kwargs = {}
        output_config = {}
        if schema:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        if effort:
            output_config["effort"] = effort
        if output_config:
            kwargs["output_config"] = output_config
        if self.model.startswith("claude-haiku"):
            # A short support reply gains nothing from thinking, which only adds latency.
            kwargs["thinking"] = {"type": "disabled"}
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            # The system prompt is identical on every message, so it is marked for
            # caching, which applies once it passes the model's minimum length.
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            **kwargs,
        )
        usage = resp.usage
        call.input_tokens = usage.input_tokens
        call.cached_input_tokens = usage.cache_read_input_tokens or 0
        call.cache_write_tokens = usage.cache_creation_input_tokens or 0
        call.output_tokens = usage.output_tokens
        if resp.stop_reason == "refusal":
            return ""
        return "".join(b.text for b in resp.content if b.type == "text").strip()


    def _gemini(self, system, user, max_tokens, schema, effort, temperature, call) -> str:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system or None,
            max_output_tokens=max_tokens,
            thinking_config=_gemini_thinking(self.model, effort),
        )
        if temperature is not None:
            config.temperature = temperature
        elif self.model.startswith("gemini-2"):
            config.temperature = 0
        # Gemini 3 models are tuned for their default temperature and can loop
        # below it, so it is left alone there.
        if schema:
            config.response_mime_type = "application/json"
            config.response_json_schema = schema
        resp = self._client.generate(model=self.model, contents=user, config=config)
        usage = resp.usage_metadata
        cached = usage.cached_content_token_count or 0
        call.input_tokens = (usage.prompt_token_count or 0) - cached
        call.cached_input_tokens = cached
        # Thinking tokens are billed as output.
        call.output_tokens = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
        return (resp.text or "").strip()


def _gemini_thinking(model: str, effort: str | None):
    """No thinking for replies; the judge's effort maps to a thinking level."""
    from google.genai import types

    if model.startswith("gemini-2"):
        return types.ThinkingConfig(thinking_budget=-1 if effort else 0)
    return types.ThinkingConfig(thinking_level=(effort or "minimal").upper())


class GeminiPool:
    """Gemini clients for one or more keys, given comma separated.

    Rate limits apply per project, so a key that is rate limited is rested
    until the time the API asks for and the next key is used. A key that is
    invalid or out of credit is dropped. When the model itself is overloaded
    (5xx, or a 429 saying the shared resource is exhausted) another key does
    not help, so the call waits with growing, jittered backoff instead.
    """

    def __init__(self, keys: list[str]):
        from google import genai
        from google.genai import types

        keys = [k.strip() for k in keys if k.strip()]
        if not keys:
            sys.exit("GEMINI_API_KEY is empty.")
        options = types.HttpOptions(timeout=120_000)
        self._clients = [genai.Client(api_key=k, http_options=options) for k in keys]
        self._rest_until = [0.0] * len(keys)
        self._next = 0
        self._lock = threading.Lock()

    SERVER_RETRIES = 8

    def _take(self) -> int:
        with self._lock:
            n = len(self._clients)
            order = [(self._next + j) % n for j in range(n)]
            i = min(order, key=lambda j: self._rest_until[j])
            self._next = (i + 1) % n
            return i

    def _rest(self, i: int, seconds: float) -> None:
        with self._lock:
            self._rest_until[i] = max(self._rest_until[i], time.time() + seconds)

    def generate(self, **kwargs):
        import httpx2
        from google.genai import errors

        rate_limited, server_errors = 0, 0
        while True:
            i = self._take()
            wait = self._rest_until[i] - time.time()
            if wait == float("inf"):
                raise RuntimeError("Every Gemini key is invalid or out of credit.")
            if wait > 0:
                time.sleep(min(wait, 120))
            try:
                return self._clients[i].models.generate_content(**kwargs)
            except errors.APIError as exc:
                text = str(exc)
                overloaded = exc.code in (500, 502, 503, 504) or (exc.code == 429 and "Resource has been exhausted" in text)
                if exc.code in (401, 402, 403) or "API_KEY_INVALID" in text:
                    self._rest(i, float("inf"))  # revoked, unpaid or not enabled: never retried
                elif overloaded and server_errors < self.SERVER_RETRIES:
                    server_errors += 1
                    _backoff(server_errors)
                elif exc.code == 429 and not overloaded and rate_limited < 2 * len(self._clients):
                    rate_limited += 1
                    self._rest(i, _retry_after(text))
                else:
                    raise
            except httpx2.TimeoutException:
                if server_errors >= self.SERVER_RETRIES:
                    raise
                server_errors += 1


def _backoff(attempt: int) -> None:
    time.sleep(min(2**attempt, 60) * (0.5 + random.random()))


def _retry_after(message: str) -> float:
    if "PerDay" in message:
        return 24 * 3600.0
    m = re.search(r"retryDelay['\"]?:\s*['\"](\d+(?:\.\d+)?)s", message)
    return float(m.group(1)) + 1 if m else 60.0


def _mock_text(user: str, schema: dict | None) -> str:
    """A deterministic stand-in so the whole pipeline runs without a key."""
    if schema:
        return json.dumps(_mock_json(schema))
    return "[mock reply] " + " ".join(user.split()[-12:])


def _mock_json(schema: dict):
    kind = schema.get("type")
    if kind == "object":
        return {k: _mock_json(v) for k, v in schema.get("properties", {}).items()}
    if kind == "array":
        return []
    if kind == "boolean":
        return True
    if "enum" in schema:
        return schema["enum"][0]
    return ""

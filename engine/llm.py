"""One thin client over OpenAI and Anthropic that records every billed call.

Each call is recorded separately with its step name, token counts (uncached,
cached and cache-write input, output), latency and dollar cost, so a run can be
broken down by step instead of reported as one lump.
"""

from __future__ import annotations

import json
import os
import sys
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
}

DEFAULT_MODELS = {
    # role: (openai, anthropic)
    "engine": ("gpt-4.1-mini", "claude-haiku-5-5"),
    "judge": ("gpt-4.1", "claude-sonnet-5-5"),
}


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
    if requested in ("openai", "anthropic"):
        return requested
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    sys.exit("No provider key found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY in .env, or use --mock.")


class LLM:
    def __init__(self, provider: str, model: str):
        self.provider, self.model = provider, model
        if provider == "openai":
            from openai import OpenAI

            self._client = OpenAI(timeout=60)
        elif provider == "anthropic":
            import anthropic

            self._client = anthropic.Anthropic(timeout=60)
        elif provider != "mock":
            raise ValueError(f"unknown provider {provider!r}")

    @classmethod
    def for_role(cls, role: str, mock: bool = False) -> "LLM":
        if mock:
            return cls("mock", "mock")
        provider = pick_provider()
        env_model = os.environ.get(f"{role.upper()}_MODEL")
        default = DEFAULT_MODELS[role][0 if provider == "openai" else 1]
        return cls(provider, env_model or default)

    def complete(
        self,
        step: str,
        system: str,
        user: str,
        max_tokens: int,
        schema: dict | None = None,
        effort: str | None = None,
    ) -> tuple[str, Call]:
        """Run one completion. With a schema, the text returned is JSON that matches it."""
        call = Call(step=step, model=self.model)
        t0 = time.perf_counter()
        if self.provider == "mock":
            text = _mock_text(user, schema)
            call.input_tokens = (len(system) + len(user)) // 4
            call.output_tokens = len(text) // 4
        elif self.provider == "openai":
            text = self._openai(system, user, max_tokens, schema, call)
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
            # The system prompt is identical on every message, so it is cached.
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

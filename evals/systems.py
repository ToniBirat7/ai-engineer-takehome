"""Run a system over the eval set and record one uniform row per message.

Both systems are measured by the same code: what each model call cost, how
long the whole turn took, and the exact context the reply was written from,
which is what groundedness is judged against.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from engine.llm import DEFAULT_MODELS, LLM, Call, cost_of, pick_provider
from engine.pipeline import Engine
from engine.tenant import load_tenant

SYSTEMS = ("baseline", "engine", "engine-fullkb")


def run_system(name: str, items: list[dict], mock: bool = False) -> list[dict]:
    if name == "baseline":
        return _run_baseline(items, mock)
    tenant = load_tenant()
    engine = Engine(tenant, LLM.for_role("engine", mock), full_kb=(name == "engine-fullkb"))

    def run_one(item: dict) -> dict:
        try:
            res = engine.handle(item["message"], item["history"])
        except Exception as exc:  # one failed message must not lose the rest of the run
            return _error_row(item, exc)
        context = [{"source": d, "text": tenant.doc(d).text} for d in res.context_doc_ids]
        return {
            "id": item["id"],
            "reply": res.reply,
            "lead_fields": res.lead_fields,
            "route": res.route,
            "reply_language": res.reply_language,
            "retrieved": res.retrieved,
            "context": context,
            "calls": [c.as_dict() for c in res.calls],
            "step_latency_s": res.step_latency_s,
            "latency_s": res.latency_s,
        }

    return _run_all(name, items, run_one)


def _run_all(name: str, items: list[dict], run_one: Callable[[dict], dict]) -> list[dict]:
    """Run every message, RUN_WORKERS at a time, rows kept in input order.

    Each turn is timed inside its own thread, so running messages side by side
    shortens the run without changing any one turn's latency. With several
    Gemini keys each concurrent call goes to a different key.
    """
    done, lock = [0], threading.Lock()

    def run_and_report(item: dict) -> dict:
        row = run_one(item)
        with lock:
            done[0] += 1
            _progress(name, row, done[0], len(items))
        return row

    workers = max(1, int(os.environ.get("RUN_WORKERS", "1")))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_and_report, items))


_BASELINE_STEPS = (
    ("You are a data extraction assistant", "extract_lead"),
    ("What language is this message", "detect_language"),
    ("You are a helpful customer support", "reply"),
    ("Translate the reply", "translate"),
    ("Rewrite the reply", "shorten"),
)


def _baseline_step(prompt: str) -> str:
    return next((step for prefix, step in _BASELINE_STEPS if prompt.startswith(prefix)), "other")


def _run_baseline(items: list[dict], mock: bool) -> list[dict]:
    """Run baseline.py's own pipeline, recording each call as it happens.

    Only the provider wrapper is replaced, to record input and output tokens
    per call; the prompts, retrieval, models and step order are baseline.py's.
    baseline.py has no Gemini path, so on Gemini it runs on the engine's model
    (or BASELINE_MODEL) and the two systems differ only in design.
    """
    import baseline

    turn = threading.local()  # each thread records its own turn's calls and context

    class RecordingProvider(baseline.Provider):
        def __init__(self, mock: bool):
            if not mock and pick_provider() == "gemini":
                self.mock, self.name = False, "gemini"
                self.model = os.environ.get("BASELINE_MODEL") or os.environ.get("ENGINE_MODEL") or DEFAULT_MODELS["gemini"]["engine"]
                self._llm = LLM("gemini", self.model)
                return
            super().__init__(mock=mock)

        def complete(self, prompt: str, usage, temperature: float = 0.7) -> str:
            if self.name == "gemini":
                text, call = self._llm.complete(
                    _baseline_step(prompt), "", prompt, max_tokens=1024, temperature=temperature
                )
                usage.add(call.input_tokens + call.cached_input_tokens + call.output_tokens)
                turn.calls.append(call)
                return text
            call = Call(step=_baseline_step(prompt), model=self.model)
            t0 = time.perf_counter()
            if self.mock:
                text = super().complete(prompt, usage, temperature)
                call.input_tokens, call.output_tokens = len(prompt) // 4, 40
            elif self.name == "openai":
                resp = self._client.chat.completions.create(
                    model=self.model, temperature=temperature,
                    messages=[{"role": "user", "content": prompt}],
                )
                usage.add(resp.usage.total_tokens)
                cached = getattr(getattr(resp.usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
                call.input_tokens = resp.usage.prompt_tokens - cached
                call.cached_input_tokens = cached
                call.output_tokens = resp.usage.completion_tokens
                text = (resp.choices[0].message.content or "").strip()
            else:
                # Current Claude models reject a non-default temperature, so the
                # baseline's 0.7 is not sent on this path. Nothing else changes.
                resp = self._client.messages.create(
                    model=self.model, max_tokens=1024,
                    messages=[{"role": "user", "content": prompt}],
                )
                usage.add(resp.usage.input_tokens + resp.usage.output_tokens)
                call.input_tokens = resp.usage.input_tokens
                call.output_tokens = resp.usage.output_tokens
                text = "".join(b.text for b in resp.content if b.type == "text").strip()
            call.latency_s = round(time.perf_counter() - t0, 3)
            call.cost_usd = cost_of(call)
            turn.calls.append(call)
            return text

    original_retrieve = baseline.retrieve

    def recording_retrieve(query, kb, top_k=5):
        turn.context = original_retrieve(query, kb, top_k)
        return turn.context

    baseline.retrieve = recording_retrieve
    provider = RecordingProvider(mock)
    kb = baseline.load_kb()

    def run_one(item: dict) -> dict:
        turn.calls, turn.context = [], []
        conversation = baseline.Conversation(history=list(item.get("history") or []))
        t0 = time.perf_counter()
        try:
            out = baseline.handle_message(provider, kb, conversation, item["message"])
        except Exception as exc:
            return _error_row(item, exc, turn.calls)
        return {
            "id": item["id"],
            "reply": out["reply"],
            "lead_fields": out["lead_fields"],
            "route": "model",
            "reply_language": out["detected_language"],
            "retrieved": out["retrieved"],
            "context": [
                {"source": chunk.split("\n", 1)[0], "text": chunk.split("\n", 1)[1]}
                for chunk in turn.context
            ],
            "calls": [c.as_dict() for c in turn.calls],
            "step_latency_s": {},
            "latency_s": round(time.perf_counter() - t0, 3),
        }

    try:
        return _run_all("baseline", items, run_one)
    finally:
        baseline.retrieve = original_retrieve


def _error_row(item: dict, exc: Exception, calls: list[Call] | None = None) -> dict:
    print(f"  {item['id']} failed: {type(exc).__name__}: {exc}", flush=True)
    return {
        "id": item["id"], "reply": "", "lead_fields": {}, "route": "error", "reply_language": None,
        "retrieved": [], "context": [], "calls": [c.as_dict() for c in calls or []],
        "step_latency_s": {}, "latency_s": 0.0, "error": f"{type(exc).__name__}: {exc}",
    }


def _progress(name: str, row: dict, i: int, n: int) -> None:
    calls = len(row["calls"])
    print(f"  {name} [{i}/{n}] {row['id']} calls={calls} {row['latency_s']:.2f}s", flush=True)

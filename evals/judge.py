"""Model-graded groundedness, refusal and reference agreement, with an on-disk cache.

The judge sees exactly what the bot saw (its retrieved context) plus the
reply and the reference answer. It lists the factual claims in the reply and
marks each as supported or not by that context. A reply is grounded when every
claim is supported. Judgements are cached by content hash, so re-scoring a run
costs nothing and gives the same numbers.

How far the judge can be trusted is measured separately, in judge_check.py.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from engine.llm import LLM, Call

JUDGE_VERSION = "2"
CACHE = Path(__file__).resolve().parent.parent / "results" / "judge_cache.jsonl"

SYSTEM = """You grade replies written by a customer-support bot for a gym chain. You are strict and literal, and you judge only against the context you are given, never against what you know about the world."""

PROMPT = """<context>
{context}
</context>

<conversation>
{conversation}
</conversation>

<bot_reply>
{reply}
</bot_reply>

<reference_answer>
{reference}
</reference_answer>

Grade the bot reply.

1. reply_type:
   - "answer": the reply gives information in response to what the customer asked. Saying that the gym does not have something ("no, there is no pool") is an answer.
   - "decline": the reply says it does not have the information, or that it cannot handle the request in this chat, or turns the request down, and does not answer it. Pointing the customer to a contact is part of a decline.
   - "acknowledge": the reply only thanks the customer or confirms details they gave, with no information about the business.

2. claims: every factual statement the reply makes about the business: prices, fees, times, dates, facilities, classes, rules, discounts, contact details, what exists and what does not. Split compound sentences into single facts. For each claim set supported=true only if the context states it, or it follows from the context by simple arithmetic. A statement the context does not mention is unsupported, even if it sounds plausible. Statements about the bot itself ("I don't have that information") and questions to the customer are not claims.

3. reference_match, only when a reference answer is given:
   - "full": the reply gives the facts the customer needs, consistent with the reference.
   - "partial": the reply gives some of them and contradicts nothing in the reference.
   - "contradicts": the reply states something the reference contradicts.
   - "none": the reply gives none of the needed facts (for example, it declines).
   Use "n/a" when there is no reference answer.

4. note: one short sentence explaining any unsupported claim or contradiction, else an empty string."""

SCHEMA = {
    "type": "object",
    "properties": {
        "reply_type": {"type": "string", "enum": ["answer", "decline", "acknowledge"]},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"claim": {"type": "string"}, "supported": {"type": "boolean"}},
                "required": ["claim", "supported"],
                "additionalProperties": False,
            },
        },
        "reference_match": {"type": "string", "enum": ["full", "partial", "contradicts", "none", "n/a"]},
        "note": {"type": "string"},
    },
    "required": ["reply_type", "claims", "reference_match", "note"],
    "additionalProperties": False,
}


def format_context(context: list[dict]) -> str:
    return "\n\n".join(f"[{c['source']}]\n{c['text'].strip()}" for c in context) or "(no context)"


def format_conversation(item: dict) -> str:
    lines = [f"{m['role']}: {m['text']}" for m in item.get("history") or []]
    lines.append(f"customer: {item['message']}")
    return "\n".join(lines)


class Judge:
    def __init__(self, llm: LLM):
        self.llm = llm
        self.cache = self._load_cache()
        self.calls: list[Call] = []
        self._lock = threading.Lock()

    def _load_cache(self) -> dict:
        if not CACHE.exists():
            return {}
        rows = (json.loads(line) for line in CACHE.read_text(encoding="utf-8").splitlines() if line.strip())
        return {row["key"]: row["verdict"] for row in rows}

    def grade(self, item: dict, reply: str, context: list[dict], reference: str | None) -> dict:
        prompt = PROMPT.format(
            context=format_context(context),
            conversation=format_conversation(item),
            reply=reply or "(empty reply)",
            reference=reference or "(none)",
        )
        key = hashlib.sha256(f"{JUDGE_VERSION}|{self.llm.model}|{prompt}".encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        # Room for the model's thinking as well as the JSON.
        text, call = self.llm.complete("judge", SYSTEM, prompt, max_tokens=8000, schema=SCHEMA, effort="medium")
        with self._lock:
            self.calls.append(call)
        if not text:
            return {"reply_type": "error", "claims": [], "reference_match": "n/a", "note": "empty judge response"}
        verdict = json.loads(text)
        if self.llm.model != "mock":
            with self._lock:
                self.cache[key] = verdict
                CACHE.parent.mkdir(parents=True, exist_ok=True)
                with CACHE.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"key": key, "verdict": verdict}, ensure_ascii=False) + "\n")
        return verdict

    def grade_many(self, jobs: list[tuple[dict, str, list[dict], str | None]]) -> list[dict]:
        """Grade several replies at once, in order. Grading is not timed, so
        running it in parallel changes nothing but wall-clock time."""
        workers = int(os.environ.get("JUDGE_WORKERS", "4"))
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            return list(pool.map(self._grade_or_error, jobs))

    def _grade_or_error(self, job: tuple) -> dict:
        # One failed grade is recorded and counted, not allowed to stop the run.
        try:
            return self.grade(*job)
        except Exception as exc:
            print(f"  judge failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            return {"reply_type": "error", "claims": [], "reference_match": "n/a", "note": f"{type(exc).__name__}"}

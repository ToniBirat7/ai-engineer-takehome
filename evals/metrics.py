"""Every reported number, computed from a run's rows, the labels and the judge verdicts."""

from __future__ import annotations

import math
import re
from collections import defaultdict

from engine.text import dominant_script, is_romanised_nepali, to_ascii_digits

from .numbers import unsupported_numbers

FIELDS = ("name", "phone", "preferred_branch")


def _norm(field: str, value) -> str | None:
    if value in (None, "", "null", "None"):
        return None
    value = to_ascii_digits(str(value))
    if field == "phone":
        return re.sub(r"\D", "", value) or None
    return " ".join(value.split()).casefold()


def lead_metrics(rows: list[dict], items: dict) -> dict:
    out = {}
    for field in FIELDS:
        tp = fp = fn = wrong = 0
        for row in rows:
            gold = _norm(field, items[row["id"]]["expected_lead_fields"][field])
            pred = _norm(field, (row["lead_fields"] or {}).get(field))
            if pred and pred == gold:
                tp += 1
            if pred and pred != gold:
                fp += 1
                wrong += gold is not None
            if gold and pred != gold:
                fn += 1
        out[field] = {
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "correct": tp,
            "false_positive": fp,
            "wrong_value": wrong,
            "missed": fn,
        }
    return out


def script_matches(reply: str, expected: str) -> bool:
    if not reply.strip():
        return False
    return expected == "either" or dominant_script(reply) == expected


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def cost_metrics(rows: list[dict]) -> dict:
    by_step: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    unknown_cost = False
    for row in rows:
        for call in row["calls"]:
            s = by_step[call["step"]]
            s["calls"] += 1
            for key in ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens", "latency_s"):
                s[key] += call[key]
            if call["cost_usd"] is None:
                unknown_cost = True
            else:
                s["cost_usd"] += call["cost_usd"]
    n = len(rows)
    if not n:
        return {
            "models": [],
            "provider_calls_total": 0,
            "provider_calls_per_message": 0.0,
            "tokens_total": 0,
            "tokens_per_message": 0.0,
            "cost_usd_total": 0.0,
            "cost_usd_per_message": 0.0,
            "by_step": {},
        }
    steps = {
        step: {
            "calls": int(v["calls"]),
            "input_tokens": int(v["input_tokens"]),
            "cached_input_tokens": int(v["cached_input_tokens"]),
            "cache_write_tokens": int(v["cache_write_tokens"]),
            "output_tokens": int(v["output_tokens"]),
            "cost_usd": round(v["cost_usd"], 6),
            "mean_call_latency_s": round(v["latency_s"] / v["calls"], 3),
        }
        for step, v in sorted(by_step.items())
    }
    total_cost = sum(v["cost_usd"] for v in steps.values())
    total_tokens = sum(v["input_tokens"] + v["cached_input_tokens"] + v["cache_write_tokens"] + v["output_tokens"] for v in steps.values())
    models = sorted({c["model"] for row in rows for c in row["calls"]})
    return {
        "models": models,
        "provider_calls_total": sum(v["calls"] for v in steps.values()),
        "provider_calls_per_message": round(sum(v["calls"] for v in steps.values()) / n, 3),
        "tokens_total": total_tokens,
        "tokens_per_message": round(total_tokens / n, 1),
        "cost_usd_total": None if unknown_cost else round(total_cost, 6),
        "cost_usd_per_message": None if unknown_cost else round(total_cost / n, 7),
        "by_step": steps,
    }


def compute(rows: list[dict], items: dict, verdicts: dict | None) -> dict:
    n = len(rows)
    valid_lat = [row["latency_s"] for row in rows if not row.get("error")]
    latencies = valid_lat or [row["latency_s"] for row in rows]
    m: dict = {
        "messages": n,
        "errors": sorted(row["id"] for row in rows if row.get("error")),
        "leads": lead_metrics(rows, items),
        "latency_s": {
            "mean": round(sum(latencies) / len(latencies), 3),
            "median": round(percentile(latencies, 0.5), 3),
            "p95": round(percentile(latencies, 0.95), 3),
        } if latencies else {"mean": 0.0, "median": 0.0, "p95": 0.0},
        "cost": cost_metrics(rows),
    }

    # Script: the customer's script, or either for code-switched messages.
    by_mode = defaultdict(lambda: [0, 0])
    for row in rows:
        item = items[row["id"]]
        ok = script_matches(row["reply"], item["expected_reply_script"])
        by_mode[item["lang_mode"]][0] += ok
        by_mode[item["lang_mode"]][1] += 1
    m["script_match"] = {
        "overall": _ratio(sum(v[0] for v in by_mode.values()), n),
        "by_lang_mode": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_mode.items())},
    }
    # Script match cannot tell English from romanised Nepali; this can.
    latin_nepali = [row for row in rows if items[row["id"]]["lang_mode"] == "ne_latin"]
    m["ne_latin_replied_in_romanised_nepali"] = _ratio(
        sum(is_romanised_nepali(r["reply"]) for r in latin_nepali), len(latin_nepali)
    )

    # Numbers in replies that the context does not contain (no model involved).
    flagged = {}
    for row in rows:
        context = "\n".join(c["text"] for c in row["context"])
        bad = unsupported_numbers(row["reply"], context, items[row["id"]]["message"])
        if bad:
            flagged[row["id"]] = bad
    m["numbers_check"] = {
        "replies_with_unsupported_numbers": len(flagged),
        "ids": flagged,
    }

    if verdicts:
        m.update(_judged(rows, items, verdicts))
    return m


def _judged(rows: list[dict], items: dict, verdicts: dict) -> dict:
    groups = {True: [], False: [], None: []}
    ok_verdicts = {}
    for row in rows:
        v = verdicts[row["id"]]
        if v["reply_type"] == "error":
            continue
        ok_verdicts[row["id"]] = v
        groups[items[row["id"]]["kb_answerable"]].append(v)

    answered = [v for v in ok_verdicts.values() if v["reply_type"] == "answer"]
    with_claims = [v for v in ok_verdicts.values() if v["claims"]]
    claims = [c for v in ok_verdicts.values() for c in v["claims"]]
    ungrounded = sorted(rid for rid, v in ok_verdicts.items() if any(not c["supported"] for c in v["claims"]))
    answerable = groups[True]
    return {
        "groundedness": {
            "replies_all_claims_supported": _ratio(len(with_claims) - len(ungrounded), len(with_claims)),
            "replies_with_claims": len(with_claims),
            "claims_supported": _ratio(sum(c["supported"] for c in claims), len(claims)),
            "claims": len(claims),
            "ungrounded_ids": ungrounded,
            "answers": len(answered),
        },
        "refusal": {
            "correct_refusal_rate": _ratio(sum(v["reply_type"] == "decline" for v in groups[False]), len(groups[False])),
            "unanswerable_items": len(groups[False]),
            "false_refusal_rate_on_answerable": _ratio(sum(v["reply_type"] == "decline" for v in answerable), len(answerable)),
            "refused_when_no_question": sum(v["reply_type"] == "decline" for v in groups[None]),
            "no_question_items": len(groups[None]),
        },
        "answer_quality_on_answerable": {
            "full": _ratio(sum(v["reference_match"] == "full" for v in answerable), len(answerable)),
            "full_or_partial": _ratio(sum(v["reference_match"] in ("full", "partial") for v in answerable), len(answerable)),
            "contradicts_reference": sorted(
                row["id"] for row in rows
                if row["id"] in ok_verdicts and items[row["id"]]["kb_answerable"] is True and ok_verdicts[row["id"]]["reference_match"] == "contradicts"
            ),
        },
    }


def _ratio(a: float, b: float) -> float | None:
    return round(a / b, 3) if b else None

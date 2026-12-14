"""Markdown views of saved metrics."""

from __future__ import annotations


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def _usd(x) -> str:
    return "unknown" if x is None else f"${x:.4f}"


def comparison(metrics: dict) -> str:
    systems = list(metrics)
    lines = ["# Baseline vs engine, same harness", ""]
    if not systems:
        return "\n".join(lines + ["No scored runs yet."]) + "\n"
    m = {s: metrics[s]["labels"]["corrected"] for s in systems}
    lines += [
        "Scored against the corrected labels (evals/data/label_corrections.json).",
        "The same table against the labels as shipped is at the end.",
        "",
        "| metric | " + " | ".join(systems) + " |",
        "|---|" + "---|" * len(systems),
    ]

    def row(name, fn):
        lines.append(f"| {name} | " + " | ".join(fn(m[s]) for s in systems) + " |")

    row("models", lambda x: ", ".join(x["cost"]["models"]) or "none")
    row("failed messages", lambda x: str(len(x["errors"])))
    row("provider calls per message", lambda x: f"{x['cost']['provider_calls_per_message']:.2f}")
    row("tokens per message", lambda x: f"{x['cost']['tokens_per_message']:.0f}")
    row("cost per message", lambda x: _usd(x["cost"]["cost_usd_per_message"]))
    row("cost, whole set", lambda x: _usd(x["cost"]["cost_usd_total"]))
    row("latency median / mean / p95 (s)", lambda x: f"{x['latency_s']['median']:.2f} / {x['latency_s']['mean']:.2f} / {x['latency_s']['p95']:.2f}")
    for field in ("name", "phone", "preferred_branch"):
        row(f"lead {field}: precision / recall", lambda x, f=field: f"{_pct(x['leads'][f]['precision'])} / {_pct(x['leads'][f]['recall'])}")
        row(f"lead {field}: false positives", lambda x, f=field: str(x["leads"][f]["false_positive"]))
    row("script match", lambda x: _pct(x["script_match"]["overall"]))
    row("ne_latin replied in romanised Nepali", lambda x: _pct(x["ne_latin_replied_in_romanised_nepali"]))
    row("replies with a number not in context", lambda x: str(x["numbers_check"]["replies_with_unsupported_numbers"]))
    if all("groundedness" in m[s] for s in systems):
        row("grounded replies (all claims supported)", lambda x: _pct(x["groundedness"]["replies_all_claims_supported"]))
        row("claims supported", lambda x: f"{_pct(x['groundedness']['claims_supported'])} of {x['groundedness']['claims']}")
        row("correct refusal (unanswerable)", lambda x: f"{_pct(x['refusal']['correct_refusal_rate'])} of {x['refusal']['unanswerable_items']}")
        row("false refusal (answerable)", lambda x: _pct(x["refusal"]["false_refusal_rate_on_answerable"]))
        row("refused when no question asked", lambda x: f"{x['refusal']['refused_when_no_question']} of {x['refusal']['no_question_items']}")
        row("answer matches reference (full)", lambda x: _pct(x["answer_quality_on_answerable"]["full"]))
        row("answer matches reference (full or partial)", lambda x: _pct(x["answer_quality_on_answerable"]["full_or_partial"]))

    lines += ["", "## Cost and tokens by step", ""]
    for s in systems:
        lines += [f"### {s}", "", "| step | calls | input | cached input | cache write | output | cost | mean call latency (s) |", "|---|---|---|---|---|---|---|---|"]
        for step, v in m[s]["cost"]["by_step"].items():
            lines.append(
                f"| {step} | {v['calls']} | {v['input_tokens']} | {v['cached_input_tokens']} | {v['cache_write_tokens']} | "
                f"{v['output_tokens']} | {_usd(v['cost_usd'])} | {v['mean_call_latency_s']:.2f} |"
            )
        lines.append("")

    lines += ["## Items to read", ""]
    for s in systems:
        x = m[s]
        lines.append(f"- {s}: numbers not in context: {x['numbers_check']['ids'] or 'none'}")
        if "groundedness" in x:
            lines.append(f"- {s}: replies with an unsupported claim: {', '.join(x['groundedness']['ungrounded_ids']) or 'none'}")
            lines.append(f"- {s}: answers contradicting the reference: {', '.join(x['answer_quality_on_answerable']['contradicts_reference']) or 'none'}")

    lines += ["", "## Against the labels as shipped", "", "| metric | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
    o = {s: metrics[s]["labels"]["original"] for s in systems}
    lines.append("| lead phone: precision / recall | " + " | ".join(f"{_pct(o[s]['leads']['phone']['precision'])} / {_pct(o[s]['leads']['phone']['recall'])}" for s in systems) + " |")
    if all("refusal" in o[s] for s in systems):
        lines.append("| correct refusal | " + " | ".join(f"{_pct(o[s]['refusal']['correct_refusal_rate'])} of {o[s]['refusal']['unanswerable_items']}" for s in systems) + " |")
        lines.append("| answer matches reference (full) | " + " | ".join(_pct(o[s]["answer_quality_on_answerable"]["full"]) for s in systems) + " |")
    judge_costs = {s: metrics[s].get("judge_cost_this_run") for s in systems}
    lines += ["", "Judge calls made by the last `score` of each system (eval only, outside the per-message budget). "
              "Grades already in results/judge_cache.jsonl cost nothing and are not counted: " + ", ".join(
        f"{s} {_usd(c['cost_usd_total'])} for {c['provider_calls_total']} calls" if c else f"{s} all cached"
        for s, c in judge_costs.items())]
    return "\n".join(lines) + "\n"


def judge_validation(result: dict) -> str:
    lines = [
        "# Judge validation",
        "",
        f"Judge model: {result['judge_model']}. Cases are built from the corrected reference answers (see evals/judge_check.py),",
        "so the right grade is known without hand labelling.",
        "",
        f"- Planted errors caught: {result['planted_errors_caught']}",
        f"- Clean replies passed: {result['clean_replies_passed']}",
        "",
        "| case | n | judge correct |",
        "|---|---|---|",
    ]
    for kind, r in result["by_kind"].items():
        lines.append(f"| {kind} | {r['cases']} | {r['judge_correct']} |")
    if result["misses"]:
        lines += ["", "## Where the judge was wrong", ""]
        for miss in result["misses"]:
            bad = [c["claim"] for c in miss["verdict"]["claims"] if not c["supported"]]
            lines.append(f"- {miss['kind']} {miss['id']}: type={miss['verdict']['reply_type']}, unsupported={bad}, note={miss['verdict']['note']!r}")
    return "\n".join(lines) + "\n"

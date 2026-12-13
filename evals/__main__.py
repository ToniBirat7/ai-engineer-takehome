"""Eval harness. One command runs everything:

    python -m evals all              # audit, retrieval, judge check, run + score every system, compare
    python -m evals all --mock       # the same pipeline offline, no key, no cost

Or one step at a time:

    python -m evals audit            # checks on the labels themselves
    python -m evals retrieval        # retrieval recall, no model needed
    python -m evals judge-check      # how far the judge can be trusted
    python -m evals run engine       # run a system (baseline, engine, engine-fullkb)
    python -m evals run engine --retry-errors   # rerun only messages a provider error failed
    python -m evals score engine     # judge + metrics for a saved run
    python -m evals compare          # results/comparison.md from saved metrics
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from engine.llm import LLM, load_dotenv

from . import judge_check, report
from .audit import audit
from .dataset import load_items
from .judge import Judge
from .metrics import compute, cost_metrics
from .retrieval_eval import retrieval_report
from .systems import SYSTEMS, run_system

RESULTS = Path(__file__).resolve().parent.parent / "results"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path.relative_to(RESULTS.parent)}")


def _dir(system: str, mock: bool) -> Path:
    return RESULTS / ("mock" if mock else "") / system


def cmd_run(system: str, mock: bool, limit: int, retry_errors: bool = False) -> None:
    items = load_items()[: limit or None]
    out = _dir(system, mock) / "outputs.jsonl"
    if retry_errors:
        saved = {r["id"]: r for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
        redo = [i for i in items if i["id"] not in saved or saved[i["id"]].get("error")]
        saved.update((r["id"], r) for r in run_system(system, redo, mock))
        rows = [saved[i["id"]] for i in items]
    else:
        rows = run_system(system, items, mock)
    _write(out, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def cmd_score(system: str, mock: bool) -> dict:
    path = _dir(system, mock) / "outputs.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    judge = Judge(LLM.for_role("judge", mock))
    corrected = {i["id"]: i for i in load_items("corrected")}
    original = {i["id"]: i for i in load_items("original")}
    ok = [row for row in rows if not row.get("error")]
    verdicts = {
        row["id"]: {"reply_type": "error", "claims": [], "reference_match": "n/a", "note": row["error"]}
        for row in rows if row.get("error")
    }
    jobs = [(corrected[r["id"]], r["reply"], r["context"], corrected[r["id"]]["reference_answer"] or None) for r in ok]
    verdicts.update(zip((r["id"] for r in ok), judge.grade_many(jobs)))
    # Reference agreement differs between the label sets only on corrected items.
    original_verdicts = dict(verdicts)
    changed = [r for r in ok if original[r["id"]]["reference_answer"] != corrected[r["id"]]["reference_answer"]]
    jobs = [(original[r["id"]], r["reply"], r["context"], original[r["id"]]["reference_answer"] or None) for r in changed]
    original_verdicts.update(zip((r["id"] for r in changed), judge.grade_many(jobs)))
    metrics = {
        "system": system,
        "labels": {
            "corrected": compute(rows, corrected, verdicts),
            "original": compute(rows, original, original_verdicts),
        },
        "judge_cost_this_run": cost_metrics([{"calls": [c.as_dict() for c in judge.calls]}]) if judge.calls else None,
    }
    _write(_dir(system, mock) / "verdicts.json", json.dumps(verdicts, ensure_ascii=False, indent=1))
    _write(_dir(system, mock) / "metrics.json", json.dumps(metrics, ensure_ascii=False, indent=1))
    return metrics


def cmd_compare(mock: bool) -> None:
    metrics = {}
    for system in SYSTEMS:
        path = _dir(system, mock) / "metrics.json"
        if path.exists():
            metrics[system] = json.loads(path.read_text(encoding="utf-8"))
    _write(RESULTS / ("mock" if mock else "") / "comparison.md", report.comparison(metrics))


def cmd_judge_check(mock: bool) -> None:
    result = judge_check.run(Judge(LLM.for_role("judge", mock)), load_items("corrected"))
    base = RESULTS / ("mock" if mock else "")
    _write(base / "judge_validation.json", json.dumps(result, ensure_ascii=False, indent=1))
    _write(base / "judge_validation.md", report.judge_validation(result))


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(prog="python -m evals", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["all", "audit", "retrieval", "judge-check", "run", "score", "compare"])
    ap.add_argument("system", nargs="?", choices=SYSTEMS)
    ap.add_argument("--mock", action="store_true", help="no provider calls; fake replies and judge")
    ap.add_argument("--limit", type=int, default=0, help="only the first N messages (run)")
    ap.add_argument("--retry-errors", action="store_true", help="run only the messages whose saved row is an error, keep the rest (run)")
    args = ap.parse_args()

    if args.command in ("run", "score") and not args.system:
        sys.exit(f"{args.command} needs a system: {', '.join(SYSTEMS)}")

    if args.command in ("audit", "all"):
        text = "\n".join(audit("original")) + "\n\n" + "\n".join(audit("corrected")) + "\n"
        _write(RESULTS / "label_audit.md", text)
    if args.command in ("retrieval", "all"):
        _write(RESULTS / "retrieval.md", retrieval_report())
    if args.command in ("judge-check", "all"):
        cmd_judge_check(args.mock)
    if args.command == "run":
        cmd_run(args.system, args.mock, args.limit, args.retry_errors)
    if args.command == "score":
        cmd_score(args.system, args.mock)
    if args.command == "all":
        for system in SYSTEMS:
            cmd_run(system, args.mock, args.limit)
            cmd_score(system, args.mock)
    if args.command in ("compare", "all"):
        cmd_compare(args.mock)


if __name__ == "__main__":
    main()

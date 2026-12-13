"""Retrieval recall by language mode, with no model involved.

A question counts as a hit at k when any document it cites (or its twin in
the other language) is among the top k results. Two query sets:

- the eval set's answerable items that cite a document;
- retrieval_paraphrases.jsonl: 40 questions written after the concept list
  was finished, with spelling variants and topics the eval set never asks
  about. It tests whether the concept list generalises past the eval wording.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import baseline
from engine.retrieval import Retriever
from engine.tenant import canonical_doc, load_tenant

from .dataset import load_items

PARAPHRASES = Path(__file__).resolve().parent / "data" / "retrieval_paraphrases.jsonl"
MODES = ("en", "ne_deva", "ne_latin", "mixed")


def _gold(item: dict) -> set[str]:
    return {canonical_doc(d) for d in item["kb_doc_ids"]}


def _recall(search, queries: list[dict], k: int) -> dict:
    hits, all_hits, totals = defaultdict(int), defaultdict(int), defaultdict(int)
    for q in queries:
        totals[q["lang_mode"]] += 1
        gold = _gold(q)
        got = set(search(q["message"], k))
        hits[q["lang_mode"]] += bool(gold & got)
        all_hits[q["lang_mode"]] += gold.issubset(got)
    row = {m: f"{hits[m]}/{totals[m]}" for m in MODES if totals[m]}
    row["all"] = f"{sum(hits.values())}/{sum(totals.values())}"
    row["all_docs"] = f"{sum(all_hits.values())}/{sum(totals.values())}"
    return row


def retrieval_report() -> str:
    tenant = load_tenant()
    t0 = time.perf_counter()
    with_concepts = Retriever(tenant.docs)
    build_ms = (time.perf_counter() - t0) * 1000
    plain = Retriever(tenant.docs, use_concepts=False)
    kb = baseline.load_kb()

    def baseline_docs(query: str, k: int) -> list[str]:
        # baseline.py keeps its top 5 chunks of 800 characters; map them to documents.
        chunks = baseline.retrieve(query, kb, top_k=5)
        return [canonical_doc(c.split("\n", 1)[0].strip("[]").split("#")[0]) for c in chunks]

    sets = {
        "eval set (answerable, cites a document)": [i for i in load_items() if i["kb_doc_ids"]],
        "paraphrase set (written after the concept list)": [
            json.loads(line) for line in PARAPHRASES.read_text(encoding="utf-8").splitlines() if line.strip()
        ],
    }
    lines = [
        "# Retrieval recall",
        "",
        "Hit at k: a cited document (or its other-language twin) is in the top k. No model calls.",
        f"Index build: {build_ms:.1f} ms for {len(tenant.docs)} documents, in process. Rebuilt whenever kb/ changes.",
    ]
    for title, queries in sets.items():
        lines += ["", f"## {title}, {len(queries)} questions", "", "| retriever | k | " + " | ".join(MODES) + " | any-doc | all-docs |", "|---|---|" + "---|" * (len(MODES) + 2)]
        for name, search, ks in (
            ("baseline.py keyword overlap (top 5 chunks)", baseline_docs, (5,)),
            ("BM25, words only", lambda q, k: [h.doc_id for h in plain.search(q, k)], (1, 3, 5)),
            ("BM25 + concept tags (engine)", lambda q, k: [h.doc_id for h in with_concepts.search(q, k)], (1, 3, 5)),
        ):
            for k in ks:
                row = _recall(search, queries, k)
                lines.append(f"| {name} | {k} | " + " | ".join(row.get(m, "-") for m in MODES) + f" | {row['all']} | {row['all_docs']} |")
    return "\n".join(lines) + "\n"

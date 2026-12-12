"""Regression guards for the parts that use no model, measured on the eval set."""

import json

from engine.llm import LLM
from engine.pipeline import Engine
from engine.retrieval import Retriever
from engine.tenant import canonical_doc, load_tenant
from engine.text import lang_mode
from evals.dataset import load_items
from evals.metrics import lead_metrics, percentile
from evals.numbers import unsupported_numbers
from evals.retrieval_eval import PARAPHRASES

TENANT = load_tenant()
ITEMS = load_items()


def test_language_mode_matches_every_label():
    assert [lang_mode(i["message"]) for i in ITEMS] == [i["lang_mode"] for i in ITEMS]


def test_only_no_question_messages_skip_the_model():
    engine = Engine(TENANT, LLM("mock", "mock"))
    templated = {i["id"] for i in ITEMS if engine.handle(i["message"], i["history"]).route == "template"}
    assert templated == {i["id"] for i in ITEMS if i["kb_answerable"] is None}


def test_leads_match_corrected_labels():
    engine = Engine(TENANT, LLM("mock", "mock"))
    rows = [{"id": i["id"], "lead_fields": engine.handle(i["message"], i["history"]).lead_fields} for i in ITEMS]
    scores = lead_metrics(rows, {i["id"]: i for i in ITEMS})
    assert all(s["precision"] == 1.0 and s["recall"] == 1.0 for s in scores.values())


def test_retrieval_recall_at_3():
    retriever = Retriever(TENANT.docs)
    paraphrases = [json.loads(line) for line in PARAPHRASES.read_text(encoding="utf-8").splitlines()]
    for queries in ([i for i in ITEMS if i["kb_doc_ids"]], paraphrases):
        hits = sum(
            bool({canonical_doc(d) for d in q["kb_doc_ids"]} & {h.doc_id for h in retriever.search(q["message"], 3)})
            for q in queries
        )
        assert hits == len(queries)


def test_numbers_check():
    context = "Premium 8,500 per month. Jhamsikhel adds NPR 500. Open 05:00 - 21:30."
    assert unsupported_numbers("Premium at Jhamsikhel is NPR 9,000 a month.", context) == []
    assert unsupported_numbers("It closes at 9:30 pm.", context) == []
    assert unsupported_numbers("Premium is NPR 7,777.", context) == ["7777"]
    assert unsupported_numbers("Premium is NPR 9,000.", context, allow_arithmetic=False) == ["9000"]


def test_label_corrections_apply():
    original = {i["id"]: i for i in load_items("original")}
    corrected = {i["id"]: i for i in ITEMS}
    assert "4,500" in original["c041"]["reference_answer"] and "5,200" in corrected["c041"]["reference_answer"]
    assert original["c030"]["kb_answerable"] is True and corrected["c030"]["kb_answerable"] is False
    assert corrected["c009"]["expected_lead_fields"]["phone"] is None


def test_percentile_is_nearest_rank():
    assert percentile(list(range(1, 21)), 0.95) == 19
    assert percentile([5.0], 0.95) == 5.0

"""Regression guards for the parts that use no model, measured on the eval set."""

import json

from engine.llm import LLM, Call, GeminiPool, cost_of, pick_provider
from engine.pipeline import Engine
from engine.retrieval import Retriever
from engine.tenant import canonical_doc, load_tenant
from engine.text import lang_mode
from evals.dataset import load_items
from evals.metrics import compute, lead_metrics, percentile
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


def test_template_does_not_echo_phone_and_rejects_complaints():
    engine = Engine(TENANT, LLM("mock", "mock"))
    by_id = {i["id"]: i for i in ITEMS}
    for cid, phone in (("c010", "9841223344"), ("c050", "9841234567")):
        res = engine.handle(by_id[cid]["message"], by_id[cid]["history"])
        assert res.route == "template"
        assert phone not in res.reply
        assert res.context_doc_ids == ["02-locations.md"]  # where the branch names it asks about come from
    complaint = engine.handle("My name is Ram. You people are useless, fix it now.", [])
    assert complaint.route == "model"


def test_numbers_check_formats_large_integers_without_scientific_notation():
    assert unsupported_numbers("Call 9841223344.", "No numbers here.") == ["9841223344"]


def test_cost_of_matches_dated_models_and_provider_precedence(monkeypatch):
    call = Call(step="reply", model="gpt-4.1-mini-2025-04-14", input_tokens=1_000_000)
    assert cost_of(call) == 0.40
    monkeypatch.delenv("PROVIDER", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert pick_provider() == "openai"


def test_compute_excludes_error_latency_and_counts_false_positives():
    items = {
        "a": {"id": "a", "lang_mode": "en", "expected_reply_script": "latin", "expected_lead_fields": {"name": None, "phone": None, "preferred_branch": None}, "kb_answerable": True, "message": "hi"},
        "b": {"id": "b", "lang_mode": "en", "expected_reply_script": "latin", "expected_lead_fields": {"name": None, "phone": None, "preferred_branch": None}, "kb_answerable": True, "message": "hi"},
    }
    rows = [
        {"id": "a", "reply": "ok", "lead_fields": {"phone": "9841234567"}, "context": [], "calls": [], "latency_s": 1.2},
        {"id": "b", "reply": "", "lead_fields": {}, "context": [], "calls": [], "latency_s": 0.0, "error": "TimeoutError: x"},
    ]
    metrics = compute(rows, items, None)
    assert metrics["errors"] == ["b"]
    assert metrics["latency_s"] == {"mean": 1.2, "median": 1.2, "p95": 1.2}
    assert metrics["leads"]["phone"]["false_positive"] == 1


def test_gemini_is_picked_when_its_key_is_the_only_one(monkeypatch):
    for var in ("PROVIDER", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "key-a,key-b")
    assert pick_provider() == "gemini"


class _FakeModels:
    def __init__(self, error=None):
        self.error, self.calls = error, 0
        self.models = self

    def generate_content(self, **kwargs):
        self.calls += 1
        if self.error:
            raise self.error
        return "ok"


def test_gemini_pool_rests_rate_limited_keys_and_drops_dead_ones(monkeypatch):
    from google.genai import errors

    monkeypatch.setattr("engine.llm.time.sleep", lambda s: None)
    limited = _FakeModels(errors.ClientError(429, {"error": {"code": 429, "details": [{"retryDelay": "30s"}]}}))
    unpaid = _FakeModels(errors.ClientError(402, {"error": {"code": 402, "message": "credits depleted"}}))
    working = _FakeModels()
    pool = GeminiPool(["a", "b", "c"])
    pool._clients = [limited, unpaid, working]
    assert pool.generate(model="m", contents="x") == "ok"
    assert pool.generate(model="m", contents="x") == "ok"
    assert (limited.calls, unpaid.calls, working.calls) == (1, 1, 2)
    assert pool._rest_until[1] == float("inf")


def test_gemini_pool_raises_other_client_errors(monkeypatch):
    from google.genai import errors

    pool = GeminiPool(["a"])
    pool._clients = [_FakeModels(errors.ClientError(400, {"error": {"code": 400, "message": "bad schema"}}))]
    try:
        pool.generate(model="m", contents="x")
    except errors.ClientError as exc:
        assert exc.code == 400
    else:
        raise AssertionError("a 400 must not be retried")


def test_gemini_pool_waits_on_an_overloaded_model_instead_of_resting_the_key(monkeypatch):
    from google.genai import errors

    waits = []
    monkeypatch.setattr("engine.llm.time.sleep", waits.append)

    class Flaky(_FakeModels):
        def generate_content(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise errors.ClientError(429, {"error": {"code": 429, "message": "Resource has been exhausted (e.g. check quota)."}})
            return "ok"

    pool = GeminiPool(["a"])
    pool._clients = [Flaky()]
    assert pool.generate(model="m", contents="x") == "ok"
    assert len(waits) == 1 and pool._rest_until == [0.0]


def test_retry_errors_reruns_only_failed_messages(monkeypatch, tmp_path):
    import evals.__main__ as cli

    monkeypatch.setattr(cli, "RESULTS", tmp_path)
    ids = [i["id"] for i in ITEMS[:3]]
    saved = [{"id": ids[0], "reply": "kept"}, {"id": ids[1], "reply": "", "error": "ClientError: 429"}, {"id": ids[2], "reply": "kept"}]
    out = tmp_path / "mock" / "engine" / "outputs.jsonl"
    out.parent.mkdir(parents=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in saved), encoding="utf-8")
    cli.cmd_run("engine", mock=True, limit=3, retry_errors=True)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ids
    assert rows[0]["reply"] == rows[2]["reply"] == "kept"
    assert "error" not in rows[1] and rows[1]["reply"]


def test_parallel_runs_keep_each_turns_calls_and_context_apart(monkeypatch):
    from evals.systems import run_system

    def run(workers: str) -> list[tuple]:
        monkeypatch.setenv("RUN_WORKERS", workers)
        rows = run_system("baseline", ITEMS[:12], mock=True)
        return [(r["id"], r["reply"], [c["step"] for c in r["calls"]], r["context"]) for r in rows]

    assert run("1") == run("6")


def test_planted_number_change_really_changes_the_value():
    from evals.judge_check import _change_number

    assert _change_number("Open 7:00 to 19:00.", "Sunday: 07:00 - 19:00") == "Open 9:00 to 19:00."
    assert _change_number("बिहान ७:०० बजे", "07:00") == "बिहान ९:०० बजे"
    assert _change_number("Plus is NPR 5,200 a month.", "Plus 5,200, Premium 10,400") == "Plus is NPR 15,600 a month."
    assert _change_number("Room 00 only.", "") is None

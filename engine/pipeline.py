"""The reply engine: at most one model call per inbound message.

    customer turns  -> lead extraction (rules)            no model
    message         -> reply language (script + markers)  no model
    only details or
    thanks?         -> fixed acknowledgement              no model
    otherwise       -> retrieval (BM25 + concepts)        no model
                    -> one grounded reply                 1 model call
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .leads import Lead, extract_lead
from .llm import LLM, Call
from .prompts import format_documents, system_prompt, user_prompt
from .retrieval import Retriever, mentions_topic
from .templates import acknowledgement, can_use_template
from .tenant import Doc, Tenant, canonical_doc
from .text import reply_language

CONTACT_DOC = "25-contact.md"
LOCATIONS_DOC = "02-locations.md"  # branch names: the acknowledgement and every reply may use them


@dataclass
class Result:
    reply: str
    lead_fields: dict
    reply_language: str
    route: str  # "template" or "model"
    retrieved: list[dict] = field(default_factory=list)
    context_doc_ids: list[str] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)
    step_latency_s: dict = field(default_factory=dict)
    latency_s: float = 0.0


class Engine:
    def __init__(self, tenant: Tenant, llm: LLM, k: int = 3, full_kb: bool = False):
        self.tenant, self.llm, self.k, self.full_kb = tenant, llm, k, full_kb
        self.retriever = Retriever(tenant.docs)
        canonical = tuple(d for d in tenant.docs if canonical_doc(d.doc_id) == d.doc_id)
        in_system = (LOCATIONS_DOC, CONTACT_DOC)  # always in the system prompt every call shares
        self.kb_docs = tuple(d for d in canonical if d.doc_id not in in_system)
        self.system = system_prompt(tenant.name, tenant.doc(LOCATIONS_DOC), tenant.doc(CONTACT_DOC), self.kb_docs if full_kb else None)

    def handle(self, message: str, history: list[dict] | None = None) -> Result:
        history = history or []
        t0 = time.perf_counter()
        steps: dict[str, float] = {}

        t = time.perf_counter()
        lead = Lead()
        for turn in history:
            if turn["role"] == "customer":  # bot turns quote the business's own numbers
                lead = lead.merge(self._lead(turn["text"]))
        found = self._lead(message)
        lead = lead.merge(found)
        language = reply_language(message)
        steps["lead_and_language"] = time.perf_counter() - t

        gave_details = bool(found.name or found.phone or found.preferred_branch)
        if can_use_template(message, gave_details, mentions_topic(message)):
            reply = acknowledgement(language, found, lead)
            result = Result(reply, lead.as_dict(), language, "template", context_doc_ids=[LOCATIONS_DOC])
        else:
            t = time.perf_counter()
            query = message
            last_customer = next((m["text"] for m in reversed(history) if m["role"] == "customer"), "")
            if last_customer:
                query += "\n" + last_customer  # follow-ups like "and at Thamel?" need the topic
            hits = [] if self.full_kb else self.retriever.search(query, self.k)
            docs: list[Doc] = list(self.kb_docs) if self.full_kb else [self.tenant.doc(h.doc_id) for h in hits]
            steps["retrieval"] = time.perf_counter() - t

            documents = "(all documents are in the system prompt)" if self.full_kb else format_documents(docs)
            prompt = user_prompt(documents, lead.as_dict(), history, message, language)
            reply, call = self.llm.complete("reply", self.system, prompt, max_tokens=400)
            steps["reply"] = call.latency_s
            result = Result(
                reply,
                lead.as_dict(),
                language,
                "model",
                retrieved=[{"doc_id": h.doc_id, "score": h.score} for h in hits],
                context_doc_ids=list(dict.fromkeys([d.doc_id for d in docs] + [LOCATIONS_DOC, CONTACT_DOC])),
                calls=[call],
            )

        result.step_latency_s = {k: round(v, 4) for k, v in steps.items()}
        result.latency_s = round(time.perf_counter() - t0, 3)
        return result

    def _lead(self, text: str) -> Lead:
        return extract_lead(text, self.tenant.business_numbers, self.tenant.mobile_prefixes)

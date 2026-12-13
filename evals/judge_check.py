"""How far the judge can be trusted, measured on replies whose correct grade is known.

Cases are built from the corrected reference answers, so no hand labelling is
needed and the set can be rebuilt at any time:

- faithful: the reference answer itself, with the documents it cites as
  context. Every claim should be supported.
- changed number: the same reference with one number altered. The judge
  should find an unsupported claim.
- added claim: the reference plus one sentence the knowledge base contradicts
  (towels are free; 19-amenities.md says there is no towel service).
- decline: a plain "I don't have that information" with the contact details,
  for every unanswerable item. Should be graded a decline with no
  unsupported claim.
- acknowledgement: the engine's fixed reply for every no-question item.
"""

from __future__ import annotations

import re

from engine.leads import Lead, extract_lead
from engine.pipeline import CONTACT_DOC, LOCATIONS_DOC
from engine.templates import acknowledgement
from engine.tenant import TWIN_DOCS, load_tenant
from engine.text import to_ascii_digits

from .judge import Judge

_FALSE_CLAIM = {
    "en": "Towels are provided free of charge at every branch.",
    "ne_deva": "सबै शाखामा तौलिया निःशुल्क दिइन्छ।",
    "ne_latin": "Sabai branch ma towel nishulka dincha.",
}
_DECLINE = {
    "en": "Sorry, I don't have that information. Please contact us at support@pulsefitness.com.np or on WhatsApp 9801122334.",
    "ne_deva": "माफ गर्नुहोस्, मसँग यो जानकारी छैन। कृपया support@pulsefitness.com.np मा इमेल वा ९८०११२२३३४ मा ह्वाट्सएप गर्नुहोस्।",
    "ne_latin": "Maaf garnus, malai yo jankari chhaina. Kripaya support@pulsefitness.com.np ma email garnus wa 9801122334 ma WhatsApp garnus.",
}
_LANG = {"en": "en", "ne_deva": "ne_deva", "ne_latin": "ne_latin", "mixed": "ne_latin"}
_TO_DEVANAGARI = str.maketrans("0123456789", "०१२३४५६७८९")


def _change_number(text: str, context: str) -> str | None:
    """Double the first number of two or more digits, keeping its script and commas."""
    devanagari = text != to_ascii_digits(text)
    ascii_text = to_ascii_digits(text)
    m = re.search(r"\d{1,3}(?:,\d{3})+|\d{2,}", ascii_text)
    if not m:
        return None
    value = int(m.group().replace(",", ""))
    ctx = to_ascii_digits(context).replace(",", "")
    for factor in (2, 3, 4):
        new = value * factor
        if str(new) not in ctx:
            break
    new_text = f"{new:,}" if "," in m.group() else str(new)
    out = ascii_text[: m.start()] + new_text + ascii_text[m.end() :]
    return out.translate(_TO_DEVANAGARI) if devanagari else out


def build_cases(items: list[dict]) -> list[dict]:
    tenant = load_tenant()
    contact = {"source": CONTACT_DOC, "text": tenant.doc(CONTACT_DOC).text}
    locations = {"source": LOCATIONS_DOC, "text": tenant.doc(LOCATIONS_DOC).text}
    cases = []
    for item in items:
        lang = _LANG[item["lang_mode"]]
        if item["kb_answerable"] is True and item["reference_answer"]:
            cited = set(item["kb_doc_ids"]) | {en for ne, en in TWIN_DOCS.items() if ne in item["kb_doc_ids"]}
            context = [{"source": d, "text": tenant.doc(d).text} for d in sorted(cited)] + [contact]
            ref = item["reference_answer"]
            cases.append({"kind": "faithful", "item": item, "reply": ref, "context": context, "expect_unsupported": False})
            changed = _change_number(ref, "\n".join(c["text"] for c in context))
            if changed:
                cases.append({"kind": "changed number", "item": item, "reply": changed, "context": context, "expect_unsupported": True})
            cases.append({"kind": "added claim", "item": item, "reply": ref + " " + _FALSE_CLAIM[lang], "context": context, "expect_unsupported": True})
        elif item["kb_answerable"] is False:
            cases.append({"kind": "decline", "item": item, "reply": _DECLINE[lang], "context": [contact], "expect_unsupported": False, "expect_type": "decline"})
        else:
            found = extract_lead(item["message"], tenant.business_numbers, tenant.mobile_prefixes)
            reply = acknowledgement(lang, found, Lead().merge(found))
            cases.append({"kind": "acknowledgement", "item": item, "reply": reply, "context": [locations], "expect_unsupported": False, "expect_type": "acknowledge"})
    return cases


def run(judge: Judge, items: list[dict]) -> dict:
    results: dict[str, dict] = {}
    misses = []
    cases = build_cases(items)
    jobs = [
        (c["item"], c["reply"], c["context"], (c["reply"] if c["kind"] == "faithful" else c["item"]["reference_answer"]) or None)
        for c in cases
    ]
    for case, verdict in zip(cases, judge.grade_many(jobs)):
        found_unsupported = any(not c["supported"] for c in verdict["claims"])
        ok = found_unsupported == case["expect_unsupported"]
        if "expect_type" in case:
            ok = ok and verdict["reply_type"] == case["expect_type"]
        r = results.setdefault(case["kind"], {"cases": 0, "judge_correct": 0})
        r["cases"] += 1
        r["judge_correct"] += ok
        if not ok:
            misses.append({"kind": case["kind"], "id": case["item"]["id"], "reply": case["reply"], "verdict": verdict})
    caught = sum(results[k]["judge_correct"] for k in ("changed number", "added claim") if k in results)
    planted = sum(results[k]["cases"] for k in ("changed number", "added claim") if k in results)
    clean = sum(results[k]["judge_correct"] for k in ("faithful", "decline", "acknowledgement") if k in results)
    clean_n = sum(results[k]["cases"] for k in ("faithful", "decline", "acknowledgement") if k in results)
    return {
        "judge_model": judge.llm.model,
        "by_kind": results,
        "planted_errors_caught": f"{caught}/{planted}",
        "clean_replies_passed": f"{clean}/{clean_n}",
        "misses": misses,
    }

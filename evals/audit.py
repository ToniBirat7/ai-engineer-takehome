"""Checks on the labelled data itself, run before any system is scored.

Each check is mechanical, so it can be re-run whenever the labels change:
counts against the README, phone labels against the tenant's own rule,
answerable items with no source, and every number in every reference answer
against the documents that reference cites.
"""

from __future__ import annotations

from collections import Counter

from engine.leads import _normalise_phone, extract_branch
from engine.tenant import TWIN_DOCS, load_tenant
from engine.text import dominant_script

from .dataset import load_items
from .numbers import unsupported_numbers

README_COUNTS = {"kb_answerable=true": 41, "kb_answerable=false": 13, "kb_answerable=null": 6, "with a lead field": 21}


def _twins(doc_id: str) -> set[str]:
    out = {doc_id}
    for ne, en in TWIN_DOCS.items():
        if doc_id in (ne, en):
            out |= {ne, en}
    return out


def audit(labels: str = "original") -> list[str]:
    tenant = load_tenant()
    items = load_items(labels)
    lines = [f"# Label audit ({labels} labels)", ""]

    counts = Counter(f"kb_answerable={str(i['kb_answerable']).lower().replace('none', 'null')}" for i in items)
    counts["with a lead field"] = sum(any(v for v in i["expected_lead_fields"].values()) for i in items)
    lines.append("## Counts against the README")
    for key, claimed in README_COUNTS.items():
        flag = "" if counts[key] == claimed else "  <- differs"
        lines.append(f"- {key}: {counts[key]} (README says {claimed}){flag}")

    lines += ["", "## Findings"]
    findings = 0
    for item in items:
        iid, phone = item["id"], item["expected_lead_fields"]["phone"]
        if phone and _normalise_phone(phone, tenant.mobile_prefixes) != phone:
            lines.append(f"- {iid}: phone label {phone} fails the tenant rule (mobiles start 97 or 98). Message: {item['message']!r}")
            findings += 1
        if item["kb_answerable"] is True and not item["kb_doc_ids"]:
            lines.append(f"- {iid}: marked answerable but cites no document. Reference: {item['reference_answer']!r}")
            findings += 1
        if item["reference_answer"] and item["kb_doc_ids"] or item["kb_answerable"] is True:
            cited = set().union(*(_twins(d) for d in item["kb_doc_ids"])) if item["kb_doc_ids"] else set()
            context = "\n".join(tenant.doc(d).text for d in sorted(cited))
            bad = unsupported_numbers(item["reference_answer"], context, item["message"], allow_arithmetic=False)
            if bad:
                derived = set(bad) - set(unsupported_numbers(item["reference_answer"], context, item["message"]))
                note = f" ({', '.join(sorted(derived))} is a sum or difference of cited numbers)" if derived else ""
                lines.append(f"- {iid}: reference states {', '.join(bad)}, not written in the cited documents {sorted(item['kb_doc_ids'])}{note}")
                findings += 1
        expected_script = item["expected_reply_script"]
        if item["reference_answer"] and expected_script != "either" and dominant_script(item["reference_answer"]) != expected_script:
            lines.append(f"- {iid}: reference is in {dominant_script(item['reference_answer'])} script, label expects {expected_script}")
            findings += 1
        branch = extract_branch(item["message"])
        if item["expected_lead_fields"]["preferred_branch"] and branch != item["expected_lead_fields"]["preferred_branch"]:
            lines.append(f"- {iid}: branch label {item['expected_lead_fields']['preferred_branch']} not named in the message")
            findings += 1
    if not findings:
        lines.append("- none")
    lines += [
        "",
        "Not mechanical, found by reading: c059's reference says all five days of Dashain are closed;",
        "03-opening-hours.md says only the first day is, with Sunday hours on other public holidays.",
    ]
    return lines

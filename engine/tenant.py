"""Tenant configuration: the business profile plus the knowledge base on disk."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# English and Nepali documents that cover the same policy. The English one is
# always the more complete of the two, so retrieval keeps one per pair.
TWIN_DOCS = {
    "05-mulya-suchi-ne.md": "04-membership-pricing.md",
    "06-samaya-ne.md": "03-opening-hours.md",
    "08-nishulka-parikshan-ne.md": "07-free-trial.md",
    "12-vyaktigat-prashikshan-ne.md": "11-personal-training.md",
    "14-bhuktani-ne.md": "13-payment-methods.md",
    "17-rad-ra-firta-ne.md": "16-cancellation-refund.md",
    "23-mahila-samaya-ne.md": "22-women-only-hours.md",
}


def canonical_doc(doc_id: str) -> str:
    return TWIN_DOCS.get(doc_id, doc_id)


@dataclass(frozen=True)
class Doc:
    doc_id: str
    text: str

    @property
    def title(self) -> str:
        return self.text.splitlines()[0].lstrip("# ").strip()


@dataclass(frozen=True)
class Tenant:
    name: str
    branches: tuple[str, ...]
    business_numbers: frozenset[str]
    mobile_prefixes: tuple[str, ...]
    escalation_email: str
    docs: tuple[Doc, ...]

    def doc(self, doc_id: str) -> Doc:
        return next(d for d in self.docs if d.doc_id == doc_id)


def load_tenant(root: Path = ROOT) -> Tenant:
    profile = json.loads((root / "business_profile.json").read_text(encoding="utf-8"))
    fields = {f["key"]: f for f in profile["lead_fields"]}
    docs = tuple(
        Doc(p.name, p.read_text(encoding="utf-8")) for p in sorted((root / "kb").glob("*.md"))
    )
    return Tenant(
        name=profile["business_name"],
        branches=tuple(fields["preferred_branch"]["allowed_values"]),
        business_numbers=frozenset(re.sub(r"\D", "", n) for n in profile["business_contact_numbers"]),
        # business_profile.json: "Nepali mobile numbers are 10 digits and begin with 97 or 98."
        mobile_prefixes=("97", "98"),
        escalation_email=profile["escalation"]["email"],
        docs=docs,
    )

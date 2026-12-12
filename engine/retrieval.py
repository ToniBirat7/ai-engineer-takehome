"""Document-level BM25 over surface words plus cross-script concept tags.

The knowledge base is 25 short documents, one topic each, so the unit of
retrieval is the whole document: a price table is never cut away from its
header or from the surcharge note further down the same file. English and
Nepali twins count as one document and the English text, which is always the
more complete of the two, is what goes to the model.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .lexicon import CONCEPTS
from .tenant import Doc, canonical_doc
from .text import tokens

_STOPWORDS = set(tokens(
    "a an the is are am be do does did you your yours we our us i me my it its this that there "
    "to of in on at for and or with what which how can could would will any have has please "
    "hi hello sir madam about want know tell some also than then if so not no yes ok "
    "cha chha ho hoina ma mero ko ki ra pani le lai ta nai yo tyo tapai tapaiko hamro kati "
    "ke kun garna garne garnu chahanchu huncha hunchha milcha milchha hola "
    "छ हो र पनि म मेरो तपाईं तपाईंको हामी यो त्यो के कति कुन गर्न मिल्छ हुन्छ लागि नै"
))

_CONCEPT_OF: dict[str, set[str]] = {}
for _concept, _words in CONCEPTS.items():
    for _word in _words:
        for _tok in tokens(_word):
            _CONCEPT_OF.setdefault(_tok, set()).add("#" + _concept)


def analyse(text: str) -> list[str]:
    """Content words plus one concept tag for every word the lexicon knows."""
    out: list[str] = []
    for tok in tokens(text):
        if tok in _STOPWORDS:
            continue
        out.append(tok)
        out.extend(_CONCEPT_OF.get(tok, ()))
    return out


@dataclass(frozen=True)
class Hit:
    doc_id: str
    score: float


class Retriever:
    def __init__(self, docs: tuple[Doc, ...], k1: float = 1.2, b: float = 0.3, use_concepts: bool = True):
        self.k1, self.b, self.use_concepts = k1, b, use_concepts
        self.doc_ids = [d.doc_id for d in docs]
        # The title counts twice: it is the best one-line summary of the topic.
        self.doc_terms = [Counter(self._analyse(d.title + "\n" + d.text)) for d in docs]
        self.doc_len = [sum(c.values()) for c in self.doc_terms]
        self.avg_len = sum(self.doc_len) / len(self.doc_len)
        df = Counter(term for terms in self.doc_terms for term in terms)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def _analyse(self, text: str) -> list[str]:
        terms = analyse(text)
        return terms if self.use_concepts else [t for t in terms if not t.startswith("#")]

    def search(self, query: str, k: int = 3) -> list[Hit]:
        q = Counter(self._analyse(query))
        best: dict[str, float] = {}
        for doc_id, terms, length in zip(self.doc_ids, self.doc_terms, self.doc_len):
            score = 0.0
            for term in q:
                tf = terms.get(term, 0)
                if tf:
                    norm = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avg_len))
                    score += self.idf[term] * norm
            if score > 0:
                canonical = canonical_doc(doc_id)
                best[canonical] = max(best.get(canonical, 0.0), score)
        ranked = sorted(best.items(), key=lambda item: -item[1])
        return [Hit(doc_id, round(score, 3)) for doc_id, score in ranked[:k]]


# Concepts that say who the customer is or how to reach them, not what they want to know.
_NOT_A_TOPIC = {"#thamel", "#baluwatar", "#jhamsikhel", "#branch", "#contact", "#membership"}


def mentions_topic(text: str) -> bool:
    """True when the message names something the knowledge base covers (a plan, a class, ...)."""
    return any(t.startswith("#") and t not in _NOT_A_TOPIC for t in analyse(text))

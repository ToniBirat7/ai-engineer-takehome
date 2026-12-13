"""Lead capture without a model: phone, name and preferred branch.

Every rule here favours precision. A wrong phone number sends the sales desk to
a stranger, so anything ambiguous is left empty for the reply to ask about.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .text import normalise_latin, strip_devanagari_suffix, to_ascii_digits

_NUMBER_WORDS = {
    # Devanagari
    "शून्य": "0", "सुन्ना": "0", "एक": "1", "दुई": "2", "तीन": "3", "चार": "4",
    "पाँच": "5", "पांच": "5", "छ": "6", "सात": "7", "आठ": "8", "नौ": "9",
    # Romanised Nepali, with the Hindi forms people also type
    "sunya": "0", "shunya": "0", "sunna": "0", "ek": "1", "dui": "2", "do": "2",
    "tin": "3", "teen": "3", "char": "4", "chaar": "4", "panch": "5", "paanch": "5",
    "pach": "5", "cha": "6", "chha": "6", "chhe": "6", "che": "6", "sat": "7",
    "saat": "7", "aath": "8", "ath": "8", "nau": "9", "nou": "9",
    # English
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}

# A valid-looking number right after one of these words is a reference, not a phone.
_NOT_A_PHONE_CONTEXT = {
    "order", "id", "invoice", "receipt", "transaction", "txn", "ref", "reference",
    "pan", "account", "acc", "booking", "ticket", "अर्डर", "रसिद", "खाता",
}

_PIECE = re.compile(r"\d+|[A-Za-z]+|[\u0900-\u0963\u0971-\u097F]+")
_GAP_WITHOUT_LETTERS = re.compile(r"[^A-Za-z\u0900-\u0963\u0971-\u097F]*")


@dataclass
class Lead:
    name: str | None = None
    phone: str | None = None
    preferred_branch: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)

    def merge(self, newer: "Lead") -> "Lead":
        return Lead(
            name=newer.name or self.name,
            phone=newer.phone or self.phone,
            preferred_branch=newer.preferred_branch or self.preferred_branch,
        )


def _normalise_phone(digits: str, mobile_prefixes: tuple[str, ...]) -> str | None:
    if len(digits) == 13 and digits.startswith("977"):
        digits = digits[3:]
    if len(digits) == 10 and digits.startswith(mobile_prefixes):
        return digits
    if len(digits) == 9 and digits.startswith("01"):
        return digits  # Kathmandu landline: 01 followed by 7 digits
    return None


def _number_runs(text: str) -> list[tuple[list[str], int]]:
    """Group digits and number words that sit next to each other.

    Pieces separated only by spaces, dashes, dots, brackets or emoji belong to
    the same run, so "98-41-22-33-44" and "nau aath char ..." each form one run.
    Returns (digit groups, index of the first piece) per run.
    """
    pieces = list(_PIECE.finditer(text))
    runs: list[tuple[list[str], int]] = []
    current: list[str] = []
    start = 0
    for i, piece in enumerate(pieces):
        word = piece.group()
        value = word if word.isdigit() else _NUMBER_WORDS.get(word.lower())
        joined = i > 0 and _GAP_WITHOUT_LETTERS.fullmatch(text[pieces[i - 1].end() : piece.start()])
        if value is None:
            if current:
                runs.append((current, start))
            current = []
            continue
        if current and not joined:
            runs.append((current, start))
            current = []
        if not current:
            start = i
        current.append(value)
    if current:
        runs.append((current, start))
    return runs


def extract_phone(text: str, business_numbers: frozenset[str], mobile_prefixes: tuple[str, ...]) -> str | None:
    text = to_ascii_digits(text)
    words_before = [p.group().lower() for p in _PIECE.finditer(text)]
    found: list[str] = []
    for groups, first_piece in _number_runs(text):
        context = set(words_before[max(0, first_piece - 3) : first_piece])
        if context & _NOT_A_PHONE_CONTEXT:
            continue
        i = 0
        while i < len(groups):
            digits = ""
            for j in range(i, len(groups)):
                digits += groups[j]
                phone = _normalise_phone(digits, mobile_prefixes)
                if phone:
                    if phone not in business_numbers:
                        found.append(phone)
                    i = j
                    break
                if len(digits) > 13:
                    break
            i += 1
    distinct = list(dict.fromkeys(found))
    return distinct[0] if len(distinct) == 1 else None


_NOT_NAMES = {
    "sir", "madam", "hi", "hello", "here", "interested", "looking", "moving", "planning",
    "thinking", "new", "not", "a", "an", "the", "student", "member", "premium", "plus",
    "basic", "nepali", "from", "in", "at", "going", "trying", "calling", "writing",
    "thamel", "baluwatar", "jhamsikhel", "pregnant", "ready", "sorry", "fine", "ok",
}

_NAME_EN_EXPLICIT = re.compile(
    r"\b(?i:my\s+name\s+is|my\s+name's|name\s*[:-])\s+"
    r"([A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*){0,2})"
)
_NAME_EN = re.compile(
    r"\b(?i:this\s+is|i\s+am|i'm|im)\s+"
    r"([A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+){0,2})"
)
_EN_NAME_STOP = _NOT_NAMES | {
    "and", "my", "number", "no", "phone", "call", "reach", "can", "i", "im", "i'm", "want", "please",
}
_NAME_ROMAN = re.compile(
    r"\b(?i:mero\s+(?:naam|nam|name)|naam\s*[:-])\s+([A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*){0,2})"
)
_DEVA_WORD = r"[\u0900-\u0963\u0966-\u097F]+"  # Devanagari letters, without the danda
_NAME_DEVA = re.compile(r"मेरो\s+नाम\s+(" + _DEVA_WORD + r"(?:\s+" + _DEVA_WORD + r"){0,2})")
_ROMAN_NAME_STOP = {"ho", "hu", "hun", "ra", "and", "number", "no", "phone", "cha", "chha", "chu"}
_DEVA_NAME_STOP = {"हो", "हुँ", "हु", "र", "नम्बर"}


def _clean_name(words: list[str], stop: set[str]) -> str | None:
    kept: list[str] = []
    for w in words:
        if w.lower().strip(".,") in stop:
            break
        kept.append(w.strip(".,"))
    if not kept or kept[0].lower() in _NOT_NAMES:
        return None
    return " ".join(kept)


def extract_name(text: str) -> str | None:
    m = _NAME_DEVA.search(text)
    if m:
        words = [w.strip("।,.") for w in m.group(1).split()]
        return _clean_name([w for w in words if w], _DEVA_NAME_STOP)
    m = _NAME_ROMAN.search(text)
    if m:
        name = _clean_name(m.group(1).split(), _ROMAN_NAME_STOP)
        return name.title() if name else None
    m = _NAME_EN_EXPLICIT.search(text)
    if m:
        name = _clean_name(m.group(1).split(), _EN_NAME_STOP)
        if name:
            return name.title() if name.islower() else name
        return None
    m = _NAME_EN.search(text)
    if m:
        return _clean_name(m.group(1).split(), _NOT_NAMES)
    return None


_BRANCH_ALIASES = {
    "Thamel": ["thamel", "थमेल"],
    "Baluwatar": ["baluwatar", "baluatar", "baluwater", "बालुवाटार", "बालुवाटर", "बालुटार"],
    "Jhamsikhel": ["jhamsikhel", "jhamshikhel", "jhamsikhyal", "झम्सिखेल", "झमसिखेल", "झाम्सिखेल"],
}


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _fold(token: str) -> str:
    return strip_devanagari_suffix(token) if re.match(r"[\u0900-\u097F]", token) else normalise_latin(token.lower())


_FOLDED_ALIASES = {branch: {_fold(a) for a in aliases} for branch, aliases in _BRANCH_ALIASES.items()}


def extract_branch(text: str) -> str | None:
    """The one branch the customer names; None when they name none or several."""
    named = set()
    for raw in re.findall(r"[A-Za-z]+|[\u0900-\u0963\u0971-\u097F]+", text):
        token = _fold(raw)
        if len(token) < 4:
            continue
        for branch, aliases in _FOLDED_ALIASES.items():
            if any(token == a or (len(a) >= 6 and _edit_distance(token, a) <= 1) for a in aliases):
                named.add(branch)
    return named.pop() if len(named) == 1 else None


def extract_lead(text: str, business_numbers: frozenset[str], mobile_prefixes: tuple[str, ...]) -> Lead:
    return Lead(
        name=extract_name(text),
        phone=extract_phone(text, business_numbers, mobile_prefixes),
        preferred_branch=extract_branch(text),
    )

"""Script detection, digit normalisation and tokenisation shared by every step."""

from __future__ import annotations

import re
import unicodedata

DEVANAGARI_CHAR = re.compile(r"[\u0900-\u097F]")
LATIN_CHAR = re.compile(r"[A-Za-z]")

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Romanised Nepali function words and verb endings. Two or more of these in a
# Latin-script message is a strong signal that it is Nepali, not English.
_ROMAN_NEPALI_MARKERS = {
    "cha", "chha", "chaina", "chhaina", "ho", "hoina", "ma", "mero", "tapai", "tapaai",
    "tapaiko", "hamro", "kati", "kaha", "kahaa", "kasari", "kun", "kina", "kahile",
    "ke", "ki", "ko", "ra", "pani", "garna", "garne", "garnu", "milcha", "milchha",
    "milne", "parcha", "parchha", "huncha", "hunchha", "khulcha", "khulchha", "baje",
    "samma", "dekhi", "bata", "lai", "le", "naam", "chahanchu", "chahinchha", "chahincha",
    "sakchu", "hola", "dinus", "garnus", "bhannus", "sakha", "saakha", "matra", "matrai",
}


def to_ascii_digits(text: str) -> str:
    return text.translate(_DEVANAGARI_DIGITS)


def script_shares(text: str) -> tuple[int, int]:
    """Count Devanagari and Latin letters (digits and punctuation are ignored)."""
    deva = len(DEVANAGARI_CHAR.findall(text))
    latin = len(LATIN_CHAR.findall(text))
    return deva, latin


def dominant_script(text: str) -> str:
    """'devanagari', 'latin' or 'none' by majority of letters."""
    deva, latin = script_shares(text)
    if deva == 0 and latin == 0:
        return "none"
    return "devanagari" if deva > latin else "latin"


def is_romanised_nepali(text: str) -> bool:
    words = re.findall(r"[a-z]+", text.lower())
    if not words:
        return False
    hits = sum(1 for w in words if w in _ROMAN_NEPALI_MARKERS)
    return hits >= 2 or (hits == 1 and len(words) <= 4)


def lang_mode(text: str) -> str:
    """Classify a message as en, ne_deva, ne_latin or mixed (the eval set's labels)."""
    deva, latin = script_shares(text)
    total = deva + latin
    if total == 0:
        return "en"
    if deva and latin and min(deva, latin) / total >= 0.15:
        return "mixed"
    if deva > latin:
        return "ne_deva"
    return "ne_latin" if is_romanised_nepali(text) else "en"


def reply_language(text: str) -> str:
    """The language the reply should be written in: en, ne_deva or ne_latin.

    Mixed messages are answered in the script that carries most of the letters,
    and in Nepali, since a customer who mixes scripts is writing Nepali.
    """
    mode = lang_mode(text)
    if mode == "mixed":
        return "ne_deva" if dominant_script(text) == "devanagari" else "ne_latin"
    return mode


# Postpositions and plural markers that attach to Devanagari nouns
# (थमेलमा -> थमेल, शाखाको -> शाखा). Longest first.
_DEVANAGARI_SUFFIXES = sorted(
    ["हरूलाई", "हरूको", "हरूमा", "हरूले", "हरू", "लाई", "बाट", "देखि", "सम्म", "भन्दा",
     "भित्र", "को", "का", "की", "मा", "ले", "मै"],
    key=len,
    reverse=True,
)

_TOKEN = re.compile(r"[a-z0-9]+|[\u0900-\u0963\u0971-\u097F]+")


def strip_devanagari_suffix(token: str) -> str:
    for suffix in _DEVANAGARI_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 2:
            return token[: -len(suffix)]
    return token


def normalise_latin(token: str) -> str:
    """Fold the spelling variation common in romanised Nepali.

    chha/cha, khulchha/khulcha, paanch/panch, xa/cha and baaje/baje all collapse
    to one form. The same folding is applied to the knowledge base, so English
    words stay matchable with each other.
    """
    t = token
    if len(t) > 4 and t.endswith("ies"):
        t = t[:-3] + "y"
    elif len(t) > 4 and t.endswith(("ses", "xes", "ches", "shes")):
        t = t[:-2]
    elif len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us")):
        t = t[:-1]
    t = t.replace("x", "ch").replace("chh", "ch").replace("sh", "s").replace("w", "v")
    return re.sub(r"(.)\1+", r"\1", t)  # aa -> a, ll -> l


def tokens(text: str) -> list[str]:
    """Lower-cased, digit-normalised, suffix-stripped tokens in both scripts."""
    text = unicodedata.normalize("NFC", to_ascii_digits(text)).lower()
    out = []
    for tok in _TOKEN.findall(text):
        if DEVANAGARI_CHAR.match(tok):
            out.append(strip_devanagari_suffix(tok))
        elif tok.isdigit():
            out.append(tok)
        else:
            out.append(normalise_latin(tok))
    return out

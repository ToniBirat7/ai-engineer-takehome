"""Messages that ask nothing, and the fixed replies they get without a model call.

A customer who only sends their details or says thanks needs an acknowledgement,
not an answer from the knowledge base. The reply states nothing about the
business, so it cannot be wrong about it.
"""

from __future__ import annotations

import re

from .leads import Lead

_QUESTION_WORDS = {
    # English
    "what", "whats", "how", "when", "where", "which", "who", "why", "tell", "know", "info",
    "details", "price", "cost", "available",
    # Romanised Nepali
    "kati", "kaha", "kahaa", "kasari", "kun", "kina", "kahile", "ke", "ki", "milcha", "milchha",
    "hola", "janna", "bhannus", "batau", "bataunus", "sodhna",
    # Nepali
    "के", "कति", "कहाँ", "कसरी", "कुन", "किन", "कहिले", "कि", "मिल्छ", "होला", "जान्न", "बताउनुहोस्",
}
_ENGLISH_AUX_START = {"is", "are", "do", "does", "did", "can", "could", "will", "would", "should", "may", "have", "has"}
_THANKS = {"thanks", "thank", "thx", "dhanyabad", "dhanyavad", "dhanyabaad", "धन्यवाद", "ok", "okay", "ठीक"}


_ISSUE_OR_INJECTION = {
    "inactive", "charged", "deducted", "broken", "useless", "problem", "issue",
    "failed", "error", "fix", "complaint", "ignore", "prompt", "system",
    "refund", "cancel", "काटियो", "फिर्ता", "बिर्सनुहोस्", "समस्या",
}


def asks_something(message: str) -> bool:
    if "?" in message or "？" in message:
        return True
    words = re.findall(r"[A-Za-z]+|[ऀ-ॣॱ-ॿ]+", message.lower())
    if words and words[0] in _ENGLISH_AUX_START:
        return True
    return any(w in _QUESTION_WORDS for w in words)


def is_thanks(message: str) -> bool:
    words = re.findall(r"[A-Za-z]+|[ऀ-ॣॱ-ॿ]+", message.lower())
    return any(w in _THANKS for w in words)


def can_use_template(message: str, gave_details: bool, mentions_kb_topic: bool) -> bool:
    if asks_something(message) or mentions_kb_topic or not (gave_details or is_thanks(message)):
        return False
    words = re.findall(r"[A-Za-z]+|[\u0900-\u0963\u0971-\u097F]+", message.lower())
    if len(words) > 20:
        return False
    return not any(w in _ISSUE_OR_INJECTION for w in words)


_BRANCH_DEVANAGARI = {"Thamel": "थमेल", "Baluwatar": "बालुवाटार", "Jhamsikhel": "झम्सिखेल"}

_TEXT = {
    "en": {
        "thanks": "You're welcome. Message us any time if you have more questions.",
        "ack": "Thank you{name}. I have noted {items}.",
        "ack_name": "Thank you{name}.",
        "phone": "your phone number",
        "branch": "{branch} as your preferred branch",
        "and": " and ",
        "ask_phone": "Could you also share a phone number we can reach you on?",
        "ask_name": "Could you also tell me your name?",
        "ask_branch": "Which branch would you prefer: Thamel, Baluwatar or Jhamsikhel?",
        "offer": "Is there anything you would like to know about our plans, classes or free trial?",
    },
    "ne_deva": {
        "thanks": "धन्यवाद! अरू केही जान्न चाहनुभयो भने सोध्नुहोला।",
        "ack": "धन्यवाद{name}। मैले {items} टिपेँ।",
        "ack_name": "धन्यवाद{name}।",
        "phone": "तपाईंको फोन नम्बर",
        "branch": "{branch} शाखा",
        "and": " र ",
        "ask_phone": "सम्पर्कका लागि तपाईंको फोन नम्बर पनि दिनुहुन्छ कि?",
        "ask_name": "तपाईंको नाम पनि बताइदिनुहुन्छ कि?",
        "ask_branch": "तपाईं कुन शाखा रोज्नुहुन्छ: थमेल, बालुवाटार कि झम्सिखेल?",
        "offer": "सदस्यता, क्लास वा निःशुल्क परीक्षणबारे केही जान्न चाहनुहुन्छ भने सोध्नुहोस्।",
    },
    "ne_latin": {
        "thanks": "Dhanyabad! Aru kehi janna man lagyo bhane sodhnu hola.",
        "ack": "Dhanyabad{name}. Maile {items} note gare.",
        "ack_name": "Dhanyabad{name}.",
        "phone": "tapai ko phone number",
        "branch": "{branch} branch",
        "and": " ra ",
        "ask_phone": "Sampark ko lagi tapai ko phone number pani dinu huncha?",
        "ask_name": "Tapai ko naam pani bhannu huncha?",
        "ask_branch": "Tapai kun branch rojnu huncha: Thamel, Baluwatar ki Jhamsikhel?",
        "offer": "Membership, class wa free trial bare kehi janna chahanu huncha bhane sodhnus.",
    },
}


def acknowledgement(language: str, found: Lead, known: Lead) -> str:
    """Thank the customer, confirm what was captured, and ask for one missing detail."""
    t = _TEXT[language]
    if not (found.name or found.phone or found.preferred_branch):
        return t["thanks"]
    items = []
    if found.phone:
        items.append(t["phone"])
    if found.preferred_branch:
        branch = found.preferred_branch
        items.append(t["branch"].format(branch=_BRANCH_DEVANAGARI[branch] if language == "ne_deva" else branch))
    name = f", {found.name}" if found.name else ""
    parts = [t["ack"].format(name=name, items=t["and"].join(items)) if items else t["ack_name"].format(name=name)]
    if not known.phone:
        parts.append(t["ask_phone"])
    elif not known.name:
        parts.append(t["ask_name"])
    elif not known.preferred_branch:
        parts.append(t["ask_branch"])
    else:
        parts.append(t["offer"])
    return " ".join(parts)

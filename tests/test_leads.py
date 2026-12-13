"""Lead extraction on inputs written for these tests, not taken from the eval set."""

import pytest

from engine.leads import extract_branch, extract_name, extract_phone
from engine.tenant import load_tenant

TENANT = load_tenant()


def phone(text: str) -> str | None:
    return extract_phone(text, TENANT.business_numbers, TENANT.mobile_prefixes)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("call 9851012345", "9851012345"),
        ("+977 9801234567 is mine", "9801234567"),
        ("+977-985-1012345", "9851012345"),
        ("number: 98510 12345 📞", "9851012345"),
        ("मेरो नम्बर ९८५१०१२३४५", "9851012345"),
        ("९८५१-०१२३४५ मा फोन गर्नुस्", "9851012345"),
        ("nine eight five one zero one two three four five", "9851012345"),
        ("nau aath paanch ek sunya ek dui tin char panch", "9851012345"),
        ("नौ आठ पाँच एक शून्य एक दुई तीन चार पाँच", "9851012345"),
        ("landline 01-4433221", "014433221"),
        ("my number 9851012345 cha", "9851012345"),
    ],
)
def test_phone_found(text, expected):
    assert phone(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "order id 9851012345 is still pending",  # valid shape, but a reference number
        "transaction 9841234567 failed",
        "9912345678",  # 99 is not a Nepali mobile prefix
        "1234567890",
        "985101234",  # nine digits, not a landline
        "I'll text 9801122334 then",  # the business's own WhatsApp
        "call 01-4512300",  # the business's landline
        "Premium is 8,500 and I can pay 60000",
        "9851012345 or 9841234567",  # two numbers: do not guess
        "ek session kati ho?",
    ],
)
def test_phone_rejected(text):
    assert phone(text) is None


@pytest.mark.parametrize(
    "text, expected",
    [
        ("My name is Hari Bahadur Thapa and I want to join", "Hari Bahadur Thapa"),
        ("Hello, I'm Sita. Is yoga daily?", "Sita"),
        ("this is Ramesh from Lalitpur", "Ramesh"),
        ("mero naam sita ho", "Sita"),
        ("mero name Ram Kumar, number 9851012345", "Ram Kumar"),
        ("मेरो नाम हरि हो।", "हरि"),
        ("मेरो नाम गीता श्रेष्ठ, नम्बर ९८५१०१२३४५", "गीता श्रेष्ठ"),
        ("my name is sabina rai", "Sabina Rai"),
        ("name: bikash karki, number 9851012345", "Bikash Karki"),
    ],
)
def test_name_found(text, expected):
    assert extract_name(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "I'm looking for a gym near Thamel",
        "I am interested in Premium",
        "I'm moving to Pokhara",
        "this is too expensive",
        "Hi, I'm Sir",
    ],
)
def test_name_rejected(text):
    assert extract_name(text) is None


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Is Thamel open on Saturday?", "Thamel"),
        ("baluatar ma parking cha?", "Baluwatar"),
        ("jhamshikhel branch", "Jhamsikhel"),
        ("झम्सिखेलमा योग कति बजे?", "Jhamsikhel"),
        ("बालुवाटारको समय", "Baluwatar"),
        ("Thamel or Baluwatar, which is bigger?", None),  # two branches: not a preference
        ("Do you have a branch in Pokhara?", None),
    ],
)
def test_branch(text, expected):
    assert extract_branch(text) == expected

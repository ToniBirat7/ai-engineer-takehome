"""A model-free groundedness check: every number in a reply must come from the context.

Prices, times, percentages and counts are where an invented answer does the
most damage, and they can be checked exactly. A number counts as supported if
the context or the customer's message contains it, or if it is the sum or
difference of two numbers in the context (a plan price plus a surcharge).
Times match across the 12 and 24 hour clocks.
"""

from __future__ import annotations

import re

from engine.text import to_ascii_digits

_TIME = re.compile(r"(?<![\d:])(\d{1,2})[:.](\d{2})(?![\d:])")
_NUMBER = re.compile(r"\d+(?:,\d{2,3})*(?:\.\d+)?")


def _times_and_numbers(text: str) -> tuple[set[str], set[float]]:
    text = to_ascii_digits(text)
    times = set()
    for h, m in _TIME.findall(text):
        times.add(f"{int(h)}:{m}")
    text = _TIME.sub(" ", text)
    numbers = {float(n.replace(",", "")) for n in _NUMBER.findall(text)}
    return times, numbers


def unsupported_numbers(reply: str, context: str, message: str = "", allow_arithmetic: bool = True) -> list[str]:
    ctx_times, ctx_numbers = _times_and_numbers(context + "\n" + message)
    allowed_times = set(ctx_times)
    for t in ctx_times:
        h, m = t.split(":")
        h = int(h)
        allowed_times |= {f"{(h + 12) % 24}:{m}", f"{(h - 12) % 24}:{m}"}
        if m == "00":
            ctx_numbers |= {float(h), float(h % 12 or 12)}
    values = sorted(ctx_numbers)
    derived = {a + b for a in values for b in values} | {abs(a - b) for a in values for b in values}
    allowed = ctx_numbers | derived if allow_arithmetic else ctx_numbers

    times, numbers = _times_and_numbers(reply)
    bad = [t for t in sorted(times) if t not in allowed_times]
    bad += [str(int(n)) if n.is_integer() else f"{n:g}" for n in sorted(numbers) if n not in allowed]
    return bad

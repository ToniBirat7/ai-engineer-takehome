"""The labelled eval set, as shipped or with the documented label corrections."""

from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONVERSATIONS = ROOT / "conversations.jsonl"
CORRECTIONS = Path(__file__).resolve().parent / "data" / "label_corrections.json"


def load_items(labels: str = "corrected") -> list[dict]:
    items = [json.loads(line) for line in CONVERSATIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if labels == "original":
        return items
    if labels != "corrected":
        raise ValueError("labels must be 'original' or 'corrected'")
    by_id = {item["id"]: item for item in items}
    for fix in json.loads(CORRECTIONS.read_text(encoding="utf-8")):
        item = by_id[fix["id"]] = copy.deepcopy(by_id[fix["id"]])
        target, *path = fix["field"].split(".")
        if path:
            item[target][path[0]] = fix["value"]
        else:
            item[target] = fix["value"]
    return [by_id[item["id"]] for item in items]

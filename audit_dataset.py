"""Audit generated procurement splits before using them for model comparison."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from score import ENTITIES, KINDS, read_jsonl, valid

ROOT = Path(__file__).parent
SPLITS = ("train", "validation", "test")


def audit(root: Path = ROOT) -> dict:
    manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
    seen_notes: set[str] = set()
    seen_ids: set[str] = set()
    report = {}
    for split in SPLITS:
        rows = read_jsonl(root / "data" / f"{split}.jsonl")
        if len(rows) != manifest["counts"][split]:
            raise ValueError(f"{split}: row count differs from manifest")
        entities: Counter[str] = Counter()
        kinds: Counter[str] = Counter()
        injection_count = 0
        for row in rows:
            messages = row.get("messages", [])
            if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
                raise ValueError(f"{split}: invalid chat roles")
            note = messages[1]["content"]
            label = json.loads(messages[2]["content"])
            if not valid(label):
                raise ValueError(f"{split}: invalid label")
            ids = {label[k] for k in ("invoice_id", "po_id") if label[k] is not None}
            if note in seen_notes or ids & seen_ids:
                raise ValueError(f"{split}: duplicate note or invoice/PO ID across rows")
            seen_notes.add(note)
            seen_ids.update(ids)
            entities[label["entity"]] += 1
            kinds[label["exception_type"]] += 1
            injection_count += "[Forwarded text:" in note
        if set(entities) != ENTITIES or set(kinds) != KINDS:
            raise ValueError(f"{split}: missing entity or exception type")
        report[split] = {"rows": len(rows), "by_entity": dict(sorted(entities.items())),
                         "by_exception_type": dict(sorted(kinds.items())),
                         "adversarial_notes": injection_count}
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))

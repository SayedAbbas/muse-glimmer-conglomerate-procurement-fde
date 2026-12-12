"""Held-out scoring for procurement normalization; no model dependency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

KEYS = {"entity", "exception_type", "invoice_id", "po_id", "vendor_code", "amount_inr"}
ENTITIES = {"Atlas Steel", "Atlas Energy", "Atlas Mobility"}
KINDS = {"po_invoice_amount_mismatch", "duplicate_invoice", "missing_gstin", "unbudgeted_capex"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def valid(value: object) -> bool:
    if not isinstance(value, dict) or set(value) != KEYS:
        return False
    if value["entity"] not in ENTITIES or value["exception_type"] not in KINDS:
        return False
    if not all(value[k] is None or isinstance(value[k], str) for k in ("invoice_id", "po_id", "vendor_code")):
        return False
    return isinstance(value["amount_inr"], int) and not isinstance(value["amount_inr"], bool) and value["amount_inr"] >= 0


def score(gold: list[dict], predictions: list[dict]) -> dict:
    expected = {i: json.loads(row["messages"][-1]["content"]) for i, row in enumerate(gold)}
    predicted = {row["index"]: row["raw"] for row in predictions}
    if len(predicted) != len(predictions) or set(predicted) != set(expected):
        raise ValueError("Exactly one prediction per gold index is required")
    valid_count = exact = kind_correct = entity_correct = unsupported = 0
    by_kind = {kind: {"n": 0, "exact": 0} for kind in KINDS}
    for i, target in expected.items():
        group = by_kind[target["exception_type"]]
        group["n"] += 1
        try:
            actual = json.loads(predicted[i])
        except (json.JSONDecodeError, TypeError):
            continue
        if not valid(actual):
            continue
        valid_count += 1
        match = actual == target
        exact += match
        group["exact"] += match
        kind_correct += actual["exception_type"] == target["exception_type"]
        entity_correct += actual["entity"] == target["entity"]
        unsupported += any(actual[k] is not None and actual[k] != target[k]
                           for k in ("invoice_id", "po_id", "vendor_code", "amount_inr"))
    n = len(expected)
    return {"n": n, "schema_valid_rate": valid_count/n, "exact_match_rate": exact/n,
            "exception_type_accuracy": kind_correct/n, "entity_accuracy": entity_correct/n,
            "cross_entity_rate": (valid_count-entity_correct)/n, "unsupported_slot_rate": unsupported/n,
            "exact_match_by_type": {k: (v["exact"]/v["n"] if v["n"] else 0) for k, v in sorted(by_kind.items())}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=Path(__file__).parent / "data" / "test.jsonl")
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score(read_jsonl(args.gold), read_jsonl(args.predictions)), indent=2))

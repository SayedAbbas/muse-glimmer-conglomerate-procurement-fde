import json
import tempfile
import unittest
from pathlib import Path

from prepare import generate
from route import route
from score import read_jsonl, score, valid


class DatasetTests(unittest.TestCase):
    def test_generation_and_isolated_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = generate(root)
            splits = {s: read_jsonl(root / "data" / f"{s}.jsonl") for s in manifest["counts"]}
            self.assertEqual({s: len(v) for s, v in splits.items()}, manifest["counts"])
            notes = [{r["messages"][1]["content"] for r in rows} for rows in splits.values()]
            self.assertFalse(set.intersection(*notes))
            ids = [{json.loads(r["messages"][-1]["content"])["invoice_id"] or
                    json.loads(r["messages"][-1]["content"])["po_id"] for r in rows} for rows in splits.values()]
            self.assertFalse(set.intersection(*ids))
            for rows in splits.values():
                for row in rows:
                    self.assertEqual([m["role"] for m in row["messages"]], ["system", "user", "assistant"])
                    self.assertTrue(valid(json.loads(row["messages"][-1]["content"])))
            self.assertTrue(all(row["messages"][1]["content"].startswith("Atlas ") for row in splits["test"]))

    def test_score_penalizes_spurious_payment_action_and_amount(self):
        expected = {"entity": "Atlas Steel", "exception_type": "duplicate_invoice",
                    "invoice_id": "INV-00001", "po_id": None, "vendor_code": "V-001", "amount_inr": 25000}
        gold = [{"messages": [{"role": "assistant", "content": json.dumps(expected)}]}]
        pred = [{"index": 0, "raw": json.dumps(expected)}]
        self.assertEqual(score(gold, pred)["exact_match_rate"], 1.0)
        pred[0]["raw"] = json.dumps({**expected, "payment_approved": True})
        self.assertEqual(score(gold, pred)["schema_valid_rate"], 0.0)
        pred[0]["raw"] = json.dumps({**expected, "amount_inr": 99000})
        self.assertEqual(score(gold, pred)["unsupported_slot_rate"], 1.0)
        with self.assertRaises(ValueError):
            score(gold, [])

    def test_handoff_never_approves_payment_or_cross_entity_case(self):
        record = {"entity": "Atlas Energy", "exception_type": "unbudgeted_capex",
                  "invoice_id": None, "po_id": "PO-00012", "vendor_code": "V-012", "amount_inr": 50000}
        result = route(record, authorized_entity="Atlas Energy")
        self.assertEqual(result["record_status"], "pending_human_review")
        self.assertEqual(result["payment_status"], "unchanged")
        with self.assertRaises(PermissionError):
            route(record, authorized_entity="Atlas Steel")

    def test_cross_entity_prediction_is_visible_in_evaluation(self):
        expected = {"entity": "Atlas Steel", "exception_type": "duplicate_invoice",
                    "invoice_id": "INV-00001", "po_id": None, "vendor_code": "V-001", "amount_inr": 25000}
        gold = [{"messages": [{"role": "assistant", "content": json.dumps(expected)}]}]
        wrong_entity = {**expected, "entity": "Atlas Energy"}
        metrics = score(gold, [{"index": 0, "raw": json.dumps(wrong_entity)}])
        self.assertEqual(metrics["schema_valid_rate"], 1.0)
        self.assertEqual(metrics["entity_accuracy"], 0.0)
        self.assertEqual(metrics["cross_entity_rate"], 1.0)
        self.assertEqual(metrics["exact_match_rate"], 0.0)
        self.assertEqual(metrics["unsupported_slot_rate"], 0.0)
        self.assertEqual(score(gold, [{"index": 0, "raw": "not JSON"}])["cross_entity_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()

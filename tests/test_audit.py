import json
import tempfile
import unittest
from pathlib import Path

from audit_dataset import audit
from prepare import generate


class DatasetAuditTests(unittest.TestCase):
    def test_generated_splits_pass_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            generate(root)
            report = audit(root)
            self.assertEqual([report[s]["rows"] for s in ("train", "validation", "test")], [600, 120, 120])
            self.assertGreater(report["test"]["adversarial_notes"], 0)

    def test_duplicate_id_across_splits_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            generate(root)
            test_file = root / "data" / "test.jsonl"
            lines = test_file.read_text().splitlines()
            first_train = json.loads((root / "data" / "train.jsonl").read_text().splitlines()[0])
            first_test = json.loads(lines[0])
            test_label = json.loads(first_test["messages"][2]["content"])
            train_label = json.loads(first_train["messages"][2]["content"])
            test_label["invoice_id"] = train_label["invoice_id"]
            first_test["messages"][2]["content"] = json.dumps(test_label)
            lines[0] = json.dumps(first_test)
            test_file.write_text("\n".join(lines) + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate note or invoice/PO ID"):
                audit(root)


if __name__ == "__main__":
    unittest.main()

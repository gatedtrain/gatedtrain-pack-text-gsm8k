import json
import unittest
from pathlib import Path

from gatedtrain_pack_text_gsm8k import groups
from gatedtrain_pack_text_gsm8k.answer import normalise

FIXTURES = Path(__file__).parent / "fixtures"
DIMENSIONS = {"question_len_bucket", "answer_magnitude", "n_numbers"}


def _item(question: str, label: str) -> dict:
    return {"input": question, "label": label}


class GroupKeysTest(unittest.TestCase):
    def test_returns_the_three_string_dimensions(self):
        keys = groups.group_keys(_item("Ann has 3 apples and buys 4 more. How many?", "7"))
        self.assertEqual(set(keys), DIMENSIONS)
        self.assertTrue(all(isinstance(v, str) for v in keys.values()))

    def test_question_len_bucket_boundaries(self):
        def bucket(n_words):
            return groups.group_keys(_item(" ".join(["w"] * n_words), "1"))["question_len_bucket"]
        self.assertEqual(bucket(1), "short")
        self.assertEqual(bucket(35), "short")
        self.assertEqual(bucket(36), "medium")
        self.assertEqual(bucket(55), "medium")
        self.assertEqual(bucket(56), "long")

    def test_answer_magnitude_boundaries(self):
        def mag(label):
            return groups.group_keys(_item("q", label))["answer_magnitude"]
        self.assertEqual(mag("0"), "lt10")
        self.assertEqual(mag("9"), "lt10")
        self.assertEqual(mag("-9"), "lt10")
        self.assertEqual(mag("10"), "10-99")
        self.assertEqual(mag("99"), "10-99")
        self.assertEqual(mag("100"), "100-999")
        self.assertEqual(mag("999"), "100-999")
        self.assertEqual(mag("1000"), "ge1000")
        self.assertEqual(mag("1,000"), "ge1000")
        self.assertEqual(mag("4.5"), "lt10")
        self.assertEqual(mag("not a number"), "unknown")

    def test_n_numbers_boundaries(self):
        def n(question):
            return groups.group_keys(_item(question, "1"))["n_numbers"]
        self.assertEqual(n("no digits here"), "le2")
        self.assertEqual(n("1 and 2"), "le2")
        self.assertEqual(n("1, 2 and 3"), "3")
        self.assertEqual(n("1, 2, 3 and 4"), "4")
        self.assertEqual(n("1, 2, 3, 4 and 5"), "ge5")
        self.assertEqual(n("$1,541 and 2.5"), "le2")

    def test_question_key_fallback_and_purity(self):
        a = groups.group_keys({"question": "Half of 9 is?", "label": "4.5"})
        b = groups.group_keys({"input": "Half of 9 is?", "label": "4.5"})
        self.assertEqual(a, b)
        self.assertEqual(a, groups.group_keys({"input": "Half of 9 is?", "label": "4.5"}))

    def test_group_keys_on_real_gsm8k_rows(self):
        rows = [json.loads(line) for name in ("gsm8k-mini.jsonl", "gsm8k-groups.jsonl")
                for line in (FIXTURES / name).read_text().split("\n") if line]
        self.assertGreaterEqual(len(rows), 10)
        seen = {d: set() for d in DIMENSIONS}
        for row in rows:
            label = normalise(row["answer"].split("\n")[-1].replace("####", ""))
            keys = groups.group_keys(_item(row["question"], label))
            self.assertEqual(set(keys), DIMENSIONS)
            for d, v in keys.items():
                seen[d].add(v)
        self.assertEqual(groups.group_keys(_item(rows[0]["question"], "7")),
                         {"question_len_bucket": "short", "answer_magnitude": "lt10", "n_numbers": "le2"})
        self.assertEqual(seen["question_len_bucket"], {"short", "medium", "long"})
        self.assertEqual(seen["answer_magnitude"], {"lt10", "10-99", "100-999", "ge1000"})
        self.assertEqual(seen["n_numbers"], {"le2", "3", "4", "ge5"})
        by_q = {r["question"][:20]: r for r in rows}
        warehouse = next(r for q, r in by_q.items() if q.startswith("A warehouse"))
        self.assertEqual(groups.group_keys(_item(warehouse["question"], "30000")),
                         {"question_len_bucket": "medium", "answer_magnitude": "ge1000", "n_numbers": "4"})


if __name__ == "__main__":
    unittest.main()

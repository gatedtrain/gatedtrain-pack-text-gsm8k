import unittest

from gatedtrain_pack_text_gsm8k import weakness


def _rows(spec):
    """spec: list of (n_words, label, correct, count)."""
    rows = []
    for n_words, label, correct, count in spec:
        rows += [{"item": {"input": " ".join(["w"] * n_words), "label": label}, "correct": correct}] * count
    return rows


class WilsonTest(unittest.TestCase):
    def test_wilson_lower_bound_known_values(self):
        self.assertAlmostEqual(weakness.wilson_lower(0, 0), 0.0)
        self.assertAlmostEqual(weakness.wilson_lower(0, 10), 0.0, places=6)
        self.assertAlmostEqual(weakness.wilson_lower(10, 10), 0.72246, places=4)
        self.assertAlmostEqual(weakness.wilson_lower(50, 100), 0.40383, places=4)
        self.assertAlmostEqual(weakness.wilson_lower(8, 10), 0.49016, places=4)


class SelectTargetsTest(unittest.TestCase):
    def _mixed(self):
        # short/lt10 is weak (10 of 40 right); medium/10-99 and long/100-999 are strong; "ge1000" is tiny.
        return _rows([(5, "3", True, 10), (5, "3", False, 30), (40, "50", True, 40),
                      (60, "500", True, 40), (60, "5000", False, 5)])

    def test_same_inputs_same_targets(self):
        rows = self._mixed()
        a = weakness.select_targets(rows)
        self.assertEqual(a, weakness.select_targets(list(rows)))
        self.assertEqual(a["signal"], "dev-errors")
        self.assertEqual(a["targets"], ["answer_magnitude=lt10", "question_len_bucket=short"])
        for g in a["groups"]:
            self.assertEqual(set(g), {"key", "n", "errors", "deficit"})

    def test_ties_break_by_key(self):
        # Two identical weak groups in different dimensions: equal deficit, the smaller key goes first.
        rows = _rows([(5, "3", False, 25), (40, "50", True, 25)])
        out = weakness.select_targets(rows, k=1)
        d = {g["key"]: g["deficit"] for g in out["groups"]}
        self.assertEqual(d["question_len_bucket=short"], d["answer_magnitude=lt10"])
        self.assertEqual(out["targets"], ["answer_magnitude=lt10"])
        out2 = weakness.select_targets(rows, k=2)
        self.assertEqual(out2["targets"], sorted(out2["targets"], key=lambda t: (-d[t], t)))

    def test_min_support_excludes_small_groups(self):
        rows = _rows([(5, "3", False, 19), (40, "50", True, 60)])
        out = weakness.select_targets(rows)
        self.assertNotIn("question_len_bucket=short", out["targets"])
        self.assertEqual(weakness.select_targets(rows, min_support=19)["targets"][0], "answer_magnitude=lt10")

    def test_no_target_when_all_groups_equal(self):
        rows = _rows([(5, "3", True, 15), (5, "3", False, 15), (40, "50", True, 15), (40, "50", False, 15)])
        self.assertEqual(weakness.select_targets(rows)["targets"], [])
        self.assertEqual(weakness.select_targets(_rows([(5, "3", True, 40)]))["targets"], [])

    def test_k_limits_targets_and_empty_rows(self):
        out = weakness.select_targets(self._mixed(), k=1)
        self.assertEqual(len(out["targets"]), 1)
        self.assertEqual(weakness.select_targets([]), {"signal": "dev-errors", "groups": [], "targets": []})


if __name__ == "__main__":
    unittest.main()

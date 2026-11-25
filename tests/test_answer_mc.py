"""The multiple-choice letter scorer `answer.score_mc`."""

import unittest

from gatedtrain_pack_text_gsm8k import answer


class McLetterTests(unittest.TestCase):
    def test_mc_letter_cases(self):
        table = [
            ("B", "B", 1.0),
            ("  C \n", "C", 1.0),
            ("<answer>B</answer>", "B", 1.0),
            ("<answer>B</answer>", "A", 0.0),
            ("I think A, but on reflection the answer is C", "C", 1.0),   # last letter wins
            ("I think A, but on reflection the answer is C", "A", 0.0),
            ("A car travels 3 m. <answer>D</answer>", "D", 1.0),          # tag beats stray capital A
            ("<answer>B</answer> and then A", "B", 1.0),                    # a tag beats later prose
            ("(B)", "B", 1.0),
            ("B.", "B", 1.0),
            ("no letter here", "A", 0.0),
            ("", "A", 0.0),
            ("Because", "B", 0.0),                                          # not standalone
            ("E", "A", 0.0),                                                # outside A-D
            ("Ｂ", "B", 0.0),                                           # full-width B: ASCII only
            ("B", "b", 0.0),                                                # label must be A-D
            ("B", "", 0.0),
        ]
        for output, label, want in table:
            with self.subTest(output=output, label=label):
                self.assertEqual(answer.score_mc(output, label), want)

    def test_non_string_inputs_score_zero(self):
        self.assertEqual(answer.score_mc(None, "A"), 0.0)
        self.assertEqual(answer.score_mc("A", None), 0.0)

    def test_label_ok_mc(self):
        self.assertTrue(answer.label_ok_mc("D"))
        for bad in ("E", "a", "AB", "", None, 1):
            self.assertFalse(answer.label_ok_mc(bad))


if __name__ == "__main__":
    unittest.main()

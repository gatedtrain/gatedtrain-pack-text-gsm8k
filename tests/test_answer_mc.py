"""The multiple-choice letter scorer `answer.score_mc`."""

import unittest

from gatedtrain_pack_text_gsm8k import answer


class McLetterTests(unittest.TestCase):
    def test_mc_letter_cases(self):
        table = [
            ("B", "B", 1.0),
            ("  C \n", "C", 1.0),
            ("(B)", "B", 1.0),
            ("B.", "B", 1.0),
            ("B)", "B", 1.0),
            ("<answer>B</answer>", "B", 1.0),
            ("<answer>B</answer>", "A", 0.0),
            ("<answer> D </answer>", "D", 1.0),
            ("A car travels 3 m. <answer>D</answer>", "D", 1.0),          # a tag beats prose
            ("<answer>B</answer> and then A", "B", 1.0),                    # a tag beats later prose
            ("<answer>A</answer> then <answer>C</answer>", "C", 1.0),       # the last tag wins
            ("<answer>B or C</answer>", "B", 0.0),                          # malformed tag: no fallthrough
            ("<answer>B or C</answer>", "C", 0.0),
            ("<answer>X</answer> D", "D", 0.0),
            ("<answer>B", "B", 0.0),                                        # unclosed tag
            ("<answer></answer>", "A", 0.0),
            ("I think A, but on reflection the answer is C", "C", 0.0),     # prose letters no longer count
            ("The answer is B", "B", 0.0),
            ("no letter here", "A", 0.0),
            ("", "A", 0.0),
            ("Because", "B", 0.0),
            ("E", "A", 0.0),                                                # outside A-D
            ("\uff22", "B", 0.0),                                           # full-width B: ASCII only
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

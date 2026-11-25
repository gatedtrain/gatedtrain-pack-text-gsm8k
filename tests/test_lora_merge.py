"""The LoRA merge formula (`lora_merge.merge_lora`), the reference the pack holds the trainer's merge to.

peft 0.21.2 (the runtime lock's pin) merges a LoRA `Linear` layer as `W + transpose(B @ A, fan_in_fan_out) * scaling`
with `scaling = lora_alpha / r` unless `use_rslora` (peft/tuners/lora/layer.py:278-281 and `get_delta_weight`,
:1044); the pack's training script sets `use_rslora=False` and `fan_in_fan_out=False`, so the merged weight is
`W + (alpha / rank) * (B @ A)`. The examples below are computed by hand.
"""

import unittest

import numpy as np

from gatedtrain_pack_text_gsm8k.lora_merge import merge_lora


class MergeTests(unittest.TestCase):
    def test_merge_matches_reference_formula(self):
        # rank 1, square: scale 2 / 1 = 2; B @ A = [[2, -2], [0.5, -0.5]]; W + 2 * (B @ A) = [[5, -2], [4, 3]]
        w = np.array([[1.0, 2.0], [3.0, 4.0]])
        a = np.array([[1.0, -1.0]])
        b = np.array([[2.0], [0.5]])
        got = merge_lora(w, a, b, alpha=2, rank=1)
        np.testing.assert_allclose(got, [[5.0, -2.0], [4.0, 3.0]], rtol=0, atol=1e-6)
        # rank 2, out 3 x in 2: scale 1 / 2; B @ A = [[1, 2], [3, 4], [-2, -2]]
        w = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        a = np.array([[1.0, 2.0], [3.0, 4.0]])
        b = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
        got = merge_lora(w, a, b, alpha=1.0, rank=2)
        np.testing.assert_allclose(got, [[1.5, 1.0], [1.5, 3.0], [0.0, 0.0]], rtol=0, atol=1e-6)

    def test_merge_does_not_change_its_inputs(self):
        w = np.ones((2, 3))
        a, b = np.ones((1, 3)), np.ones((2, 1))
        before = (w.copy(), a.copy(), b.copy())
        merge_lora(w, a, b, alpha=4, rank=1)
        for x, y in zip((w, a, b), before):
            np.testing.assert_array_equal(x, y)

    def test_zero_b_is_the_base(self):
        """peft initialises B to zeros (init_lora_weights=True), so an untrained adapter merges to the base."""
        rng = np.random.default_rng(0)
        w, a = rng.normal(size=(4, 3)), rng.normal(size=(2, 3))
        np.testing.assert_array_equal(merge_lora(w, a, np.zeros((4, 2)), alpha=32, rank=2), w)

    def test_merge_rejects_shape_mismatch(self):
        w = np.zeros((3, 2))
        cases = [
            (np.zeros((2, 3)), np.zeros((3, 2)), 2, "in_features"),       # A's columns are not W's columns
            (np.zeros((2, 2)), np.zeros((2, 2)), 2, "out_features"),       # B's rows are not W's rows
            (np.zeros((2, 2)), np.zeros((3, 1)), 2, "rank"),               # B's columns are not the rank
            (np.zeros((1, 2)), np.zeros((3, 1)), 2, "rank"),               # A's rows are not the rank
            (np.zeros(2), np.zeros((3, 1)), 1, "2-D"),                     # A is not a matrix
        ]
        for a, b, rank, word in cases:
            with self.subTest(a=a.shape, b=b.shape, rank=rank):
                with self.assertRaises(ValueError) as cm:
                    merge_lora(w, a, b, alpha=1, rank=rank)
                self.assertIn(word, str(cm.exception))

    def test_merge_rejects_bad_rank_and_alpha(self):
        w, a, b = np.zeros((2, 2)), np.zeros((1, 2)), np.zeros((2, 1))
        for rank in (0, -1, 1.0, True):
            with self.assertRaises(ValueError):
                merge_lora(w, a, b, alpha=1, rank=rank)
        for alpha in (float("nan"), float("inf"), "2", None):
            with self.assertRaises(ValueError):
                merge_lora(w, a, b, alpha=alpha, rank=1)


if __name__ == "__main__":
    unittest.main()

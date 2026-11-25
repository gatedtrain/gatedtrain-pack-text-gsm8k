"""The LoRA merge formula: the formula peft's merge computes under LORA_FIXED (design 5.3, 5.7).

The LoRA update stage (`stages.UpdateLora`) trains an adapter with TRL and peft and merges it into the start weights
inside the training job, with peft's `merge_and_unload` (`train_grpo.py` `save_lora_outputs`); the job hands off the
merged full weights, never the adapter. This module states what that merge computes for one linear layer, in numpy,
so the pack's CPU tests can check the formula without torch or peft:

    merged = W + (alpha / rank) * (B @ A)

with W of shape (out_features, in_features), A (peft `lora_A.weight`) of shape (rank, in_features) and B (peft
`lora_B.weight`) of shape (out_features, rank). Read in peft 0.21.2, the runtime lock's pin: a LoRA `Linear` layer
merges `base_layer.weight += get_delta_weight(adapter)` (peft/tuners/lora/layer.py `Linear.merge`, :952), the delta
is `transpose(B @ A, fan_in_fan_out) * scaling` (`get_delta_weight`, layer.py:1044) and `scaling = lora_alpha / r`
unless `use_rslora` (layer.py:278-281). The training script sets `use_rslora=False` and `fan_in_fan_out=False`
(`train_grpo.py` `LORA_FIXED`), which makes peft's merge this formula. peft computes it in torch in the model's dtype
(float32 here), so the two agree up to rounding: a one-off CPU run of `save_lora_outputs` on a tiny random Qwen3 with
the pinned transformers and peft agreed to 6e-8. Nothing checks a job's merge against this formula at run time: the
pack's tests check the formula only (no torch in them), and the job's merged weights are what peft wrote.
"""

from __future__ import annotations

import math
from numbers import Real

import numpy as np


def merge_lora(weight: np.ndarray, a: np.ndarray, b: np.ndarray, *, alpha: float, rank: int) -> np.ndarray:
    """`weight + (alpha / rank) * (b @ a)`, a new array (the inputs are not changed). ValueError when an input is not
    a 2-D array, when the shapes are not W (out, in), A (rank, in), B (out, rank), when `rank` is not a positive
    integer, or when `alpha` is not a finite real number."""
    if not (isinstance(rank, int) and not isinstance(rank, bool) and rank >= 1):
        raise ValueError(f"rank {rank!r} is not a positive integer")
    if not (isinstance(alpha, Real) and not isinstance(alpha, bool) and math.isfinite(alpha)):
        raise ValueError(f"alpha {alpha!r} is not a finite number")
    w, a_, b_ = (np.asarray(x) for x in (weight, a, b))
    for name, x in (("weight", w), ("A", a_), ("B", b_)):
        if x.ndim != 2:
            raise ValueError(f"{name} has shape {x.shape}; a 2-D matrix is needed")
    out_features, in_features = w.shape
    if a_.shape[1] != in_features:
        raise ValueError(f"A has shape {a_.shape}: its in_features {a_.shape[1]} are not the weight's {in_features}")
    if b_.shape[0] != out_features:
        raise ValueError(f"B has shape {b_.shape}: its out_features {b_.shape[0]} are not the weight's {out_features}")
    if a_.shape[0] != rank or b_.shape[1] != rank:
        raise ValueError(f"A {a_.shape} and B {b_.shape} do not have the rank {rank} (A rank x in, B out x rank)")
    return w + (alpha / rank) * (b_ @ a_)

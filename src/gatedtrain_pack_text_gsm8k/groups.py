"""Pure grouping of one GSM8K item into coarse, stable groups for dev-set error analysis. This file imports only the
standard library and no model: the same item always lands in the same groups.

`group_keys(item)` takes a canonical item (`{"input": <question>, "label": <number>}`; `"question"` is accepted in place
of `"input"`) and returns one string value per dimension:

- `question_len_bucket`: words in the question (whitespace split): `short` (<= 35), `medium` (36-55), `long` (>= 56).
- `answer_magnitude`: the absolute value of the label: `lt10` (< 10), `10-99`, `100-999`, `ge1000`; `unknown` when the
  label is not a number. Non-integers fall in the bucket of their absolute value.
- `n_numbers`: how many numbers the question contains, counted with the scorer's own number pattern (so `$1,541` is one
  number): `le2` (0-2), `3`, `4`, `ge5`.

Boundary reasoning: the buckets are few so that every group is reachable at a dev set of 500 rows with the default
`min_support` of 20. They follow the GSM8K training distribution as remembered, not measured here (no network, the
fixture is a dozen rows): question length has a median near 45 words, so the cuts at 35 and 55 give roughly thirds;
answers are mostly integers in the tens and hundreds, so the four magnitude decades each hold well over 5% of rows (at
least 25 of 500); questions mostly hold 2-5 numbers, so each `n_numbers` bucket holds well over 5% too. The boundaries
are part of the report's group keys and must not change between rounds of one campaign."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from .answer import _NUMBER, normalise

DIMENSIONS = ("question_len_bucket", "answer_magnitude", "n_numbers")


def _question(item: dict[str, Any]) -> str:
    text = item.get("input", item.get("question", ""))
    return text if isinstance(text, str) else ""


def _len_bucket(question: str) -> str:
    n = len(question.split())
    return "short" if n <= 35 else "medium" if n <= 55 else "long"


def _magnitude(label: Any) -> str:
    value = normalise(label) if isinstance(label, str) else None
    if value is None:
        return "unknown"
    v = abs(Decimal(value))
    return "lt10" if v < 10 else "10-99" if v < 100 else "100-999" if v < 1000 else "ge1000"


def _n_numbers(question: str) -> str:
    n = len(_NUMBER.findall(question))
    return "le2" if n <= 2 else str(n) if n <= 4 else "ge5"


def group_keys(item: dict[str, Any]) -> dict[str, str]:
    """The group value of `item` in each dimension (see the module docstring)."""
    question = _question(item)
    return {
        "question_len_bucket": _len_bucket(question),
        "answer_magnitude": _magnitude(item.get("label")),
        "n_numbers": _n_numbers(question),
    }

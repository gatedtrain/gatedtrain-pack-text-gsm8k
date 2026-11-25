"""Deterministic dev-set error analysis: which groups the model is weakest on. Standard library only.

A row is `{"item": <canonical item>, "correct": <bool>}`, one per dev item scored by the pack's scorer. A group key is
`<dimension>=<value>` (see `groups.group_keys`); every item belongs to one group per dimension, so groups overlap across
dimensions. Deficit = (dev accuracy over all rows) - (Wilson 95% lower bound of the group's accuracy), so a small group
needs a large gap to rank high. Targets are the `k` groups with the largest deficit among those that have at least
`min_support` rows and an accuracy strictly below the dev accuracy (a group at or above the mean is not a weakness, so
equal groups yield no target); ties break by group key. No randomness is used: `seed` is accepted for the stage
contract and does not change the result."""

from __future__ import annotations

import math
from typing import Any

from .groups import group_keys

_Z = 1.96


def wilson_lower(successes: int, n: int, z: float = _Z) -> float:
    """The lower end of the Wilson score interval for `successes` of `n` (0.0 when n is 0)."""
    if n <= 0:
        return 0.0
    p = successes / n
    z2 = z * z
    centre = p + z2 / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return max(0.0, (centre - spread) / (1 + z2 / n))


def select_targets(rows: list[dict[str, Any]], *, min_support: int = 20, k: int = 2, seed: int = 0) -> dict[str, Any]:
    """`{"signal": "dev-errors", "groups": [{key, n, errors, deficit}, ...], "targets": [key, ...]}`; groups are
    listed in key order, targets by descending deficit then key."""
    counts: dict[str, list[int]] = {}
    total_correct = 0
    for row in rows:
        correct = bool(row["correct"])
        total_correct += correct
        for dim, value in group_keys(row["item"]).items():
            c = counts.setdefault(f"{dim}={value}", [0, 0])
            c[0] += 1
            c[1] += correct
    mean = total_correct / len(rows) if rows else 0.0
    out = []
    for key in sorted(counts):
        n, ok = counts[key]
        out.append({"key": key, "n": n, "errors": n - ok, "deficit": round(mean - wilson_lower(ok, n), 6),
                    "_below": ok / n < mean})
    eligible = [g for g in out if g["n"] >= min_support and g["_below"]]
    eligible.sort(key=lambda g: (-g["deficit"], g["key"]))
    targets = [g["key"] for g in eligible[:max(k, 0)]]
    return {"signal": "dev-errors", "groups": [{f: g[f] for f in ("key", "n", "errors", "deficit")} for g in out],
            "targets": targets}

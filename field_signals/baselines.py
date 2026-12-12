"""Naive detectors that a team would plausibly build first. Both read raw mention counts: no dedupe, no exposure.

wow     - week-over-week: alert when this week's count is at least ``ratio`` times last week's and >= ``min_count``.
zscore  - alert when (y - mean) / sd of the previous ``lookback`` weeks is at least ``z`` and y >= ``min_count``.
Each returns a score per series-week so the evaluation can sweep thresholds for a matched false-alert budget.
"""
import math


def wow_scores(counts, eval_weeks, min_count=3):
    """Score = this week / last week (inf when last week was 0). Weeks below min_count get score 0."""
    out = {}
    for t in eval_weeks:
        y, prev = counts[t], counts[t - 1]
        if y < min_count:
            out[t] = 0.0
        else:
            out[t] = y / prev if prev > 0 else math.inf
    return out


def z_scores(counts, eval_weeks, lookback=8, min_count=3):
    out = {}
    for t in eval_weeks:
        hist = counts[t - lookback:t]
        m = sum(hist) / lookback
        sd = math.sqrt(sum((h - m) ** 2 for h in hist) / (lookback - 1))
        y = counts[t]
        out[t] = (y - m) / max(sd, 1.0) if y >= min_count else -math.inf
    return out

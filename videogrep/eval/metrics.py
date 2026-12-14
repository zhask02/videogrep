"""Pure evaluation metrics for moment and clip retrieval."""

from __future__ import annotations

import math
from collections.abc import Sequence

TimeRange = Sequence[float]
Prediction = float | TimeRange


def _as_range(value: Prediction) -> tuple[float, float]:
    """Normalize a point or a two-value range and validate its order."""
    if isinstance(value, (int, float)):
        start = end = float(value)
    else:
        if len(value) != 2:
            raise ValueError("A time range must contain [start, end].")
        start, end = float(value[0]), float(value[1])
    if end < start:
        raise ValueError("Time range end must be greater than or equal to start.")
    return start, end


def _valid_windows(windows: Sequence[TimeRange]) -> list[tuple[float, float]]:
    """Normalize labeled windows and validate their shape and order."""
    normalized = []
    for window in windows:
        if len(window) != 2:
            raise ValueError("Each window must contain [start, end].")
        start, end = float(window[0]), float(window[1])
        if end < start:
            raise ValueError("Window end must be greater than or equal to start.")
        normalized.append((start, end))
    return normalized


def moment_hit(
    pred_time_s: Prediction,
    windows: Sequence[TimeRange],
    tolerance_s: float,
) -> bool:
    """Return whether a point or predicted range intersects a tolerated window."""
    if tolerance_s < 0:
        raise ValueError("tolerance_s must be non-negative.")
    pred_start, pred_end = _as_range(pred_time_s)
    return any(
        pred_end >= window_start - tolerance_s
        and pred_start <= window_end + tolerance_s
        for window_start, window_end in _valid_windows(windows)
    )


def recall_at_k(ranked_hits: Sequence[bool], k: int) -> float:
    """Return per-query moment recall: 1 if any top-k result is a moment hit."""
    if k < 1:
        raise ValueError("k must be at least 1.")
    return float(any(ranked_hits[:k]))


def clip_recall_at_k(
    ranked_clip_ids: Sequence[str], relevant_clip_id: str, k: int
) -> float:
    """Return per-query clip recall: 1 if the relevant clip is in the top k."""
    if k < 1:
        raise ValueError("k must be at least 1.")
    return float(relevant_clip_id in ranked_clip_ids[:k])


def temporal_iou(pred: Prediction, windows: Sequence[TimeRange]) -> float:
    """Return the best IoU against labeled windows.

    A point prediction has IoU 1 when it falls inside a labeled window and 0
    otherwise; range predictions use standard interval intersection over union.
    """
    pred_start, pred_end = _as_range(pred)
    normalized_windows = _valid_windows(windows)
    if not normalized_windows:
        return 0.0

    if pred_start == pred_end:
        return float(
            any(start <= pred_start <= end for start, end in normalized_windows)
        )

    best_iou = 0.0
    for window_start, window_end in normalized_windows:
        intersection = max(
            0.0, min(pred_end, window_end) - max(pred_start, window_start)
        )
        union = max(pred_end, window_end) - min(pred_start, window_start)
        if union > 0:
            best_iou = max(best_iou, intersection / union)
    return best_iou


def ndcg_at_k(relevances: Sequence[float], k: int) -> float:
    """Compute normalized discounted cumulative gain using exponential gain."""
    if k < 1:
        raise ValueError("k must be at least 1.")
    if any(relevance < 0 for relevance in relevances):
        raise ValueError("Relevance values must be non-negative.")

    def dcg(values: Sequence[float]) -> float:
        return sum(
            (2**relevance - 1) / math.log2(rank + 2)
            for rank, relevance in enumerate(values[:k])
        )

    ideal = sorted(relevances, reverse=True)
    ideal_dcg = dcg(ideal)
    return dcg(relevances) / ideal_dcg if ideal_dcg else 0.0


def percentiles(
    latencies: Sequence[float], requested: Sequence[float]
) -> dict[float, float | None]:
    """Return linearly interpolated latency percentiles; empty input maps to None."""
    for percentile in requested:
        if not 0 <= percentile <= 100:
            raise ValueError("Percentiles must be between 0 and 100.")
    if not latencies:
        return {percentile: None for percentile in requested}

    ordered = sorted(float(value) for value in latencies)
    results = {}
    for percentile in requested:
        position = (len(ordered) - 1) * percentile / 100
        lower = math.floor(position)
        upper = math.ceil(position)
        fraction = position - lower
        results[percentile] = (
            ordered[lower] * (1 - fraction) + ordered[upper] * fraction
        )
    return results

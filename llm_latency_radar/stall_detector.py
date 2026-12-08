"""Detect observed pauses between streaming token arrivals."""

from math import isfinite

__all__ = ["detect_stream_stalls"]


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    return numeric


def detect_stream_stalls(
    token_timestamps_ms: list[float], stall_threshold_ms: float = 1500.0
) -> dict:
    """Report consecutive arrival gaps strictly above the threshold.

    Timestamps must be finite and nondecreasing on the same clock. Equal
    timestamps are allowed for buffered arrivals; the input is never sorted
    or mutated. The threshold must be finite and strictly positive.

    Each entry in ``stalls`` identifies the zero-based token indices bounding
    a pause, its start/end timestamps, and its full duration. Summary fields
    include ``has_stalls``, ``stall_count``, ``total_stall_duration_ms`` (the
    sum of full flagged gaps), ``max_gap_ms`` (across all arrivals), and
    ``stall_fraction`` (flagged duration divided by observed stream duration).
    Empty and single-token streams return zero-valued summaries.

    These pauses can indicate generation freezes, GC pauses, or network
    interruptions, but timestamps alone cannot distinguish those causes.
    First-token latency and freezes after the final arrival are unobservable
    without request-start and observation-end timestamps.

    Raises:
        TypeError: Inputs are not a list and numeric values, respectively.
        ValueError: Values are nonfinite, timestamps decrease, a gap overflows,
            or the threshold is not positive.
    """
    threshold = _finite_number(stall_threshold_ms, "stall_threshold_ms")
    if threshold <= 0:
        raise ValueError("stall_threshold_ms must be strictly positive")
    if not isinstance(token_timestamps_ms, list):
        raise TypeError("token_timestamps_ms must be a list")

    timestamps = [
        _finite_number(value, f"token_timestamps_ms[{index}]")
        for index, value in enumerate(token_timestamps_ms)
    ]
    stalls = []
    max_gap = 0.0
    total_stall_duration = 0.0
    for index in range(1, len(timestamps)):
        start, end = timestamps[index - 1], timestamps[index]
        gap = end - start
        if gap < 0:
            raise ValueError("token_timestamps_ms must be nondecreasing")
        if not isfinite(gap):
            raise ValueError("inter-token gaps must be finite")
        max_gap = max(max_gap, gap)
        if gap > threshold:
            stalls.append({
                "start_token_index": index - 1,
                "end_token_index": index,
                "start_ms": start,
                "end_ms": end,
                "duration_ms": gap,
            })
            total_stall_duration += gap

    duration = timestamps[-1] - timestamps[0] if timestamps else 0.0
    if not isfinite(duration):
        raise ValueError("observed stream duration must be finite")
    return {
        "has_stalls": bool(stalls),
        "stall_count": len(stalls),
        "stalls": stalls,
        "stall_threshold_ms": threshold,
        "total_stall_duration_ms": total_stall_duration,
        "max_gap_ms": max_gap,
        "stall_fraction": total_stall_duration / duration if duration > 0 else 0.0,
    }

"""Metrics for streaming LLM requests using millisecond timestamps."""

from dataclasses import dataclass
from itertools import pairwise
from math import ceil, floor


@dataclass
class StreamTrace:
    provider: str
    model: str
    request_start_ms: float
    token_timestamps_ms: list[float]
    token_count: int = 0


def percentile(values: list[float], q: float) -> float:
    """Return the linearly interpolated percentile on a 0–100 scale."""
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    if not values:
        return 0.0

    ordered = sorted(values)
    rank = (len(ordered) - 1) * (q / 100)
    lower = floor(rank)
    upper = ceil(rank)
    if lower == upper:
        return float(ordered[lower])
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def compute_trace_metrics(trace: StreamTrace) -> dict:
    """Measure first-token latency, P95 token gaps, and end-to-end throughput."""
    timestamps = trace.token_timestamps_ms
    token_count = trace.token_count or len(timestamps)
    ttft_ms = timestamps[0] - trace.request_start_ms if timestamps else None
    duration_ms = timestamps[-1] - trace.request_start_ms if timestamps else 0.0
    gaps_ms = [current - previous for previous, current in pairwise(timestamps)]

    return {
        "provider": trace.provider,
        "model": trace.model,
        "token_count": token_count,
        "ttft_ms": ttft_ms,
        "duration_ms": duration_ms,
        "p95_jitter_ms": percentile(gaps_ms, 95),
        "tokens_per_second": token_count * 1000 / duration_ms if duration_ms > 0 else 0.0,
    }


def aggregate_runs(traces: list[StreamTrace], slo_ttft_ms: float = 500.0) -> dict:
    """Summarize runs, counting streams without a first token as SLO misses."""
    runs = [compute_trace_metrics(trace) for trace in traces]
    ttfts = [run["ttft_ms"] for run in runs if run["ttft_ms"] is not None]
    jitters = [run["p95_jitter_ms"] for run in runs]
    throughputs = [run["tokens_per_second"] for run in runs]
    slo_met_count = sum(ttft <= slo_ttft_ms for ttft in ttfts)
    run_count = len(runs)

    return {
        "run_count": run_count,
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_p95_ms": percentile(ttfts, 95),
        "ttft_p99_ms": percentile(ttfts, 99),
        "p95_jitter_ms": percentile(jitters, 95),
        "tokens_per_second_p50": percentile(throughputs, 50),
        "slo_ttft_ms": slo_ttft_ms,
        "slo_met_count": slo_met_count,
        "slo_pass_rate": slo_met_count / run_count if run_count else 0.0,
    }

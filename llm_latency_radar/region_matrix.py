"""Multi-region LLM gateway latency matrix and failover routing recommender."""

from __future__ import annotations

from collections import defaultdict
import math
from statistics import mean

from llm_latency_radar.stats import percentile

_REGION_PREFIXES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("eu", "europe"), "EU"),
    (("us", "na", "america"), "US"),
    (("ap", "apac", "asia"), "APAC"),
)


def _normalize_region_group(region: str) -> str:
    """Map a region identifier to a macro-region group (EU, US, APAC, or upper)."""
    cleaned = region.strip().lower()
    if not cleaned:
        return "UNKNOWN"
    for prefixes, group in _REGION_PREFIXES:
        if any(cleaned == prefix or cleaned.startswith(f"{prefix}-") or cleaned.startswith(f"{prefix}_") for prefix in prefixes):
            return group
    return region.strip().upper()


def _extract_numeric(entry: dict, keys: tuple[str, ...], field_label: str) -> float | None:
    """Extract and validate a non-negative finite float from candidate keys."""
    for key in keys:
        if key in entry and entry[key] is not None:
            value = float(entry[key])
            if math.isnan(value) or math.isinf(value) or value < 0:
                raise ValueError(f"{field_label} must be a finite non-negative number, got {entry[key]!r}")
            return value
    return None


def _select_failover_chain(
    current: dict,
    healthy_ranked: list[dict],
) -> list[str]:
    """Order healthy failover endpoints, preferring cross-region diversity first."""
    others = [item for item in healthy_ranked if item["endpoint"] != current["endpoint"]]
    cross_region = [item for item in others if item["region_group"] != current["region_group"]]
    same_region = [item for item in others if item["region_group"] == current["region_group"]]
    return [item["endpoint"] for item in (*cross_region, *same_region)]


def rank_region_endpoints(measurements: list[dict]) -> list[dict]:
    """Rank EU/US/APAC LLM gateway endpoints by RTT + TTFT overhead and recommend failover routing.

    Aggregates one or more measurement samples per ``(region, endpoint)`` pair,
    computes combined network RTT and model TTFT overhead, penalizes elevated
    error rates, and returns endpoints ordered from best primary candidate to
    worst, annotated with failover routing recommendations.
    """
    if not measurements:
        return []

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for sample in measurements:
        region = str(sample.get("region") or "unknown").strip() or "unknown"
        endpoint = str(
            sample.get("endpoint")
            or sample.get("gateway")
            or sample.get("url")
            or sample.get("name")
            or region
        ).strip()
        grouped[(region, endpoint)].append(sample)

    summaries: list[dict] = []
    for (region, endpoint), samples in grouped.items():
        rtts: list[float] = []
        ttfts: list[float] = []
        overheads: list[float] = []
        error_rates: list[float] = []
        explicit_unhealthy = False
        provider: str | None = None

        for sample in samples:
            if provider is None and sample.get("provider") is not None:
                provider = str(sample["provider"])
            if sample.get("healthy") is False:
                explicit_unhealthy = True

            rtt = _extract_numeric(sample, ("rtt_ms", "network_rtt_ms"), "rtt_ms")
            ttft = _extract_numeric(
                sample, ("ttft_ms", "p50_ttft_ms", "ttft_p50_ms", "model_ttft_ms"), "ttft_ms"
            )
            if rtt is not None:
                rtts.append(rtt)
            if ttft is not None:
                ttfts.append(ttft)
            if rtt is not None or ttft is not None:
                overheads.append((rtt or 0.0) + (ttft or 0.0))

            if "error_rate" in sample and sample["error_rate"] is not None:
                rate = float(sample["error_rate"])
                if math.isnan(rate) or not 0.0 <= rate <= 1.0:
                    raise ValueError(f"error_rate must be between 0.0 and 1.0, got {sample['error_rate']!r}")
                error_rates.append(rate)
            elif "success" in sample and sample["success"] is not None:
                error_rates.append(0.0 if bool(sample["success"]) else 1.0)
            else:
                error_rates.append(0.0)

        avg_rtt = round(mean(rtts), 3) if rtts else 0.0
        avg_ttft = round(mean(ttfts), 3) if ttfts else 0.0
        avg_overhead = round(mean(overheads), 3) if overheads else round(avg_rtt + avg_ttft, 3)
        p95_overhead = round(percentile(overheads, 95), 3) if overheads else avg_overhead
        avg_error_rate = round(mean(error_rates), 4) if error_rates else 0.0
        healthy = (not explicit_unhealthy) and (avg_error_rate < 1.0) and bool(overheads)

        # Penalize partial error rates so degraded gateways yield to clean ones.
        effective_score = (
            round(avg_overhead * (1.0 + avg_error_rate * 5.0), 3)
            if healthy
            else math.inf
        )

        summaries.append(
            {
                "region": region,
                "region_group": _normalize_region_group(region),
                "endpoint": endpoint,
                "provider": provider,
                "sample_count": len(samples),
                "rtt_ms": avg_rtt,
                "ttft_ms": avg_ttft,
                "total_overhead_ms": avg_overhead,
                "p95_total_overhead_ms": p95_overhead,
                "error_rate": avg_error_rate,
                "healthy": healthy,
                "effective_score_ms": effective_score,
            }
        )

    summaries.sort(
        key=lambda item: (
            0 if item["healthy"] else 1,
            item["effective_score_ms"],
            item["total_overhead_ms"],
            item["rtt_ms"],
            item["endpoint"],
        )
    )

    healthy_ranked = [item for item in summaries if item["healthy"]]
    baseline_overhead = healthy_ranked[0]["total_overhead_ms"] if healthy_ranked else 0.0

    for idx, item in enumerate(summaries, start=1):
        item["rank"] = idx
        if not item["healthy"]:
            item["routing_role"] = "quarantined"
            item["overhead_delta_ms"] = None
        else:
            item["routing_role"] = "primary" if idx == 1 else "failover"
            item["overhead_delta_ms"] = round(item["total_overhead_ms"] - baseline_overhead, 3)

        failover_chain = _select_failover_chain(item, healthy_ranked)
        item["failover_chain"] = failover_chain
        item["recommended_failover"] = failover_chain[0] if failover_chain else None

    return summaries

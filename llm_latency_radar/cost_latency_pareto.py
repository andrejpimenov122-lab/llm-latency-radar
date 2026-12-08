"""Select models on the cost, first-token latency, and quality frontier."""


def compute_pareto_frontier(candidates: list[dict]) -> list[dict]:
    """Return nondominated candidates in their original input order.

    Lower ``cost_per_1m_usd`` and ``p50_ttft_ms`` are better; higher
    ``quality_score`` is better. A candidate dominates another only when
    it is no worse on every metric and strictly better on at least one.
    Consequently, candidates with identical metrics are all retained.

    Each dictionary must contain all three metrics as comparable numeric
    values (not NaN). The original dictionaries are returned unchanged.
    The algorithm takes O(n**2) time and O(n) additional space.
    """
    metrics = [
        (candidate["cost_per_1m_usd"], candidate["p50_ttft_ms"],
         candidate["quality_score"])
        for candidate in candidates
    ]
    frontier = []
    for candidate, (cost, latency, quality) in zip(candidates, metrics):
        dominated = any(
            other_cost <= cost
            and other_latency <= latency
            and other_quality >= quality
            and (other_cost < cost or other_latency < latency or other_quality > quality)
            for other_cost, other_latency, other_quality in metrics
        )
        if not dominated:
            frontier.append(candidate)
    return frontier

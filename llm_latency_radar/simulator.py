"""Deterministic offline streaming traces with synthetic millisecond timings.

Profiles are illustrative simulation parameters, not provider benchmarks. Returned
records can be passed directly to ``stats.StreamTrace(**record)``.
"""

from __future__ import annotations

import random


PROVIDER_PROFILES = {
    "openai": {
        "model": "simulated-openai",
        "ttft_ms": 300.0,
        "ttft_stddev_ms": 60.0,
        "token_gap_ms": 20.0,
        "token_gap_stddev_ms": 4.0,
    },
    "anthropic": {
        "model": "simulated-anthropic",
        "ttft_ms": 400.0,
        "ttft_stddev_ms": 80.0,
        "token_gap_ms": 25.0,
        "token_gap_stddev_ms": 5.0,
    },
    "google": {
        "model": "simulated-google",
        "ttft_ms": 250.0,
        "ttft_stddev_ms": 70.0,
        "token_gap_ms": 18.0,
        "token_gap_stddev_ms": 6.0,
    },
    "groq": {
        "model": "simulated-groq",
        "ttft_ms": 150.0,
        "ttft_stddev_ms": 30.0,
        "token_gap_ms": 5.0,
        "token_gap_stddev_ms": 1.0,
    },
    "ollama": {
        "model": "simulated-ollama",
        "ttft_ms": 600.0,
        "ttft_stddev_ms": 150.0,
        "token_gap_ms": 50.0,
        "token_gap_stddev_ms": 12.0,
    },
}


def simulate_provider_traces(
    provider: str,
    runs: int = 10,
    output_tokens: int = 64,
    seed: int = 42,
) -> list[dict]:
    """Return reproducible synthetic traces without networking or real delays.

    Provider names match ``PROVIDER_PROFILES``. Each run uses a relative request
    start of zero and strictly increasing token timestamps in milliseconds.
    Zero runs returns an empty list; zero tokens produces empty streams.
    Unknown providers or negative counts raise ``ValueError``. Counts and seed
    must be integers (excluding booleans), otherwise ``TypeError`` is raised.
    The generator does not change Python's global random state.
    """
    if not isinstance(provider, str):
        raise TypeError("provider must be a string")
    if provider not in PROVIDER_PROFILES:
        raise ValueError(
            f"Unknown provider {provider!r}; choose from "
            + ", ".join(PROVIDER_PROFILES)
        )
    for name, value in (("runs", runs), ("output_tokens", output_tokens), ("seed", seed)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if name != "seed" and value < 0:
            raise ValueError(f"{name} must be non-negative")

    rng = random.Random(seed)
    profile = PROVIDER_PROFILES[provider]
    traces = []
    for _ in range(runs):
        timestamps = []
        if output_tokens:
            elapsed_ms = max(
                0.001, rng.gauss(profile["ttft_ms"], profile["ttft_stddev_ms"])
            )
            timestamps.append(elapsed_ms)
            for _ in range(output_tokens - 1):
                elapsed_ms += max(
                    0.001,
                    rng.gauss(profile["token_gap_ms"], profile["token_gap_stddev_ms"]),
                )
                timestamps.append(elapsed_ms)
        traces.append(
            {
                "provider": provider,
                "model": profile["model"],
                "request_start_ms": 0.0,
                "token_timestamps_ms": timestamps,
                "token_count": output_tokens,
            }
        )
    return traces

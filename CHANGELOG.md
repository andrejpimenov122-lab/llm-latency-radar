# Changelog

## 0.3.2 (2026-12-20)

Point Live Demo to Latency Radar and add the repository link. Align the import version with the release.

## [Unreleased] - 0.4.0 candidate

### Added

- `region_matrix.py` ranks regional LLM gateways by network round-trip time and TTFT overhead, accounts for endpoint errors, and recommends failover routes.
- `stall_detector.py` flags gaps between consecutive token arrivals above a configurable threshold and summarizes their durations.

### Other modules matched by the November 22 file scan

The scan uses modification times. The v0.3.0 benchmark specification documents the package and the following workflows.

- `__init__.py` identifies the package as a dependency-free streaming profiler for TTFT and jitter.
- `cli.py` runs offline simulations, formats aggregated latency results, and reports the package version.
- `cost_latency_pareto.py` selects nondominated models by cost, first-token latency, and quality.
- `exporters.py` renders latency summaries as Markdown, CSV, and self-contained SVG charts.
- `har_importer.py` extracts LLM request and streaming latency summaries from HAR 1.2 captures.
- `simulator.py` generates reproducible synthetic streaming traces with millisecond timings.
- `slo_gate.py` evaluates latency and throughput objectives for CI.
- `sse_parser.py` extracts content chunks and arrival timestamps from providers’ Server-Sent Events streams.
- `stats.py` computes streaming latency metrics from millisecond timestamps.

## [0.3.0] - 2026-11-21

### Added

- Streaming-trace metrics for time to first token (TTFT), duration, P95 arrival-gap jitter, and end-to-end throughput, with aggregate TTFT P50/P95/P99 and TTFT SLO pass rates.
- A deterministic offline simulator for OpenAI, Anthropic, Google, Groq, and Ollama profiles, with JSON, Markdown, CSV, and SVG output through the CLI.
- Server-Sent Events parsing for OpenAI, Groq, Anthropic, Gemini, and Cohere content chunks.
- Configurable SLO checks for P95 TTFT, P99 inter-token latency, and throughput, with a JSON report and exit statuses for CI.
- A Pareto frontier API for comparing model cost, median TTFT, and quality.
- A HAR 1.2 import API for LLM request metadata and timing summaries. The HAR wait field serves as a first-response timing proxy.

[0.3.0]: https://pypi.org/project/llm-latency-radar/0.3.0/

## GitHub Release notes (copy-paste for v0.4.0)

**LLM Latency Radar v0.4.0**

### Highlights

- Detect pauses in a stream when the gap between consecutive token arrivals exceeds a configurable threshold.
- Report the token indices, timestamps, and duration of each flagged pause.
- Summarize the stall count, total flagged duration, longest arrival gap, and fraction of observed stream time spent in stalls.
- Rank regional LLM gateway endpoints using network round-trip time, model TTFT overhead, and endpoint error rates.
- Recommend healthy failover endpoints, with a preference for cross-region routes.

```sh
pip install llm-latency-radar==0.4.0
```

[PyPI](https://pypi.org/project/llm-latency-radar/) · [GitHub](https://github.com/andrejpimenov122-lab/llm-latency-radar)
<!-- Add the project’s Hugging Face Space link before publishing. -->

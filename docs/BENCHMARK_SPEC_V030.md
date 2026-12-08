# LLM Latency Radar v0.3.0 benchmark specification

Version: 0.3.0. Assignment: A89. Runtime: Python 3.11+.

This specification documents the existing offline TTFT, inter-token latency
(ITL), Pareto, SLO, and HAR workflows. Examples use the Python standard library
and local package modules only. They require no installation, API credentials,
HTTP requests, or browser interaction. Synthetic results are illustrative and
must not be presented as measurements of actual providers.

## 1. Execution and evidence contract

Run commands from the repository root, `projects_src/llm-latency-radar`, relative
to the workspace. Set `PYTHONDONTWRITEBYTECODE=1` to avoid bytecode artifacts.
The examples print results to stdout and do not create benchmark files.

```sh
export PYTHONDONTWRITEBYTECODE=1
python3 -m llm_latency_radar.cli version
python3 -m llm_latency_radar.cli simulate --providers all --runs 100 --tokens 64 --seed 42 --format json
```

The simulator supports `openai`, `anthropic`, `google`, `groq`, and `ollama`.
Provider arguments accept comma-separated or space-separated names, normalize
case, remove duplicates, and expand `all`. Defaults are 10 runs per provider,
64 output tokens, and seed 42. Formats are `json`, `markdown`, `csv`, and `svg`;
SVG displays `ttft_p50_ms`. The simulation CLI returns 0 on success and 1 for
caught simulation errors; argument syntax errors use argparse's status 2.

The CLI exposes `simulate` and `version`, plus `--version`. Pareto and HAR are
Python APIs. SLO evaluation has its own module CLI. There are no `har`, `pareto`,
or `benchmark` subcommands in v0.3.0.

For reproducibility, retain the package revision, Python version, provider/model,
seed, run count, output length, source kind, and SLO policy alongside output.
For measured data, also record prompt/workload identity, token-count source,
clock origin, region, concurrency, retry policy, cache state, and warm-up rules.
Keep different workloads and capture methods in separate comparison groups.
Freeze exclusions before evaluation and report excluded/error/empty-run counts;
do not silently remove slow requests. No confidence interval, concurrency load
generator, or live transport is provided by these offline workflows.

## 2. Trace representation and timing semantics

`stats.StreamTrace` accepts these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `provider` | string | Source/provider label |
| `model` | string | Model label |
| `request_start_ms` | float | Request start on the capture clock |
| `token_timestamps_ms` | list of floats | Ordered arrivals on the same clock, in milliseconds |
| `token_count` | integer, default 0 | Output count; zero falls back to timestamp count |

For a benchmark, supply finite timestamps in nondecreasing order, all at or
after request start, and a nonnegative count. The stats functions do not enforce
these conditions; validate upstream. Do not mix epoch times with relative or
monotonic times. For instrumentation, use a monotonic clock such as
`time.perf_counter_ns()` and convert consistently to milliseconds.

For start `s`, arrivals `t[0] ... t[n-1]`, and effective count `N`:

- TTFT = `t[0] - s`, measured to the first nonempty content arrival.
- ITL samples = `t[i] - t[i-1]` for `i = 1 ... n-1`.
- Duration = `t[n-1] - s`, including the initial wait.
- End-to-end throughput = `N * 1000 / duration_ms` if duration is positive,
  otherwise 0. It is not decode-only throughput.

A streamed content chunk can contain multiple model tokens. Without token-level
arrival instrumentation, timestamps describe chunks and gaps describe
inter-chunk latency. With no authoritative output-token count, throughput based
on chunk count must be labeled chunks/sec. Even when a true token count is
available, chunk arrivals cannot reconstruct token-level ITL.

`parse_sse_events(raw_lines, provider)` accepts `(timestamp_ms, line)` pairs and
returns `text`, `chunk_timestamps_ms`, and `chunk_count`. It recognizes `openai`,
`groq`, `anthropic`, `gemini`, and `cohere`, ignoring empty lines, comments,
`[DONE]`, malformed JSON, non-object JSON, and events without extracted text.
It expects complete lines, not arbitrary byte fragments. It does not capture
network timing or tokenize text. Note the naming difference: the simulator uses
`google`, while the SSE parser and HAR importer use `gemini`.

## 3. Percentiles, TTFT, and ITL workflow

`stats.percentile(values, q)` sorts values and uses linear interpolation:
`rank = (n - 1) * q / 100`, interpolating between floor/ceiling ranks. `q` must
be between 0 and 100. Empty input returns `0.0`; a singleton returns that value.

`compute_trace_metrics` returns provider/model, effective `token_count`,
`ttft_ms`, `duration_ms`, `p95_jitter_ms`, and `tokens_per_second`.
Here, jitter means P95 of arrival gaps, not variance or deviation from a mean.

`aggregate_runs(traces, slo_ttft_ms=500.0)` returns:

| Output | Definition |
| --- | --- |
| `run_count` | All supplied runs, including empty streams |
| `ttft_p50_ms`, `ttft_p95_ms`, `ttft_p99_ms` | Percentiles of nonempty-run TTFT values |
| `p95_jitter_ms` | P95 across the per-run P95 gap values |
| `tokens_per_second_p50` | Median of per-run end-to-end throughput |
| `slo_ttft_ms` | Per-run TTFT threshold, default 500 ms |
| `slo_met_count` | Nonempty runs with TTFT at or below that threshold |
| `slo_pass_rate` | `slo_met_count / run_count`, or 0 for no runs |

An empty stream has `ttft_ms=None`, zero duration, zero gap percentile, and zero
throughput. It is omitted from TTFT percentiles but counts as a TTFT SLO miss.
A one-arrival stream has no gaps and a gap percentile of 0. With no runs, all
aggregate percentiles and the pass rate are 0. These zeros mean insufficient
observations, not proof of low latency. Record sample counts with every result.

The aggregate jitter field is neither pooled P95 nor P99 ITL. To evaluate a
P99 ITL objective, compute it explicitly from declared gap samples. The following
workflow pools gaps across runs, so longer streams contribute more samples.
It uses genuinely token-timed synthetic arrivals and gates one provider/model.

```sh
python3 - <<'PY'
import json
from itertools import pairwise
from llm_latency_radar.simulator import simulate_provider_traces
from llm_latency_radar.stats import StreamTrace, aggregate_runs, percentile
from llm_latency_radar.slo_gate import evaluate_slo

traces = [StreamTrace(**record) for record in simulate_provider_traces(
    'groq', runs=100, output_tokens=64, seed=42
)]
summary = aggregate_runs(traces)
gaps = [b - a for trace in traces
        for a, b in pairwise(trace.token_timestamps_ms)]
if not traces or any(not trace.token_timestamps_ms for trace in traces) or not gaps:
    raise SystemExit('insufficient complete timing observations')
metrics = {
    'p95_ttft_ms': summary['ttft_p95_ms'],
    'p99_itl_ms': percentile(gaps, 99),
    'tokens_per_sec': summary['tokens_per_second_p50'],
}
report = evaluate_slo(metrics)
print(json.dumps({'source': 'synthetic', 'gap_count': len(gaps),
                  'summary': summary, 'metrics': metrics, 'slo': report}, indent=2))
raise SystemExit(report['exit_code'])
PY
```

The simulator uses a local `random.Random(seed)`, starts each request at zero,
and clamps sampled TTFT/gaps to at least 0.001 ms. It does not sleep or modify
global random state. Runs, output tokens, and seed must be integers excluding
booleans; negative run/token counts fail. Zero runs and zero tokens are accepted
by the simulator but require explicit insufficient-data handling in benchmarks.
Record the Python runtime as part of deterministic replay evidence.

## 4. SLO evaluation and CI workflow

`evaluate_slo(metrics, policy=None)` applies three inclusive checks:

| Canonical metric | Default requirement | Accepted keys, in precedence order |
| --- | --- | --- |
| `p95_ttft_ms` | <= 600 ms | `p95_ttft_ms`, `ttft_p95_ms`, `ttft_ms` |
| `p99_itl_ms` | <= 80 ms | `p99_itl_ms`, `itl_p99_ms`, `p99_jitter_ms`, `p95_jitter_ms` |
| `tokens_per_sec` | >= 25 tokens/sec | `tokens_per_sec`, `tokens_per_second`, `tokens_per_second_p50`, `tps` |

Aliases are compatibility behavior; they do not convert measurement semantics.
In particular, accepting `p95_jitter_ms` does not make it a P99 measurement, and
accepting `ttft_ms` does not turn a single request into a P95 population. Use
canonical keys with independently verified definitions for benchmark claims.
The first present key wins even if invalid; resolution does not fall through.

Missing, null, boolean, nonnumeric, and nonfinite metric values fail their checks.
Policy thresholds must be finite nonnegative integers/floats, excluding booleans;
they are normalized to floats. Negative finite metrics are accepted by the gate,
so benchmark input validation must reject physically invalid measurements first.
The gate does not inspect sample counts, source provenance, or workload identity.

The report contains `passed`, `status`, `exit_code`, `policy`, `checks`,
`violations`, and `summary`. Each check records its source key, actual value,
threshold, operator, pass flag, reason, and margin. Margin is threshold minus
actual for upper bounds and actual minus threshold for lower bounds, rounded to
six decimals. Invalid metrics have a null margin. All three checks must pass.

Supply one JSON object per CLI invocation, not the array emitted by `simulate`:

```sh
python3 -m llm_latency_radar.slo_gate - \
  --max-p95-ttft-ms 600 --max-p99-itl-ms 80 --min-tokens-per-sec 25 <<'JSON'
{"p95_ttft_ms": 420, "p99_itl_ms": 45, "tokens_per_sec": 62.5}
JSON
```

A local metrics filename may replace `-`; stdin is the default. Exit codes are
0 for pass, 1 for an evaluated SLO failure, and 2 for read/JSON/type/policy or
argument errors. Evaluation results are JSON on stdout; caught input errors are
prefixed `slo_gate: error:` on stderr. Preserve this status in CI. Evaluate each
provider/model/workload group separately. The gate uses absolute thresholds;
baseline-relative regression calculations and comparisons are caller-owned.
The aggregate per-run 500 ms pass rate is separate from this three-metric policy.

## 5. Cost/latency/quality Pareto workflow

`compute_pareto_frontier(candidates)` requires each candidate to contain
`cost_per_1m_usd`, `p50_ttft_ms`, and `quality_score`. Lower cost and median TTFT
are better; higher quality is better. Candidate A dominates B only if A is no
worse on all three axes and strictly better on at least one. The function
returns original candidate dictionaries in input order without mutation;
identical nondominated ties remain. Empty input returns an empty list.
Complexity is O(n²) time and O(n) additional space.

```sh
python3 - <<'PY'
import json
from llm_latency_radar.cost_latency_pareto import compute_pareto_frontier

candidates = [
    {'name': 'balanced', 'cost_per_1m_usd': 1.0, 'p50_ttft_ms': 200.0, 'quality_score': 0.8},
    {'name': 'dominated', 'cost_per_1m_usd': 2.0, 'p50_ttft_ms': 300.0, 'quality_score': 0.7},
    {'name': 'premium', 'cost_per_1m_usd': 3.0, 'p50_ttft_ms': 150.0, 'quality_score': 0.9},
]
print(json.dumps(compute_pareto_frontier(candidates), indent=2))
PY
```

Expected retained names: `balanced`, `premium`. Values are fictional fixtures.
The function does not fetch prices, score quality, validate units, or choose a
single winner. Validate finite comparable numbers before calling it; missing
keys raise `KeyError`. Map aggregate `ttft_p50_ms` explicitly to `p50_ttft_ms`.
Use the same workload and quality rubric for all candidates. Record the cost
basis (input/output mix, cached-token treatment, pricing date, currency) and
quality scale externally; this function supplies no cost formula. If selection
requires SLO compliance, gate candidates first, then compute the frontier of
eligible candidates and retain failure evidence separately.

## 6. HAR import workflow and limitations

`extract_llm_traces_from_har(har_data)` consumes a decoded local HAR object with
`log.entries`. It returns summaries in entry order and never fetches URLs.
Malformed top-level structures return `[]`; non-object entries and unsupported
hosts are skipped. Matching is primarily by host, so matching entries may be
non-generation requests, nonstreaming responses, or failures. Filter explicitly
by method, status, model, endpoint, and workload before benchmark aggregation.

Recognized provider labels include OpenAI (including Azure OpenAI), Anthropic,
Groq, Gemini (including Gemini paths on Vertex AI hosts), and Cohere. Model is
read from JSON `request.postData.text.model`, with a Gemini `/models/...` URL
fallback. Streaming is inferred from `text/event-stream` MIME type, a JSON
`stream` value of true, or a Gemini `streamGenerateContent` URL. Inference does
not prove successful delivery of content.

Each summary contains `provider`, `url`, uppercase `method`, integer-or-null
`status`, `model`, `is_streaming`, `started_at`, `wait_ms`, `receive_ms`,
`ttft_ms`, `total_ms`, and `timings_ms`. `started_at` is retained as a string,
without timestamp validation. Missing/unparseable model metadata becomes null.

Timing normalization converts missing, negative (including HAR's -1 sentinel),
boolean, nonnumeric, and nonfinite timings to 0. `timings_ms` contains `blocked`,
`dns`, `connect`, `send`, `wait`, `receive`, and `ssl`. A finite nonnegative
`entry.time` takes precedence for total duration. Otherwise, total is the sum
of normalized timing fields excluding `ssl`, which is already included in
`connect`. Preserve original availability information: normalized zero cannot
distinguish a genuine zero from a missing/invalid value.

The importer sets `ttft_ms = wait_ms`. This is a HAR wait/first-response proxy,
not measured time from request start to the first generated token. HAR summaries
have no token arrival timestamps or output-token counts. They cannot supply
ITL, P99 ITL, or token throughput and cannot be passed directly to `StreamTrace`
or treated as a complete SLO metric set. Do not fabricate token timings from
`receive_ms` or fill missing metrics with zero.

For an existing, locally supplied sanitized HAR, run:

```sh
python3 - capture.har <<'PY'
import json
import sys
from pathlib import Path
from llm_latency_radar.har_importer import extract_llm_traces_from_har

har = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
for row in extract_llm_traces_from_har(har):
    # Print timing metadata only; importer output also retains request URLs.
    print(json.dumps({key: row[key] for key in (
        'provider', 'model', 'method', 'status', 'is_streaming',
        'wait_ms', 'receive_ms', 'total_ms'
    )}))
PY
```

Use an already available file; this workflow does not require creating a new
browser capture. HAR files can contain credentials, query parameters, prompts,
and response bodies. Remove secrets and sensitive content before sharing input
or results. The importer does not redact retained URLs automatically.

## 7. Acceptance and interpretation checklist

- Replay a fixed provider/seed/run/token configuration and compare results using
  the same runtime. Label all simulated output as synthetic.
- Verify percentile interpolation on a known trace: start 0, arrivals
  `[100, 120, 150]`, count 3 gives TTFT 100 ms, gaps `[20, 30]`, P95 jitter
  29.5 ms, P99 ITL 29.9 ms, duration 150 ms, and throughput 20 tokens/sec.
- Verify empty streams count as per-run TTFT misses, and refuse performance
  claims when required timing samples are absent.
- Verify inclusive SLO boundaries, missing-metric failures, and CI status codes.
  Keep the canonical metric meanings and the selected pooling method explicit.
- Verify Pareto dominance, retained ties, and preserved input order against
  fictional candidates before using measured cost/quality data.
- Verify HAR filtering and timing fallbacks, keeping wait proxies separate from
  content-timed results. Do not infer token metrics from aggregate HAR timings.
- Retain raw sanitized evidence, grouping/exclusion rules, sample counts, policy,
  metric definitions, and runtime metadata with any published comparison.

Relevant implementation: `stats.py`, `simulator.py`, `sse_parser.py`, `cli.py`,
`exporters.py`, `slo_gate.py`, `cost_latency_pareto.py`, and `har_importer.py`
under `llm_latency_radar/`. This document specifies their existing behavior and
benchmark interpretation; it does not change their algorithms.

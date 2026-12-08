# Security Policy

## Supported Versions

The live `llm-latency-radar` package is published on [PyPI](https://pypi.org/project/llm-latency-radar/) (current release `0.3.0`, MIT License).

| Version | Supported |
| ------- | --------- |
| 0.3.x   | Yes       |
| < 0.3   | No        |

## Reporting a Vulnerability

Please **do not** open a public issue for security vulnerabilities, credential-leak vectors, or parser bypasses.

- **Preferred (planned):** Private report via GitHub Security Advisories at `https://github.com/andrejpimenov122-lab/llm-latency-radar/security/advisories/new` (planned, published after the owner pushes the repository).
- **Fallback email:** `andreyy.2200223@gmail.com`
- **What to include:** Affected version, module or file (`index.html`, `har_importer.py`, `sse_parser.py`, `slo_gate.py`, etc.), a minimal reproducible input (sanitized HAR/SSE/JSON snippet), and expected vs. actual behavior.
- **Response targets:** We aim to acknowledge reports within **72 hours** and target a **14-day** coordinated disclosure timeline.

## Scope

In scope for `llm-latency-radar`:

- **Python package (`llm_latency_radar/`):**
  - Core v0.3.0 modules: `__init__.py`, `cli.py`, `stats.py`, `simulator.py`, `sse_parser.py`, `slo_gate.py`, `exporters.py`, `cost_latency_pareto.py`, and `har_importer.py`.
  - Unreleased `0.4.0` candidate modules present in the repository: `region_matrix.py` and `stall_detector.py`.
- **Browser UI & deployment config:** `index.html` and `vercel.json`.

Out of scope:

- Third-party LLM provider APIs, user-hosted endpoints, and Vercel platform infrastructure.
- Synthetic simulation profiles (`simulator.py`), which are illustrative offline fixtures rather than live network clients.

## Threat Model

`llm-latency-radar` is an offline Python latency profiler and a static client-side browser profiler (`index.html`):

- **Browser-side API key handling (`index.html`):** The browser UI states that Bearer API keys stay 100% in browser memory with zero server storage. Any XSS or malicious browser extension running in the same origin could access in-memory credentials.
- **Unsanitized HAR 1.2 captures (`har_importer.py`):** `extract_llm_traces_from_har` parses local HAR JSON and retains request URLs without automatic redaction. As documented in `docs/BENCHMARK_SPEC_V030.md`, HAR files may contain credentials, query parameters, prompts, and response bodies; sharing unsanitized inputs or exporter outputs can leak secrets.
- **Untrusted SSE, JSON, and export inputs (`sse_parser.py`, `slo_gate.py`, `exporters.py`):** Malformed SSE lines, non-finite/negative timing values, or untrusted strings rendered to Markdown, CSV, or self-contained SVG (`exporters.py`) could cause parser errors, misleading metrics, or markup/formula injection if unescaped.
- **CI SLO gate integrity (`slo_gate.py`):** Invalid metric types, non-finite values, or aliased metric keys could distort CI gating; `slo_gate.py` is expected to fail closed (exit code `2` on input/policy errors, `1` on SLO violations).
- **Offline Python execution:** The Python CLI and library make no outbound HTTP requests and handle no API credentials, so server-side request forgery (SSRF) does not apply to the Python package.

## Security Practices

- **Zero runtime dependencies:** `pyproject.toml` declares `dependencies = []` (Python `>=3.11` standard library only), minimizing third-party supply-chain exposure.
- **No telemetry or server storage:** The Python modules operate offline with no telemetry (`docs/BENCHMARK_SPEC_V030.md`), and the browser UI uses zero server storage (`README.md`).
- **Artifacts and lockfiles:** No dependency lockfile is used because there are no runtime dependencies; verify release distributions against [PyPI](https://pypi.org/project/llm-latency-radar/).

## Coordinated Disclosure & Credit

We follow Coordinated Vulnerability Disclosure (CVD). Please allow up to **14 days** for a fix and advisory before public disclosure. Reporters who follow this policy will be credited in release notes or advisories unless they request anonymity.

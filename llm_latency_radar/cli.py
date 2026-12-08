"""Command-line interface for LLM Latency Radar."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from . import __version__
from .exporters import export_csv, export_markdown_table, export_svg_chart
from .simulator import PROVIDER_PROFILES, simulate_provider_traces
from .stats import StreamTrace, aggregate_runs

SUPPORTED_FORMATS = ("json", "markdown", "csv", "svg")


def parse_providers(raw_providers: list[str] | str | None) -> list[str]:
    """Normalize comma- or space-separated provider names against PROVIDER_PROFILES."""
    if raw_providers is None:
        return list(PROVIDER_PROFILES)

    tokens_raw = [raw_providers] if isinstance(raw_providers, str) else list(raw_providers)
    resolved: list[str] = []
    seen: set[str] = set()

    for entry in tokens_raw:
        for part in entry.split(","):
            name = part.strip().lower()
            if not name:
                continue
            expanded = list(PROVIDER_PROFILES) if name == "all" else [name]
            for provider in expanded:
                if provider not in PROVIDER_PROFILES:
                    available = ", ".join(PROVIDER_PROFILES)
                    raise ValueError(f"Unknown provider {provider!r}; choose from {available}")
                if provider not in seen:
                    seen.add(provider)
                    resolved.append(provider)

    if not resolved:
        raise ValueError("At least one provider must be specified")
    return resolved


def run_simulation(
    providers: list[str],
    runs: int = 10,
    tokens: int = 64,
    seed: int = 42,
    slo_ttft_ms: float = 500.0,
) -> list[dict[str, Any]]:
    """Simulate streaming traces for each provider and aggregate latency metrics."""
    rows: list[dict[str, Any]] = []
    for provider in providers:
        raw_traces = simulate_provider_traces(
            provider=provider,
            runs=runs,
            output_tokens=tokens,
            seed=seed,
        )
        traces = [StreamTrace(**record) for record in raw_traces]
        summary = aggregate_runs(traces, slo_ttft_ms=slo_ttft_ms)
        model = raw_traces[0]["model"] if raw_traces else PROVIDER_PROFILES[provider]["model"]
        rows.append(
            {
                "provider": provider,
                "model": model,
                **summary,
            }
        )
    return rows


def format_simulation_output(rows: list[dict[str, Any]], output_format: str = "json") -> str:
    """Render aggregated latency rows in JSON, Markdown, CSV, or SVG format."""
    if output_format == "json":
        return json.dumps(rows, indent=2)
    if output_format == "markdown":
        return export_markdown_table(rows)
    if output_format == "csv":
        return export_csv(rows).rstrip("\r\n")
    if output_format == "svg":
        return export_svg_chart(rows, metric_key="ttft_p50_ms")
    raise ValueError(f"Unsupported format {output_format!r}; choose from {', '.join(SUPPORTED_FORMATS)}")


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="llm-latency-radar",
        description="Zero-dependency streaming latency, TTFT, and jitter profiler for LLM providers.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command")

    sim_parser = subparsers.add_parser(
        "simulate",
        help="Run deterministic offline streaming latency simulations across providers",
    )
    sim_parser.add_argument(
        "--providers",
        action="extend",
        nargs="+",
        default=None,
        metavar="PROVIDER",
        help=(
            "Provider name(s) to simulate (comma- or space-separated). "
            f"Choices: {', '.join(PROVIDER_PROFILES)}, or 'all' (default: all)."
        ),
    )
    sim_parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help="Number of simulated streaming runs per provider (default: 10).",
    )
    sim_parser.add_argument(
        "--tokens",
        type=int,
        default=64,
        help="Number of generated output tokens per run (default: 64).",
    )
    sim_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    sim_parser.add_argument(
        "--format",
        choices=SUPPORTED_FORMATS,
        default="json",
        help="Output format: json, markdown, csv, or svg (default: json).",
    )

    subparsers.add_parser(
        "version",
        help="Print package version and exit",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning a POSIX exit status code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "version":
        print(f"llm-latency-radar {__version__}")
        return 0

    if args.command == "simulate":
        try:
            providers = parse_providers(args.providers)
            rows = run_simulation(
                providers=providers,
                runs=args.runs,
                tokens=args.tokens,
                seed=args.seed,
            )
            rendered = format_simulation_output(rows, output_format=args.format)
        except (ValueError, TypeError) as exc:
            sys.stderr.write(f"llm-latency-radar: error: {exc}\n")
            return 1

        print(rendered)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

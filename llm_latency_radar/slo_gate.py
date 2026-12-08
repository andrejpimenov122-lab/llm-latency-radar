"""SLO regression gate for LLM Latency Radar CI checks."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import asdict, dataclass
import json
import math
import sys
from typing import Any

__all__ = ["SLOPolicy", "evaluate_slo"]

_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "p95_ttft_ms": ("p95_ttft_ms", "ttft_p95_ms", "ttft_ms"),
    "p99_itl_ms": ("p99_itl_ms", "itl_p99_ms", "p99_jitter_ms", "p95_jitter_ms"),
    "tokens_per_sec": (
        "tokens_per_sec",
        "tokens_per_second",
        "tokens_per_second_p50",
        "tps",
    ),
}


@dataclass(frozen=True)
class SLOPolicy:
    """Service-level objective thresholds for streaming LLM latency and throughput."""

    max_p95_ttft_ms: float = 600.0
    max_p99_itl_ms: float = 80.0
    min_tokens_per_sec: float = 25.0

    def __post_init__(self) -> None:
        for field_name in ("max_p95_ttft_ms", "max_p99_itl_ms", "min_tokens_per_sec"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{field_name} must be a finite number, got {type(value).__name__}")
            numeric = float(value)
            if not math.isfinite(numeric) or numeric < 0.0:
                raise ValueError(f"{field_name} must be finite and >= 0.0, got {value!r}")
            object.__setattr__(self, field_name, numeric)

    def to_dict(self) -> dict[str, float]:
        """Return policy thresholds as a plain dictionary."""
        return asdict(self)


def _extract_metric(metrics: Mapping[str, Any], canonical_name: str) -> tuple[float | None, str | None, str | None]:
    """Resolve a metric value by canonical name or supported aliases.

    Returns ``(value, source_key, error_reason)``.
    """
    aliases = _METRIC_ALIASES[canonical_name]
    for key in aliases:
        if key not in metrics:
            continue
        raw = metrics[key]
        if raw is None:
            return None, key, f"metric '{key}' is None"
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None, key, f"metric '{key}' must be numeric, got {type(raw).__name__}"
        numeric = float(raw)
        if not math.isfinite(numeric):
            return None, key, f"metric '{key}' must be finite, got {raw!r}"
        return numeric, key, None

    expected = ", ".join(aliases)
    return None, None, f"missing required metric '{canonical_name}' (accepted keys: {expected})"


def _evaluate_single_check(
    *,
    metric_name: str,
    actual: float | None,
    source_key: str | None,
    error_reason: str | None,
    threshold: float,
    operator: str,
) -> dict[str, Any]:
    """Evaluate one SLO threshold check and produce structured diagnostics."""
    if error_reason is not None or actual is None:
        return {
            "metric": metric_name,
            "source_key": source_key,
            "actual": actual,
            "threshold": threshold,
            "operator": operator,
            "passed": False,
            "margin": None,
            "reason": error_reason or f"missing metric '{metric_name}'",
        }

    if operator == "<=":
        passed = actual <= threshold
        margin = round(threshold - actual, 6)
    elif operator == ">=":
        passed = actual >= threshold
        margin = round(actual - threshold, 6)
    else:
        raise ValueError(f"Unsupported operator: {operator!r}")

    reason = (
        f"{metric_name}={actual:.3f} {operator} {threshold:.3f}"
        if passed
        else f"{metric_name}={actual:.3f} failed requirement {operator} {threshold:.3f}"
    )

    return {
        "metric": metric_name,
        "source_key": source_key,
        "actual": actual,
        "threshold": threshold,
        "operator": operator,
        "passed": passed,
        "margin": margin,
        "reason": reason,
    }


def evaluate_slo(metrics: Mapping[str, Any], policy: SLOPolicy | None = None) -> dict[str, Any]:
    """Evaluate latency and throughput metrics against an ``SLOPolicy``.

    Returns a dictionary containing overall pass/fail status, CI ``exit_code``
    (``0`` for pass, ``1`` for fail), per-check breakdown, and violation details.
    """
    if not isinstance(metrics, Mapping):
        raise TypeError(f"metrics must be a mapping, got {type(metrics).__name__}")

    active_policy = SLOPolicy() if policy is None else policy
    if not isinstance(active_policy, SLOPolicy):
        raise TypeError(f"policy must be an SLOPolicy instance, got {type(active_policy).__name__}")

    check_specs = (
        ("p95_ttft_ms", active_policy.max_p95_ttft_ms, "<="),
        ("p99_itl_ms", active_policy.max_p99_itl_ms, "<="),
        ("tokens_per_sec", active_policy.min_tokens_per_sec, ">="),
    )

    checks: dict[str, dict[str, Any]] = {}
    violations: list[dict[str, Any]] = []

    for metric_name, threshold, operator in check_specs:
        actual, source_key, error_reason = _extract_metric(metrics, metric_name)
        result = _evaluate_single_check(
            metric_name=metric_name,
            actual=actual,
            source_key=source_key,
            error_reason=error_reason,
            threshold=threshold,
            operator=operator,
        )
        checks[metric_name] = result
        if not result["passed"]:
            violations.append(
                {
                    "metric": metric_name,
                    "source_key": source_key,
                    "actual": actual,
                    "threshold": threshold,
                    "operator": operator,
                    "message": result["reason"],
                }
            )

    passed = len(violations) == 0
    exit_code = 0 if passed else 1
    status = "pass" if passed else "fail"
    total_checks = len(checks)
    if passed:
        summary = f"SLO PASS: all {total_checks} checks met"
    else:
        failed_names = ", ".join(item["metric"] for item in violations)
        summary = f"SLO FAIL: {len(violations)}/{total_checks} checks failed ({failed_names})"

    return {
        "passed": passed,
        "status": status,
        "exit_code": exit_code,
        "policy": active_policy.to_dict(),
        "checks": checks,
        "violations": violations,
        "summary": summary,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m llm_latency_radar.slo_gate",
        description="Evaluate streaming LLM latency metrics JSON against an SLO policy.",
    )
    parser.add_argument(
        "metrics_file",
        nargs="?",
        default="-",
        help="Path to JSON metrics file, or '-' to read from stdin (default: -).",
    )
    parser.add_argument(
        "--max-p95-ttft-ms",
        type=float,
        default=600.0,
        help="Maximum allowed P95 TTFT in milliseconds (default: 600.0).",
    )
    parser.add_argument(
        "--max-p99-itl-ms",
        type=float,
        default=80.0,
        help="Maximum allowed P99 inter-token latency in milliseconds (default: 80.0).",
    )
    parser.add_argument(
        "--min-tokens-per-sec",
        type=float,
        default=25.0,
        help="Minimum allowed output throughput in tokens/sec (default: 25.0).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning the evaluated SLO CI exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        raw_text = (
            sys.stdin.read()
            if args.metrics_file == "-"
            else open(args.metrics_file, encoding="utf-8").read()
        )
        metrics = json.loads(raw_text)
        policy = SLOPolicy(
            max_p95_ttft_ms=args.max_p95_ttft_ms,
            max_p99_itl_ms=args.max_p99_itl_ms,
            min_tokens_per_sec=args.min_tokens_per_sec,
        )
        report = evaluate_slo(metrics, policy)
    except (OSError, ValueError, TypeError) as exc:
        sys.stderr.write(f"slo_gate: error: {exc}\n")
        return 2

    print(json.dumps(report, indent=2))
    return int(report["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())

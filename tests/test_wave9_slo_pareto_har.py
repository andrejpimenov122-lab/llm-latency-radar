"""Deterministic offline unit tests for Wave 9: SLO gate, Pareto frontier, and HAR importer."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from llm_latency_radar.cost_latency_pareto import compute_pareto_frontier
from llm_latency_radar.har_importer import extract_llm_traces_from_har
from llm_latency_radar.slo_gate import SLOPolicy, evaluate_slo, main as slo_gate_main


# ---------------------------------------------------------------------------
# slo_gate.py tests
# ---------------------------------------------------------------------------


def test_slo_policy_defaults_and_validation() -> None:
    policy = SLOPolicy()
    assert policy.to_dict() == {
        "max_p95_ttft_ms": 600.0,
        "max_p99_itl_ms": 80.0,
        "min_tokens_per_sec": 25.0,
    }

    int_policy = SLOPolicy(max_p95_ttft_ms=500, max_p99_itl_ms=50, min_tokens_per_sec=40)
    assert isinstance(int_policy.max_p95_ttft_ms, float)
    assert int_policy.max_p95_ttft_ms == 500.0

    with pytest.raises(TypeError):
        SLOPolicy(max_p95_ttft_ms=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SLOPolicy(min_tokens_per_sec="25")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SLOPolicy(max_p99_itl_ms=-1.0)
    with pytest.raises(ValueError):
        SLOPolicy(max_p95_ttft_ms=math.nan)
    with pytest.raises(ValueError):
        SLOPolicy(min_tokens_per_sec=math.inf)


def test_evaluate_slo_pass_and_exact_boundaries() -> None:
    policy = SLOPolicy(max_p95_ttft_ms=600.0, max_p99_itl_ms=80.0, min_tokens_per_sec=25.0)
    metrics = {
        "p95_ttft_ms": 600.0,
        "p99_itl_ms": 80.0,
        "tokens_per_sec": 25.0,
    }
    report = evaluate_slo(metrics, policy)

    assert report["passed"] is True
    assert report["status"] == "pass"
    assert report["exit_code"] == 0
    assert report["violations"] == []
    assert report["summary"] == "SLO PASS: all 3 checks met"
    assert report["policy"] == policy.to_dict()
    for name in ("p95_ttft_ms", "p99_itl_ms", "tokens_per_sec"):
        assert report["checks"][name]["passed"] is True
        assert report["checks"][name]["margin"] == 0.0
        assert report["checks"][name]["source_key"] == name


def test_evaluate_slo_resolves_metric_aliases() -> None:
    metrics = {
        "ttft_p95_ms": 420.5,
        "p99_jitter_ms": 45.0,
        "tokens_per_second_p50": 62.5,
    }
    report = evaluate_slo(metrics)

    assert report["passed"] is True
    assert report["exit_code"] == 0
    assert report["checks"]["p95_ttft_ms"]["source_key"] == "ttft_p95_ms"
    assert report["checks"]["p95_ttft_ms"]["margin"] == 179.5
    assert report["checks"]["p99_itl_ms"]["source_key"] == "p99_jitter_ms"
    assert report["checks"]["p99_itl_ms"]["margin"] == 35.0
    assert report["checks"]["tokens_per_sec"]["source_key"] == "tokens_per_second_p50"
    assert report["checks"]["tokens_per_sec"]["margin"] == 37.5


def test_evaluate_slo_violations_and_invalid_metric_values() -> None:
    metrics = {
        "p95_ttft_ms": 750.0,
        "p99_itl_ms": None,
        "tps": False,
    }
    report = evaluate_slo(metrics)

    assert report["passed"] is False
    assert report["status"] == "fail"
    assert report["exit_code"] == 1
    assert len(report["violations"]) == 3
    assert "p95_ttft_ms" in report["summary"]
    assert "p99_itl_ms" in report["summary"]
    assert "tokens_per_sec" in report["summary"]
    assert report["checks"]["p95_ttft_ms"]["margin"] == -150.0
    assert report["checks"]["p99_itl_ms"]["reason"] == "metric 'p99_itl_ms' is None"
    assert "must be numeric" in report["checks"]["tokens_per_sec"]["reason"]

    # Missing metrics and non-finite numbers also fail cleanly.
    missing_report = evaluate_slo({"p95_ttft_ms": math.nan})
    assert missing_report["passed"] is False
    assert "must be finite" in missing_report["checks"]["p95_ttft_ms"]["reason"]
    assert "missing required metric" in missing_report["checks"]["p99_itl_ms"]["reason"]

    with pytest.raises(TypeError):
        evaluate_slo(["not", "a", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        evaluate_slo({}, policy="not-a-policy")  # type: ignore[arg-type]


def test_slo_gate_cli_main_pass_fail_and_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pass_file = tmp_path / "pass.json"
    pass_file.write_text(
        json.dumps({"p95_ttft_ms": 300.0, "p99_itl_ms": 40.0, "tokens_per_sec": 50.0}),
        encoding="utf-8",
    )
    rc_pass = slo_gate_main([str(pass_file)])
    out_pass = capsys.readouterr()
    assert rc_pass == 0
    parsed_pass = json.loads(out_pass.out)
    assert parsed_pass["passed"] is True

    rc_fail = slo_gate_main([str(pass_file), "--max-p95-ttft-ms", "200"])
    out_fail = capsys.readouterr()
    assert rc_fail == 1
    parsed_fail = json.loads(out_fail.out)
    assert parsed_fail["passed"] is False
    assert parsed_fail["violations"][0]["metric"] == "p95_ttft_ms"

    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    rc_err = slo_gate_main([str(bad_file)])
    out_err = capsys.readouterr()
    assert rc_err == 2
    assert "slo_gate: error:" in out_err.err


# ---------------------------------------------------------------------------
# cost_latency_pareto.py tests
# ---------------------------------------------------------------------------


def test_pareto_frontier_empty_and_single_candidate() -> None:
    assert compute_pareto_frontier([]) == []

    only = {"name": "solo", "cost_per_1m_usd": 1.5, "p50_ttft_ms": 200.0, "quality_score": 0.85}
    result = compute_pareto_frontier([only])
    assert result == [only]
    assert result[0] is only


def test_pareto_frontier_filters_dominated_and_preserves_order() -> None:
    cheap = {"name": "cheap", "cost_per_1m_usd": 0.5, "p50_ttft_ms": 400.0, "quality_score": 0.70}
    dominated = {
        "name": "dominated",
        "cost_per_1m_usd": 2.0,
        "p50_ttft_ms": 350.0,
        "quality_score": 0.75,
    }
    balanced = {
        "name": "balanced",
        "cost_per_1m_usd": 1.5,
        "p50_ttft_ms": 250.0,
        "quality_score": 0.85,
    }
    flagship = {
        "name": "flagship",
        "cost_per_1m_usd": 5.0,
        "p50_ttft_ms": 300.0,
        "quality_score": 0.95,
    }
    fast = {"name": "fast", "cost_per_1m_usd": 3.0, "p50_ttft_ms": 120.0, "quality_score": 0.80}

    frontier = compute_pareto_frontier([cheap, dominated, balanced, flagship, fast])
    assert [m["name"] for m in frontier] == ["cheap", "balanced", "flagship", "fast"]
    assert frontier[0] is cheap
    assert frontier[1] is balanced


def test_pareto_frontier_retains_identical_nondominated_ties() -> None:
    a = {"name": "model-a", "cost_per_1m_usd": 1.0, "p50_ttft_ms": 150.0, "quality_score": 0.9}
    b = {"name": "model-b", "cost_per_1m_usd": 1.0, "p50_ttft_ms": 150.0, "quality_score": 0.9}
    worse = {"name": "worse", "cost_per_1m_usd": 1.0, "p50_ttft_ms": 151.0, "quality_score": 0.9}

    frontier = compute_pareto_frontier([a, worse, b])
    assert [m["name"] for m in frontier] == ["model-a", "model-b"]


def test_pareto_frontier_strict_dominance_per_axis() -> None:
    base = {"name": "base", "cost_per_1m_usd": 2.0, "p50_ttft_ms": 200.0, "quality_score": 0.8}
    cheaper = {"name": "cheaper", "cost_per_1m_usd": 1.9, "p50_ttft_ms": 200.0, "quality_score": 0.8}
    faster = {"name": "faster", "cost_per_1m_usd": 2.0, "p50_ttft_ms": 199.0, "quality_score": 0.8}
    smarter = {"name": "smarter", "cost_per_1m_usd": 2.0, "p50_ttft_ms": 200.0, "quality_score": 0.81}

    assert [m["name"] for m in compute_pareto_frontier([base, cheaper])] == ["cheaper"]
    assert [m["name"] for m in compute_pareto_frontier([base, faster])] == ["faster"]
    assert [m["name"] for m in compute_pareto_frontier([base, smarter])] == ["smarter"]


def test_pareto_frontier_missing_required_key_raises() -> None:
    with pytest.raises(KeyError):
        compute_pareto_frontier([{"cost_per_1m_usd": 1.0, "p50_ttft_ms": 100.0}])


# ---------------------------------------------------------------------------
# har_importer.py tests
# ---------------------------------------------------------------------------


def _make_har_entry(
    url: str,
    *,
    method: str = "POST",
    status: int | bool | None = 200,
    post_text: str | None = None,
    mime_type: str = "application/json",
    timings: dict | None = None,
    total_time: float | int | None = None,
    started: str | None = "2026-11-22T00:00:00.000Z",
) -> dict:
    request: dict = {"method": method, "url": url}
    if post_text is not None:
        request["postData"] = {"text": post_text}
    entry: dict = {
        "request": request,
        "response": {"status": status, "content": {"mimeType": mime_type}},
        "timings": timings if timings is not None else {"wait": 120.0, "receive": 300.0},
    }
    if total_time is not None:
        entry["time"] = total_time
    if started is not None:
        entry["startedDateTime"] = started
    return entry


def test_har_importer_extracts_all_supported_providers_and_ignores_others() -> None:
    har = {
        "log": {
            "version": "1.2",
            "entries": [
                _make_har_entry("https://api.openai.com/v1/chat/completions"),
                _make_har_entry("https://my-res.openai.azure.com/openai/deployments/gpt4/chat/completions"),
                _make_har_entry("https://api.anthropic.com/v1/messages"),
                _make_har_entry("https://api.groq.com/openai/v1/chat/completions"),
                _make_har_entry(
                    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"
                ),
                _make_har_entry(
                    "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/publishers/google/models/gemini-2.5-flash:streamGenerateContent"
                ),
                _make_har_entry("https://api.cohere.ai/v1/chat"),
                # Non-LLM / unsupported hosts that must be filtered out:
                _make_har_entry("https://example.com/v1/chat/completions"),
                _make_har_entry(
                    "https://us-central1-aiplatform.googleapis.com/v1/projects/p/models/text-bison:predict"
                ),
            ],
        }
    }

    traces = extract_llm_traces_from_har(har)
    assert [t["provider"] for t in traces] == [
        "openai",
        "openai",
        "anthropic",
        "groq",
        "gemini",
        "gemini",
        "cohere",
    ]


def test_har_importer_model_extraction_and_streaming_detection() -> None:
    har = {
        "log": {
            "entries": [
                _make_har_entry(
                    "https://api.openai.com/v1/chat/completions",
                    post_text=json.dumps({"model": " gpt-4o-mini ", "stream": True}),
                    mime_type="application/json",
                ),
                _make_har_entry(
                    "https://api.anthropic.com/v1/messages",
                    post_text=json.dumps({"model": "claude-3-5-sonnet", "stream": False}),
                    mime_type="text/event-stream; charset=utf-8",
                ),
                _make_har_entry(
                    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse",
                    post_text="{}",
                    mime_type="application/json",
                ),
                _make_har_entry(
                    "https://api.cohere.com/v2/chat",
                    post_text=json.dumps({"model": "command-r", "stream": False}),
                    mime_type="application/json",
                ),
            ]
        }
    }

    traces = extract_llm_traces_from_har(har)
    assert len(traces) == 4

    assert traces[0]["model"] == "gpt-4o-mini"
    assert traces[0]["is_streaming"] is True

    assert traces[1]["model"] == "claude-3-5-sonnet"
    assert traces[1]["is_streaming"] is True

    assert traces[2]["model"] == "gemini-2.5-flash"
    assert traces[2]["is_streaming"] is True

    assert traces[3]["model"] == "command-r"
    assert traces[3]["is_streaming"] is False


def test_har_importer_timings_normalization_and_total_fallback() -> None:
    har = {
        "log": {
            "entries": [
                # Explicit valid entry["time"] takes precedence over sum of timings.
                _make_har_entry(
                    "https://api.openai.com/v1/chat/completions",
                    timings={
                        "blocked": -1,
                        "dns": 10.0,
                        "connect": 25.0,
                        "ssl": 15.0,
                        "send": 2.0,
                        "wait": 180.5,
                        "receive": 410.25,
                    },
                    total_time=650.0,
                ),
                # Missing/negative entry["time"] falls back to sum of _TIMING_KEYS excluding ssl.
                _make_har_entry(
                    "https://api.anthropic.com/v1/messages",
                    timings={
                        "blocked": -1,
                        "dns": math.nan,
                        "connect": 30.0,
                        "ssl": 20.0,
                        "send": True,
                        "wait": 100.0,
                        "receive": 200.0,
                    },
                    total_time=-1,
                ),
            ]
        }
    }

    traces = extract_llm_traces_from_har(har)
    assert len(traces) == 2

    first = traces[0]
    assert first["wait_ms"] == 180.5
    assert first["ttft_ms"] == 180.5
    assert first["receive_ms"] == 410.25
    assert first["total_ms"] == 650.0
    assert first["timings_ms"]["blocked"] == 0.0
    assert first["timings_ms"]["ssl"] == 15.0

    second = traces[1]
    assert second["timings_ms"]["dns"] == 0.0
    assert second["timings_ms"]["send"] == 0.0
    assert second["timings_ms"]["ssl"] == 20.0
    # connect (30) + wait (100) + receive (200) = 330.0 (ssl excluded per HAR 1.2)
    assert second["total_ms"] == 330.0
    assert second["ttft_ms"] == 100.0


def test_har_importer_malformed_inputs_handled_safely() -> None:
    assert extract_llm_traces_from_har("not-a-dict") == []  # type: ignore[arg-type]
    assert extract_llm_traces_from_har({}) == []
    assert extract_llm_traces_from_har({"log": "not-a-dict"}) == []
    assert extract_llm_traces_from_har({"log": {"entries": "not-a-list"}}) == []

    har = {
        "log": {
            "entries": [
                "not-a-dict",
                {"request": "not-a-dict"},
                {"request": {"url": 12345}},
                _make_har_entry(
                    "https://api.groq.com/openai/v1/chat/completions",
                    method="post",
                    status=True,
                    post_text="{broken-json",
                    started="",
                ),
            ]
        }
    }

    traces = extract_llm_traces_from_har(har)
    assert len(traces) == 1
    trace = traces[0]
    assert trace["provider"] == "groq"
    assert trace["method"] == "POST"
    assert trace["status"] is None
    assert trace["model"] is None
    assert trace["started_at"] is None

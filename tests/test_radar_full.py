"""Comprehensive deterministic offline unit tests for llm_latency_radar."""

from __future__ import annotations

import csv
import io
import json
import random
import xml.etree.ElementTree as ET

import pytest

from llm_latency_radar import __version__
from llm_latency_radar.cli import (
    format_simulation_output,
    main,
    parse_providers,
    run_simulation,
)
from llm_latency_radar.exporters import (
    export_csv,
    export_markdown_table,
    export_svg_chart,
)
from llm_latency_radar.simulator import PROVIDER_PROFILES, simulate_provider_traces
from llm_latency_radar.sse_parser import SUPPORTED_PROVIDERS, parse_sse_events
from llm_latency_radar.stats import (
    StreamTrace,
    aggregate_runs,
    compute_trace_metrics,
    percentile,
)


# ---------------------------------------------------------------------------
# stats.py tests
# ---------------------------------------------------------------------------


def test_percentile_interpolation_and_boundaries():
    assert percentile([], 50) == 0.0
    assert percentile([42.0], 99) == 42.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 0) == 10.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 100) == 40.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == pytest.approx(25.0)
    assert percentile([40.0, 10.0, 30.0, 20.0], 25) == pytest.approx(17.5)

    with pytest.raises(ValueError, match="between 0 and 100"):
        percentile([1.0, 2.0], -0.1)
    with pytest.raises(ValueError, match="between 0 and 100"):
        percentile([1.0, 2.0], 100.1)


def test_compute_trace_metrics_normal_and_edge_cases():
    trace = StreamTrace(
        provider="openai",
        model="gpt-4o",
        request_start_ms=1000.0,
        token_timestamps_ms=[1200.0, 1220.0, 1250.0, 1300.0],
    )
    metrics = compute_trace_metrics(trace)
    assert metrics["provider"] == "openai"
    assert metrics["model"] == "gpt-4o"
    assert metrics["token_count"] == 4
    assert metrics["ttft_ms"] == pytest.approx(200.0)
    assert metrics["duration_ms"] == pytest.approx(300.0)
    # gaps: [20.0, 30.0, 50.0]; 95th percentile rank = 2 * 0.95 = 1.9 -> 30 + 0.9*20 = 48.0
    assert metrics["p95_jitter_ms"] == pytest.approx(48.0)
    assert metrics["tokens_per_second"] == pytest.approx(4 * 1000 / 300.0)

    # Single token: zero duration -> 0 throughput, empty gaps -> 0 jitter
    single = StreamTrace(
        provider="groq",
        model="llama",
        request_start_ms=100.0,
        token_timestamps_ms=[100.0],
    )
    single_metrics = compute_trace_metrics(single)
    assert single_metrics["ttft_ms"] == pytest.approx(0.0)
    assert single_metrics["duration_ms"] == pytest.approx(0.0)
    assert single_metrics["p95_jitter_ms"] == 0.0
    assert single_metrics["tokens_per_second"] == 0.0

    # Empty stream
    empty = StreamTrace(
        provider="cohere",
        model="command",
        request_start_ms=500.0,
        token_timestamps_ms=[],
    )
    empty_metrics = compute_trace_metrics(empty)
    assert empty_metrics["token_count"] == 0
    assert empty_metrics["ttft_ms"] is None
    assert empty_metrics["duration_ms"] == 0.0
    assert empty_metrics["tokens_per_second"] == 0.0


def test_aggregate_runs_counts_empty_streams_as_slo_misses():
    traces = [
        StreamTrace("openai", "m", 0.0, [100.0, 120.0]),
        StreamTrace("openai", "m", 0.0, [600.0, 620.0]),
        StreamTrace("openai", "m", 0.0, []),
    ]
    summary = aggregate_runs(traces, slo_ttft_ms=500.0)
    assert summary["run_count"] == 3
    assert summary["slo_met_count"] == 1
    assert summary["slo_pass_rate"] == pytest.approx(1 / 3)
    assert summary["ttft_p50_ms"] == pytest.approx(350.0)

    empty_summary = aggregate_runs([], slo_ttft_ms=500.0)
    assert empty_summary["run_count"] == 0
    assert empty_summary["slo_met_count"] == 0
    assert empty_summary["slo_pass_rate"] == 0.0


# ---------------------------------------------------------------------------
# sse_parser.py tests
# ---------------------------------------------------------------------------


def test_parse_sse_events_openai_and_groq():
    raw_lines = [
        (10.0, ": keep-alive"),
        (11.0, ""),
        (12.0, 'data: {"choices": [{"delta": {"content": "Hello"}}]}'),
        (25.0, 'data: {"choices": [{"text": " world"}]}'),
        (40.0, 'data: {"type": "response.output_text.delta", "delta": "!"}'),
        (50.0, "data: [DONE]"),
    ]
    for provider in ("openai", "groq", " OpenAI "):
        parsed = parse_sse_events(raw_lines, provider=provider)
        assert parsed["text"] == "Hello world!"
        assert parsed["chunk_timestamps_ms"] == [12.0, 25.0, 40.0]
        assert parsed["chunk_count"] == 3


def test_parse_sse_events_anthropic_gemini_cohere():
    anthropic_lines = [
        (100.0, 'data: {"type": "message_start"}'),
        (120.0, 'data: {"type": "content_block_delta", "delta": {"text": "Hi "}}'),
        (140.0, 'data: {"type": "completion", "completion": "there"}'),
    ]
    anth = parse_sse_events(anthropic_lines, provider="anthropic")
    assert anth == {
        "text": "Hi there",
        "chunk_timestamps_ms": [120.0, 140.0],
        "chunk_count": 2,
    }

    gemini_lines = [
        (50.0, 'data: {"candidates": [{"content": {"parts": [{"text": "Gem"}, {"text": "ini"}]}}]}'),
        (60.0, 'data: {"candidates": [{}]}'),
    ]
    gem = parse_sse_events(gemini_lines, provider="gemini")
    assert gem == {
        "text": "Gemini",
        "chunk_timestamps_ms": [50.0],
        "chunk_count": 1,
    }

    cohere_lines = [
        (10.0, '{"delta": {"message": {"content": {"text": "Co"}}}}'),
        (20.0, 'data: {"delta": {"text": "here"}}'),
        (30.0, 'data: {"text": "!"}'),
        (40.0, 'data: {"event_type": "stream-end", "text": "ignored"}'),
        (50.0, 'data: {"type": "message-end", "text": "ignored"}'),
    ]
    coh = parse_sse_events(cohere_lines, provider="cohere")
    assert coh == {
        "text": "Cohere!",
        "chunk_timestamps_ms": [10.0, 20.0, 30.0],
        "chunk_count": 3,
    }


def test_parse_sse_events_ignores_malformed_json_and_rejects_unknown_provider():
    raw_lines = [
        (1.0, "event: ping"),
        (2.0, "data: {not-valid-json"),
        (3.0, "data: [1, 2, 3]"),
        (4.0, 'data: {"choices": [{"delta": {"content": "ok"}}]}'),
    ]
    parsed = parse_sse_events(raw_lines, provider="openai")
    assert parsed["text"] == "ok"
    assert parsed["chunk_count"] == 1

    with pytest.raises(ValueError, match="Unsupported provider"):
        parse_sse_events(raw_lines, provider="unknown-llm")
    assert {"openai", "groq", "anthropic", "gemini", "cohere"} <= SUPPORTED_PROVIDERS


# ---------------------------------------------------------------------------
# simulator.py tests
# ---------------------------------------------------------------------------


def test_simulator_determinism_and_global_rng_isolation():
    random.seed(999)
    expected_next = random.random()

    random.seed(999)
    run_a = simulate_provider_traces("openai", runs=4, output_tokens=12, seed=42)
    actual_next = random.random()
    assert actual_next == expected_next

    run_b = simulate_provider_traces("openai", runs=4, output_tokens=12, seed=42)
    run_c = simulate_provider_traces("openai", runs=4, output_tokens=12, seed=43)
    assert run_a == run_b
    assert run_a != run_c

    for record in run_a:
        assert record["request_start_ms"] == 0.0
        assert record["token_count"] == 12
        ts = record["token_timestamps_ms"]
        assert len(ts) == 12
        assert all(ts[i] < ts[i + 1] for i in range(len(ts) - 1))
        trace = StreamTrace(**record)
        assert compute_trace_metrics(trace)["token_count"] == 12


def test_simulator_zero_counts_and_validation_errors():
    assert simulate_provider_traces("groq", runs=0, output_tokens=10) == []

    zero_toks = simulate_provider_traces("groq", runs=2, output_tokens=0)
    assert len(zero_toks) == 2
    assert all(r["token_timestamps_ms"] == [] and r["token_count"] == 0 for r in zero_toks)

    with pytest.raises(ValueError, match="Unknown provider"):
        simulate_provider_traces("nonexistent")
    with pytest.raises(TypeError, match="provider must be a string"):
        simulate_provider_traces(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="runs must be an integer"):
        simulate_provider_traces("openai", runs=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="seed must be an integer"):
        simulate_provider_traces("openai", seed=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative"):
        simulate_provider_traces("openai", runs=-1)
    with pytest.raises(ValueError, match="non-negative"):
        simulate_provider_traces("openai", output_tokens=-5)


# ---------------------------------------------------------------------------
# exporters.py tests
# ---------------------------------------------------------------------------


def test_export_markdown_table_escaping_and_empty():
    assert export_markdown_table([]) == ""
    assert export_markdown_table([{}]) == ""

    rows = [
        {"provider": "openai", "note": "a | b\nnext", "extra": None},
        {"provider": "groq", "note": "fast\r\nline", "score": 99.5},
    ]
    md = export_markdown_table(rows)
    lines = md.splitlines()
    assert len(lines) == 4
    assert lines[0] == "| provider | note | extra | score |"
    assert lines[1] == "| --- | --- | --- | --- |"
    assert lines[2] == "| openai | a \\| b next |  |  |"
    assert lines[3] == "| groq | fast line |  | 99.5 |"


def test_export_csv_normal_and_empty():
    assert export_csv([]) == ""
    assert export_csv([{}]) == ""

    rows = [
        {"provider": "openai", "ttft_p50_ms": 250.5, "note": 'a, "b"'},
        {"provider": "anthropic", "ttft_p50_ms": None},
    ]
    csv_text = export_csv(rows)
    parsed = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(parsed) == 2
    assert parsed[0] == {"provider": "openai", "ttft_p50_ms": "250.5", "note": 'a, "b"'}
    assert parsed[1] == {"provider": "anthropic", "ttft_p50_ms": "", "note": ""}


def test_export_svg_chart_valid_xml_and_xss_escaping():
    rows = [
        {
            "label": '<script>alert("xss")</script> & very long provider label exceeding limit',
            "ttft_p50_ms": 123.456,
        },
        {"provider": "groq", "model": "llama", "ttft_p50_ms": 0.0},
        {"provider": "bad-bool", "ttft_p50_ms": True},
        {"provider": "bad-nan", "ttft_p50_ms": float("nan")},
    ]
    svg = export_svg_chart(
        rows,
        metric_key="ttft_p50_ms",
        title='Latency <Report> & "Quotes"',
    )
    assert "<script>" not in svg
    assert "&lt;script&gt;" in svg
    assert "..." in svg

    root = ET.fromstring(svg)
    assert root.tag == "{http://www.w3.org/2000/svg}svg"

    # Empty / non-numeric fallback SVG must also be valid XML
    empty_svg = export_svg_chart([{"provider": "x", "ttft_p50_ms": None}], metric_key="ttft_p50_ms")
    empty_root = ET.fromstring(empty_svg)
    assert empty_root.tag == "{http://www.w3.org/2000/svg}svg"
    assert "No numeric data" in empty_svg


# ---------------------------------------------------------------------------
# cli.py tests
# ---------------------------------------------------------------------------


def test_parse_providers_normalization_and_validation():
    assert parse_providers(None) == list(PROVIDER_PROFILES)
    assert parse_providers("openai, groq, openai") == ["openai", "groq"]
    assert parse_providers(["anthropic", "all"]) == [
        "anthropic",
        "openai",
        "google",
        "groq",
        "ollama",
    ]

    with pytest.raises(ValueError, match="Unknown provider"):
        parse_providers("openai,unknown")
    with pytest.raises(ValueError, match="At least one provider"):
        parse_providers(" , ")


def test_cli_main_formats_and_error_handling(capsys):
    # version command
    assert main(["version"]) == 0
    assert f"llm-latency-radar {__version__}" in capsys.readouterr().out

    # simulate json
    assert main(["simulate", "--providers", "openai,groq", "--runs", "3", "--tokens", "8", "--seed", "7", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [row["provider"] for row in payload] == ["openai", "groq"]
    assert all(row["run_count"] == 3 for row in payload)

    # simulate markdown, csv, svg
    for fmt in ("markdown", "csv", "svg"):
        assert main(["simulate", "--providers", "groq", "--runs", "2", "--tokens", "5", "--format", fmt]) == 0
        out = capsys.readouterr().out
        assert out.strip()
        if fmt == "svg":
            ET.fromstring(out)

    # invalid format in helper
    with pytest.raises(ValueError, match="Unsupported format"):
        format_simulation_output([], output_format="xml")

    # negative runs returns exit code 1
    assert main(["simulate", "--providers", "openai", "--runs", "-2"]) == 1
    assert "error:" in capsys.readouterr().err

    # unknown provider returns exit code 1
    assert main(["simulate", "--providers", "bogus"]) == 1
    assert "error:" in capsys.readouterr().err

    # run_simulation direct check
    rows = run_simulation(["google"], runs=2, tokens=4, seed=11)
    assert len(rows) == 1
    assert rows[0]["provider"] == "google"
    assert rows[0]["model"] == PROVIDER_PROFILES["google"]["model"]

"""Deterministic offline tests for regional routing and stream stalls."""

from copy import deepcopy
import math

import pytest

from llm_latency_radar.region_matrix import rank_region_endpoints
from llm_latency_radar.stall_detector import detect_stream_stalls


def test_region_empty():
    assert rank_region_endpoints([]) == []


def test_region_error_penalty_ranking_and_roles():
    rows = rank_region_endpoints([
        {"endpoint": "degraded", "rtt_ms": 10, "error_rate": 0.5},
        {"endpoint": "slow", "rtt_ms": 40},
        {"endpoint": "clean", "rtt_ms": 20},
    ])
    assert [r["endpoint"] for r in rows] == ["clean", "degraded", "slow"]
    assert [r["rank"] for r in rows] == [1, 2, 3]
    assert [r["routing_role"] for r in rows] == ["primary", "failover", "failover"]
    assert [r["effective_score_ms"] for r in rows] == [20, 35, 40]
    assert [r["overhead_delta_ms"] for r in rows] == [0, -10, 20]


def test_region_failover_prefers_cross_region_and_excludes_unhealthy():
    rows = rank_region_endpoints([
        {"region": "eu-west", "endpoint": "primary", "rtt_ms": 10},
        {"region": "europe_north", "endpoint": "local", "rtt_ms": 20},
        {"region": "us-east", "endpoint": "us", "rtt_ms": 30},
        {"region": "ap-south", "endpoint": "apac", "rtt_ms": 40},
        {"region": "us-west", "endpoint": "down", "rtt_ms": 1, "healthy": False},
    ])
    by_name = {r["endpoint"]: r for r in rows}
    assert by_name["primary"]["failover_chain"] == ["us", "apac", "local"]
    assert by_name["primary"]["recommended_failover"] == "us"
    assert by_name["us"]["failover_chain"] == ["primary", "local", "apac"]
    assert by_name["down"]["failover_chain"] == ["primary", "local", "apac", "us"]


def test_region_normalization():
    for region, group in {
        " EU-west ": "EU", "europe": "EU", "na_east": "US",
        "america-south": "US", "us": "US", "apac": "APAC",
        "asia_north": "APAC", "ap-east": "APAC", "africa": "AFRICA",
        "european": "EUROPEAN", " ": "UNKNOWN",
    }.items():
        assert rank_region_endpoints([{"region": region, "rtt_ms": 1}])[0]["region_group"] == group


def test_region_sample_aggregation_and_percentile():
    row = rank_region_endpoints([
        {"endpoint": "a", "rtt_ms": 10, "ttft_ms": 20},
        {"endpoint": "a", "rtt_ms": 30, "ttft_ms": 40, "provider": "first", "success": False},
        {"endpoint": "a", "rtt_ms": 20, "ttft_ms": 30, "provider": "later", "error_rate": 0.2},
    ])[0]
    assert row["sample_count"] == 3
    assert row["provider"] == "first"
    assert row["rtt_ms"] == 20
    assert row["ttft_ms"] == 30
    assert row["total_overhead_ms"] == 50
    assert row["p95_total_overhead_ms"] == 68
    assert row["error_rate"] == 0.4
    assert row["effective_score_ms"] == 150


def test_region_missing_and_partial_metrics():
    row = rank_region_endpoints([
        {"endpoint": "a", "rtt_ms": 10}, {"endpoint": "a", "ttft_ms": 30},
        {"endpoint": "a", "rtt_ms": None, "ttft_ms": None},
    ])[0]
    assert row["rtt_ms"] == 10
    assert row["ttft_ms"] == 30
    assert row["total_overhead_ms"] == 20
    assert row["p95_total_overhead_ms"] == 29
    assert row["sample_count"] == 3
    assert row["healthy"] is True
    missing = rank_region_endpoints([{}])[0]
    assert missing["endpoint"] == "unknown"
    assert missing["total_overhead_ms"] == missing["p95_total_overhead_ms"] == 0
    assert missing["healthy"] is False


def test_region_metric_aliases_strings_and_precedence():
    for alias in ("p50_ttft_ms", "ttft_p50_ms", "model_ttft_ms"):
        row = rank_region_endpoints([{
            "rtt_ms": None, "network_rtt_ms": "2.5", "ttft_ms": None, alias: "7.5",
        }])[0]
        assert row["total_overhead_ms"] == 10
    row = rank_region_endpoints([{
        "rtt_ms": 1, "network_rtt_ms": -1, "ttft_ms": 2, "p50_ttft_ms": -1,
    }])[0]
    assert row["total_overhead_ms"] == 3


def test_region_endpoint_aliases_zero_latency_and_single_endpoint():
    for alias in ("endpoint", "gateway", "url", "name"):
        row = rank_region_endpoints([{"region": " eu ", alias: " target ", "rtt_ms": 0}])[0]
        assert row["endpoint"] == "target"
        assert row["region"] == "eu"
        assert row["healthy"] is True
        assert row["effective_score_ms"] == 0
        assert row["failover_chain"] == []
        assert row["recommended_failover"] is None
    assert rank_region_endpoints([{"region": "eu", "rtt_ms": 0}])[0]["endpoint"] == "eu"


def test_region_all_unhealthy_and_explicit_failure_overrides_good_sample():
    rows = rank_region_endpoints([
        {"endpoint": "explicit", "rtt_ms": 1},
        {"endpoint": "explicit", "rtt_ms": 1, "healthy": False},
        {"endpoint": "failed", "rtt_ms": 2, "success": False},
        {"endpoint": "missing"},
    ])
    assert [r["endpoint"] for r in rows] == ["missing", "explicit", "failed"]
    for row in rows:
        assert row["healthy"] is False
        assert row["routing_role"] == "quarantined"
        assert math.isinf(row["effective_score_ms"])
        assert row["overhead_delta_ms"] is None
        assert row["failover_chain"] == []
        assert row["recommended_failover"] is None


def test_region_score_ties_use_overhead_rtt_and_endpoint():
    rows = rank_region_endpoints([
        {"endpoint": "z", "rtt_ms": 10, "ttft_ms": 20},
        {"endpoint": "a", "rtt_ms": 10, "ttft_ms": 20},
        {"endpoint": "low-rtt", "rtt_ms": 5, "ttft_ms": 25},
        {"endpoint": "penalized", "rtt_ms": 10, "error_rate": 0.4},
    ])
    assert [r["endpoint"] for r in rows] == ["penalized", "low-rtt", "a", "z"]


def test_region_groups_by_region_and_endpoint_without_mutation():
    measurements = [
        {"region": "eu", "endpoint": "shared", "rtt_ms": 1},
        {"region": "us", "endpoint": "shared", "rtt_ms": 2},
        {"region": "ap", "endpoint": "other", "rtt_ms": 3},
    ]
    original = deepcopy(measurements)
    rows = rank_region_endpoints(measurements)
    assert len(rows) == 3
    assert rows[0]["failover_chain"] == rows[1]["failover_chain"] == ["other"]
    assert measurements == original


def test_region_invalid_latency_values():
    for key in ("rtt_ms", "network_rtt_ms", "ttft_ms", "p50_ttft_ms", "ttft_p50_ms", "model_ttft_ms"):
        label = "rtt_ms" if key in ("rtt_ms", "network_rtt_ms") else "ttft_ms"
        for value in (-1, math.nan, math.inf, -math.inf):
            with pytest.raises(ValueError, match=f"{label} must be a finite non-negative number"):
                rank_region_endpoints([{key: value}])
        with pytest.raises(ValueError):
            rank_region_endpoints([{key: "invalid"}])
        with pytest.raises(TypeError):
            rank_region_endpoints([{key: []}])


def test_region_error_rate_validation_and_precedence():
    for value in (-0.1, 1.1, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="error_rate must be between 0.0 and 1.0"):
            rank_region_endpoints([{"rtt_ms": 1, "error_rate": value}])
    row = rank_region_endpoints([{"rtt_ms": 1, "success": False, "error_rate": 0}])[0]
    assert row["healthy"] is True
    assert row["error_rate"] == 0
    assert rank_region_endpoints([{"rtt_ms": 1, "error_rate": 1}])[0]["healthy"] is False


def test_stalls_empty_single_and_equal_timestamps():
    for timestamps in ([], [10], [10, 10, 10]):
        assert detect_stream_stalls(timestamps) == {
            "has_stalls": False, "stall_count": 0, "stalls": [],
            "stall_threshold_ms": 1500.0, "total_stall_duration_ms": 0.0,
            "max_gap_ms": 0.0, "stall_fraction": 0.0,
        }


def test_stalls_no_stall_stream_reports_max_gap():
    report = detect_stream_stalls([100, 120, 170, 180])
    assert report["has_stalls"] is False
    assert report["stalls"] == []
    assert report["stall_count"] == 0
    assert report["max_gap_ms"] == 50
    assert report["total_stall_duration_ms"] == report["stall_fraction"] == 0


def test_stalls_default_threshold_strict_boundary():
    report = detect_stream_stalls([0, 1499, 2999, 4500])
    assert report["stalls"] == [{
        "start_token_index": 2, "end_token_index": 3,
        "start_ms": 2999.0, "end_ms": 4500.0, "duration_ms": 1501.0,
    }]
    assert report["stall_count"] == 1
    assert report["stall_fraction"] == pytest.approx(1501 / 4500)


def test_stalls_multiple_pauses_full_durations_and_no_mutation():
    timestamps = [100, 110, 310, 310, 610, 620]
    report = detect_stream_stalls(timestamps, 100)
    assert report["has_stalls"] is True
    assert report["stall_threshold_ms"] == 100
    assert report["stall_count"] == 2
    assert report["stalls"] == [
        {"start_token_index": 1, "end_token_index": 2, "start_ms": 110.0,
         "end_ms": 310.0, "duration_ms": 200.0},
        {"start_token_index": 3, "end_token_index": 4, "start_ms": 310.0,
         "end_ms": 610.0, "duration_ms": 300.0},
    ]
    assert report["total_stall_duration_ms"] == 500
    assert report["max_gap_ms"] == 300
    assert report["stall_fraction"] == pytest.approx(500 / 520)
    assert timestamps == [100, 110, 310, 310, 610, 620]


def test_stalls_negative_timestamps_and_custom_threshold():
    report = detect_stream_stalls([-2, -1.5, -1, 0], 0.5)
    assert report["stall_count"] == 1
    assert report["stalls"][0]["start_ms"] == -1
    assert report["stalls"][0]["end_ms"] == 0
    assert report["stall_fraction"] == 0.5


def test_stalls_adjacent_float_boundaries():
    for gap, count in ((math.nextafter(1.0, 0), 0), (1.0, 0),
                       (math.nextafter(1.0, math.inf), 1)):
        report = detect_stream_stalls([0, gap], 1)
        assert report["stall_count"] == count
        assert report["max_gap_ms"] == gap


def test_stalls_all_gaps_flagged():
    report = detect_stream_stalls([0, 2, 4, 6], 1)
    assert report["stall_count"] == 3
    assert report["total_stall_duration_ms"] == 6
    assert report["stall_fraction"] == 1


def test_stalls_nonpositive_threshold():
    for threshold in (0, -0.0, -1):
        with pytest.raises(ValueError, match="stall_threshold_ms must be strictly positive"):
            detect_stream_stalls([], threshold)


def test_stalls_nonfinite_threshold():
    for threshold in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="stall_threshold_ms must be finite"):
            detect_stream_stalls([], threshold)


def test_stalls_nonfinite_timestamp():
    for timestamp in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match=r"token_timestamps_ms\[1\] must be finite"):
            detect_stream_stalls([0, timestamp])


def test_stalls_invalid_numeric_types():
    for value in (True, False, "1", None, [], complex(1, 0)):
        with pytest.raises(TypeError, match="stall_threshold_ms must be a finite number"):
            detect_stream_stalls([], value)
        with pytest.raises(TypeError, match=r"token_timestamps_ms\[0\] must be a finite number"):
            detect_stream_stalls([value])


def test_stalls_requires_list():
    for timestamps in ((), (0, 1), None, "0,1", {0: 1}):
        with pytest.raises(TypeError, match="token_timestamps_ms must be a list"):
            detect_stream_stalls(timestamps)


def test_stalls_decreasing_timestamps_not_sorted():
    timestamps = [0, 100, 99]
    with pytest.raises(ValueError, match="token_timestamps_ms must be nondecreasing"):
        detect_stream_stalls(timestamps)
    assert timestamps == [0, 100, 99]


def test_stalls_integer_conversion_overflow():
    enormous = 10 ** 1000
    with pytest.raises(ValueError, match="stall_threshold_ms must be finite"):
        detect_stream_stalls([], enormous)
    with pytest.raises(ValueError, match=r"token_timestamps_ms\[0\] must be finite"):
        detect_stream_stalls([enormous])


def test_stalls_gap_overflow():
    with pytest.raises(ValueError, match="inter-token gaps must be finite"):
        detect_stream_stalls([-1e308, 1e308])


def test_stalls_duration_overflow_with_finite_gaps():
    with pytest.raises(ValueError, match="observed stream duration must be finite"):
        detect_stream_stalls([-1e308, 0, 1e308])

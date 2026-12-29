"""Unit and FastAPI integration tests for Prometheus / OpenMetrics telemetry."""
from __future__ import annotations

import threading

from fastapi.testclient import TestClient
import pytest

from waf.api.production_api import create_app
from waf.security.production_security import issue_token
from waf.telemetry import PROMETHEUS_CONTENT_TYPE, PrometheusMetricsRegistry

_TEST_SECRET = "test-prometheus-secret-key-at-least-32-chars"


def _dev_env() -> dict[str, str]:
    return {
        "WAF_ENV": "development",
        "WAF_AUTH_SECRET": _TEST_SECRET,
        "WAF_ALLOWED_ORIGINS": "http://localhost:3000",
    }


def _auth_header(role: str = "admin", sub: str = "ops-user") -> dict[str, str]:
    token = issue_token(secret=_TEST_SECRET, subject=sub, role=role, ttl_seconds=600)
    return {"Authorization": f"Bearer {token}"}


def test_registry_records_inbound_outbound_and_histograms() -> None:
    reg = PrometheusMetricsRegistry()
    reg.record_inbound(decision="allow", latency_ms=0.8, detectors=("rules", "ml"))
    reg.record_inbound(decision="block", latency_ms=1.7, rule_ids=("WAF-SQL-001",), detectors=("rules",))
    reg.record_outbound(decision="block", latency_ms=2.4, leak_detected=True)
    reg.set_gauge("swavlamban_waf_active_sources", 42, "Active tracked sources.")

    text = reg.render_prometheus()
    assert 'swavlamban_waf_inbound_decisions_total{decision="allow"} 1' in text
    assert 'swavlamban_waf_inbound_decisions_total{decision="block"} 1' in text
    assert 'swavlamban_waf_outbound_decisions_total{decision="block"} 1' in text
    assert "swavlamban_waf_outbound_leaks_total 1" in text
    assert 'swavlamban_waf_rule_hits_total{rule_id="WAF-SQL-001"} 1' in text
    assert 'swavlamban_waf_detector_signals_total{detector="rules"} 2' in text
    assert 'swavlamban_waf_decision_latency_ms_bucket{le="1"} 1' in text
    assert 'swavlamban_waf_decision_latency_ms_bucket{le="2"} 2' in text
    assert "swavlamban_waf_decision_latency_ms_count 2" in text
    assert "swavlamban_waf_active_sources 42" in text
    assert text.endswith("\n")


def test_registry_bounds_cardinality_and_sanitizes_labels() -> None:
    reg = PrometheusMetricsRegistry(max_rule_labels=2, max_detector_labels=2)
    reg.record_inbound(
        decision="block",
        latency_ms=1.0,
        rule_ids=("R1", "R2", "R3", "SELECT * FROM users\n1.2.3.4"),
        detectors=("D1", "D2", "D3"),
    )
    snap = reg.snapshot()
    assert snap["rule_hits"] == {"R1": 1, "R2": 1, "other": 2}
    assert snap["detector_signals"] == {"D1": 1, "D2": 1, "other": 1}


def test_registry_normalizes_unknown_decisions_and_negative_latency() -> None:
    reg = PrometheusMetricsRegistry()
    reg.record_inbound(decision="DROP_NOW", latency_ms=-5.0)
    snap = reg.snapshot()
    assert snap["inbound_decisions"]["other"] == 1
    assert snap["inbound_latency_ms"]["sum_ms"] == 0.0
    assert snap["inbound_latency_ms"]["count"] == 1


def test_registry_rejects_invalid_metric_names_and_non_finite_gauges() -> None:
    reg = PrometheusMetricsRegistry()
    with pytest.raises(ValueError):
        reg.set_gauge("bad-metric-name", 1.0)
    with pytest.raises(ValueError):
        reg.set_gauge("valid_metric", float("nan"))
    with pytest.raises(ValueError):
        PrometheusMetricsRegistry(max_rule_labels=0)


def test_registry_thread_safety() -> None:
    reg = PrometheusMetricsRegistry()

    def worker() -> None:
        for _ in range(100):
            reg.record_inbound(decision="allow", latency_ms=0.5, detectors=("ml",))

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    snap = reg.snapshot()
    assert snap["inbound_decisions"]["allow"] == 500
    assert snap["inbound_latency_ms"]["count"] == 500


def test_fastapi_metrics_endpoint_tracks_live_requests() -> None:
    app = create_app(env=_dev_env())
    headers = _auth_header()
    with TestClient(app) as client:
        r_in = client.post(
            "/api/analyze",
            headers=headers,
            json={
                "method": "GET",
                "uri": "/api/items?id=1%20UNION%20SELECT%201,2",
                "headers": {"User-Agent": "pytest"},
                "body": "",
                "source_ip": "198.51.100.42",
            },
        )
        assert r_in.status_code == 200
        assert r_in.json()["blocked"] is True

        r_out = client.post(
            "/api/outbound/inspect",
            headers=headers,
            json={
                "status": 200,
                "headers": {"Content-Type": "text/plain"},
                "body": "root:x:0:0:root:/root:/bin/bash",
            },
        )
        assert r_out.status_code == 200

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        assert r_metrics.headers["content-type"].startswith("text/plain")
        body = r_metrics.text
        assert 'swavlamban_waf_inbound_decisions_total{decision="block"} 1' in body
        assert "swavlamban_waf_outbound_decisions_total" in body
        assert "swavlamban_waf_decision_latency_ms_count 1" in body
        assert "swavlamban_waf_live_ws_clients 0" in body
        assert "198.51.100.42" not in body
        assert "UNION" not in body
        assert PROMETHEUS_CONTENT_TYPE.startswith("text/plain")

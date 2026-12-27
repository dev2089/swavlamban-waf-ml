"""Security hardening, fail-closed integrity, bounded memory, strict CSP & real-time WebSocket SOC tests."""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from waf.api.production_api import create_app
from waf.core.models import Decision, RequestEnvelope
from waf.edge.pipeline import EdgeWAF
from waf.core.config import WAFConfig
from waf.gateway.proxy import GatewayConfig, WAFGateway
from waf.ml.ensemble import Phase4MLEnsemble
from waf.ml.outbound import ResponseEnvelope
from waf.security.production_security import issue_token

TEST_SECRET = "swavlamban-test-secret-key-at-least-32-bytes-long!"


def test_trusted_proxy_prevents_ip_spoofing_and_validates_ip() -> None:
    gw = WAFGateway(EdgeWAF(WAFConfig()), GatewayConfig(trusted_proxies=GatewayConfig.from_env({"WAF_TRUSTED_PROXIES": "127.0.0.1,::1"}).trusted_proxies))

    untrusted_req = MagicMock()
    untrusted_req.remote = "203.0.113.99"
    untrusted_req.headers = {"X-WAF-Source-IP": "10.0.0.1"}
    assert gw._source_ip(untrusted_req) == "203.0.113.99"

    trusted_req = MagicMock()
    trusted_req.remote = "127.0.0.1"
    trusted_req.headers = {"X-WAF-Source-IP": "198.51.100.42"}
    assert gw._source_ip(trusted_req) == "198.51.100.42"

    # Malformed X-WAF-Source-IP from trusted proxy falls back to remote
    malformed_req = MagicMock()
    malformed_req.remote = "127.0.0.1"
    malformed_req.headers = {"X-WAF-Source-IP": "not-an-ip, 1.2.3.4"}
    assert gw._source_ip(malformed_req) == "127.0.0.1"

    # Wildcard '*' is forbidden in WAF_TRUSTED_PROXIES
    with pytest.raises(ValueError, match="wildcard"):
        GatewayConfig.from_env({"WAF_TRUSTED_PROXIES": "*"})


def test_model_artifact_sha256_integrity_blocks_tampering_and_missing_sidecar(tmp_path: Path) -> None:
    model_path = tmp_path / "test_model.joblib"
    ens = Phase4MLEnsemble.train_default()
    ens.save(model_path)
    sidecar = Path(f"{model_path}.sha256")
    assert sidecar.exists()

    # Valid load succeeds
    loaded = Phase4MLEnsemble.load(model_path)
    assert loaded.model_version == "phase10-ml-v3"

    # Corrupt model bytes => must fail SHA-256 verification
    with model_path.open("ab") as fh:
        fh.write(b"TAMPERED")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        Phase4MLEnsemble.load(model_path)

    # Deleted sidecar => must fail closed by default
    sidecar.unlink()
    with pytest.raises(ValueError, match="missing model artifact SHA-256 sidecar"):
        Phase4MLEnsemble.load(model_path)


def test_sqli_comment_variants_and_benign_operators() -> None:
    waf = EdgeWAF(WAFConfig())
    # Comment-space and line-comment SQLi must be blocked
    for q in ("q=1'/**/OR/**/'1'='1", "q=1 UNION--comment\nSELECT 1,2", "q=1/**/UN/**/ION/**/SEL/**/ECT/**/1,2"):
        res = waf.analyze(RequestEnvelope("sqli-v", "GET", "https", "example.test", "/search", q, {}, b"", "10.0.0.5", 1000.0))
        assert res.decision is Decision.BLOCK
        assert "WAF-SQL-001" in res.rule_ids

    # Benign &&, ||, and markdown backticks must NOT trigger WAF-CMD-001
    for body in (b'{"note":"if (a && b) return c || d"}', b'{"doc":"use `hello` in markdown"}'):
        res = waf.analyze(RequestEnvelope("ben-op", "POST", "https", "example.test", "/api/notes", "", {"Content-Type": "application/json"}, body, "10.0.0.6", 1001.0))
        assert "WAF-CMD-001" not in res.rule_ids


def test_outbound_case_insensitive_headers_and_luhn_filter() -> None:
    waf = EdgeWAF(WAFConfig())
    # Lowercase content-type + benign 16-digit non-Luhn ID + plain word "secret" must stay allow
    sig = waf.inspect_response(200, {"content-type": "application/json"}, b'{"order_id":"4111111111111112","note":"no secret exposed"}')
    assert sig.score < 0.5, f"False positive on non-Luhn/benign JSON: {sig}"

    # Valid Luhn Visa card must trigger PII exfiltration
    sig_cc = waf.inspect_response(200, {"content-type": "application/json"}, b'{"card":"4111-1111-1111-1111"}')
    assert sig_cc.score >= 0.94


def test_behavioural_detector_lru_bounds_memory() -> None:
    waf = EdgeWAF(WAFConfig())
    waf.ml.behaviour.max_sources = 100
    for i in range(250):
        req = RequestEnvelope(f"lru-{i}", "GET", "https", "example.test", "/health", "", {}, b"", f"198.51.100.{i % 250}", 2000.0 + i * 0.1)
        waf.ml.behaviour.detect(req, waf.features.extract(req))
    assert len(waf.ml.behaviour._sources) <= 100


def test_realtime_websocket_broadcasts_strict_csp_and_subprotocol_auth() -> None:
    app = create_app(env={"WAF_ENV": "development", "WAF_AUTH_SECRET": TEST_SECRET})
    token = issue_token(subject="soc-admin", role="admin", secret=TEST_SECRET)
    headers = {"Authorization": f"Bearer {token}"}

    with TestClient(app) as client:
        # Strict CSP on /dashboard (zero 'unsafe-inline')
        dash = client.get("/dashboard/")
        assert dash.status_code == 200
        csp = dash.headers.get("Content-Security-Policy", "")
        assert "'unsafe-inline'" not in csp
        assert "frame-ancestors 'none'" in csp

        # Invalid X-Request-ID is sanitized
        r_health = client.get("/api/health", headers={"X-Request-ID": "bad\r\nheader!!"})
        assert r_health.status_code == 200
        assert "\r" not in r_health.headers["X-Request-ID"]

        # /api/threats enforces limit <= 500
        r_limit = client.get("/api/threats?limit=9999", headers=headers)
        assert r_limit.status_code == 422

        # Live WebSocket using Sec-WebSocket-Protocol subprotocol receives privacy-safe real-time broadcasts
        with client.websocket_connect("/ws", subprotocols=["bearer", token]) as ws:
            hello = ws.receive_json()
            assert hello["type"] == "connected"
            assert hello["schema_version"] == "ws-event-v1"
            assert hello["subject"] == "soc-admin"

            r_atk = client.post(
                "/api/analyze",
                headers=headers,
                json={"method": "GET", "uri": "/search?secret=1", "query": "q=1 UNION SELECT password FROM users--", "source_ip": "10.0.0.99"},
            )
            assert r_atk.status_code == 200
            assert r_atk.json()["decision"] == "block"

            ws_msg = ws.receive_json()
            assert ws_msg["type"] == "waf_decision"
            assert ws_msg["schema_version"] == "ws-event-v1"
            assert ws_msg["decision"] == "block"
            assert "WAF-SQL-001" in ws_msg["rule_ids"]
            assert "source_ip" not in ws_msg
            assert ws_msg["path"] == "/search"

            r_out = client.post(
                "/api/outbound/inspect",
                headers=headers,
                json={"status": 200, "headers": {"content-type": "application/json"}, "body": '{"key":"' + 'AKIA' + 'IOSFODNN7EXAMPLE"}'},
            )
            assert r_out.status_code == 200
            assert r_out.json()["leak_detected"] is True
            assert r_out.json()["blocked"] is True

            ws_out = ws.receive_json()
            assert ws_out["type"] == "outbound_decision"
            assert ws_out["leak_detected"] is True

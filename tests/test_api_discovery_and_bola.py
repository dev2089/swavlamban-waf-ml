"""Unit and integration tests for passive API endpoint discovery and BOLA/IDOR heuristics."""
from __future__ import annotations

from fastapi.testclient import TestClient

from waf.api.production_api import create_app
from waf.discovery import APIEndpointInventory, BOLAEnumerationDetector, canonicalize_path
from waf.security.production_security import issue_token


def _auth_header(secret: str, role: str = "admin") -> dict[str, str]:
    token = issue_token(secret=secret, subject="tester", role=role, ttl_seconds=600)
    return {"Authorization": f"Bearer {token}"}


def test_canonicalize_path_collapses_ids_and_strips_queries():
    tpl, ids = canonicalize_path(
        "/api/v1/users/48291/orders/550e8400-e29b-41d4-a716-446655440000?secret=abc&token=xyz"
    )
    assert tpl == "/api/v1/users/{int}/orders/{uuid}"
    assert ids == ("48291", "550e8400-e29b-41d4-a716-446655440000")

    hex_tpl, hex_ids = canonicalize_path("/api/v1/files/0123456789abcdef0123456789abcdef")
    assert hex_tpl == "/api/v1/files/{hex}"
    assert hex_ids == ("0123456789abcdef0123456789abcdef",)


def test_inventory_tracks_hits_decisions_and_shadow_endpoints():
    inv = APIEndpointInventory(
        documented_routes=[("GET", "/api/v1/users/1"), ("POST", "/api/v1/login")]
    )
    inv.record("GET", "/api/v1/users/101?debug=1", decision="allow", now=100.0)
    inv.record("GET", "/api/v1/users/102", decision="block", now=101.0)
    inv.record("DELETE", "/api/internal/export/999", decision="alert", now=102.0)

    snap = inv.snapshot()
    assert snap["total_endpoints"] == 2
    assert snap["shadow_endpoints"] == 1
    assert snap["documented_spec_loaded"] is True

    shadows = inv.shadow_endpoints()
    assert len(shadows) == 1
    assert shadows[0]["method"] == "DELETE"
    assert shadows[0]["template"] == "/api/internal/export/{int}"
    assert shadows[0]["decisions"]["alert"] == 1


def test_inventory_enforces_bounded_lru_cardinality():
    inv = APIEndpointInventory(max_endpoints=4)
    for idx in range(12):
        inv.record("GET", f"/api/v1/resource{idx}", decision="allow", now=float(idx))
    assert inv.count == 4
    templates = {item["template"] for item in inv.snapshot()["endpoints"]}
    assert templates == {
        "/api/v1/resource8",
        "/api/v1/resource9",
        "/api/v1/resource10",
        "/api/v1/resource11",
    }


def test_bola_detector_flags_sequential_numeric_enumeration():
    detector = BOLAEnumerationDetector(window_seconds=60.0, distinct_threshold=20, sequential_threshold=5)
    sig = None
    for obj_id in range(1001, 1006):
        sig = detector.record("subj-fp-1", "GET", f"/api/v1/invoices/{obj_id}", now=1000.0 + obj_id)
    assert sig is not None
    assert sig.detected is True
    assert sig.reason == "bola_sequential_id_enumeration"
    assert sig.sequential_run_length == 5
    assert sig.template == "/api/v1/invoices/{int}"


def test_bola_detector_flags_high_cardinality_uuid_sweep_without_storing_raw_ids():
    detector = BOLAEnumerationDetector(window_seconds=60.0, distinct_threshold=6, sequential_threshold=5)
    raw_uuids = [f"550e8400-e29b-41d4-a716-44665544000{i}" for i in range(6)]
    sig = None
    for idx, uid in enumerate(raw_uuids):
        sig = detector.record("subj-fp-2", "GET", f"/api/v1/accounts/{uid}", now=2000.0 + idx)

    assert sig is not None
    assert sig.detected is True
    assert sig.reason == "bola_high_cardinality_object_sweep"
    assert sig.distinct_object_count == 6

    bucket = next(iter(detector._state.values()))
    stored_keys = " ".join(bucket.seen_hashes.keys())
    for uid in raw_uuids:
        assert uid not in stored_keys


def test_bola_detector_respects_sliding_window_and_bounded_subjects():
    detector = BOLAEnumerationDetector(window_seconds=10.0, distinct_threshold=4, sequential_threshold=4, max_subjects=3)
    for i in range(3):
        sig = detector.record("subj-a", "GET", f"/api/v1/orders/{i}", now=100.0 + i)
        assert sig.detected is False
    sig_after = detector.record("subj-a", "GET", "/api/v1/orders/99", now=125.0)
    assert sig_after.detected is False
    assert sig_after.distinct_object_count == 1

    for s in range(10):
        detector.record(f"subj-{s}", "GET", "/api/v1/orders/1", now=200.0 + s)
    assert detector.tracked_keys == 3


def test_production_api_discovery_inventory_endpoint_and_privacy():
    secret = "test-secret-discovery-key-1234567890"
    app = create_app(env={"WAF_ENV": "development", "WAF_AUTH_SECRET": secret})
    with TestClient(app) as client:
        headers = _auth_header(secret, role="admin")
        for idx in (10, 11, 12):
            res = client.post(
                "/api/analyze",
                headers=headers,
                json={
                    "method": "GET",
                    "uri": f"/api/v1/customers/{idx}?token=topsecret123",
                    "headers": {"User-Agent": "pytest"},
                    "body": "",
                    "source_ip": "198.51.100.42",
                },
            )
            assert res.status_code == 200

        inv_res = client.get("/api/discovery/inventory", headers=headers)
        assert inv_res.status_code == 200
        body = inv_res.json()
        assert body["total_endpoints"] == 1
        ep = body["endpoints"][0]
        assert ep["method"] == "GET"
        assert ep["template"] == "/api/v1/customers/{int}"
        assert ep["total_hits"] == 3
        assert "topsecret123" not in inv_res.text
        assert "198.51.100.42" not in inv_res.text

        rel = client.get("/api/release", headers=headers)
        assert rel.status_code == 200
        assert rel.json()["release_line"] == "v1.0.6"
        assert rel.json()["runtime_version"] == "1.0.6"

        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert "swavlamban_waf_discovered_endpoints" in metrics_res.text


def test_inventory_normalizes_openapi_placeholders_for_shadow_comparison():
    inv = APIEndpointInventory(
        documented_routes=[("GET", "/api/v1/users/{user_id}/orders/{order_uuid}")]
    )
    rec = inv.record(
        "GET",
        "/api/v1/users/42/orders/550e8400-e29b-41d4-a716-446655440000",
        decision="allow",
        now=500.0,
    )
    assert rec.shadow is False
    assert inv.shadow_endpoints() == []


def test_canonicalize_path_handles_malformed_uris_and_percent_encoding():
    tpl_bad, ids_bad = canonicalize_path("http://[invalid-host/api/v1/items/77?x=1")
    assert tpl_bad == "/api/v1/items/{int}"
    assert ids_bad == ("77",)

    tpl_enc, ids_enc = canonicalize_path("/api/v1/users/%31%32%33")
    assert tpl_enc == "/api/v1/users/{int}"
    assert ids_enc == ("123",)

    tpl_denc, ids_denc = canonicalize_path("/api/v1/users/%2534%2535")
    assert tpl_denc == "/api/v1/users/{int}"
    assert ids_denc == ("45",)


def test_bola_detector_masks_numeric_state_and_detects_encoded_sweep():
    detector = BOLAEnumerationDetector(window_seconds=60.0, distinct_threshold=20, sequential_threshold=5)
    for i in range(100, 105):
        encoded = "".join(f"%{ord(ch):02X}" for ch in str(i))
        sig = detector.record("subj-enc", "GET", f"/api/v1/records/{encoded}", now=3000.0 + i)
    assert sig.detected is True
    assert sig.reason == "bola_sequential_id_enumeration"
    bucket = next(iter(detector._state.values()))
    assert bucket.last_masked_numeric != 104


def test_production_api_shadow_detection_and_bola_signal_published():
    secret = "test-secret-discovery-key-1234567890"
    app = create_app(
        env={
            "WAF_ENV": "development",
            "WAF_AUTH_SECRET": secret,
            "WAF_DOCUMENTED_ROUTES": "GET /api/v1/customers/{id}",
        }
    )
    with TestClient(app) as client:
        headers = _auth_header(secret, role="admin")
        last = None
        for idx in range(20, 25):
            last = client.post(
                "/api/analyze",
                headers=headers,
                json={
                    "method": "GET",
                    "uri": f"/api/internal/invoices/{idx}",
                    "headers": {"User-Agent": "pytest"},
                    "body": "",
                    "source_ip": "198.51.100.77",
                },
            )
            assert last.status_code == 200
        assert last.json()["bola"]["detected"] is True
        assert last.json()["bola"]["reason"] == "bola_sequential_id_enumeration"

        inv_res = client.get("/api/discovery/inventory", headers=headers)
        assert inv_res.status_code == 200
        assert inv_res.json()["shadow_endpoints"] == 1
        assert "swavlamban_waf_bola_alerts_total 1" in client.get("/metrics").text


def test_bola_detector_ignores_ping_pong_and_expires_slow_run():
    detector = BOLAEnumerationDetector(window_seconds=10.0, distinct_threshold=20, sequential_threshold=4)
    for idx, obj_id in enumerate((10, 11, 10, 11, 10, 11)):
        sig = detector.record("subj-pingpong", "GET", f"/api/v1/items/{obj_id}", now=100.0 + idx)
        assert sig.detected is False

    for step in range(5):
        sig = detector.record("subj-slow", "GET", f"/api/v1/items/{100 + step}", now=200.0 + step * 6.0)
        assert sig.detected is False

"""Unit tests for the session-aware ATO, credential-stuffing, and password-spraying detector."""
from __future__ import annotations

from waf.detection.ato_guard import ATOGuard, extract_auth_identity, is_auth_path


def test_detects_single_account_brute_force_and_warns_before_block():
    guard = ATOGuard(window_seconds=60.0, brute_force_threshold=5)
    t0 = 1000.0
    for i in range(3):
        res = guard.record_auth_attempt("198.51.100.1", "alice@example.com", success=False, now=t0 + i)
        assert res.decision == "allow"

    warn = guard.record_auth_attempt("198.51.100.1", "alice@example.com", success=False, now=t0 + 3)
    assert warn.decision == "alert"
    assert "ATO-WARN-001" in warn.rule_ids

    block = guard.record_auth_attempt("198.51.100.1", "alice@example.com", success=False, now=t0 + 4)
    assert block.blocked is True
    assert block.decision == "block"
    assert "ATO-BRUTE-001" in block.rule_ids
    assert block.account_failures == 5


def test_detects_credential_stuffing_from_single_source_ip():
    guard = ATOGuard(window_seconds=60.0, credential_stuffing_accounts=4)
    t0 = 2000.0
    for i in range(3):
        guard.record_auth_attempt("203.0.113.50", f"victim{i}@example.com", success=False, now=t0 + i)
    res = guard.record_auth_attempt("203.0.113.50", "victim3@example.com", success=False, now=t0 + 3)
    assert res.blocked is True
    assert "ATO-STUFF-001" in res.rule_ids
    assert res.distinct_accounts_from_source == 4
    assert res.risk_score >= 0.95


def test_detects_distributed_password_spraying_across_ips():
    guard = ATOGuard(window_seconds=60.0, password_spray_sources=3)
    t0 = 3000.0
    guard.record_auth_attempt("198.51.100.10", "admin@corp.local", success=False, now=t0)
    guard.record_auth_attempt("198.51.100.11", "admin@corp.local", success=False, now=t0 + 1)
    res = guard.record_auth_attempt("198.51.100.12", "admin@corp.local", success=False, now=t0 + 2)
    assert res.blocked is True
    assert "ATO-SPRAY-001" in res.rule_ids
    assert res.distinct_sources_for_account == 3


def test_sliding_window_expires_old_failures_and_allows_benign_logins():
    guard = ATOGuard(window_seconds=30.0, brute_force_threshold=4)
    guard.record_auth_attempt("198.51.100.20", "bob@example.com", success=False, now=100.0)
    guard.record_auth_attempt("198.51.100.20", "bob@example.com", success=False, now=101.0)
    # After window expires, old failures are pruned.
    res = guard.record_auth_attempt("198.51.100.20", "bob@example.com", success=False, now=200.0)
    assert res.decision == "allow"
    assert res.account_failures == 1

    ok = guard.record_auth_attempt("198.51.100.20", "bob@example.com", success=True, now=201.0)
    assert ok.decision == "allow"


def test_bounded_lru_memory_and_zero_raw_pii_stored():
    guard = ATOGuard(max_sources=64, max_accounts=64)
    for i in range(250):
        guard.record_auth_attempt(f"192.0.2.{i % 250}", f"secret_user_{i}@corp.test", success=False, now=500.0 + i * 0.01)
    st = guard.stats()
    assert st["tracked_sources"] <= 64
    assert st["tracked_accounts"] <= 64
    assert all("secret_user_" not in k for k in guard._by_account)
    assert all("192.0.2." not in k for k in guard._by_source)


def test_auth_path_and_identity_extraction_helpers():
    assert is_auth_path("/api/v1/auth/login") is True
    assert is_auth_path("/oauth/token") is True
    assert is_auth_path("/api/v1/products") is False
    assert extract_auth_identity(b'{"email":"Alice@Example.com","password":"x"}') == "alice@example.com"
    assert extract_auth_identity("username=Bob&password=secret") == "bob"
    assert extract_auth_identity("") is None

def test_successful_login_clears_single_account_streak_and_caps_per_key_history():
    guard = ATOGuard(window_seconds=60.0, brute_force_threshold=5, max_events_per_key=16)
    t0 = 4000.0
    for i in range(4):
        guard.record_auth_attempt("198.51.100.5", "carol@example.com", success=False, now=t0 + i)
    ok = guard.record_auth_attempt("198.51.100.5", "carol@example.com", success=True, now=t0 + 4)
    assert ok.decision == "allow"
    # Single mistype after successful login must NOT trigger brute-force block.
    mistype = guard.record_auth_attempt("198.51.100.5", "carol@example.com", success=False, now=t0 + 5)
    assert mistype.blocked is False
    assert mistype.account_failures == 1

    # Verify per-key deque length is strictly capped under high-rate bursts.
    for i in range(100):
        guard.record_auth_attempt("198.51.100.99", "burst@example.com", success=False, now=t0 + 10 + i * 0.01)
    assert guard.stats()["max_events_per_key"] == 16
    assert all(len(dq) <= 16 for dq in guard._by_source.values())
    assert all(len(dq) <= 16 for dq in guard._by_account.values())

"""Unit tests for the padding-evasion and oversized-body streaming guard."""
from __future__ import annotations

from waf.detection.padding_guard import PaddingEvasionGuard


def test_blocks_exploit_hidden_past_128kb_padding():
    guard = PaddingEvasionGuard()
    # 140 KB whitespace padding + React2Shell / prototype gadget at deep offset
    body = (b" " * (140 * 1024)) + b'{"__proto__":{"polluted":true},"cmd":"child_process"}'
    res = guard.scan_body(body)
    assert res.blocked is True
    assert res.decision == "block"
    assert res.padding_detected is True
    assert res.payload_offset is not None and res.payload_offset >= 140 * 1024
    assert "PAD-RSC-001" in res.matched_rules
    assert res.risk_score >= 0.95


def test_detects_exploit_straddling_chunk_boundary():
    guard = PaddingEvasionGuard(chunk_bytes=4096, overlap_bytes=256)
    # Place SQLi right across the 4096-byte chunk boundary.
    prefix = b"x" * (4096 - 6)
    body = prefix + b"1 UNION SELECT username,password FROM users"
    res = guard.scan_body(body)
    assert res.blocked is True
    assert "PAD-SQLI-001" in res.matched_rules


def test_alerts_on_suspicious_padding_without_exploit_payload():
    guard = PaddingEvasionGuard()
    res = guard.scan_body(b"\x00" * 8192 + b'{"status":"ok"}')
    assert res.blocked is False
    assert res.decision == "alert"
    assert res.padding_detected is True
    assert "PAD-ANOMALY-001" in res.matched_rules


def test_allows_large_benign_json_body_and_enforces_max_scan_cap():
    guard = PaddingEvasionGuard(max_scan_bytes=65536)
    benign_items = ",".join(f'{{"id":{i},"name":"item_{i}","price":199}}' for i in range(1200))
    body = f'{{"items":[{benign_items}]}}'.encode("utf-8")
    assert len(body) > 40000
    res = guard.scan_body(body)
    assert res.blocked is False
    assert res.decision == "allow"
    assert res.risk_score == 0.0

    # Oversized body beyond max_scan_bytes is bounded cleanly.
    huge = b"x" * 100000
    res_huge = guard.scan_body(huge)
    assert res_huge.truncated is True
    assert res_huge.scanned_bytes == 65536
    assert res_huge.total_bytes == 100000

def test_catches_sqli_split_across_window_by_over_512_spaces():
    guard = PaddingEvasionGuard(chunk_bytes=4096, overlap_bytes=256)
    prefix = b"a" * 4079 + b" "
    body = prefix + b"UNION" + (b" " * 700) + b"SELECT username,password FROM users"
    res = guard.scan_body(body)
    assert res.blocked is True
    assert "PAD-SQLI-001" in res.matched_rules

"""Padding-evasion and oversized-body streaming inspection guard (React2Shell / CVE-2025-55182 parity).

Legacy WAFs with fixed 8 KB - 128 KB body inspection buffers fail open when attackers pad
HTTP bodies with junk whitespace, NULs, or dummy JSON keys before appending an exploit payload.
This module performs bounded, overlapping sliding-window scanning across large request bodies
so deep-offset exploits cannot evade inspection while keeping CPU and memory strictly O(N).
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

_DEFAULT_CHUNK_BYTES = 16384
_DEFAULT_OVERLAP_BYTES = 512
_DEFAULT_MAX_SCAN_BYTES = 2 * 1024 * 1024  # 2 MiB hard ceiling
_PADDING_RUN_THRESHOLD = 4096

_PADDING_RUN_RE = re.compile(
    r"(?:[ \t\r\n\x00]{4096,}|(?:A{4096,})|(?:0{4096,})|(?:/\*[^*]{4096,}\*/))"
)

_DEEP_EXPLOIT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "PAD-SQLI-001",
        re.compile(
            r"(?i)(?:\bunion\s+(?:all\s+)?select\b|\bwaitfor\s+delay\b|\bsleep\s*\(\s*\d+\s*\)|"
            r"'\s*or\s+1\s*=\s*1\b)",
        ),
    ),
    (
        "PAD-XSS-001",
        re.compile(r"(?i)(?:<script\b[^>]*>|<svg\b[^>]*\bonload\s*=|<img\b[^>]*\bonerror\s*=)"),
    ),
    (
        "PAD-LFI-001",
        re.compile(r"(?i)(?:(?:\.\./|\.\.\\){3,}(?:etc/passwd|etc/shadow|windows/win\.ini)|/etc/passwd\b)"),
    ),
    (
        "PAD-CMDI-001",
        re.compile(r"(?i)(?:;\s*(?:cat|sh|bash|nc|curl|wget)\s+|\$\(\s*(?:whoami|id|cat|sh)\b)"),
    ),
    (
        "PAD-JNDI-001",
        re.compile(r"(?i)\$\{\s*jndi\s*:\s*(?:ldap|ldaps|rmi|dns|iiop)://"),
    ),
    (
        "PAD-RSC-001",
        re.compile(
            r"(?i)(?:__proto__|constructor\s*\"?\s*:\s*\{[^}]{0,120}prototype|"
            r"child_process|execSync|process\.mainModule\.require)"
        ),
    ),
    (
        "PAD-XXE-001",
        re.compile(r"(?i)<!ENTITY\s+\w+\s+SYSTEM\s+[\"'](?:file|http|https|ftp)://"),
    ),
)


@dataclass(frozen=True)
class PaddingScanResult:
    decision: str  # "allow" | "alert" | "block"
    blocked: bool
    risk_score: float
    padding_detected: bool
    payload_offset: int | None
    matched_rules: tuple[str, ...]
    scanned_bytes: int
    total_bytes: int
    truncated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "blocked": self.blocked,
            "risk_score": round(self.risk_score, 3),
            "padding_detected": self.padding_detected,
            "payload_offset": self.payload_offset,
            "matched_rules": list(self.matched_rules),
            "scanned_bytes": self.scanned_bytes,
            "total_bytes": self.total_bytes,
            "truncated": self.truncated,
        }


class PaddingEvasionGuard:
    """Overlapping sliding-window inspector for padded and oversized HTTP request bodies."""

    def __init__(
        self,
        *,
        chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
        overlap_bytes: int = _DEFAULT_OVERLAP_BYTES,
        max_scan_bytes: int = _DEFAULT_MAX_SCAN_BYTES,
        alert_on_padding_only: bool = True,
    ) -> None:
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        if overlap_bytes < 0 or overlap_bytes >= chunk_bytes:
            raise ValueError("overlap_bytes must be >= 0 and < chunk_bytes")
        if max_scan_bytes <= 0:
            raise ValueError("max_scan_bytes must be positive")
        self._chunk_bytes = int(chunk_bytes)
        self._overlap_bytes = int(overlap_bytes)
        self._max_scan_bytes = int(max_scan_bytes)
        self._alert_on_padding_only = bool(alert_on_padding_only)

    def scan_body(self, body: bytes | bytearray | str) -> PaddingScanResult:
        """Scan an arbitrary body using bounded overlapping chunks."""
        if isinstance(body, str):
            raw = body.encode("utf-8", errors="ignore")
        else:
            raw = bytes(body)

        total_bytes = len(raw)
        if total_bytes == 0:
            return PaddingScanResult(
                decision="allow",
                blocked=False,
                risk_score=0.0,
                padding_detected=False,
                payload_offset=None,
                matched_rules=(),
                scanned_bytes=0,
                total_bytes=0,
                truncated=False,
            )

        limit = min(total_bytes, self._max_scan_bytes)
        truncated = total_bytes > self._max_scan_bytes
        step = self._chunk_bytes - self._overlap_bytes

        padding_detected = False
        matched_rules: list[str] = []
        seen_rules: set[str] = set()
        first_payload_offset: int | None = None

        offset = 0
        prev_end = 0
        carry_collapsed = ""
        ws_collapse_re = re.compile(r"[ \t\r\n\x00]+")
        while offset < limit:
            end = min(limit, offset + self._chunk_bytes)
            window_text = raw[offset:end].decode("latin-1", errors="ignore")
            fresh_text = raw[prev_end:end].decode("latin-1", errors="ignore")
            prev_end = end

            if not padding_detected and _PADDING_RUN_RE.search(window_text):
                padding_detected = True

            collapsed_fresh = ws_collapse_re.sub(" ", fresh_text)
            probe_text = (carry_collapsed + collapsed_fresh) if carry_collapsed else collapsed_fresh
            for rule_id, pattern in _DEEP_EXPLOIT_PATTERNS:
                m = pattern.search(window_text)
                if m is not None:
                    abs_pos = offset + m.start()
                    if first_payload_offset is None or abs_pos < first_payload_offset:
                        first_payload_offset = abs_pos
                    if rule_id not in seen_rules:
                        seen_rules.add(rule_id)
                        matched_rules.append(rule_id)
                elif pattern.search(probe_text):
                    if first_payload_offset is None or offset < first_payload_offset:
                        first_payload_offset = offset
                    if rule_id not in seen_rules:
                        seen_rules.add(rule_id)
                        matched_rules.append(rule_id)

            # Retain last 512 chars of collapsed stream so split keywords across >512 spaces still match.
            carry_collapsed = probe_text[-512:]
            if end >= limit:
                break
            offset += step

        if matched_rules:
            # Deep-offset padded exploit gets maximum risk score.
            score = 0.98 if (padding_detected or (first_payload_offset is not None and first_payload_offset >= 8192)) else 0.92
            return PaddingScanResult(
                decision="block",
                blocked=True,
                risk_score=score,
                padding_detected=padding_detected,
                payload_offset=first_payload_offset,
                matched_rules=tuple(matched_rules),
                scanned_bytes=limit,
                total_bytes=total_bytes,
                truncated=truncated,
            )

        if padding_detected and self._alert_on_padding_only:
            return PaddingScanResult(
                decision="alert",
                blocked=False,
                risk_score=0.55,
                padding_detected=True,
                payload_offset=None,
                matched_rules=("PAD-ANOMALY-001",),
                scanned_bytes=limit,
                total_bytes=total_bytes,
                truncated=truncated,
            )

        return PaddingScanResult(
            decision="allow",
            blocked=False,
            risk_score=0.0,
            padding_detected=padding_detected,
            payload_offset=None,
            matched_rules=(),
            scanned_bytes=limit,
            total_bytes=total_bytes,
            truncated=truncated,
        )

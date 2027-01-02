"""Session-aware Account Takeover (ATO), credential-stuffing, and password-spraying detector.

Inspired by Fastly Next-Gen WAF / Imperva WAAP ATO controls, this zero-dependency,
thread-safe detector uses bounded OrderedDict LRU state and salted SHA-256 hashing so
no raw usernames, emails, or client IPs are ever retained in memory.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import hashlib
import json
import secrets
import threading
import time
from typing import Any
from urllib.parse import parse_qs

_AUTH_PATH_TOKENS: tuple[str, ...] = (
    "/login",
    "/signin",
    "/sign-in",
    "/auth",
    "/oauth/token",
    "/session",
    "/token",
)

_IDENTITY_KEYS: tuple[str, ...] = ("username", "email", "user", "login", "account", "phone")


def is_auth_path(path: str) -> bool:
    """Return True when the request path resembles an authentication or token endpoint."""
    lower = path.lower()
    return any(tok in lower for tok in _AUTH_PATH_TOKENS)


def extract_auth_identity(body: bytes | str) -> str | None:
    """Best-effort extraction of an authentication identifier from JSON or form-encoded bodies."""
    if not body:
        return None
    text = body.decode("utf-8", errors="ignore") if isinstance(body, (bytes, bytearray)) else body
    stripped = text.strip()
    if not stripped:
        return None
    if stripped[0] == "{":
        try:
            parsed = json.loads(stripped)
        except (ValueError, TypeError):
            parsed = None
        if isinstance(parsed, dict):
            for key in _IDENTITY_KEYS:
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip().lower()
    else:
        qs = parse_qs(stripped, keep_blank_values=False)
        for key in _IDENTITY_KEYS:
            vals = qs.get(key)
            if vals and vals[0].strip():
                return vals[0].strip().lower()
    return None


@dataclass(frozen=True)
class ATODecision:
    decision: str  # "allow" | "alert" | "block"
    blocked: bool
    risk_score: float
    rule_ids: tuple[str, ...]
    reasons: tuple[str, ...]
    source_failures: int
    distinct_accounts_from_source: int
    account_failures: int
    distinct_sources_for_account: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "blocked": self.blocked,
            "risk_score": round(self.risk_score, 3),
            "rule_ids": list(self.rule_ids),
            "reasons": list(self.reasons),
            "source_failures": self.source_failures,
            "distinct_accounts_from_source": self.distinct_accounts_from_source,
            "account_failures": self.account_failures,
            "distinct_sources_for_account": self.distinct_sources_for_account,
        }


class ATOGuard:
    """Bounded-memory, privacy-safe sliding-window ATO & credential-stuffing detector."""

    def __init__(
        self,
        *,
        window_seconds: float = 60.0,
        brute_force_threshold: int = 5,
        credential_stuffing_accounts: int = 4,
        password_spray_sources: int = 3,
        max_sources: int = 4096,
        max_accounts: int = 4096,
        max_events_per_key: int = 64,
        salt: str | None = None,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if brute_force_threshold < 2 or credential_stuffing_accounts < 2 or password_spray_sources < 2:
            raise ValueError("thresholds must be >= 2")
        if max_sources <= 0 or max_accounts <= 0:
            raise ValueError("max_sources and max_accounts must be positive")
        if max_events_per_key < 2:
            raise ValueError("max_events_per_key must be >= 2")
        self._window = float(window_seconds)
        self._brute_threshold = int(brute_force_threshold)
        self._stuffing_accounts = int(credential_stuffing_accounts)
        self._spray_sources = int(password_spray_sources)
        self._max_sources = int(max_sources)
        self._max_accounts = int(max_accounts)
        self._max_events_per_key = max(
            int(max_events_per_key),
            self._brute_threshold,
            self._stuffing_accounts,
            self._spray_sources,
        )
        self._salt = salt if salt is not None else secrets.token_hex(16)
        self._lock = threading.Lock()
        # source_hash -> deque[(ts, account_hash)]
        self._by_source: OrderedDict[str, deque[tuple[float, str]]] = OrderedDict()
        # account_hash -> deque[(ts, source_hash)]
        self._by_account: OrderedDict[str, deque[tuple[float, str]]] = OrderedDict()
        self._total_events = 0
        self._total_blocks = 0

    def _hash_token(self, namespace: str, raw: str) -> str:
        digest = hashlib.sha256(f"{self._salt}:{namespace}:{raw}".encode("utf-8", errors="ignore")).hexdigest()
        return digest[:20]

    @staticmethod
    def _prune(entries: deque[tuple[float, str]], cutoff: float) -> None:
        while entries and entries[0][0] < cutoff:
            entries.popleft()

    def _touch_lru(
        self,
        store: OrderedDict[str, deque[tuple[float, str]]],
        key: str,
        max_size: int,
    ) -> deque[tuple[float, str]]:
        if key in store:
            store.move_to_end(key)
            return store[key]
        while len(store) >= max_size:
            store.popitem(last=False)
        dq: deque[tuple[float, str]] = deque(maxlen=self._max_events_per_key)
        store[key] = dq
        return dq

    def record_auth_attempt(
        self,
        source_ip: str,
        username: str | None,
        *,
        success: bool = False,
        now: float | None = None,
    ) -> ATODecision:
        """Record an authentication attempt and return an ATO risk decision."""
        ts = time.monotonic() if now is None else float(now)
        cutoff = ts - self._window
        src_hash = self._hash_token("src", (source_ip or "unknown").strip())
        acct_hash = self._hash_token("acct", (username or "anonymous").strip().lower())

        with self._lock:
            self._total_events += 1
            if success:
                # Successful login clears single-account streak only if no active spray/stuffing.
                src_dq = self._by_source.get(src_hash)
                if src_dq is not None:
                    self._prune(src_dq, cutoff)
                    if len({a for _, a in src_dq}) < self._stuffing_accounts:
                        self._by_source[src_hash] = deque(
                            (item for item in src_dq if item[1] != acct_hash),
                            maxlen=self._max_events_per_key,
                        )
                        if not self._by_source[src_hash]:
                            del self._by_source[src_hash]
                acct_dq = self._by_account.get(acct_hash)
                if acct_dq is not None:
                    self._prune(acct_dq, cutoff)
                    if len({s for _, s in acct_dq}) < self._spray_sources:
                        self._by_account[acct_hash] = deque(
                            (item for item in acct_dq if item[1] != src_hash),
                            maxlen=self._max_events_per_key,
                        )
                        if not self._by_account[acct_hash]:
                            del self._by_account[acct_hash]
                return ATODecision("allow", False, 0.0, (), (), 0, 0, 0, 0)

            src_dq = self._touch_lru(self._by_source, src_hash, self._max_sources)
            self._prune(src_dq, cutoff)
            src_dq.append((ts, acct_hash))

            acct_dq = self._touch_lru(self._by_account, acct_hash, self._max_accounts)
            self._prune(acct_dq, cutoff)
            acct_dq.append((ts, src_hash))

            src_failures = len(src_dq)
            distinct_accts = len({a for _, a in src_dq})
            acct_failures = len(acct_dq)
            distinct_srcs = len({s for _, s in acct_dq})

            rule_ids: list[str] = []
            reasons: list[str] = []
            risk = 0.0

            if acct_failures >= self._brute_threshold:
                rule_ids.append("ATO-BRUTE-001")
                reasons.append("Single-account brute-force failure burst exceeded threshold")
                risk = max(risk, 0.90)

            if distinct_accts >= self._stuffing_accounts:
                rule_ids.append("ATO-STUFF-001")
                reasons.append("Credential stuffing detected: single source failing across multiple accounts")
                risk = max(risk, 0.95)

            if distinct_srcs >= self._spray_sources:
                rule_ids.append("ATO-SPRAY-001")
                reasons.append("Distributed password spraying detected across multiple sources")
                risk = max(risk, 0.93)

            if not rule_ids:
                # Early warning alert when approaching thresholds
                if (
                    acct_failures == self._brute_threshold - 1
                    or distinct_accts == self._stuffing_accounts - 1
                ):
                    return ATODecision(
                        decision="alert",
                        blocked=False,
                        risk_score=0.55,
                        rule_ids=("ATO-WARN-001",),
                        reasons=("Elevated authentication failure velocity approaching ATO threshold",),
                        source_failures=src_failures,
                        distinct_accounts_from_source=distinct_accts,
                        account_failures=acct_failures,
                        distinct_sources_for_account=distinct_srcs,
                    )
                return ATODecision(
                    decision="allow",
                    blocked=False,
                    risk_score=0.0,
                    rule_ids=(),
                    reasons=(),
                    source_failures=src_failures,
                    distinct_accounts_from_source=distinct_accts,
                    account_failures=acct_failures,
                    distinct_sources_for_account=distinct_srcs,
                )

            if len(rule_ids) > 1:
                risk = min(0.99, risk + 0.03 * (len(rule_ids) - 1))
            self._total_blocks += 1
            return ATODecision(
                decision="block",
                blocked=True,
                risk_score=risk,
                rule_ids=tuple(rule_ids),
                reasons=tuple(reasons),
                source_failures=src_failures,
                distinct_accounts_from_source=distinct_accts,
                account_failures=acct_failures,
                distinct_sources_for_account=distinct_srcs,
            )

    def stats(self) -> dict[str, int]:
        """Return bounded-memory observability counters (no PII)."""
        with self._lock:
            return {
                "tracked_sources": len(self._by_source),
                "tracked_accounts": len(self._by_account),
                "max_sources": self._max_sources,
                "max_accounts": self._max_accounts,
                "max_events_per_key": self._max_events_per_key,
                "total_events": self._total_events,
                "total_blocks": self._total_blocks,
            }

"""Passive API endpoint discovery, shadow-route inventory, and privacy-safe BOLA/IDOR enumeration detection."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import re
import secrets
import threading
import time
from typing import Any, Iterable
from urllib.parse import unquote, urlsplit

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_INT_RE = re.compile(r"^\d+$")
_HEX_TOKEN_RE = re.compile(r"^[0-9a-fA-F]{16,}$")
_OPAQUE_ID_RE = re.compile(r"^(?=.*[0-9])(?=.*[A-Za-z])[A-Za-z0-9_-]{16,}$")
_PARAM_PLACEHOLDER_RE = re.compile(r"^\{[^{}]+\}$")


def _normalize_documented_template(template: str) -> str:
    parts = [seg for seg in template.split("/") if seg]
    if not parts:
        return "/"
    return "/" + "/".join("{param}" if _PARAM_PLACEHOLDER_RE.match(seg) else seg for seg in parts)


def canonicalize_path(uri: str) -> tuple[str, tuple[str, ...]]:
    """Strip query/fragment, decode percent-encoding, and collapse dynamic IDs into bounded templates.

    Handles malformed absolute URIs gracefully without raising ``ValueError``.
    Returns ``(template_path, extracted_object_ids)``.
    """
    raw = str(uri or "/").strip()
    try:
        path = urlsplit(raw).path or "/"
    except ValueError:
        no_query = raw.split("?", 1)[0].split("#", 1)[0]
        if "://" in no_query:
            after_scheme = no_query.split("://", 1)[1]
            path = "/" + after_scheme.split("/", 1)[1] if "/" in after_scheme else "/"
        else:
            path = no_query or "/"
    if not path.startswith("/"):
        path = "/" + path

    raw_segments = [seg for seg in path.split("/") if seg]
    if not raw_segments:
        return "/", ()

    template_parts: list[str] = []
    extracted_ids: list[str] = []
    for raw_seg in raw_segments:
        seg = unquote(raw_seg)
        if "%" in seg:
            seg = unquote(seg)
        if _INT_RE.match(seg):
            template_parts.append("{int}")
            extracted_ids.append(seg)
        elif _UUID_RE.match(seg):
            template_parts.append("{uuid}")
            extracted_ids.append(seg.lower())
        elif _HEX_TOKEN_RE.match(seg):
            template_parts.append("{hex}")
            extracted_ids.append(seg.lower())
        elif _OPAQUE_ID_RE.match(seg):
            template_parts.append("{id}")
            extracted_ids.append(seg)
        else:
            template_parts.append(seg)

    return "/" + "/".join(template_parts), tuple(extracted_ids)


@dataclass
class EndpointRecord:
    method: str
    template: str
    total_hits: int = 0
    allow_hits: int = 0
    alert_hits: int = 0
    block_hits: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0
    shadow: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "template": self.template,
            "total_hits": self.total_hits,
            "decisions": {
                "allow": self.allow_hits,
                "alert": self.alert_hits,
                "block": self.block_hits,
            },
            "first_seen": round(self.first_seen, 3),
            "last_seen": round(self.last_seen, 3),
            "shadow": self.shadow,
        }


class APIEndpointInventory:
    """Thread-safe bounded-memory passive API route inventory with shadow endpoint detection."""

    def __init__(
        self,
        *,
        max_endpoints: int = 1024,
        documented_routes: Iterable[tuple[str, str]] | None = None,
    ) -> None:
        if max_endpoints <= 0:
            raise ValueError("max_endpoints must be positive")
        self._max_endpoints = max_endpoints
        self._lock = threading.Lock()
        self._endpoints: OrderedDict[tuple[str, str], EndpointRecord] = OrderedDict()
        self._documented: set[tuple[str, str]] | None = None
        if documented_routes is not None:
            self.set_documented_routes(documented_routes)

    def set_documented_routes(self, documented_routes: Iterable[tuple[str, str]]) -> None:
        """Load or replace the documented route allowlist and recompute shadow flags."""
        normalized = {
            (str(method).upper().strip(), _normalize_documented_template(canonicalize_path(route)[0]))
            for method, route in documented_routes
        }
        with self._lock:
            self._documented = normalized
            for (verb, template), rec in self._endpoints.items():
                rec.shadow = (verb, _normalize_documented_template(template)) not in normalized

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._endpoints)

    def record(
        self,
        method: str,
        uri: str,
        decision: str = "allow",
        *,
        now: float | None = None,
    ) -> EndpointRecord:
        verb = str(method or "GET").upper().strip() or "GET"
        template, _ = canonicalize_path(uri)
        ts = time.time() if now is None else float(now)
        key = (verb, template)
        norm_decision = str(decision or "allow").lower().strip()

        with self._lock:
            rec = self._endpoints.get(key)
            if rec is None:
                is_shadow = (
                    self._documented is not None
                    and (verb, _normalize_documented_template(template)) not in self._documented
                )
                rec = EndpointRecord(
                    method=verb,
                    template=template,
                    first_seen=ts,
                    last_seen=ts,
                    shadow=is_shadow,
                )
                self._endpoints[key] = rec
            else:
                self._endpoints.move_to_end(key)
                rec.last_seen = ts

            rec.total_hits += 1
            if norm_decision == "block":
                rec.block_hits += 1
            elif norm_decision == "alert":
                rec.alert_hits += 1
            else:
                rec.allow_hits += 1

            while len(self._endpoints) > self._max_endpoints:
                self._endpoints.popitem(last=False)

            return EndpointRecord(
                method=rec.method,
                template=rec.template,
                total_hits=rec.total_hits,
                allow_hits=rec.allow_hits,
                alert_hits=rec.alert_hits,
                block_hits=rec.block_hits,
                first_seen=rec.first_seen,
                last_seen=rec.last_seen,
                shadow=rec.shadow,
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            items = [rec.to_dict() for rec in self._endpoints.values()]
        items.sort(key=lambda item: (-item["total_hits"], item["template"], item["method"]))
        shadow_count = sum(1 for item in items if item["shadow"])
        return {
            "total_endpoints": len(items),
            "shadow_endpoints": shadow_count,
            "max_endpoints": self._max_endpoints,
            "documented_spec_loaded": self._documented is not None,
            "endpoints": items,
        }

    def shadow_endpoints(self) -> list[dict[str, Any]]:
        return [item for item in self.snapshot()["endpoints"] if item["shadow"]]


@dataclass(frozen=True)
class BOLASignal:
    detected: bool
    reason: str | None
    score: float
    distinct_object_count: int
    sequential_run_length: int
    template: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected": self.detected,
            "reason": self.reason,
            "score": self.score,
            "distinct_object_count": self.distinct_object_count,
            "sequential_run_length": self.sequential_run_length,
            "template": self.template,
        }


class _SubjectWindow:
    __slots__ = ("seen_hashes", "last_numeric_ts", "last_masked_numeric", "sequential_run", "sequential_dir", "sequential_run_start_ts")

    def __init__(self) -> None:
        self.seen_hashes: dict[str, float] = {}
        self.last_numeric_ts: float = 0.0
        self.last_masked_numeric: int | None = None
        self.sequential_run: int = 0
        self.sequential_dir: int = 0
        self.sequential_run_start_ts: float = 0.0


def _hash_object_id(raw_id: str) -> str:
    return hashlib.sha256(raw_id.encode("utf-8", errors="ignore")).hexdigest()[:16]


class BOLAEnumerationDetector:
    """Privacy-safe BOLA/IDOR object-ID enumeration detector.

    Tracks per-(subject_fingerprint, method, template) distinct object IDs as
    irreversible truncated SHA-256 digests and masks numeric delta state with a
    per-instance random offset so raw object identifiers are never retained.
    """

    def __init__(
        self,
        *,
        window_seconds: float = 60.0,
        distinct_threshold: int = 10,
        sequential_threshold: int = 5,
        max_subjects: int = 4096,
        max_hashes_per_subject: int = 128,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if distinct_threshold < 2 or sequential_threshold < 2:
            raise ValueError("thresholds must be >= 2")
        if max_subjects <= 0:
            raise ValueError("max_subjects must be positive")
        self._window_seconds = float(window_seconds)
        self._distinct_threshold = int(distinct_threshold)
        self._sequential_threshold = int(sequential_threshold)
        self._max_subjects = int(max_subjects)
        self._max_hashes_per_subject = int(max_hashes_per_subject)
        self._numeric_offset = secrets.randbits(63) | 1
        self._lock = threading.Lock()
        self._state: OrderedDict[tuple[str, str, str], _SubjectWindow] = OrderedDict()

    @property
    def tracked_keys(self) -> int:
        with self._lock:
            return len(self._state)

    def record(
        self,
        subject_fingerprint: str,
        method: str,
        uri: str,
        *,
        now: float | None = None,
    ) -> BOLASignal:
        template, extracted_ids = canonicalize_path(uri)
        if not extracted_ids:
            return BOLASignal(
                detected=False,
                reason=None,
                score=0.0,
                distinct_object_count=0,
                sequential_run_length=0,
                template=template,
            )

        ts = time.time() if now is None else float(now)
        cutoff = ts - self._window_seconds
        verb = str(method or "GET").upper().strip() or "GET"
        key = (str(subject_fingerprint or "anonymous")[:64], verb, template)
        obj_token = "|".join(extracted_ids)
        obj_hash = _hash_object_id(obj_token)
        masked_numeric = (
            int(extracted_ids[-1]) + self._numeric_offset
            if _INT_RE.match(extracted_ids[-1])
            else None
        )

        with self._lock:
            bucket = self._state.get(key)
            if bucket is None:
                bucket = _SubjectWindow()
                self._state[key] = bucket
            else:
                self._state.move_to_end(key)

            expired = [h for h, seen_ts in bucket.seen_hashes.items() if seen_ts < cutoff]
            for h in expired:
                del bucket.seen_hashes[h]

            bucket.seen_hashes[obj_hash] = ts
            if len(bucket.seen_hashes) > self._max_hashes_per_subject:
                oldest_hash = min(bucket.seen_hashes, key=bucket.seen_hashes.__getitem__)
                del bucket.seen_hashes[oldest_hash]

            if masked_numeric is not None:
                within_window = (
                    bucket.last_masked_numeric is not None
                    and bucket.last_numeric_ts >= cutoff
                    and bucket.sequential_run_start_ts >= cutoff
                )
                if within_window:
                    delta = masked_numeric - bucket.last_masked_numeric
                    if delta in (1, -1):
                        if bucket.sequential_dir in (0, delta):
                            bucket.sequential_run += 1
                            bucket.sequential_dir = delta
                        else:
                            bucket.sequential_run = 2
                            bucket.sequential_dir = delta
                            bucket.sequential_run_start_ts = bucket.last_numeric_ts
                    elif delta != 0:
                        bucket.sequential_run = 1
                        bucket.sequential_dir = 0
                        bucket.sequential_run_start_ts = ts
                else:
                    bucket.sequential_run = 1
                    bucket.sequential_dir = 0
                    bucket.sequential_run_start_ts = ts
                bucket.last_masked_numeric = masked_numeric
                bucket.last_numeric_ts = ts
            else:
                bucket.sequential_run = 0
                bucket.sequential_dir = 0
                bucket.sequential_run_start_ts = 0.0
                bucket.last_masked_numeric = None
                bucket.last_numeric_ts = 0.0

            distinct_count = len(bucket.seen_hashes)
            seq_run = bucket.sequential_run

            while len(self._state) > self._max_subjects:
                self._state.popitem(last=False)

        if seq_run >= self._sequential_threshold:
            return BOLASignal(
                detected=True,
                reason="bola_sequential_id_enumeration",
                score=0.92,
                distinct_object_count=distinct_count,
                sequential_run_length=seq_run,
                template=template,
            )

        if distinct_count >= self._distinct_threshold:
            return BOLASignal(
                detected=True,
                reason="bola_high_cardinality_object_sweep",
                score=0.88,
                distinct_object_count=distinct_count,
                sequential_run_length=seq_run,
                template=template,
            )

        return BOLASignal(
            detected=False,
            reason=None,
            score=0.0,
            distinct_object_count=distinct_count,
            sequential_run_length=seq_run,
            template=template,
        )

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import re
from typing import Mapping

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from waf.core.models import DetectionSignal

_PASSWD_RE = re.compile(rb"root:x:0:0:|/bin/(?:ba)?sh|/usr/sbin/nologin", re.I)
_AWS_KEY_RE = re.compile(rb"AK" + rb"IA[0-9A-Z]{16}|aws_secret_" + rb"access_key", re.I)
_PRIVKEY_RE = re.compile(rb"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE " + rb"KEY-----")
_SQL_ERR_RE = re.compile(
    rb"psycopg2\.errors|syntax error at or near|mysql_fetch|sqlite3\.operationalerror|pg_query|ora-\d{5}|sqlstate\[",
    re.I,
)
_SSN_RE = re.compile(rb"\b\d{3}-\d{2}-\d{4}\b")
_CC_RE = re.compile(rb"\b(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6011)[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b")
_SECRET_ASSIGN_RE = re.compile(
    rb"(?:password|passwd|api[_-]?key|access[_-]?token|secret[_-]?key|client[_-]?secret|debug[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9/+=_.-]{6,}",
    re.I,
)

MAX_SCAN_BYTES = 262_144


def _luhn_valid(digits: str) -> bool:
    if len(digits) < 13 or len(digits) > 19 or not digits.isdigit():
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _contains_valid_card(body: bytes) -> bool:
    for match in _CC_RE.finditer(body):
        digits = match.group(0).replace(b"-", b"").replace(b" ", b"").decode("ascii", errors="ignore")
        if _luhn_valid(digits):
            return True
    return False


@dataclass(frozen=True, slots=True)
class ResponseEnvelope:
    status: int
    headers: Mapping[str, str]
    body: bytes = b""


class OutboundResponseFeatureExtractor:
    schema_version = "http-response-v1"

    @staticmethod
    def _entropy(body: bytes) -> float:
        if not body:
            return 0.0
        counts = np.bincount(np.frombuffer(body, dtype=np.uint8), minlength=256)
        probs = counts[counts > 0] / len(body)
        return float(-np.sum(probs * np.log2(probs)))

    def extract_with_signals(self, response: ResponseEnvelope) -> tuple[tuple[str, ...], tuple[float, ...], tuple[str, ...]]:
        full_len = len(response.body)
        scan_body = response.body[:MAX_SCAN_BYTES]
        body_lower = scan_body.lower()
        headers_lower = {str(k).lower(): str(v) for k, v in response.headers.items()}
        content_type = headers_lower.get("content-type", "").lower()
        location_hdr = headers_lower.get("location", "")

        has_script = b"<script" in body_lower
        has_sql_err = bool(_SQL_ERR_RE.search(scan_body))
        has_stack_kw = any(token in body_lower for token in (b"traceback", b"stack trace", b"exception", b"at java."))
        has_passwd = bool(_PASSWD_RE.search(scan_body))
        has_aws_key = bool(_AWS_KEY_RE.search(scan_body))
        has_privkey = bool(_PRIVKEY_RE.search(scan_body))
        has_secret_assign = bool(_SECRET_ASSIGN_RE.search(scan_body))
        has_pii = bool(_SSN_RE.search(scan_body)) or _contains_valid_card(scan_body)

        stack_hits = sum(
            body_lower.count(token) for token in (b"traceback", b"stack trace", b"exception", b"at java.")
        ) + (1 if has_sql_err else 0)
        error_hits = (
            body_lower.count(b"internal server error")
            + (1 if has_secret_assign else 0)
            + int(has_passwd or has_aws_key or has_privkey)
        )

        names = (
            "status",
            "body_length_log",
            "body_entropy",
            "header_count",
            "content_type_html",
            "content_type_json",
            "set_cookie_present",
            "script_token_count",
            "stack_trace_token_count",
            "error_token_count",
            "location_length_log",
        )
        values = (
            float(max(0, min(599, response.status))) / 599.0,
            math.log1p(min(full_len, 10_485_760)),
            self._entropy(scan_body),
            min(len(headers_lower), 128) / 128.0,
            1.0 if "html" in content_type else 0.0,
            1.0 if "json" in content_type else 0.0,
            1.0 if "set-cookie" in headers_lower else 0.0,
            float(body_lower.count(b"<script")),
            float(stack_hits),
            float(error_hits),
            math.log1p(min(len(location_hdr), 8192)),
        )

        reasons: list[str] = []
        if has_script:
            reasons.append("outbound signal: script-bearing response")
        if has_stack_kw or has_sql_err:
            reasons.append("outbound signal: stack-trace/error disclosure")
        if has_secret_assign or has_aws_key:
            reasons.append("outbound signal: sensitive-token pattern")
        if has_passwd:
            reasons.append("outbound signal: system file exfiltration (/etc/passwd)")
        if has_privkey:
            reasons.append("outbound signal: private key exfiltration")
        if has_pii:
            reasons.append("outbound signal: PII/payment card exfiltration")
        if full_len > 1_000_000:
            reasons.append("outbound signal: unusually large response body")

        return names, values, tuple(reasons)

    def extract(self, response: ResponseEnvelope) -> tuple[tuple[str, ...], tuple[float, ...]]:
        names, values, _ = self.extract_with_signals(response)
        return names, values


@dataclass(slots=True)
class OutboundAnomalyDetector:
    feature_names: tuple[str, ...]
    model: object
    decision_threshold: float
    baseline_version: str
    name: str = "outbound-oneclasssvm-v1"
    _extractor: OutboundResponseFeatureExtractor = field(default_factory=OutboundResponseFeatureExtractor, init=False, repr=False)

    def __getstate__(self):
        return {
            "feature_names": self.feature_names,
            "model": self.model,
            "decision_threshold": self.decision_threshold,
            "baseline_version": self.baseline_version,
            "name": self.name,
        }

    def __setstate__(self, state):
        self.feature_names = tuple(state["feature_names"])
        self.model = state["model"]
        self.decision_threshold = float(state["decision_threshold"])
        self.baseline_version = str(state["baseline_version"])
        self.name = str(state.get("name", "outbound-oneclasssvm-v1"))
        self._extractor = OutboundResponseFeatureExtractor()

    @classmethod
    def train_default(cls, samples: int = 1600, seed: int = 42) -> "OutboundAnomalyDetector":
        rng = random.Random(seed)
        extractor = OutboundResponseFeatureExtractor()
        rows: list[list[float]] = []
        names: tuple[str, ...] | None = None
        json_templates = (
            lambda r: (b'{"ok":true,"items":[' + b"0," * r.randint(1, 15) + b"1]}"),
            lambda r: f'{{"status":"ok","items":[{{"id":{r.randint(1,99)},"name":"Widget"}}]}}'.encode(),
            lambda r: f'{{"data":{{"count":{r.randint(0,500)},"page":{r.randint(1,10)}}},"message":"success"}}'.encode(),
            lambda r: f'{{"ok":true,"items":[1,2,3],"note":"normal response text #{r.randint(1,99)}"}}'.encode(),
        )
        for _ in range(max(128, samples)):
            status = rng.choice((200, 200, 200, 201, 204, 304))
            content_type = rng.choice(("application/json", "text/html", "text/plain"))
            size = rng.randint(20, 8000)
            if status == 204:
                body = b""
            elif content_type == "application/json":
                body = rng.choice(json_templates)(rng)[:size]
            elif content_type == "text/html":
                body = b"<html><body><h1>OK</h1><p>item</p></body></html>"[:size]
            else:
                body = (b"OK\n" + (b"item " * rng.randint(1, 1000)))[:size]
            headers = {"Content-Type": content_type}
            if rng.random() < 0.18:
                headers["Cache-Control"] = "no-store"
            if rng.random() < 0.08:
                headers["Set-Cookie"] = "session=opaque"
            names, values = extractor.extract(ResponseEnvelope(status, headers, body))
            names = tuple(names)
            rows.append(list(values))
        X = np.asarray(rows, dtype=float)
        pipeline = make_pipeline(
            StandardScaler(),
            OneClassSVM(kernel="rbf", gamma="scale", nu=0.025),
        )
        pipeline.fit(X)
        decision_scores = pipeline.decision_function(X)
        threshold = float(np.quantile(decision_scores, 0.025))
        return cls(names or (), pipeline, threshold, f"outbound-baseline-v2-s{len(rows)}-seed{seed}")

    def detect(self, response: ResponseEnvelope) -> DetectionSignal:
        _, values, reasons = self._extractor.extract_with_signals(response)
        raw = float(self.model.decision_function(np.asarray([values], dtype=float))[0])
        scale = max(abs(self.decision_threshold), 0.5)
        margin = (self.decision_threshold - raw) / scale
        score = 1.0 / (1.0 + math.exp(max(-60.0, min(60.0, -8.0 * margin))))
        score = min(1.0, max(0.0, score))

        if reasons:
            score = max(score, 0.94)
        confidence = min(1.0, abs(score - 0.5) * 2.0)

        return DetectionSignal(
            detector=self.name,
            score=round(score, 6),
            confidence=round(confidence, 6),
            reasons=reasons,
            metadata={
                "feature_schema": self._extractor.schema_version,
                "baseline_version": self.baseline_version,
                "direction": "outbound",
                "raw_response_retained": False,
            },
        )

    def evaluate(self, responses: list[ResponseEnvelope]) -> dict[str, float | int | str]:
        signals = [self.detect(response) for response in responses]
        return {
            "samples": len(signals),
            "anomaly_rate": float(sum(s.score >= 0.5 for s in signals) / max(1, len(signals))),
            "evaluation_scope": "deterministic synthetic HTTP response workload",
        }

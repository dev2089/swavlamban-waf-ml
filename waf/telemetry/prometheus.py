"""Zero-dependency Prometheus / OpenMetrics telemetry exporter for Swavlamban WAF-ML.

Privacy & cardinality guarantees:
- Raw IPs, URLs, query strings, headers, and payloads are NEVER accepted as labels.
- Decision labels are restricted to {"allow", "alert", "block", "other"}.
- Rule ID and detector labels are sanitized and bounded with an "other" overflow bucket.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import math
import re
import threading
from typing import Any

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

DEFAULT_LATENCY_BUCKETS_MS: tuple[float, ...] = (
    0.5,
    1.0,
    2.0,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
)

_ALLOWED_DECISIONS = frozenset({"allow", "alert", "block"})
_SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,48}$")
_SAFE_METRIC_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")


def _escape_label_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _normalize_decision(decision: str) -> str:
    cleaned = str(decision).strip().lower()
    return cleaned if cleaned in _ALLOWED_DECISIONS else "other"


def _sanitize_label(value: str, seen: dict[str, int], max_labels: int) -> str:
    cleaned = str(value).strip()
    if not cleaned or not _SAFE_LABEL_RE.match(cleaned):
        return "other"
    if cleaned in seen:
        return cleaned
    if len(seen) >= max_labels:
        return "other"
    return cleaned


def _format_float(value: float) -> str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    if value == int(value):
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


class _LatencyHistogram:
    """Thread-safe cumulative histogram stored in milliseconds."""

    def __init__(self, buckets: tuple[float, ...]) -> None:
        self.buckets: tuple[float, ...] = tuple(sorted(b for b in buckets if b > 0 and math.isfinite(b)))
        self._counts: list[int] = [0] * len(self.buckets)
        self._inf_count: int = 0
        self._sum: float = 0.0

    def observe(self, value_ms: float) -> None:
        if not math.isfinite(value_ms) or value_ms < 0:
            value_ms = 0.0
        self._inf_count += 1
        self._sum += value_ms
        for idx, upper in enumerate(self.buckets):
            if value_ms <= upper:
                self._counts[idx] += 1

    def render(self, metric_name: str, help_text: str) -> list[str]:
        lines = [
            f"# HELP {metric_name} {help_text}",
            f"# TYPE {metric_name} histogram",
        ]
        for upper, count in zip(self.buckets, self._counts):
            lines.append(f'{metric_name}_bucket{{le="{_format_float(upper)}"}} {count}')
        lines.append(f'{metric_name}_bucket{{le="+Inf"}} {self._inf_count}')
        lines.append(f"{metric_name}_sum {_format_float(self._sum)}")
        lines.append(f"{metric_name}_count {self._inf_count}")
        return lines

    def snapshot(self) -> dict[str, Any]:
        return {
            "count": self._inf_count,
            "sum_ms": round(self._sum, 6),
            "buckets": {
                _format_float(upper): count
                for upper, count in zip(self.buckets, self._counts)
            },
        }


class PrometheusMetricsRegistry:
    """Thread-safe, bounded-cardinality metrics registry for Swavlamban WAF-ML."""

    def __init__(
        self,
        *,
        latency_buckets_ms: tuple[float, ...] = DEFAULT_LATENCY_BUCKETS_MS,
        max_rule_labels: int = 128,
        max_detector_labels: int = 32,
    ) -> None:
        if max_rule_labels <= 0 or max_detector_labels <= 0:
            raise ValueError("label caps must be positive integers")
        self._lock = threading.Lock()
        self._max_rule_labels = max_rule_labels
        self._max_detector_labels = max_detector_labels

        self._inbound_decisions: dict[str, int] = {"allow": 0, "alert": 0, "block": 0}
        self._outbound_decisions: dict[str, int] = {"allow": 0, "alert": 0, "block": 0}
        self._outbound_leaks_total: int = 0
        self._rule_hits: dict[str, int] = {}
        self._detector_signals: dict[str, int] = {}
        self._inbound_latency = _LatencyHistogram(latency_buckets_ms)
        self._outbound_latency = _LatencyHistogram(latency_buckets_ms)
        self._static_gauges: dict[str, tuple[str, float]] = {}
        self._gauge_providers: dict[str, tuple[str, Callable[[], float]]] = {}

    def record_inbound(
        self,
        *,
        decision: str,
        latency_ms: float = 0.0,
        rule_ids: Sequence[str] = (),
        detectors: Sequence[str] = (),
    ) -> None:
        key = _normalize_decision(decision)
        with self._lock:
            self._inbound_decisions[key] = self._inbound_decisions.get(key, 0) + 1
            self._inbound_latency.observe(latency_ms)
            for rid in rule_ids:
                safe_rid = _sanitize_label(rid, self._rule_hits, self._max_rule_labels)
                self._rule_hits[safe_rid] = self._rule_hits.get(safe_rid, 0) + 1
            for det in detectors:
                safe_det = _sanitize_label(det, self._detector_signals, self._max_detector_labels)
                self._detector_signals[safe_det] = self._detector_signals.get(safe_det, 0) + 1

    def record_outbound(
        self,
        *,
        decision: str,
        latency_ms: float = 0.0,
        leak_detected: bool = False,
    ) -> None:
        key = _normalize_decision(decision)
        with self._lock:
            self._outbound_decisions[key] = self._outbound_decisions.get(key, 0) + 1
            self._outbound_latency.observe(latency_ms)
            if leak_detected:
                self._outbound_leaks_total += 1

    def set_gauge(self, name: str, value: float, help_text: str = "") -> None:
        if not _SAFE_METRIC_RE.match(name):
            raise ValueError(f"invalid Prometheus metric name: {name!r}")
        if not math.isfinite(value):
            raise ValueError("gauge value must be finite")
        with self._lock:
            existing_help = self._static_gauges[name][0] if name in self._static_gauges else ""
            self._static_gauges[name] = (help_text or existing_help or name, float(value))

    def register_gauge(self, name: str, help_text: str, provider: Callable[[], float]) -> None:
        if not _SAFE_METRIC_RE.match(name):
            raise ValueError(f"invalid Prometheus metric name: {name!r}")
        with self._lock:
            self._gauge_providers[name] = (help_text, provider)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            gauges: dict[str, float] = {k: v[1] for k, v in self._static_gauges.items()}
            providers = list(self._gauge_providers.items())
            data: dict[str, Any] = {
                "inbound_decisions": dict(self._inbound_decisions),
                "outbound_decisions": dict(self._outbound_decisions),
                "outbound_leaks_total": self._outbound_leaks_total,
                "rule_hits": dict(self._rule_hits),
                "detector_signals": dict(self._detector_signals),
                "inbound_latency_ms": self._inbound_latency.snapshot(),
                "outbound_latency_ms": self._outbound_latency.snapshot(),
            }
        for name, (_, fn) in providers:
            try:
                val = float(fn())
                if math.isfinite(val):
                    gauges[name] = val
            except Exception:
                continue
        data["gauges"] = gauges
        return data

    def render_prometheus(self) -> str:
        lines: list[str] = []
        with self._lock:
            lines.append("# HELP swavlamban_waf_inbound_decisions_total Total inbound WAF decisions by outcome.")
            lines.append("# TYPE swavlamban_waf_inbound_decisions_total counter")
            for decision in sorted(self._inbound_decisions):
                lines.append(
                    f'swavlamban_waf_inbound_decisions_total{{decision="{_escape_label_value(decision)}"}} '
                    f"{self._inbound_decisions[decision]}"
                )

            lines.append("# HELP swavlamban_waf_outbound_decisions_total Total outbound DLP decisions by outcome.")
            lines.append("# TYPE swavlamban_waf_outbound_decisions_total counter")
            for decision in sorted(self._outbound_decisions):
                lines.append(
                    f'swavlamban_waf_outbound_decisions_total{{decision="{_escape_label_value(decision)}"}} '
                    f"{self._outbound_decisions[decision]}"
                )

            lines.append("# HELP swavlamban_waf_outbound_leaks_total Total outbound responses flagged for potential data leaks.")
            lines.append("# TYPE swavlamban_waf_outbound_leaks_total counter")
            lines.append(f"swavlamban_waf_outbound_leaks_total {self._outbound_leaks_total}")

            if self._rule_hits:
                lines.append("# HELP swavlamban_waf_rule_hits_total Total rule matches by bounded rule ID.")
                lines.append("# TYPE swavlamban_waf_rule_hits_total counter")
                for rule_id in sorted(self._rule_hits):
                    lines.append(
                        f'swavlamban_waf_rule_hits_total{{rule_id="{_escape_label_value(rule_id)}"}} '
                        f"{self._rule_hits[rule_id]}"
                    )

            if self._detector_signals:
                lines.append("# HELP swavlamban_waf_detector_signals_total Total detector signals emitted by bounded detector name.")
                lines.append("# TYPE swavlamban_waf_detector_signals_total counter")
                for detector in sorted(self._detector_signals):
                    lines.append(
                        f'swavlamban_waf_detector_signals_total{{detector="{_escape_label_value(detector)}"}} '
                        f"{self._detector_signals[detector]}"
                    )

            lines.extend(
                self._inbound_latency.render(
                    "swavlamban_waf_decision_latency_ms",
                    "Inbound WAF decision latency distribution in milliseconds.",
                )
            )
            lines.extend(
                self._outbound_latency.render(
                    "swavlamban_waf_outbound_latency_ms",
                    "Outbound DLP inspection latency distribution in milliseconds.",
                )
            )

            static_gauges = dict(self._static_gauges)
            providers = list(self._gauge_providers.items())

        for name in sorted(static_gauges):
            help_text, value = static_gauges[name]
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} gauge")
            lines.append(f"{name} {_format_float(value)}")

        for name, (help_text, fn) in sorted(providers, key=lambda item: item[0]):
            try:
                value = float(fn())
            except Exception:
                continue
            if not math.isfinite(value):
                continue
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} gauge")
            lines.append(f"{name} {_format_float(value)}")

        return "\n".join(lines) + "\n"


__all__ = [
    "DEFAULT_LATENCY_BUCKETS_MS",
    "PROMETHEUS_CONTENT_TYPE",
    "PrometheusMetricsRegistry",
]

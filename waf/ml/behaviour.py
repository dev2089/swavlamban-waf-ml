from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
import math
import random
from threading import Lock
import time

import numpy as np
from sklearn.linear_model import LogisticRegression

from waf.core.models import DetectionSignal, FeatureVector, RequestEnvelope


@dataclass(slots=True)
class _SourceWindow:
    events: deque[tuple[float, str]] = field(default_factory=deque)
    last_seen: float = 0.0


@dataclass(slots=True)
class BehaviouralDetector:
    """Stateful learned detector for request-burst, credential-stuffing, and endpoint-churn behaviour."""

    model: LogisticRegression | None = None
    window_seconds: float = 10.0
    max_events_per_source: int = 128
    max_sources: int = 4096
    name: str = "behaviour-v1"
    _sources: OrderedDict[str, _SourceWindow] = field(init=False, repr=False)
    _lock: Lock = field(init=False, repr=False)
    _coef: tuple[float, ...] = field(init=False, repr=False)
    _intercept: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.model is None:
            self.model = self.train_default().model
        self._sources = OrderedDict()
        self._lock = Lock()
        self._sync_linear_weights()

    def _sync_linear_weights(self) -> None:
        if self.model is not None and hasattr(self.model, "coef_") and hasattr(self.model, "intercept_"):
            self._coef = tuple(float(v) for v in self.model.coef_[0])
            self._intercept = float(self.model.intercept_[0])
        else:
            self._coef = ()
            self._intercept = 0.0

    @classmethod
    def train_default(cls, seed: int = 42) -> "BehaviouralDetector":
        rng = random.Random(seed)
        X: list[list[float]] = []
        y: list[int] = []
        # Normal human browsing / API usage
        for _ in range(1800):
            count = rng.randint(1, 10)
            unique = rng.randint(1, min(count, 4))
            span = rng.uniform(6.0, 12.0)
            mean_interval = rng.uniform(0.65, 2.5)
            interval_std = rng.uniform(0.05, 0.55)
            X.append(cls._summary_features(count, unique, span, mean_interval, interval_std))
            y.append(0)
        # Multi-endpoint scanning / scraping bursts
        for _ in range(900):
            count = rng.randint(20, 80)
            unique = rng.randint(5, min(count, 40))
            span = rng.uniform(0.2, 4.0)
            mean_interval = rng.uniform(0.005, 0.12)
            interval_std = rng.uniform(0.0, 0.15)
            X.append(cls._summary_features(count, unique, span, mean_interval, interval_std))
            y.append(1)
        # Single-endpoint credential stuffing / API brute-force bursts
        for _ in range(900):
            count = rng.randint(10, 45)
            unique = rng.randint(1, 2)
            span = rng.uniform(0.05, 2.5)
            mean_interval = rng.uniform(0.002, 0.15)
            interval_std = rng.uniform(0.0, 0.08)
            X.append(cls._summary_features(count, unique, span, mean_interval, interval_std))
            y.append(1)
        model = LogisticRegression(C=3.0, max_iter=500, random_state=seed)
        model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))
        return cls(model)

    @staticmethod
    def _summary_features(
        count: int,
        unique_paths: int,
        span_seconds: float,
        mean_interval: float,
        interval_std: float,
    ) -> list[float]:
        rate = count / max(0.5, span_seconds)
        unique_ratio = unique_paths / max(1, count)
        interval_cv = interval_std / max(0.001, mean_interval)
        return [
            min(1.0, count / 64.0),
            min(1.0, unique_paths / 32.0),
            min(1.0, rate / 20.0),
            min(1.0, unique_ratio),
            min(1.0, span_seconds / 10.0),
            min(1.0, mean_interval / 2.0),
            min(1.0, interval_cv),
        ]

    def _window_features(self, events: deque[tuple[float, str]], unique_paths: int) -> list[float]:
        count = len(events)
        if count <= 1:
            span = self.window_seconds
            mean_interval = self.window_seconds
            interval_std = 0.0
        else:
            prev_t = events[0][0]
            first_t = prev_t
            last_t = events[-1][0]
            diffs: list[float] = []
            for idx, (ts, _) in enumerate(events):
                if idx == 0:
                    continue
                diffs.append(max(0.0, ts - prev_t))
                prev_t = ts
            span = max(0.001, last_t - first_t)
            mean_interval = sum(diffs) / len(diffs)
            variance = sum((d - mean_interval) ** 2 for d in diffs) / len(diffs)
            interval_std = math.sqrt(variance)
        return self._summary_features(count, unique_paths, span, mean_interval, interval_std)

    def _score_summary(self, summary: list[float]) -> float:
        if self._coef and len(self._coef) == len(summary):
            z = self._intercept + sum(w * x for w, x in zip(self._coef, summary))
            z = max(-60.0, min(60.0, z))
            return 1.0 / (1.0 + math.exp(-z))
        assert self.model is not None
        return float(self.model.predict_proba(np.asarray([summary], dtype=float))[0, 1])

    def __getstate__(self):
        return {
            "model": self.model,
            "window_seconds": self.window_seconds,
            "max_events_per_source": self.max_events_per_source,
            "max_sources": self.max_sources,
            "name": self.name,
        }

    def __setstate__(self, state):
        self.model = state.get("model")
        self.window_seconds = state.get("window_seconds", 10.0)
        self.max_events_per_source = state.get("max_events_per_source", 128)
        self.max_sources = state.get("max_sources", 4096)
        self.name = state.get("name", "behaviour-v1")
        self._sources = OrderedDict()
        self._lock = Lock()
        self._sync_linear_weights()

    def detect(self, request: RequestEnvelope, features: FeatureVector) -> DetectionSignal:
        now = float(request.timestamp or time.time())
        source = (request.source_ip or "unknown")[:128]
        path_key = (request.path or "/")[:256]
        with self._lock:
            window = self._sources.get(source)
            if window is None:
                window = _SourceWindow()
                self._sources[source] = window
            else:
                self._sources.move_to_end(source)
            if window.events and now < window.events[-1][0]:
                now = window.events[-1][0]
            cutoff = now - self.window_seconds
            while window.events and window.events[0][0] < cutoff:
                window.events.popleft()
            window.events.append((now, path_key))
            window.last_seen = now
            while len(window.events) > self.max_events_per_source:
                window.events.popleft()
            count = len(window.events)
            unique_paths = len({p for _, p in window.events})
            summary = self._window_features(window.events, unique_paths)

            # Bounded LRU eviction so rotating/spoofed IPs cannot leak memory
            while len(self._sources) > self.max_sources:
                oldest_key = next(iter(self._sources))
                if oldest_key == source:
                    break
                self._sources.popitem(last=False)
            active_sources = len(self._sources)

        score = self._score_summary(summary)
        if count < 10:
            score = min(score, 0.15)
        confidence = min(1.0, abs(score - 0.5) * 2.0)
        if score >= 0.5:
            reasons = (f"learned behavioural anomaly: {count} requests/{self.window_seconds:g}s, {unique_paths} unique paths",)
        else:
            reasons = ("learned behaviour within current baseline window",)
        return DetectionSignal(
            detector=self.name,
            score=round(max(0.0, min(1.0, score)), 6),
            confidence=round(confidence, 6),
            reasons=reasons,
            metadata={
                "window_requests": count,
                "unique_paths": unique_paths,
                "window_seconds": self.window_seconds,
                "active_sources": active_sources,
                "model_type": "logistic_regression",
            },
        )

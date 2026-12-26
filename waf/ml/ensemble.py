from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import hmac
import io
import logging
import os
from pathlib import Path
import tempfile
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from waf.core.models import DetectionSignal, FeatureVector, RequestEnvelope
from waf.ml.anomaly import UnsupervisedAnomalyDetector
from waf.ml.behaviour import BehaviouralDetector
from waf.ml.dataset import build_training_dataset
from waf.ml.factory import trained_models
from waf.ml.outbound import OutboundAnomalyDetector, OutboundResponseFeatureExtractor, ResponseEnvelope
from waf.ml.semisupervised import SemiSupervisedDetector
from waf.ml.supervised import SupervisedDetector

logger = logging.getLogger("swavlamban.waf.ml.ensemble")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_verified_payload(path: Path, *, allow_unsigned: bool | None = None) -> dict[str, Any]:
    """Read model bytes once, verify SHA-256 sidecar (fail-closed by default), then deserialize."""
    if allow_unsigned is None:
        allow_unsigned = os.getenv("WAF_ALLOW_UNSIGNED_MODEL", "").strip().lower() in {"1", "true", "yes"}
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"failed to read model artifact {path}: {exc}") from exc

    sidecar = Path(f"{path}.sha256")
    if not sidecar.exists():
        if not allow_unsigned:
            raise ValueError("missing model artifact SHA-256 sidecar (set WAF_ALLOW_UNSIGNED_MODEL=true for dev only)")
        logger.warning("Loading unsigned model artifact without .sha256 sidecar: %s", path)
    else:
        try:
            tokens = sidecar.read_text(encoding="utf-8").strip().split()
            if not tokens:
                raise ValueError("empty model artifact SHA-256 sidecar")
            expected = tokens[0].lower()
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(f"invalid model artifact SHA-256 sidecar: {exc}") from exc
        actual = _sha256_bytes(raw).lower()
        if not hmac.compare_digest(actual, expected):
            raise ValueError("model artifact integrity check failed (SHA-256 mismatch)")

    try:
        payload = joblib.load(io.BytesIO(raw))
    except Exception as exc:
        raise ValueError(f"failed to deserialize model artifact: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("model artifact payload must be a mapping")
    if payload.get("artifact_version") != "phase10-model-v3":
        raise ValueError("unsupported model artifact version")
    if payload.get("feature_schema") != "http-v2":
        raise ValueError("model artifact feature schema mismatch")
    required = {
        "supervised",
        "anomaly",
        "behaviour",
        "semi_supervised",
        "outbound",
        "dataset_version",
        "baseline_version",
    }
    if not required.issubset(payload):
        raise ValueError("model artifact missing one or more required detector components")
    if not payload.get("feature_names"):
        raise ValueError("model artifact missing feature manifest")
    outbound_schema = payload.get("outbound_feature_schema")
    if outbound_schema is not None and outbound_schema != OutboundResponseFeatureExtractor.schema_version:
        raise ValueError("model artifact outbound feature schema mismatch")
    return payload


@dataclass(slots=True)
class Phase4MLEnsemble:
    supervised: SupervisedDetector
    anomaly: UnsupervisedAnomalyDetector
    behaviour: BehaviouralDetector
    semi_supervised: SemiSupervisedDetector
    outbound: OutboundAnomalyDetector
    feature_names: tuple[str, ...]
    dataset_version: str
    baseline_version: str
    model_version: str = "phase10-ml-v3"

    @classmethod
    def train_default(cls) -> "Phase4MLEnsemble":
        supervised, anomaly, behaviour, semi_supervised, feature_names, dataset_version, baseline_version = trained_models()
        outbound = OutboundAnomalyDetector.train_default(samples=1600, seed=42)
        return cls(supervised, anomaly, behaviour, semi_supervised, outbound, feature_names, dataset_version, baseline_version)

    @classmethod
    def load(cls, path: str | Path, *, allow_unsigned: bool | None = None) -> "Phase4MLEnsemble":
        payload = _load_verified_payload(Path(path), allow_unsigned=allow_unsigned)
        return cls(
            payload["supervised"],
            payload["anomaly"],
            payload["behaviour"],
            payload["semi_supervised"],
            payload["outbound"],
            tuple(payload["feature_names"]),
            payload["dataset_version"],
            payload["baseline_version"],
            payload.get("model_version", "phase10-ml-v3"),
        )

    @classmethod
    def from_stateless_components(
        cls,
        supervised: SupervisedDetector,
        anomaly: UnsupervisedAnomalyDetector,
        behaviour: BehaviouralDetector,
        feature_names: tuple[str, ...],
        dataset_version: str,
        baseline_version: str,
        model_version: str = "phase10-ml-v3",
        semi_supervised: SemiSupervisedDetector | None = None,
        outbound: OutboundAnomalyDetector | None = None,
    ) -> "Phase4MLEnsemble":
        if semi_supervised is None:
            semi_supervised = trained_models()[3]
        if outbound is None:
            outbound = OutboundAnomalyDetector.train_default(samples=1600, seed=42)
        isolated_behaviour = BehaviouralDetector(
            model=behaviour.model,
            window_seconds=behaviour.window_seconds,
            max_events_per_source=behaviour.max_events_per_source,
            name=behaviour.name,
        )
        return cls(
            supervised,
            anomaly,
            isolated_behaviour,
            semi_supervised,
            outbound,
            feature_names,
            dataset_version,
            baseline_version,
            model_version,
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "artifact_version": "phase10-model-v3",
            "feature_schema": "http-v2",
            "outbound_feature_schema": OutboundResponseFeatureExtractor.schema_version,
            "feature_names": self.feature_names,
            "dataset_version": self.dataset_version,
            "baseline_version": self.baseline_version,
            "model_version": self.model_version,
            "supervised": self.supervised,
            "anomaly": self.anomaly,
            "behaviour": self.behaviour,
            "semi_supervised": self.semi_supervised,
            "outbound": self.outbound,
        }
        fd_model, tmp_model_name = tempfile.mkstemp(prefix=".waf_model_", suffix=".tmp", dir=str(target.parent))
        os.close(fd_model)
        tmp_model = Path(tmp_model_name)
        fd_hash, tmp_hash_name = tempfile.mkstemp(prefix=".waf_hash_", suffix=".tmp", dir=str(target.parent))
        os.close(fd_hash)
        tmp_hash = Path(tmp_hash_name)
        try:
            joblib.dump(payload, tmp_model)
            digest = _sha256_bytes(tmp_model.read_bytes())
            tmp_hash.write_text(f"{digest}\n", encoding="utf-8")
            os.replace(tmp_model, target)
            os.replace(tmp_hash, Path(f"{target}.sha256"))
        finally:
            if tmp_model.exists():
                tmp_model.unlink(missing_ok=True)
            if tmp_hash.exists():
                tmp_hash.unlink(missing_ok=True)

    def detect(self, request: RequestEnvelope, features: FeatureVector) -> tuple[DetectionSignal, ...]:
        signals: list[DetectionSignal] = []
        for detector in (self.supervised, self.anomaly, self.behaviour, self.semi_supervised):
            try:
                signals.append(detector.detect(request, features))
            except Exception as exc:
                logger.exception("Detector %s failed on request %s", getattr(detector, "name", "unknown"), request.request_id)
                signals.append(
                    DetectionSignal(
                        detector=getattr(detector, "name", "unknown"),
                        score=0.0,
                        confidence=0.0,
                        reasons=(f"detector degraded: {type(exc).__name__}",),
                        metadata={"degraded": True},
                    )
                )
        return tuple(signals)

    def inspect_response(self, response: ResponseEnvelope) -> DetectionSignal:
        return self.outbound.detect(response)

    def metadata(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "feature_schema": "http-v2",
            "feature_count": len(self.feature_names),
            "dataset_version": self.dataset_version,
            "baseline_version": self.baseline_version,
            "detectors": [
                self.supervised.name,
                self.anomaly.name,
                self.behaviour.name,
                self.semi_supervised.name,
                self.outbound.name,
            ],
            "scores_are_risk_not_probability": True,
            "semi_supervised_labeled_fraction": self.semi_supervised.labeled_fraction,
            "outbound_feature_schema": OutboundResponseFeatureExtractor.schema_version,
            "outbound_direction": "response",
        }


def evaluate_unsupervised(seed: int = 42) -> dict[str, float | str | int]:
    bundle = build_training_dataset(samples=6000, seed=seed)
    X = np.asarray(bundle.X, dtype=float)
    y = np.asarray(bundle.y, dtype=int)
    benign_idx = np.flatnonzero(y == 0)
    attack_idx = np.flatnonzero(y == 1)
    split = max(1, int(len(benign_idx) * 0.75))
    train_idx = benign_idx[:split]
    eval_benign_idx = benign_idx[split:]
    detector = UnsupervisedAnomalyDetector.train(X[train_idx].tolist(), bundle.feature_names, f"benign-only-{seed}-{len(train_idx)}")
    benign_scores = detector.score_rows(X[eval_benign_idx].tolist())
    attack_scores = detector.score_rows(X[attack_idx].tolist())
    return {
        "baseline_version": detector.baseline_version,
        "benign_eval_samples": int(len(eval_benign_idx)),
        "attack_eval_samples": int(len(attack_idx)),
        "false_positive_rate": float(np.mean(benign_scores >= 0.5)),
        "attack_detection_rate": float(np.mean(attack_scores >= 0.5)),
        "mean_benign_score": float(np.mean(benign_scores)),
        "mean_attack_score": float(np.mean(attack_scores)),
        "evaluation_scope": "deterministic synthetic HTTP benchmark only",
    }


def evaluate_behaviour() -> dict[str, float | int | str]:
    from waf.core.models import RequestEnvelope
    from waf.features.http_v2 import ProductionHTTPFeatureExtractor

    extractor = ProductionHTTPFeatureExtractor()
    detector = BehaviouralDetector.train_default()
    normal_scores: list[float] = []
    for i in range(10):
        request = RequestEnvelope(f"normal-{i}", "GET", "https", "example.test", "/api/item/1", f"q={i}", source_ip="10.0.0.10", timestamp=1000.0 + i)
        normal_scores.append(detector.detect(request, extractor.extract(request)).score)
    burst_scores: list[float] = []
    for i in range(40):
        request = RequestEnvelope(f"burst-{i}", "GET", "https", "example.test", f"/api/{i % 12}", f"q={i}", source_ip="10.0.0.20", timestamp=2000.0 + i * 0.05)
        burst_scores.append(detector.detect(request, extractor.extract(request)).score)
    return {
        "normal_max_score": float(max(normal_scores)),
        "burst_final_score": float(burst_scores[-1]),
        "burst_escalated": bool(burst_scores[-1] > max(normal_scores) and burst_scores[-1] >= 0.5),
        "normal_requests": len(normal_scores),
        "burst_requests": len(burst_scores),
        "evaluation_scope": "deterministic synthetic behavioural workload",
    }


def evaluate_semi_supervised(seed: int = 42) -> dict[str, float | str | int]:
    bundle = build_training_dataset(samples=6000, seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(np.asarray(bundle.X, dtype=float), np.asarray(bundle.y, dtype=int), test_size=0.25, random_state=seed, stratify=bundle.y)
    model = SemiSupervisedDetector.train(X_train.tolist(), y_train.tolist(), bundle.feature_names, bundle.dataset_version, labeled_fraction=0.30, seed=seed)
    pred = model.model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    labeled_count = max(2, int(len(y_train) * model.labeled_fraction))
    return {
        "dataset_version": bundle.dataset_version,
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "fpr": float(fp / max(1, fp + tn)),
        "test_samples": int(len(y_test)),
        "training_samples": int(len(y_train)),
        "labeled_fraction": float(model.labeled_fraction),
        "labeled_samples": labeled_count,
        "unlabeled_samples": int(len(y_train) - labeled_count),
        "evaluation_scope": "deterministic synthetic HTTP benchmark with partial labels",
    }


def evaluate_outbound() -> dict[str, float | int | str]:
    detector = OutboundAnomalyDetector.train_default(samples=1600, seed=42)
    benign = [
        ResponseEnvelope(200, {"Content-Type": "application/json"}, b'{"ok":true,"items":[1,2,3]}'),
        ResponseEnvelope(200, {"Content-Type": "text/html"}, b"<html><body>OK</body></html>"),
        ResponseEnvelope(204, {"Content-Type": "text/plain"}, b""),
    ] * 40
    anomalous = [
        ResponseEnvelope(500, {"Content-Type": "text/plain"}, b"Traceback (most recent call last): Exception secret=admin123456789 password=admin"),
        ResponseEnvelope(200, {"Content-Type": "text/html"}, b"<html><script>steal()</script><body>debug_token=1234567890abcdef</body></html>"),
        ResponseEnvelope(200, {"Content-Type": "text/plain"}, b"internal server error " + b"X" * 1_500_000),
    ] * 20
    benign_scores = [detector.detect(x).score for x in benign]
    anomaly_scores = [detector.detect(x).score for x in anomalous]
    return {
        "detector": detector.name,
        "benign_samples": len(benign_scores),
        "anomalous_samples": len(anomaly_scores),
        "false_positive_rate": float(np.mean(np.asarray(benign_scores) >= 0.5)),
        "anomaly_detection_rate": float(np.mean(np.asarray(anomaly_scores) >= 0.5)),
        "evaluation_scope": "deterministic synthetic HTTP response workload",
    }


@lru_cache(maxsize=4)
def _cached_stateless_components(path: str, mtime_ns: int, size: int, sidecar_mtime_ns: int):
    artifact_path = Path(path)
    if artifact_path.exists():
        payload = _load_verified_payload(artifact_path)
        return (
            payload["supervised"], payload["anomaly"], payload["behaviour"],
            payload["semi_supervised"], payload["outbound"], tuple(payload["feature_names"]),
            payload["dataset_version"], payload["baseline_version"],
            payload.get("model_version", "phase10-ml-v3"),
        )
    logger.warning("Model artifact not found at %s; training default ensemble in memory", artifact_path)
    trained = Phase4MLEnsemble.train_default()
    return (
        trained.supervised, trained.anomaly, trained.behaviour,
        trained.semi_supervised, trained.outbound, trained.feature_names,
        trained.dataset_version, trained.baseline_version, trained.model_version,
    )


def load_runtime(path: str | Path) -> Phase4MLEnsemble:
    artifact_path = Path(path)
    if not artifact_path.exists() and not artifact_path.is_absolute():
        repo_candidate = Path(__file__).resolve().parents[2] / artifact_path
        if repo_candidate.exists():
            artifact_path = repo_candidate
    if artifact_path.exists():
        st = artifact_path.stat()
        sidecar = Path(f"{artifact_path}.sha256")
        sidecar_mtime = sidecar.stat().st_mtime_ns if sidecar.exists() else -1
        components = _cached_stateless_components(str(artifact_path), st.st_mtime_ns, st.st_size, sidecar_mtime)
    else:
        components = _cached_stateless_components(str(artifact_path), -1, -1, -1)
    supervised, anomaly, behaviour, semi_supervised, outbound, feature_names, dataset_version, baseline_version, model_version = components
    return Phase4MLEnsemble.from_stateless_components(
        supervised, anomaly, behaviour, feature_names, dataset_version, baseline_version,
        model_version=model_version, semi_supervised=semi_supervised, outbound=outbound,
    )


def evaluate_supervised(seed: int = 42) -> dict[str, float | str | int]:
    bundle = build_training_dataset(samples=6000, seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(np.asarray(bundle.X, dtype=float), np.asarray(bundle.y, dtype=int), test_size=0.25, random_state=seed, stratify=bundle.y)
    model = SupervisedDetector.train(X_train.tolist(), y_train.tolist(), bundle.feature_names, bundle.dataset_version)
    pred = model.model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "dataset_version": bundle.dataset_version,
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "fpr": float(fp / max(1, fp + tn)),
        "test_samples": int(len(y_test)),
        "evaluation_scope": "deterministic synthetic HTTP benchmark only",
    }

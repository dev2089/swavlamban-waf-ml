from __future__ import annotations

from dataclasses import replace

from waf.ai.guardrail import AIGuardrail
from waf.core.config import WAFConfig
from waf.detection.padding_guard import PaddingEvasionGuard
from waf.core.models import DecisionResult, DetectionSignal, RequestEnvelope
from waf.edge.policy import EdgeDecisionPolicy
from waf.edge.rules import OpenSourceWAFRuleEngine
from waf.explainability import build_decision_evidence
from waf.features.http_v2 import ProductionHTTPFeatureExtractor
from waf.ml.ensemble import load_runtime
from waf.ml.outbound import ResponseEnvelope
from waf.rules.lifecycle import RuleLifecycleManager


_AI_MCP_PATH_TOKENS: tuple[str, ...] = (
    "/chat",
    "/completions",
    "/messages",
    "/mcp",
    "/tools",
    "/llm",
    "/prompt",
    "/agent",
    "/generate",
    "/responses",
)


def _is_ai_or_mcp_request(request: RequestEnvelope) -> bool:
    """Return True when the request targets an AI/LLM/MCP endpoint or carries an MCP JSON-RPC call."""
    lower_path = request.path.lower()
    if any(tok in lower_path for tok in _AI_MCP_PATH_TOKENS):
        return True
    if b'"tools/call"' in request.body or b'"jsonrpc"' in request.body:
        return True
    return False

class EdgeWAF:
    """Phase 10 live path: signatures + four request ML detectors + outbound response ML."""

    def __init__(self, config: WAFConfig) -> None:
        self.config = config
        self.features = ProductionHTTPFeatureExtractor()
        self.rule_lifecycle = RuleLifecycleManager()
        self.signature_detector = OpenSourceWAFRuleEngine(self.rule_lifecycle)
        self.ml = load_runtime(self.config.model_artifact)
        self.policy = EdgeDecisionPolicy(config.block_threshold, config.alert_threshold)
        self.ai_guardrail = AIGuardrail(allowed_mcp_tools=config.allowed_mcp_tools)
        self.padding_guard = PaddingEvasionGuard()

    def analyze(self, request: RequestEnvelope) -> DecisionResult:
        extra_signals: list[DetectionSignal] = []
        if len(request.body) > 4096:
            pad_res = self.padding_guard.scan_body(request.body)
            if pad_res.decision != "allow":
                extra_signals.append(
                    DetectionSignal(
                        detector="padding_evasion_guard",
                        score=pad_res.risk_score,
                        confidence=pad_res.risk_score,
                        reasons=tuple(f"padding_guard:{rid}" for rid in pad_res.matched_rules),
                        rule_ids=pad_res.matched_rules,
                        metadata={"payload_offset": pad_res.payload_offset, "scanned_bytes": pad_res.scanned_bytes, "truncated": pad_res.truncated},
                    )
                )
            elif pad_res.truncated:
                # Fail closed when body exceeds PaddingEvasionGuard max_scan_bytes cap.
                extra_signals.append(
                    DetectionSignal(
                        detector="padding_evasion_guard",
                        score=0.92,
                        confidence=0.92,
                        reasons=("padding_guard:incomplete_scan_truncated",),
                        rule_ids=("PAD-LIMIT-TRUNC",),
                        metadata={
                            "scanned_bytes": pad_res.scanned_bytes,
                            "total_bytes": pad_res.total_bytes,
                            "truncated": True,
                        },
                    )
                )
        if len(request.body) > self.config.max_body_bytes:
            request = replace(request, body=request.body[: self.config.max_body_bytes])
        if request.body:
            is_ai_route = _is_ai_or_mcp_request(request)
            if is_ai_route or len(request.body) <= self.ai_guardrail.max_inspect_chars:
                ai_res = self.ai_guardrail.inspect_payload(request.body.decode("utf-8", errors="ignore"))
                if ai_res.decision != "allow":
                    extra_signals.append(
                        DetectionSignal(
                            detector="ai_guardrail",
                            score=ai_res.risk_score,
                            confidence=ai_res.risk_score,
                            reasons=tuple(f"ai_guardrail:{m.category}" for m in ai_res.matches),
                            rule_ids=tuple(dict.fromkeys(m.rule_id for m in ai_res.matches)),
                            metadata={"incomplete": ai_res.incomplete, "inspected_fields": ai_res.inspected_fields},
                        )
                    )
        features = self.features.extract(request)
        if features.schema_version != self.config.feature_schema_version:
            raise ValueError(
                f"feature schema mismatch: expected {self.config.feature_schema_version}, got {features.schema_version}"
            )
        signature = self.signature_detector.detect(request, features)
        ml_signals = self.ml.detect(request, features)
        result = self.policy.decide(request, (signature, *ml_signals, *extra_signals), self.config.pipeline_version)
        evidence = build_decision_evidence(request, features, result, self.ml)
        versions = dict(evidence.versions)
        runtime_meta = self.ml.metadata()
        ruleset_meta = self.rule_lifecycle.ruleset_metadata()
        versions.update({
            "managed_ruleset_schema": ruleset_meta["schema_version"],
            "managed_ruleset_sha256": ruleset_meta["ruleset_sha256"],
            "managed_rule_count": ruleset_meta["active_rule_count"],
            "managed_deployment_revision": ruleset_meta["deployment_revision"],
            "learning_control_schema": "phase7-learning-control-v1",
            "learning_model_version": runtime_meta["model_version"],
            "learning_baseline_version": runtime_meta["baseline_version"],
            "request_detector_count": len(ml_signals),
            "outbound_detector": runtime_meta["detectors"][-1],
        })
        evidence = replace(evidence, versions=versions)
        return replace(result, evidence=evidence)

    def inspect_response(self, status: int, headers: dict[str, str], body: bytes) -> DetectionSignal:
        """Inspect outbound HTTP response content after upstream and before client return."""
        return self.ml.inspect_response(ResponseEnvelope(status=status, headers=headers, body=body))

    def recommend_rules(self, result: DecisionResult):
        if result.evidence is None:
            raise ValueError("decision evidence is required before generating managed rules")
        return self.rule_lifecycle.generate_from_evidence(result.evidence)

    def validate_rule(self, rule_id: str):
        return self.rule_lifecycle.validate(rule_id)

    def approve_rule(self, rule_id: str, approver: str):
        return self.rule_lifecycle.approve(rule_id, approver)

    def deploy_approved_rules(self):
        return self.rule_lifecycle.deploy_approved()

    def rollback_rules(self, deployment_id: str):
        return self.rule_lifecycle.rollback(deployment_id)

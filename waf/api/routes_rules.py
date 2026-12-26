"""Managed rule lifecycle APIRouter (recommend, validate, approve, list, deploy, rollback)."""
from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from fastapi import APIRouter, Depends, HTTPException, Request

from waf.api.deps import build_envelope, request_id, safe_enqueue_audit
from waf.api.schemas import AnalyzeRequest, RuleApproval
from waf.api.ws_hub import LiveBroadcastHub
from waf.edge.pipeline import EdgeWAF


def build_rules_router(
    *,
    waf: EdgeWAF,
    telemetry: Any,
    live_hub: LiveBroadcastHub,
    require: Callable[[str], Callable[..., dict[str, Any]]],
) -> APIRouter:
    router = APIRouter(prefix="/api/rules", tags=["rules"])

    @router.post("/recommend")
    async def recommend_rules(
        payload: AnalyzeRequest,
        request: Request,
        claims: dict[str, Any] = Depends(require("analyze:requests")),
    ) -> dict[str, Any]:
        rid = request_id(request.headers.get("X-Request-ID"))
        body_bytes = payload.body.encode("utf-8")
        if len(body_bytes) > waf.config.max_body_bytes:
            raise HTTPException(status_code=413, detail="request body exceeds configured limit")
        envelope = build_envelope(payload, request, rid, body_bytes)
        try:
            result = await asyncio.to_thread(waf.analyze, envelope)
            rules = waf.recommend_rules(result)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="invalid recommendation input") from exc
        resp = {
            "request_id": rid,
            "decision": result.decision.value,
            "risk_score": result.risk_score,
            "rules": [rule.to_dict() for rule in rules],
            "model": waf.ml.metadata(),
        }
        live_hub.publish({"type": "rule_recommended", "timestamp": time.time(), **resp})
        return resp

    @router.post("/{rule_id}/validate")
    async def validate_rule(rule_id: str, claims: dict[str, Any] = Depends(require("approve:rules"))) -> dict[str, Any]:
        try:
            result = waf.validate_rule(rule_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="unknown rule") from exc
        return {"rule_id": rule_id, "valid": result.valid, "errors": list(result.errors), "warnings": list(result.warnings)}

    @router.post("/{rule_id}/approve")
    async def approve_rule(
        rule_id: str,
        payload: RuleApproval,
        request: Request,
        claims: dict[str, Any] = Depends(require("approve:rules")),
    ) -> dict[str, Any]:
        subject = str(claims["sub"])
        approver = payload.approver or subject
        if approver != subject:
            raise HTTPException(status_code=403, detail="approver must match authenticated subject")
        try:
            approved = waf.approve_rule(rule_id, approver)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="rule cannot be approved in current state") from exc
        safe_enqueue_audit(
            telemetry,
            actor=subject,
            action="approve:rules",
            target=rule_id,
            outcome="approved",
            rid=request_id(request.headers.get("X-Request-ID")),
        )
        live_hub.publish({"type": "rule_approved", "timestamp": time.time(), "rule_id": rule_id, "approver": approver})
        return approved.to_dict()

    @router.get("")
    async def list_rules(claims: dict[str, Any] = Depends(require("read:rules"))) -> dict[str, Any]:
        snapshot = waf.rule_lifecycle.export_snapshot()
        return {
            "revision": snapshot["revision"],
            "rules": snapshot["rules"],
            "deployments": snapshot["deployments"],
            "audit": snapshot["audit"][-50:],
        }

    @router.post("/deploy")
    async def deploy_rules(request: Request, claims: dict[str, Any] = Depends(require("manage:deployments"))) -> dict[str, Any]:
        try:
            result = waf.deploy_approved_rules()
        except ValueError as exc:
            raise HTTPException(status_code=409, detail="no approved rules ready for deployment") from exc
        safe_enqueue_audit(
            telemetry,
            actor=str(claims["sub"]),
            action="manage:deployments",
            target=result["deployment_id"],
            outcome="deployed",
            rid=request_id(request.headers.get("X-Request-ID")),
        )
        live_hub.publish({"type": "rules_deployed", "timestamp": time.time(), **result})
        return result

    @router.post("/{deployment_id}/rollback")
    async def rollback_rules(
        deployment_id: str,
        request: Request,
        claims: dict[str, Any] = Depends(require("manage:deployments")),
    ) -> dict[str, Any]:
        try:
            result = waf.rollback_rules(deployment_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="unknown deployment") from exc
        safe_enqueue_audit(
            telemetry,
            actor=str(claims["sub"]),
            action="manage:deployments",
            target=deployment_id,
            outcome="rollback",
            rid=request_id(request.headers.get("X-Request-ID")),
        )
        live_hub.publish({"type": "rules_rolled_back", "timestamp": time.time(), **result})
        return result

    return router

"""Command-line interface for Swavlamban WAF ML."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid

from waf.core.config import WAFConfig
from waf.core.models import RequestEnvelope
from waf.edge.pipeline import EdgeWAF
from waf.ml.ensemble import Phase4MLEnsemble


def _parse_headers(raw_headers: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in raw_headers:
        if ":" not in item:
            raise ValueError(f"invalid --header format (expected 'Key: Value'): {item!r}")
        k, v = item.split(":", 1)
        parsed[k.strip()] = v.strip()
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="swavlamban-waf", description="Swavlamban ML-Enabled WAF CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train and save verified Phase 10 ML ensemble with SHA-256 sidecar")
    p_train.add_argument("--output", default="models/phase4_models.joblib")

    p_analyze = sub.add_parser("analyze", help="Analyze a single HTTP request via EdgeWAF")
    p_analyze.add_argument("--method", default="GET")
    p_analyze.add_argument("--path", default="/")
    p_analyze.add_argument("--query", default="")
    p_analyze.add_argument("--body", default="")
    p_analyze.add_argument("--source-ip", default="127.0.0.1")
    p_analyze.add_argument("--model", default="", help="Optional path to verified model artifact")
    p_analyze.add_argument("--header", action="append", default=[], help="Optional HTTP header ('Key: Value'), repeatable")

    p_serve = sub.add_parser("serve", help="Run the FastAPI + real-time WebSocket SOC control plane")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    try:
        if args.command == "train":
            ens = Phase4MLEnsemble.train_default()
            ens.save(args.output)
            print(json.dumps({"status": "trained", "artifact": args.output, "sha256_sidecar": f"{args.output}.sha256", "metadata": ens.metadata()}, indent=2))
            return 0

        if args.command == "analyze":
            env = dict(os.environ)
            if args.model:
                env["WAF_MODEL_ARTIFACT"] = args.model
            cfg = WAFConfig.from_env(env)
            body_bytes = args.body.encode("utf-8")
            if len(body_bytes) > cfg.max_body_bytes:
                raise ValueError(f"body exceeds max_body_bytes ({cfg.max_body_bytes})")
            headers = _parse_headers(args.header)
            waf = EdgeWAF(cfg)
            req = RequestEnvelope(
                request_id=str(uuid.uuid4()),
                method=args.method.upper(),
                scheme="https",
                host="localhost",
                path=args.path,
                query=args.query,
                headers=headers,
                body=body_bytes,
                source_ip=args.source_ip,
                timestamp=time.time(),
            )
            res = waf.analyze(req)
            print(
                json.dumps(
                    {
                        "decision": res.decision.value,
                        "risk_score": res.risk_score,
                        "rule_ids": list(res.rule_ids),
                        "reasons": list(res.reasons),
                    },
                    indent=2,
                )
            )
            return 0

        if args.command == "serve":
            if not 1 <= args.port <= 65535:
                raise ValueError("--port must be between 1 and 65535")
            try:
                import uvicorn
            except ImportError as exc:
                raise RuntimeError("uvicorn is required for 'serve' (install with pip install 'uvicorn[standard]')") from exc
            uvicorn.run("waf.api.production_api:create_app", factory=True, host=args.host, port=args.port)
            return 0
    except KeyboardInterrupt:
        print(json.dumps({"status": "interrupted"}), file=sys.stderr)
        return 130
    except (ValueError, OSError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc), "error_type": type(exc).__name__}), file=sys.stderr)
        return 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

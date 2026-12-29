"""Unit and FastAPI integration tests for SwavlambanASGIMiddleware."""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.testclient import TestClient
import pytest

from waf.core.config import WAFConfig
from waf.edge.pipeline import EdgeWAF
from waf.middleware import ASGIMiddlewareConfig, SwavlambanASGIMiddleware


def _build_demo_app(mw_config: ASGIMiddlewareConfig | None = None, waf: EdgeWAF | None = None) -> FastAPI:
    app = FastAPI()
    app.add_middleware(SwavlambanASGIMiddleware, waf=waf or EdgeWAF(WAFConfig()), config=mw_config)

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/search")
    def search(q: str = ""):
        return {"query": q, "ok": True}

    @app.post("/echo")
    async def echo(request: Request):
        payload = await request.json()
        return {"received": payload}

    @app.get("/leak-key")
    def leak_key():
        token = "AK" + "IA" + "IOSFODNN7EXAMPLE"
        return JSONResponse({"key": token})

    @app.get("/leak-passwd")
    def leak_passwd():
        return PlainTextResponse("root:x:0:0:root:/root:/bin/bash\n")

    @app.get("/safe-order")
    def safe_order():
        return JSONResponse({"order_id": "4111111111111112", "note": "no secret exposed"})

    return app


def test_asgi_middleware_allows_benign_get_and_replays_post_body() -> None:
    app = _build_demo_app()
    with TestClient(app) as client:
        r_get = client.get("/search?q=python+books")
        assert r_get.status_code == 200
        assert r_get.json()["ok"] is True
        assert r_get.headers["x-waf-decision"] == "allow"
        assert r_get.headers["x-waf-outbound-dlp"] == "allow"

        r_post = client.post("/echo", json={"title": "Docs", "body": "if (a && b) return c || d"})
        assert r_post.status_code == 200
        assert r_post.json()["received"]["title"] == "Docs"


def test_asgi_middleware_blocks_sqli_and_xss_in_enforce_mode() -> None:
    app = _build_demo_app()
    with TestClient(app) as client:
        r_sqli = client.get("/search?q=1/**/UN/**/ION/**/SEL/**/ECT/**/1,2")
        assert r_sqli.status_code == 403
        body = r_sqli.json()
        assert body["error"] == "request_blocked_by_waf"
        assert body["decision"] == "block"
        assert "WAF-SQL-001" in body["rule_ids"]
        assert r_sqli.headers["x-waf-decision"] == "block"

        r_xss = client.post("/echo", json={"bio": "<script>alert(1)</script>"})
        assert r_xss.status_code == 403
        assert "WAF-XSS-001" in r_xss.json()["rule_ids"]


def test_asgi_middleware_monitor_mode_allows_and_flags() -> None:
    app = _build_demo_app(ASGIMiddlewareConfig(mode="monitor"))
    with TestClient(app) as client:
        r = client.get("/search?q=1 UNION SELECT password FROM users--")
        assert r.status_code == 200
        assert r.headers["x-waf-decision"] == "block"
        assert "WAF-SQL-001" in r.headers["x-waf-rule-ids"]


def test_asgi_middleware_outbound_dlp_blocks_leaks_and_allows_clean_json() -> None:
    app = _build_demo_app()
    with TestClient(app) as client:
        r_key = client.get("/leak-key")
        assert r_key.status_code == 502
        assert r_key.json()["error"] == "outbound_dlp_blocked"
        assert r_key.headers["x-waf-outbound-dlp"] == "blocked"
        assert "IOSFODNN7EXAMPLE" not in r_key.text

        r_pwd = client.get("/leak-passwd")
        assert r_pwd.status_code == 502
        assert "root:x:0:0:" not in r_pwd.text

        r_safe = client.get("/safe-order")
        assert r_safe.status_code == 200
        assert r_safe.json()["order_id"] == "4111111111111112"


def test_asgi_middleware_exclude_paths_bypasses_healthz() -> None:
    app = _build_demo_app()
    with TestClient(app) as client:
        r = client.get("/healthz")
        assert r.status_code == 200
        assert "x-waf-decision" not in r.headers


def test_asgi_middleware_config_validation_and_trusted_proxy() -> None:
    with pytest.raises(ValueError, match="wildcard"):
        ASGIMiddlewareConfig(trusted_proxies=("*",))
    with pytest.raises(ValueError, match="mode must be one of"):
        ASGIMiddlewareConfig(mode="invalid")

    mw = SwavlambanASGIMiddleware(
        app=lambda s, r, se: None,  # type: ignore[arg-type]
        config=ASGIMiddlewareConfig(trusted_proxies=("127.0.0.1",)),
    )
    assert mw._extract_source_ip({"client": ("203.0.113.10", 1234)}, {"x-forwarded-for": "10.0.0.1"}) == "203.0.113.10"
    assert mw._extract_source_ip({"client": ("127.0.0.1", 1234)}, {"x-forwarded-for": "198.51.100.7, 10.0.0.1"}) == "198.51.100.7"
    assert mw._extract_source_ip({"client": ("127.0.0.1", 1234)}, {"x-forwarded-for": "bad-ip"}) == "127.0.0.1"


def test_asgi_middleware_fail_closed_on_analyzer_error() -> None:
    waf = EdgeWAF(WAFConfig())

    def _boom(_req):
        raise RuntimeError("simulated model error")

    waf.analyze = _boom  # type: ignore[method-assign]
    app = _build_demo_app(ASGIMiddlewareConfig(fail_open=False), waf=waf)
    with TestClient(app) as client:
        r = client.get("/search?q=hello")
        assert r.status_code == 503
        assert r.json()["error"] == "waf_inspection_unavailable"

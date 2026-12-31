# Changelog

All notable changes to `swavlamban-waf-ml` are documented in this file.

## [1.0.6] - 2026-12-30

### Added
- **Passive API Endpoint Discovery & Shadow-Route Inventory (`waf/discovery/inventory.py`):** Thread-safe `APIEndpointInventory` with `canonicalize_path()` collapsing numeric, UUID, hex, and opaque IDs into bounded templates (`{int}`, `{uuid}`, `{hex}`, `{id}`), LRU eviction (`max_endpoints=1024`), and shadow-endpoint detection against optional documented OpenAPI route sets.
- **Privacy-Safe BOLA / IDOR Enumeration Detector (`BOLAEnumerationDetector`):** Sliding-window detector tracking truncated SHA-256 object-ID digests (zero raw identifiers or query strings stored) per `(subject_fingerprint, method, template)` with sequential numeric ID sweep and high-cardinality object sweep detection.
- **Live Discovery API & Telemetry (`waf/api/production_api.py`):** Wired passive discovery and BOLA tracking into `/api/analyze`, added RBAC-protected `GET /api/discovery/inventory`, and exported the `swavlamban_waf_discovered_endpoints` Prometheus gauge.
- **Unit & Integration Tests (`tests/test_api_discovery_and_bola.py`):** 7 new tests verifying path canonicalization, shadow-API detection, bounded LRU eviction, BOLA sequential/high-cardinality sweeps, privacy guarantees, and FastAPI integration (`178/178` pytest passing).

### Changed
- Updated `docs/ROADMAP_BACKLOG.md` (ticked off Passive API Endpoint Discovery & BOLA/IDOR Heuristics; added 2026 AI/LLM Prompt Injection & MCP Tool-Call Guardrail).
- Bumped runtime version to `1.0.6` in `waf/api/production_api.py` and updated `docs/index.html` badge to `v1.0.6` (`178/178 Tests Passing`).

## [1.0.5] - 2026-12-30

### Added
- **WAF-as-Code Policy Risk Linter (`waf/rules/linter.py`):** Zero-dependency static analyzer detecting ReDoS nested quantifiers, quantified alternations/unbounded wildcards, invalid regex syntax, duplicate rule IDs/patterns, overly broad allowlist rules, and Phase 6 `RuleValidator` violations, plus built-in self-audit (`lint_builtin_engine()`).
- **OASIS SARIF 2.1.0 Security Audit Exporter (`LintReport.to_sarif()`):** Spec-compliant SARIF 2.1.0 JSON export for policy audits and security dashboards.
- **Unit & Integration Tests (`tests/test_policy_linter_and_sarif.py`):** 6 new tests verifying built-in engine compliance, ReDoS detection, allowlist/duplicate guards, managed rule validation, and SARIF 2.1.0 round-trip (`171/171` pytest passing).

### Changed
- Updated `docs/ROADMAP_BACKLOG.md` (ticked off Policy Risk Linter & SARIF 2.1.0 exporter; added 2026 OWASP CRS v4.30+ charset/dotfile guard and RBI/PCI DSS 4.0 compliance mapper).
- Bumped runtime version to `1.0.5` in `waf/api/production_api.py` and updated `docs/index.html` badge to `v1.0.5` (`171/171 Tests Passing`).

## [1.0.4] - 2026-12-29

### Added
- **Zero-Dependency Prometheus / OpenMetrics Telemetry (`waf/telemetry/prometheus.py`):** Thread-safe `PrometheusMetricsRegistry` with inbound/outbound decision counters, rule-hit and detector-signal counters, millisecond latency histograms, dynamic gauge providers (`live_ws_clients`, `telemetry_queue_depth`), and strict privacy/cardinality guards (zero raw IPs or query strings in labels).
- **FastAPI `/metrics` Endpoint (`waf/api/production_api.py`):** Live Prometheus exposition endpoint recording inbound `/api/analyze` and outbound `/api/outbound/inspect` decisions and latency automatically.
- **Competitive Roadmap Backlog (`docs/ROADMAP_BACKLOG.md`):** Prioritized backlog benchmarking `swavlamban-waf-ml` against Cloudflare, AWS WAF, Fastly NGWAF, OWASP CRS / Coraza, Wallarm, Cequence, and Radware.
- **Unit & Integration Tests (`tests/test_prometheus_metrics.py`):** 6 new tests verifying exposition format, cardinality caps, label sanitization, negative latency handling, thread safety, and live FastAPI `/metrics` privacy guarantees (`165/165` pytest passing).

### Changed
- Updated `docs/index.html` live benchmark ledger and version badge to `v1.0.4` (`165/165 Tests Passing`, `p50=1.620 ms / p95=1.696 ms`, `617.8 req/s`).

## [1.0.3] - 2026-12-29

### Added
- **Drop-In Pure ASGI 3.0 Middleware (`waf/middleware/asgi.py`):** Added `SwavlambanASGIMiddleware` and `ASGIMiddlewareConfig` for FastAPI, Starlette, Litestar, and raw ASGI apps with non-blocking `asyncio.to_thread` ML offload, bounded request body buffering and downstream replay, `enforce`/`monitor` modes, fail-closed error handling, trusted-proxy IP validation, path exclusions, observability headers (`X-WAF-Decision`, `X-WAF-Rule-IDs`, `X-WAF-Outbound-DLP`), and optional outbound response DLP blocking (`502` safe JSON).
- **ASGI Integration Tests (`tests/test_asgi_middleware.py`):** Added 7 unit and FastAPI `TestClient` tests bringing the verified suite to **159 passed, 0 failed**.

## [1.0.2] - 2026-12-28

### Added
- **Live Interactive WAF & Outbound DLP Website (`docs/`):** Added editorial documentation site and client-side inspection workbench deployed via GitHub Pages (`main` / `/docs`).
- **Synced Hardened Outbound DLP & Realtime SOC Tests:** Synced `waf/ml/outbound.py` (Luhn card validation, 256 KB bounded scanning) and `tests/test_security_and_realtime.py`.

## [1.0.1] - 2026-12-27

### Fixed
- **Round 3 Security Hardening:** Hardened `rule_generator.py`, `waf/ml/ensemble.py` (fail-closed SHA-256 sidecars, atomic saves, detector fault isolation), `waf/gateway/proxy.py` (SSRF/hop-by-hop headers, bounded LRU), and added `tests/test_phase10_round3_hardening.py`.

## [1.0.0] - 2026-12-25

### Added
- **Multi-Vector Zero-Day & OWASP Detection:** Expanded `waf/edge/rules.py` and `waf/features/http_v2.py` for SQLi block/line-comment obfuscation, XSS SVG/event handlers, LFI, shell CMDi (without false positives on benign `&&`/`||`/backticks), SSRF (IMDS/localhost/`file://`), XXE, SSTI, Log4Shell JNDI (query + headers), and unsafe deserialization.
- **Real-Time Live SOC Control Plane:** Upgraded `/ws` in `waf/api/production_api.py` with bounded concurrent fan-out, JWT expiry pruning, `Sec-WebSocket-Protocol` bearer auth, and privacy-safe `ws-event-v1` payloads; rebuilt `dashboard/` into zero-inline-CSP externalized HTML/CSS/JS with full rule lifecycle controls (validate, approve, deploy, rollback).
- **CLI, PyPI & Docker Packaging:** Added `swavlamban-waf` CLI (`train`, `analyze`, `serve`), `pyproject.toml` (`uvicorn[standard]`), non-root multi-stage `Dockerfile`, and `docker-compose.yml`.
- **Comprehensive Verification & Benchmarks:** Added `tests/test_redteam_comprehensive.py`, `tests/test_security_and_realtime.py`, and `scripts/generate_live_benchmark_report.py` (`22` pytest modules, `149` passing tests).
- **Phase 11 Supabase RLS Hardening:** Added `supabase/migrations/20261225000000_phase11_rls_strict_hardening.sql` targeting all 9 WAF schema tables.

### Fixed
- **Outbound DLP Sign Inversion:** Fixed inverted `OneClassSVM` decision sign in `waf/ml/outbound.py`, added case-insensitive header parsing, single-pass bounded scanning, Luhn payment-card validation, and gateway outbound blocking.
- **Fail-Closed Model Integrity:** Added atomic `.joblib` + `.sha256` sidecar writes, single-read TOCTOU-free SHA-256 verification, and `(mtime_ns, size)` cache invalidation in `waf/ml/ensemble.py`.
- **Bounded Memory & Event-Loop Non-Blocking:** Added `OrderedDict` LRU eviction (`max_sources=4096`) in `waf/ml/behaviour.py` and `asyncio.to_thread` ML offload in `waf/api/production_api.py` and `waf/gateway/proxy.py`.
- **Python 3.11 Compatibility & CI:** Fixed `scripts/phase10_audit_v2.py:245` f-string backslash `SyntaxError`, added `.github/workflows/ci.yml` (Python 3.11/3.12 matrix), and archived legacy phase root files into `docs/archive/` and `benchmarks/`.

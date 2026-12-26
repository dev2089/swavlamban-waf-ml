# Changelog

All notable changes to `swavlamban-waf-ml` are documented in this file.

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

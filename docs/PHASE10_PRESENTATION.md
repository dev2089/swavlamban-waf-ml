# Swavlamban 2025 Challenge 3 — Presentation Deck (`swavlamban-waf-ml` v1.0.0)

## Slide 1 — Problem & Mission
- Modern web applications face obfuscated OWASP attacks, zero-day payloads, credential-stuffing bursts, and outbound data exfiltration that static signature WAFs miss.
- **Mission:** Build a deployable, explainable, ML-enabled WAF with real-time SOC visibility and zero-downtime rule governance.

## Slide 2 — End-to-End Architecture
- **Edge & Gateway:** `aiohttp` reverse proxy + ModSecurity v3 baseline (`deploy/nginx/phase10-modsecurity.conf`).
- **Detection Engine:** 38-feature `http-v2` extractor + 9 OWASP/zero-day rules + 5-detector ML ensemble (Supervised, Unsupervised, Semi-Supervised, Stateful Behavioural, Outbound DLP).
- **Control Plane:** FastAPI + real-time WebSocket `/ws` SOC dashboard (strict zero-inline CSP, HS256 JWT RBAC, `evidence-v1` inspector, full rule lifecycle).

## Slide 3 — Before vs. After Engineering Hardening

| Metric | Initial Baseline (`d4af54a`) | Hardened `v1.0.0` |
| --- | --- | --- |
| Pytest Verification Suite | 98 passed | **152 passed, 0 failed** |
| Steady-State Latency (`n=200`) | p95=624.4 ms | **p50=4.27 ms, p95=8.72 ms (204 RPS)** |
| Inbound Red-Team Block Rate | 16/29 (55.2%) | **20/20 (100.0%)** |
| Benign False Positive Rate | 7/8 (87.5%) | **0/6 (0.0%)** |
| Outbound DLP Accuracy | 0/6 (inverted) | **6/6 (100.0%)** |
| Model Artifact Integrity | Unchecked pickle | **Fail-closed SHA-256 sidecar** |
| Memory Under 5,000 Spoofed IPs | Unbounded growth | **Bounded LRU (4,096 cap)** |

*Note: Post-hardening benchmarks use expanded verification suites (20 inbound attack payloads, 6 benign payloads, 6 outbound DLP payloads, and 200 steady-state requests via `scripts/generate_live_benchmark_report.py`) compared to the smaller baseline harness.*

## Slide 4 — Real-Time Live SOC & Governance
- Live WebSocket feed (`Sec-WebSocket-Protocol` bearer auth, exponential backoff reconnect, 25s heartbeat).
- 1-click multi-vector red-team & outbound DLP simulator.
- Human-in-the-loop rule workflow: **Recommend -> Validate -> Approve -> Deploy -> Rollback** with audit logging.

## Slide 5 — Deployment & Open-Source Readiness
- **PyPI Package & CLI:** `swavlamban-waf train | analyze | serve` (`swavlamban-waf-ml` v1.0.0).
- **Containerized:** Non-root multi-stage `Dockerfile` + `docker-compose.yml` + GitHub Actions CI (`Python 3.11 & 3.12`).
- **Database Security:** Phase 11 strict Supabase RLS (`service_role` only across all 9 tables).

# Swavlamban WAF ML (`swavlamban-waf-ml`)

Production-hardened, ML-enabled Web Application Firewall built for **Swavlamban 2025 Hackathon Challenge 3** and open-source security engineering. Combines deterministic OWASP + zero-day edge signatures, a 5-detector ML ensemble (Supervised GradientBoostingClassifier, Unsupervised OneClassSVM, Semi-Supervised Self-Training, Stateful Behavioural Logistic Regression, and Outbound DLP OneClassSVM), explainable `evidence-v1` payloads, a human-approved rule lifecycle, and a real-time WebSocket SOC control plane.

## Key Capabilities

- **Multi-Vector Inbound Protection (`waf/edge/rules.py`, `waf/ml/`):** Blocks SQLi (including block/line-comment obfuscation), XSS, LFI/path traversal, shell command injection, SSRF (AWS IMDS, localhost, `file://`), XXE, SSTI, Log4Shell JNDI (query & headers), unsafe deserialization, and single-endpoint credential-stuffing bursts.
- **Outbound DLP & Exfiltration Inspection (`waf/ml/outbound.py`, `waf/gateway/proxy.py`):** Single-pass bounded inspection for `/etc/passwd`, AWS keys, PEM private keys, SQL stack traces, SSNs, Luhn-validated payment cards, and structured secret assignments, with configurable gateway blocking (`WAF_OUTBOUND_ACTION=block|alert`).
- **Fail-Closed Model Integrity (`waf/ml/ensemble.py`):** Atomic `.joblib` + `.sha256` sidecar saves, single-read TOCTOU-free SHA-256 verification before deserialization (fail-closed by default), and `(mtime_ns, size)` cache invalidation.
- **Real-Time Live SOC Control Plane (`waf/api/production_api.py`, `dashboard/`):** FastAPI + WebSocket `/ws` live event stream (`Sec-WebSocket-Protocol` bearer auth, concurrent bounded fan-out, strict zero-inline CSP, WCAG-AA accessible dark-mode UI) with 1-click red-team console, `evidence-v1` JSON inspector, and full rule lifecycle controls (recommend, validate, approve, deploy, rollback).
- **Production Security & Privacy (`waf/security/production_security.py`, `supabase/migrations/`):** HS256 JWT RBAC (`viewer`, `operator`, `reviewer`, `admin`), trusted-proxy CIDR allowlist, path-only privacy logging, and Phase 11 strict Supabase RLS hardening (`service_role` only).

## Verified Live Metrics (`v1.0.0`)

| Metric | Baseline (`d4af54a`) | Current (`v1.0.0`) |
| --- | --- | --- |
| Full Pytest Suite (`23` modules) | 98 passed, 22 warnings | **152 passed, 0 failed** |
| Steady-State Latency (`n=200`) | p95=624.4 ms | **p50=4.27 ms, p95=8.72 ms, p99=12.61 ms (204 RPS)** |
| Python 3.11+ `compileall -W error::SyntaxWarning` | 1 SyntaxError | **0 errors, 0 warnings** |
| Inbound Multi-Vector Red-Team Block Rate | 16/29 (55.2%) | **20/20 (100.0%)** |
| Benign Irregular Traffic False Positive Rate | 7/8 (87.5%) | **0/6 (0.0% FPR)** |
| Outbound DLP / Exfiltration Accuracy | 0/6 (inverted) | **6/6 (100.0%)** |
| Bounded Memory Stress (5,000 Unique IPs) | Unbounded leak | **4,096 active sources (LRU cap)** |

*Note: Post-hardening benchmarks use expanded verification suites (20 inbound attack payloads, 6 benign payloads, 6 outbound DLP payloads, and 200 steady-state requests via `scripts/generate_live_benchmark_report.py`) compared to the smaller baseline harness.*

See `docs/LIVE_BENCHMARK_REPORT.md` and `benchmarks/` for reproducible scripts and steady-state latency measurements.

## Quick Start (Python / CLI)

Requires **Python 3.11+**.

```bash
pip install -e ".[dev]"

# Train and save a SHA-256 verified ML ensemble artifact
swavlamban-waf train --output models/phase4_models.joblib

# Analyze a single HTTP request from the CLI
swavlamban-waf analyze --method GET --path /search --query "q=1' OR '1'='1'--"

# Launch the FastAPI + real-time WebSocket SOC control plane (/dashboard/)
export WAF_AUTH_SECRET="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
swavlamban-waf serve --host 127.0.0.1 --port 8000
```

## Quick Start (Docker Compose)

```bash
export WAF_AUTH_SECRET="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
docker compose up --build
```

Open `/dashboard/` on port `8000` and connect using a signed Bearer JWT issued with `WAF_AUTH_SECRET`.

## Testing & Verification

```bash
python3 -W error::SyntaxWarning -m compileall -q waf tests scripts
pytest -q
python3 scripts/generate_live_benchmark_report.py
```

## Architecture & Repository Layout

- `waf/edge/`: Edge pipeline, OWASP/zero-day rules (`rules.py`), risk fusion (`policy.py`).
- `waf/features/`: Normalized `http-v2` 38-feature HTTP extractor.
- `waf/ml/`: 5-detector ML ensemble, synthetic dataset builder, bounded LRU behavioural detector, outbound DLP detector, fail-closed SHA-256 artifact loader.
- `waf/gateway/`: Async `aiohttp` reverse proxy with trusted-proxy CIDR validation, LRU rate limiter, and outbound DLP blocking.
- `waf/api/`: Hardened FastAPI control plane, concurrent WebSocket `/ws` hub, strict CSP middleware.
- `dashboard/`: Externalized HTML/CSS/JS real-time SOC console (zero inline scripts/styles).
- `deploy/nginx/`: Baseline ModSecurity v3 edge configuration.
- `supabase/migrations/`: Versioned SQL schema + Phase 11 strict RLS hardening.
- `docs/`: Technical report (`PHASE10_TECHNICAL_REPORT.md`), presentation (`PHASE10_PRESENTATION.md`), 5-min demo script (`DEMO_VIDEO_SCRIPT_5MIN.md`), live benchmark (`LIVE_BENCHMARK_REPORT.md`), and audit ledger (`AUDIT_LEDGER.md`).

## Governance & License

- Licensed under the **MIT License** (`LICENSE`).
- Security disclosures: see `SECURITY.md`.
- Contributions & conduct: see `CONTRIBUTING.md` and `CODE_OF_CONDUCT.md`.

# Swavlamban WAF-ML — Competitive Roadmap & Backlog

Living backlog maintained against world-class defense platforms (Cloudflare WAF, AWS WAF, Fastly Next-Gen WAF / Signal Sciences, OWASP CRS / Coraza, Wallarm, Cequence, Radware) and Swavlamban Challenge 3 criteria.

Every shipped item (`- [x]`) is merged via Pull Request, verified with `compileall -W error::SyntaxWarning`, 100% passing `pytest -q`, and live red-team/latency benchmarks. Zero GitHub Actions workflows are used.

## Shipped & Verified

- [x] **Multi-Vector Zero-Day & OWASP Detection (`v1.0.0`)** — SQLi comment obfuscation, SVG/event-handler XSS, encoded LFI, shell CMDi, SSRF (IMDS/localhost/`file://`), XXE, SSTI, Log4Shell JNDI (query + headers), and unsafe deserialization (`20/20` blocked, `0/6` benign FPR).
- [x] **Fail-Closed Model Integrity (`v1.0.0`)** — Atomic `.joblib` + `.sha256` sidecar writes, single-read TOCTOU-free SHA-256 verification, and `(mtime_ns, size)` cache invalidation.
- [x] **Bounded-Memory Rate & Behavior Tracking (`v1.0.0`)** — `OrderedDict` LRU eviction (`max_sources=4096`) resilient to 5,000+ spoofed IP floods.
- [x] **Real-Time WebSocket SOC Control Plane (`v1.0.0`–`v1.0.2`)** — Bounded concurrent fan-out, JWT expiry pruning, `Sec-WebSocket-Protocol` bearer auth, privacy-safe `ws-event-v1` payloads, and rule lifecycle API (`validate`, `approve`, `deploy`, `rollback`).
- [x] **Outbound DLP Sign Fix & Luhn Validation (`v1.0.2`)** — Fixed `OneClassSVM` sign inversion, case-insensitive header parsing, single-pass bounded scanning, and gateway outbound blocking (`6/6` accuracy).
- [x] **Live Interactive Inspection Workbench (`v1.0.2`)** — Static GitHub Pages site (`docs/index.html`, `docs/site.css`, `docs/site.js`) mirroring inbound normalization, signatures, Luhn checks, and outbound DLP client-side with zero external build steps.
- [x] **Drop-In Pure ASGI 3.0 Middleware (`v1.0.3`)** — Zero-coupling `waf.middleware.asgi` adapter for FastAPI, Starlette, Quart, and Uvicorn with full inbound/outbound interception tests (`PR #9`).
- [x] **Zero-Dependency Prometheus / OpenMetrics Telemetry (`v1.0.4`)** — Thread-safe `PrometheusMetricsRegistry` + `GET /metrics` endpoint with latency histograms, decision/rule/detector counters, dynamic gauges, and strict privacy/cardinality guards (zero raw IPs or query strings in labels).
- [x] **WAF-as-Code Policy Risk Linter & SARIF 2.1.0 Exporter (`v1.0.5`)** — Static ReDoS catastrophic-backtracking checks, duplicate ID/pattern checks, overly broad allowlist blocking, Phase-6 managed rule linting, built-in engine self-audit, and OASIS SARIF 2.1.0 export (`waf/rules/linter.py`, `171/171` tests passing).
- [x] **Passive API Endpoint Discovery & BOLA/IDOR Enumeration Heuristics (`v1.0.6`)** — Thread-safe `APIEndpointInventory` with bounded `OrderedDict` LRU and shadow-route detection, privacy-safe `BOLAEnumerationDetector` (SHA-256-hashed object IDs, sequential & high-cardinality sweep detection), `GET /api/discovery/inventory`, and `swavlamban_waf_discovered_endpoints` Prometheus gauge (`waf/discovery/inventory.py`, `178/178` tests passing).

## Competitive Gap Discovery (`@generate-fresh-ideas` + `@get-more-perspectives`)

### Strategic Lens Summary
- **Contrarian Take:** Most enterprise WAFs drown SOC teams in rule-tuning alerts; Swavlamban's edge is explainable, bounded-memory, pure-Python decisions with zero-trust model integrity and built-in outbound DLP.
- **Most Weighted Lenses:** **Operator** (zero-dependency, low-latency, drop-in deployment) and **Customer Advocate** (instant observability, low false positives, reproducible benchmarks).

### Queued High-Impact Features (Prioritized)

#### P1 — Observability, Benchmarking & Standards
- [ ] **Multi-Engine Confusion-Matrix Harness (`wafworth` / GoTestWAF Parity)** — Report Balanced Accuracy, Youden's J index, encoding auto-mutations, and `--fail-under` / `--fail-fp-over` regression gates alongside OWASP CRS v4 parity.
- [ ] **OWASP CRS v4 Parity & Comparison Harness** — Reproducible benchmark script comparing Swavlamban WAF-ML detection rate, benign FPR, and p95 latency across standardized OWASP CRS v4 attack classes and documenting gaps honestly.

#### P2 — API Security & WAAP Parity (Wallarm / Cequence / Fastly)
- [ ] **AI/LLM Prompt Injection & MCP Tool-Call Guardrail (2026 AI WAF Parity)** — Inspect JSON AI/chat and agentic tool-call payloads for prompt injection, jailbreak overrides, system-prompt exfiltration, and unsafe tool-argument smuggling alongside OWASP L7 defense.
- [ ] **Session-Aware ATO & Credential-Stuffing Detector** — Sliding-window login failure burst and distributed source anomaly scoring inspired by Fastly Next-Gen WAF ATO controls.

#### P3 — Edge Defense & Virtual Patching (Cloudflare / Radware / AWS WAF / OWASP CRS v4.30+)
- [ ] **Padding-Evasion & Oversized-Body Streaming Guard (React2Shell / CVE-2025-55182 Parity)** — Sliding-window chunked inspection beyond fixed 8 KB–128 KB buffers so padded exploits cannot fail open (`open-appsec` 2026 WAF Comparison finding).
- [ ] **Virtual Patching CVE Rule Pack Generator** — Declarative generator producing signed, rollback-safe virtual patch rules from structured CVE pattern specs with auto-generated regression tests.
- [ ] **Multipart & File-Upload Content Inspection** — Magic-byte vs. declared `Content-Type` mismatch checks, double-extension detection, and bounded zip-bomb ratio guards.
- [ ] **Bot & Automation Fingerprint Scoring** — Header-order entropy, missing standard browser header combos, and request-cadence regularity scoring (zero external IP feed dependency).
- [ ] **Multi-Charset Smuggling & Sensitive Dotfile Guard (CRS v4.30+ Parity)** — Block duplicate `_charset_` parameter smuggling, trailing dot/slash upload bypasses (`shell.php/`), and sensitive config/AI dotfiles (`.claude`, `.env`, `.git/config`) while inspecting `application/*+json` payloads.
- [ ] **Regulator-Ready Compliance Evidence Mapper (RBI / PCI DSS 4.0 / Swavlamban)** — Export timestamped control-mapping reports linking WAF block-mode decisions, DLP rules, and audit trails to RBI, PCI DSS 4.0, and Swavlamban Challenge 3 checkpoints.
#### P4 — Live Website & Developer Experience
- [ ] **Interactive Prometheus Scrape & Chart Preview on Live Site** — Extend `docs/` workbench with live client-side telemetry counter simulation showing how `/metrics` updates as visitors test payloads.
- [ ] **Interactive Rule-Pack Diff & Dry-Run Tester on Live Site** — Let visitors paste custom regex/signature rules and test them against benign + attack samples in-browser with latency readout.
- [ ] **Swavlamban Challenge 3 Compliance Matrix Page** — Dedicated section on `docs/index.html` mapping every hackathon requirement directly to verified source modules, tests, and live benchmark evidence.

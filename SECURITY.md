# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `1.0.x` (`main`) | Yes |
| `< 1.0.0` (pre-release phases) | No |

## Security Controls Built Into `v1.0.0`

- **Fail-Closed Model Integrity:** `waf/ml/ensemble.py` verifies a `.sha256` sidecar using constant-time `hmac.compare_digest` on in-memory bytes before `joblib.load()` deserialization. Missing or mismatched sidecars fail closed by default (override only via explicit `WAF_ALLOW_UNSIGNED_MODEL=true` in local development).
- **Authentication & RBAC:** HS256 JWT tokens (`waf/security/production_security.py`) with strict header validation, issuer/audience checks, expiry enforcement (including active WebSocket session expiry pruning), and 4 least-privilege roles (`viewer`, `operator`, `reviewer`, `admin`).
- **Strict Control-Plane CSP:** `/dashboard` serves externalized CSS and JS under `default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self' ws: wss:; frame-ancestors 'none'` (zero `'unsafe-inline'`). WebSocket auth uses `Sec-WebSocket-Protocol` or `Authorization` headers; `?token=` query parameters are rejected in production.
- **Trusted Proxy & Outbound DLP:** `waf/gateway/proxy.py` validates `X-WAF-Source-IP` strictly against CIDR networks in `WAF_TRUSTED_PROXIES` (wildcards forbidden), logs paths without raw query strings, and blocks high-confidence outbound secret/PII exfiltration (`WAF_OUTBOUND_ACTION=block`).
- **Database Hardening:** `supabase/migrations/20261225000000_phase11_rls_strict_hardening.sql` enables/forces RLS, revokes all `anon`/`authenticated` table grants, drops legacy permissive policies, and restricts access to `service_role`.

## Reporting a Vulnerability

Please report security vulnerabilities privately via **GitHub Private Vulnerability Reporting** on `dev2089/swavlamban-waf-ml` rather than opening a public issue. Include reproduction steps, affected files/versions, and potential impact. We aim to acknowledge reports within 48 hours and provide a remediation timeline within 7 days.

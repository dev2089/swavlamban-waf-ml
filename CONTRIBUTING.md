# Contributing to Swavlamban WAF ML

Thank you for helping improve **Swavlamban WAF ML**!

## Development Setup
1. Fork the repository and branch from `main` (`git checkout -b feat/your-feature`).
2. Create a Python 3.11+ virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Export environment variables (`set -a && source .env && set +a`) when running local integration tests.

## Required Checks Before Opening a Pull Request
- [ ] Python 3.11+ syntax & warning check: `python3 -W error::SyntaxWarning -m compileall waf tests scripts`
- [ ] Full pytest suite passes: `pytest -q`
- [ ] If Nginx configs changed: `bash tests/test_nginx_integration.sh`
- [ ] If UI files (`src/`, `package.json`) changed: `npm run build`
- [ ] Zero secrets or `.env` files committed; any new env vars documented in `.env.example`

## High-Impact Contribution Areas
- Hardening open security roadmap items (trusted proxy allowlist for `X-WAF-Source-IP`, SHA-256 verification or `skops`/ONNX migration for model artifacts, unified RBAC codec, scoped CSP for `/dashboard`)
- Adversarial HTTP/API payload fixtures and false-positive reduction benchmarks
- Container packaging (`Dockerfile`, `docker-compose.yml`) and PyPI distribution hygiene

## Code of Conduct
All contributors must follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

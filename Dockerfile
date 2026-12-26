FROM python:3.11-slim AS builder

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY waf ./waf
RUN pip install --no-cache-dir --upgrade pip build && python -m build --wheel --outdir /wheels

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WAF_ENV=development \
    WAF_DASHBOARD_DIR=/app/dashboard \
    WAF_MODEL_ARTIFACT=/app/models/phase4_models.joblib

WORKDIR /app
RUN addgroup --system waf && adduser --system --ingroup waf waf

COPY --from=builder /wheels/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm -rf /tmp/*.whl

COPY dashboard /app/dashboard
COPY deploy /app/deploy
RUN mkdir -p /app/models && chown -R waf:waf /app

USER waf
RUN swavlamban-waf train --output /app/models/phase4_models.joblib && test -f /app/models/phase4_models.joblib.sha256

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import http.client; c=http.client.HTTPConnection('127.0.0.1',8000,timeout=3); c.request('GET','/api/health'); r=c.getresponse(); assert r.status==200"

CMD ["swavlamban-waf", "serve", "--host", "0.0.0.0", "--port", "8000"]

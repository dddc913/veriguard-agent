# Multi-stage non-root Dockerfile for VeriGuard v3.1 (Lean Core AI Relay Content Isolation Proxy & MCP Firewall)
FROM python:3.12-slim AS builder

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

# Build lean core + ONNX wheels (override EXTRAS="" for ultra-minimal <1ms L0+L1 image, or EXTRAS="onnx,rag" for full suite)
ARG EXTRAS=onnx
RUN pip install --no-cache-dir --upgrade pip \
    && if [ -n "$EXTRAS" ]; then pip wheel --no-cache-dir --wheel-dir /wheels ".[$EXTRAS]"; else pip wheel --no-cache-dir --wheel-dir /wheels .; fi

FROM python:3.12-slim AS runtime

ARG EXTRAS=onnx
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VERIGUARD_HOME=/app \
    LOCAL_DB_PATH=/app/storage/veriguard.db \
    GUARD_POLICY_PATH=/app/policies/default_guard.yaml \
    RELAY_POLICY_PATH=/app/policies/relay_isolation.yaml

WORKDIR /app

# Non-root runtime user
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid appuser --shell /bin/false --create-home appuser

COPY --from=builder /wheels /wheels
RUN if [ -n "$EXTRAS" ]; then \
        pip install --no-cache-dir --no-index --find-links=/wheels "veriguard-agent[$EXTRAS]"; \
    else \
        pip install --no-cache-dir --no-index --find-links=/wheels veriguard-agent; \
    fi && rm -rf /wheels

# Copy runtime policy configs and compliance policy corpus
COPY policies ./policies
COPY data ./data

RUN mkdir -p /app/storage /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /home/appuser/.cache
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "veriguard.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

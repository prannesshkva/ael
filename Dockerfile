# ==============================================================================
# Stage 1: Builder — Build isolated virtualenv with zero build bloat in runtime
# ==============================================================================
FROM python:3.12-alpine AS builder

ARG INSTALL_GPU="false"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build

COPY pyproject.toml LICENSE ./
COPY ael ./ael
COPY ael_engine ./ael_engine
RUN test -f README.md || echo "# Ael" > README.md
COPY README.md* ./

RUN pip install --upgrade pip && \
    if [ "$INSTALL_GPU" = "true" ]; then \
      pip install ".[gpu]"; \
    else \
      pip install .; \
    fi && \
    pip uninstall -y pip setuptools wheel || true && \
    rm -rf /opt/venv/lib/python3.12/site-packages/pip* \
           /opt/venv/lib/python3.12/site-packages/setuptools* \
           /opt/venv/lib/python3.12/site-packages/wheel*

# ==============================================================================
# Stage 2: Hardened Minimal Non-Root Runtime (UID/GID 10001)
# ==============================================================================
FROM python:3.12-alpine AS runtime

LABEL org.opencontainers.image.title="Ael — Hybrid Frontier Context & API Accelerator (ISOM-R2)" \
      org.opencontainers.image.description="Streams 2M-10M+ codebase/document tokens in bounded O(1) memory (<200 MB RAM) and slashes Frontier API prompt costs by 99.9% across OpenAI, Claude, Gemini, Groq, Azure Foundry, Ollama & vLLM." \
      org.opencontainers.image.licenses="AGPL-3.0-or-later" \
      org.opencontainers.image.source="https://github.com/Prannesshkva/ael" \
      org.opencontainers.image.version="2.3.1" \
      io.modelcontextprotocol.server.name="io.github.prannesshkva/ael"

# Apply latest Alpine security patches, strip base pip/setuptools/wheel, and create non-root user 10001
RUN apk upgrade --no-cache && \
    rm -rf /usr/local/lib/python3.12/site-packages/pip* \
           /usr/local/lib/python3.12/site-packages/setuptools* \
           /usr/local/lib/python3.12/site-packages/wheel* \
           /usr/local/bin/pip* \
           /root/.cache && \
    addgroup -g 10001 -S ael && \
    adduser -u 10001 -S -G ael -H -s /sbin/nologin ael && \
    mkdir -p /app /workspace && \
    chown -R 10001:10001 /app /workspace

COPY --from=builder --chown=10001:10001 /opt/venv /opt/venv
COPY --chown=10001:10001 LICENSE README.md /app/

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TMPDIR=/tmp \
    AEL_HOST=0.0.0.0 \
    AEL_PORT=8000 \
    AEL_CHUNK_TOKENS=2048 \
    AEL_MICRO_WINDOW_TOKENS=1536 \
    AEL_TOP_K=3 \
    AEL_MAX_SLOTS=3 \
    AEL_COMPRESS_THRESHOLD_TOKENS=4096

WORKDIR /app
USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"AEL_PORT\",\"8000\")}/v1/health/ready',timeout=4)"]

ENTRYPOINT ["ael"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]

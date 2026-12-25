FROM python:3.11-slim

LABEL org.opencontainers.image.title="Ael — Hybrid Frontier Context & API Accelerator (ISOM-R2)" \
      org.opencontainers.image.description="Streams 2M-10M+ codebase/document tokens in bounded O(1) memory (<200 MB RAM) and slashes Frontier API prompt costs by 99.9% across OpenAI, Claude, Gemini, Groq, Azure Foundry, Ollama & vLLM." \
      org.opencontainers.image.licenses="AGPL-3.0-or-later" \
      org.opencontainers.image.source="https://github.com/Prannesshkva/ael" \
      org.opencontainers.image.version="2.0.0" \
      io.modelcontextprotocol.server.name="io.github.prannesshkva/ael"

ARG INSTALL_GPU="false"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AEL_HOST=0.0.0.0 \
    AEL_PORT=8000 \
    AEL_CHUNK_TOKENS=2048 \
    AEL_MICRO_WINDOW_TOKENS=1536 \
    AEL_TOP_K=3 \
    AEL_MAX_SLOTS=3 \
    AEL_COMPRESS_THRESHOLD_TOKENS=4096

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml LICENSE ./
COPY ael ./ael
COPY ael_engine ./ael_engine

# Write minimal README placeholder if building before final README copy so pip metadata succeeds
RUN test -f README.md || echo "# Ael Engine" > README.md
COPY README.md* ./

RUN pip install --no-cache-dir --upgrade pip && \
    if [ "$INSTALL_GPU" = "true" ]; then \
      pip install --no-cache-dir ".[gpu]"; \
    else \
      pip install --no-cache-dir .; \
    fi

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${AEL_PORT}/v1/health/ready || exit 1

ENTRYPOINT ["ael"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]

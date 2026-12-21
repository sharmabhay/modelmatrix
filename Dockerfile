FROM python:3.12-slim

WORKDIR /app

# ==========================================
# 1. RUNTIME CONFIGURATION
# ==========================================

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OLLAMA_BASE_URL=http://host.docker.internal:11434

# ==========================================
# 2. INSTALL APPLICATION
# ==========================================

COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN pip install --no-cache-dir .

# ==========================================
# 3. NON-ROOT EXECUTION
# ==========================================

RUN useradd --create-home --uid 10001 appuser

USER appuser

# ==========================================
# 4. SERVER ENTRY POINT
# ==========================================

EXPOSE 8000

ENTRYPOINT ["modelmatrix", "serve", "--host", "0.0.0.0"]

# ─────────────────────────────────────────────────────────────
# SafeRoute AI — Streamlit Dashboard Container
# Cloud Run compatible: reads $PORT env var at runtime
# ─────────────────────────────────────────────────────────────
FROM python:3.11-slim

# System dependencies (slim osmnx needs these)
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ libgdal-dev curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app.py          .
COPY data_pipeline.py .
COPY model_trainer.py .
COPY main.py         .
COPY .streamlit/config.toml .

# Copy pre-trained model artifacts (run model_trainer.py locally first)
COPY models/         ./models/

# Streamlit config directory
RUN mkdir -p /root/.streamlit
COPY .streamlit/config.toml /root/.streamlit/config.toml

# Cloud Run sends traffic to $PORT (default 8080 for Cloud Run)
ENV PORT=8080
EXPOSE 8080

# SAFEROUTE_API_URL env var can point to the FastAPI Cloud Run service URL.
# If not set, the app runs in standalone mode (loads models directly).
ENV SAFEROUTE_API_URL=""

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:${PORT}/_stcore/health || exit 1

CMD sh -c "streamlit run app.py \
    --server.port=${PORT} \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false"

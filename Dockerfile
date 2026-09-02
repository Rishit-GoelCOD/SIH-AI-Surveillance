# ─────────────────────────────────────────────────────────────────────────────
# SIH AI Surveillance — Dockerfile
# Runs the orchestrator (headless) + serves the Streamlit dashboard
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.10-slim

# ── System dependencies ────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        libgl1-mesa-glx \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender-dev \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ──────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ────────────────────────────────────────────────────
# Copy requirements first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy project files ─────────────────────────────────────────────────────
COPY . .

# ── Create output & backup dirs ────────────────────────────────────────────
RUN mkdir -p output backups modules/face_recognition/watchlist \
             modules/face_recognition/outputs

# ── Expose Streamlit port ──────────────────────────────────────────────────
EXPOSE 8501

# ── Default: run the orchestrator in headless mode ─────────────────────────
# Override in docker-compose.yml per service
CMD ["python", "main.py", "--headless", "--config", "config.yaml"]

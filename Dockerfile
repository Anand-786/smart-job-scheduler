# Reproducible environment for the Smart Job Scheduler.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps (matplotlib/torch need a couple of libs)
RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first for layer caching
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Project code
COPY . .
RUN pip install -e .

# Default: run the evaluation harness. Override at `docker run`.
CMD ["python", "scripts/evaluate.py", "--config", "configs/eval.yaml"]

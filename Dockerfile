# VisionOps API (FastAPI + Prometheus metrics), CPU image.
#   docker build -t visionops-api .
#   docker run -p 8000:8000 visionops-api
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 YOLO_CONFIG_DIR=/tmp/Ultralytics
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-api.txt ./
RUN pip install -r requirements-api.txt

COPY visionops ./visionops
COPY api ./api
COPY models ./models

# YOLO11n weights are downloaded at build time so the container starts offline.
RUN mkdir -p weights && python -c "from ultralytics import YOLO; YOLO('weights/yolo11n.pt')" \
    && useradd -m appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

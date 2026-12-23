# FedGuard AI - inference API + dashboard (CPU). Model artifacts and client data are NOT baked in:
# mount them as volumes (see docker-compose.yml) so the image stays small and artifacts stay private.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FEDGUARD_DEVICE=cpu

WORKDIR /app

COPY requirements-serving.txt .
RUN pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-serving.txt

# Only what the API/dashboard import (backend -> models/preprocessing/monitoring/config).
COPY config.py ./
COPY backend ./backend
COPY dashboard ./dashboard
COPY models ./models
COPY preprocessing ./preprocessing
COPY monitoring ./monitoring

# /srv/* are the mount points of docker-compose.yml. They must exist AND be owned by the runtime user: a fresh named volume
# (fedguard-alerts) inherits the ownership of the image directory, so the API can write /srv/alerts/alerts.jsonl.
RUN useradd --create-home --uid 10001 fedguard \
 && mkdir -p /srv/alerts /srv/artifacts /srv/clients /srv/schema /srv/evaluation \
 && chown -R fedguard:fedguard /app /srv
USER fedguard

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]

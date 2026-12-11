FROM python:3.10-slim AS runtime

ARG APP_UID=1000
ARG APP_GID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    PORT=8000 \
    HOME=/home/airpulse

WORKDIR /app

# Create non-root runtime user and mount-point directories before copying code
RUN groupadd --gid "${APP_GID}" airpulse \
    && useradd --uid "${APP_UID}" --gid airpulse --create-home --shell /usr/sbin/nologin airpulse \
    && mkdir -p /app/data/bronze /app/data/silver /app/data/gold /app/models /app/mlflow/artifacts \
    && chown -R airpulse:airpulse /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=airpulse:airpulse alembic.ini ./
COPY --chown=airpulse:airpulse backend/ ./backend/

USER airpulse

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import json, os, sys, urllib.request; port = os.environ.get('PORT', '8000'); resp = urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=4); data = json.loads(resp.read().decode()); sys.exit(0 if resp.status == 200 and data.get('status') == 'healthy' else 1)"

CMD ["sh", "-c", "exec uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

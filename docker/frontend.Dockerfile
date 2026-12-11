FROM python:3.10-slim AS runtime

ARG APP_UID=1000
ARG APP_GID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    PORT=8501 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    HOME=/home/airpulse

WORKDIR /app

RUN groupadd --gid "${APP_GID}" airpulse \
    && useradd --uid "${APP_UID}" --gid airpulse --create-home --shell /usr/sbin/nologin airpulse \
    && chown -R airpulse:airpulse /app

COPY docker/requirements.frontend.txt ./requirements.frontend.txt
RUN pip install --no-cache-dir -r requirements.frontend.txt

COPY --chown=airpulse:airpulse .streamlit/ ./.streamlit/
COPY --chown=airpulse:airpulse frontend/ ./frontend/

USER airpulse

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, sys, urllib.request; port = os.environ.get('PORT', '8501'); resp = urllib.request.urlopen(f'http://127.0.0.1:{port}/_stcore/health', timeout=4); sys.exit(0 if resp.status == 200 and resp.read().decode().strip().lower() == 'ok' else 1)"

CMD ["sh", "-c", "exec streamlit run frontend/app.py --server.address=0.0.0.0 --server.port=${PORT:-8501}"]

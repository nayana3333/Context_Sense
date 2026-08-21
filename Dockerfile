FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5000

WORKDIR /app

RUN useradd --create-home --uid 10001 appuser
RUN mkdir -p /app/instance && chown appuser:appuser /app/instance
COPY requirements-docker.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.13.0 \
    && pip install --no-cache-dir -r requirements-docker.txt

COPY app.py wsgi.py ./
COPY mental_health ./mental_health
COPY templates ./templates
COPY static ./static
COPY results ./results
COPY preds ./preds
COPY reports ./reports

VOLUME ["/app/instance"]

USER appuser
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"5000\")}/healthz', timeout=3)"

CMD waitress-serve --host=0.0.0.0 --port=${PORT:-5000} --threads=4 wsgi:app

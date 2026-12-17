FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MODERATION_OCR=tesseract \
    MODERATION_OCR_LANGS=eng+ukr \
    MODERATION_MODELS=/models

WORKDIR /app

RUN --mount=type=bind,source=.,target=/build,readonly \
    --mount=type=secret,id=pip_ca \
    apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng tesseract-ocr-ukr \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system moderation \
    && useradd --system --gid moderation --no-create-home moderation \
    && if [ -f /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi \
    && pip install --no-cache-dir --no-compile -r /build/requirements-runtime.txt \
    && cp -R /build/src /build/configs /app/

USER moderation
EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:3000/ready', timeout=2).close()"]
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "3000", "--no-access-log"]

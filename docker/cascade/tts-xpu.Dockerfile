# Standalone Kokoro trilingual TTS image for Intel Arc / iGPU (XPU, zero sglang-omni).
FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends espeak-ng ffmpeg libsndfile1 libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --index-url https://download.pytorch.org/whl/xpu torch \
    && pip install \
    'kokoro==0.9.4' \
    'misaki[zh,en]==0.9.4' \
    opencc-python-reimplemented \
    fastapi \
    uvicorn \
    numpy \
    pydantic

ENV KOKORO_DEVICE=xpu
WORKDIR /app
COPY docker/cascade/kokoro_server.py docker/cascade/entrypoint.sh /app/
RUN chmod +x /app/entrypoint.sh
ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["tts"]

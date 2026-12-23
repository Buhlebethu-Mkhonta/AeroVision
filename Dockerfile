FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_CACHE_DIR=/tmp/uv-cache \
    AEROVISION_MODEL_PATH=/app/models/visdrone_person_vehicle_pilot.pt

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /uvx /bin/

COPY pyproject.toml uv.lock ./
COPY src ./src
COPY main.py ./main.py
COPY data ./data

RUN uv sync --frozen --no-dev

RUN groupadd --system --gid 10001 aerovision \
    && useradd --system --uid 10001 --gid aerovision --home-dir /home/aerovision \
        --create-home --shell /usr/sbin/nologin aerovision \
    && mkdir -p /app/models /app/data/processed /tmp/uv-cache \
    && chown -R aerovision:aerovision /app/.venv /app/data/processed \
        /home/aerovision /tmp/uv-cache \
    && chmod -R a+rX /app/models

USER aerovision:aerovision

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl --fail http://127.0.0.1:8000/health || exit 1

CMD ["uv", "run", "--no-dev", "uvicorn", "aerovision.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

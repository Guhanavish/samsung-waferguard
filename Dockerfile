FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md Makefile ./
COPY configs ./configs
COPY data/sop ./data/sop
COPY waferguard ./waferguard

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[agent]"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/v1/health || exit 1

CMD ["uvicorn", "waferguard.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.13-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
# Download the MiniLM router model at build time, so the first request isn't slow.
RUN python -c "from app.learned_router import fastembed_embedder; fastembed_embedder()" || \
    echo "router model not downloaded; it will be fetched on first use"

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

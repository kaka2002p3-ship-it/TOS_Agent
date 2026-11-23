FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Create non-root user and group for secure container execution
RUN groupadd --system tosgroup && \
    useradd --system --gid tosgroup --create-home --home-dir /home/tosuser tosuser

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY app /app/app
COPY scripts /app/scripts

RUN mkdir -p /app/data/wake_traces /app/data/tool_registry /app/data/datasets && \
    chown -R tosuser:tosgroup /app

USER tosuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

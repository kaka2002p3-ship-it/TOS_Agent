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
COPY AGENTS.md /app/AGENTS.md
COPY workspace /app/workspace
COPY data/tool_registry /app/data/tool_registry
COPY data/pricing_config.json /app/data/pricing_config.json
COPY data/glossary_vi_en.json /app/data/glossary_vi_en.json

RUN mkdir -p /app/data/wake_traces /app/data/tool_registry /app/data/datasets /app/data/books /app/data/uploads /app/workspace && \
    chown -R tosuser:tosgroup /app

USER tosuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

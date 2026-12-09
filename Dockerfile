# Quitecore backend. Runs from source at /app (knowledge_db/ and app/static/ are found next to the code).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app \
    APP_HOST=0.0.0.0 APP_PORT=8000 FASTEMBED_CACHE_PATH=/models
WORKDIR /app

# dependencies first, so code changes do not reinstall them
COPY pyproject.toml ./
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']))" > /tmp/req.txt \
    && pip install --no-cache-dir -r /tmp/req.txt && rm /tmp/req.txt

COPY app ./app
COPY knowledge_db ./knowledge_db

RUN useradd --create-home --uid 1000 quitecore && mkdir -p /app/data /models && chown -R quitecore /app/data /models
USER quitecore

EXPOSE 8000
VOLUME ["/app/data", "/models"]
CMD ["python", "-m", "app"]

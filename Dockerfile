# API image for src/Stage7 (FastAPI). The model is NOT in here: it runs in the llama.cpp server.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    LLAMA_URL=http://host.docker.internal:8081 \
    MODEL_NAME=model-q4_k_m

WORKDIR /app

# dependencies first, so this layer is cached until requirements-api.txt changes
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# only the code the API needs
COPY src/utils/eval_utils.py utils/eval_utils.py
COPY src/Stage7/app.py src/Stage7/extractor.py Stage7/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"

CMD ["uvicorn", "Stage7.app:app", "--host", "0.0.0.0", "--port", "8000"]

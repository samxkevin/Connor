FROM python:3.11-slim
WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
COPY backend/pyproject.toml ./
COPY backend/app ./app
RUN pip install --no-cache-dir '.[rag]'
COPY data ./data
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

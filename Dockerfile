FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml ./
COPY src/ ./src/
COPY README.md ./

RUN uv pip install --system --no-cache .

EXPOSE 8080

CMD ["uvicorn", "caribbean.api:app", "--host", "0.0.0.0", "--port", "8080"]

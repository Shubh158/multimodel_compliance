FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml ./
COPY src ./src
COPY policies ./policies
COPY data ./data
RUN pip install --no-cache-dir . && useradd --system app
USER app
EXPOSE 8000
CMD ["uvicorn", "compliance_engine.api:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]

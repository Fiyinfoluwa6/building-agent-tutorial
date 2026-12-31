FROM python:3.12-slim
RUN useradd -m -u 10001 app
WORKDIR /srv
COPY pyproject.toml ./
COPY src ./src
COPY app ./app
RUN pip install --no-cache-dir ".[serve]"
USER 10001
EXPOSE 8080
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8080"]

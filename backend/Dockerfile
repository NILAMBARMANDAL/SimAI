FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_NO_PROGRESS=1
WORKDIR /app
RUN pip install --no-cache-dir uv==0.13.15 && useradd --create-home --uid 10001 simai && chown simai:simai /app
COPY --chown=simai:simai pyproject.toml uv.lock ./
COPY --chown=simai:simai src ./src
COPY --chown=simai:simai config ./config
USER simai
RUN uv sync --locked --no-dev --no-cache
ENV APP_ENV=production
EXPOSE 10000
CMD ["sh","-c","exec .venv/bin/python -m uvicorn simal.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --no-access-log"]

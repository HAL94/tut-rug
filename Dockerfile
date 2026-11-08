
# === Base (Stage 0) ===
FROM python:3.13-slim AS base

ARG APP_UID=1000
ARG APP_GID=1000

RUN addgroup --gid "${APP_GID}" appuser && \
    adduser --disabled-password --gecos "" --uid "${APP_UID}" --ingroup appuser appuser

ENV PYTHONUNBUFFERED=1
ENV UV_HTTP_TIMEOUT=300
# ENV UV_CACHE_DIR=/tmp/uv-cache
ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

ENV HF_HOME=/tmp/huggingface_cache

RUN mkdir -p /tmp/huggingface_cache && \
    chown -R appuser:appuser /tmp/huggingface_cache


COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /uvx /bin/

WORKDIR /src


# === Dependencies (Stage 1) ===
FROM base AS deps

COPY ./pyproject.toml ./uv.lock ./.python-version ./

RUN --mount=type=cache,target=/tmp/uv-cache \
    UV_CACHE_DIR=/tmp/uv-cache \
    uv sync --frozen --no-install-project --no-dev

ENV PATH="/src/.venv/bin:$PATH"


# === Runner (Stage 2) ===
FROM deps AS runner

WORKDIR /src

COPY --from=deps --chown=appuser:appuser /src/.venv /src/.venv

COPY --chown=appuser:appuser ./ ./

RUN chown appuser:appuser /src

USER appuser

CMD ["python", "-m", "app"]


# === Test (Stage 3) ===
FROM deps AS test

ENV UV_PROJECT_ENVIRONMENT=/src/.venv

RUN uv sync --frozen --no-editable

RUN chown -R appuser:appuser /src/.venv

COPY --chown=appuser:appuser ./tests ./tests
COPY --chown=appuser:appuser ./app ./app
COPY --chown=appuser:appuser ./migrations ./migrations
COPY --chown=appuser:appuser ./alembic.ini ./alembic.ini
COPY --chown=appuser:appuser ./pyproject.toml ./pyproject.toml

USER appuser

CMD ["pytest", "-v"]

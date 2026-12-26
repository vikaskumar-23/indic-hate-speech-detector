# syntax=docker/dockerfile:1
# One container for the Hugging Face Docker Space: FastAPI serves the API and the
# built React app. Only the API package is installed; no PyTorch in production.

FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /bin/uv
RUN useradd --create-home --uid 1000 user
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/.venv

# The workspace lockfile needs every member's manifest, but only the API and the
# shared text package are installed.
COPY pyproject.toml uv.lock .python-version ./
COPY packages/indic-text packages/indic-text
COPY ml/pyproject.toml ml/pyproject.toml
COPY api/pyproject.toml api/pyproject.toml
COPY api/app api/app
RUN uv sync --frozen --no-dev --no-editable --package indic-hate-api

ARG MODEL_REPO=""
ARG MODEL_REVISION="main"
COPY deploy/fetch_model.py /tmp/fetch_model.py
RUN --mount=type=secret,id=HF_TOKEN,mode=0444,required=false \
    MODEL_REPO="${MODEL_REPO}" MODEL_REVISION="${MODEL_REVISION}" \
    /app/.venv/bin/python /tmp/fetch_model.py /app/model

COPY ml/reports/ /app/reports/
COPY --from=web /web/dist /app/web/dist

ENV PATH="/app/.venv/bin:${PATH}" \
    ONNX_THREADS=2 \
    MODEL_DIR=/app/model \
    REPORTS_DIR=/app/reports \
    WEB_DIST_DIR=/app/web/dist
USER user
EXPOSE 7860
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "7860"]

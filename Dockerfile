# Pit Wall dashboard image. Python packages come from uv.lock: same versions as on our laptops.
FROM python:3.12-slim

# Same uv version as the team
COPY --from=ghcr.io/astral-sh/uv:0.12.15 /uv /uvx /bin/

WORKDIR /app

# Use this image's Python (never download one); copy files into .venv instead of linking them
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy

# 1. Third-party packages only: rebuilt only when pyproject.toml or uv.lock change
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# 2. Our code, then the pitwall package (README.md is needed: pyproject.toml points to it)
COPY README.md ./
COPY src ./src
COPY app ./app
RUN uv sync --locked --no-dev
RUN useradd --create-home appuser
USER appuser

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8501
CMD ["streamlit", "run", "src/dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

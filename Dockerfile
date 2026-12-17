# Milestone 3 - Question 4
# Streamlit container (parts 3 + 4)
#   docker build -t ift6758/streamlit:latest -f Dockerfile .

FROM python:3.11-slim

# uv, to install dependencies from pyproject.toml and uv.lock
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /code

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# 1) Dependencies only (layer stays cached as long as pyproject.toml/uv.lock don't change)
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-dev

# 2) Project code (models and data are excluded by .dockerignore)
COPY . .
RUN uv sync --locked --no-dev

# Use the virtual environment created by uv
ENV PATH="/code/.venv/bin:$PATH"

# Default values, can be overridden at runtime (-e / docker-compose)
ENV STREAMLIT_FILE=streamlit_app.py \
    STREAMLIT_PORT=8501 \
    STREAMLIT_IP=0.0.0.0 \
    SERVING_IP=serving \
    SERVING_PORT=5000

EXPOSE 8501

# Shell form so that environment variables are expanded
CMD streamlit run ${STREAMLIT_FILE} --server.port ${STREAMLIT_PORT} --server.address ${STREAMLIT_IP}
# docker build --target development -t decoderesearch/saedashboard-cuda --file Dockerfile .
# docker run --entrypoint /bin/bash -it decoderesearch/saedashboard-cuda

ARG APP_NAME=sae_dashboard
ARG APP_PATH=/opt/$APP_NAME
ARG PYTHON_VERSION=3.12.2

FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-devel AS staging
ARG APP_NAME
ARG APP_PATH

ENV \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1
ENV \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

RUN apt-get update && apt-get install --no-install-recommends -y curl git-lfs vim && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR $APP_PATH
COPY ./pyproject.toml ./uv.lock ./README.md ./LICENSE ./
COPY ./$APP_NAME ./$APP_NAME

FROM staging AS development
ARG APP_NAME
ARG APP_PATH

WORKDIR $APP_PATH
RUN uv sync --locked --no-dev --no-cache

RUN curl -s https://packagecloud.io/install/repositories/github/git-lfs/script.deb.sh | bash
RUN git lfs install

ENTRYPOINT ["/bin/bash"]
ENV PATH="$APP_PATH/.venv/bin:$PATH"
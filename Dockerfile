# syntax=docker/dockerfile:1.7
# The image of 1 model. Build with the SSH key that reads jgornet/singlomers and a Hugging Face token:
#   docker buildx build --ssh default=$HOME/.ssh/id_ed25519 \
#     --secret id=hf_token,src=$HOME/.cache/huggingface/token \
#     --build-arg MODEL_REPO=jamesgornet/cifm-v1-100m-data-v1-23m \
#     --build-arg MODEL_REVISION=a6409b6d9aa14e534d417a51ef983d9063fa5d1d \
#     -t cr.jamesgornet.com/singlomers/singlomers-serve:cifm-v1-100m-data-v1-23m-<commit> .
# Neither the key nor the token is in a layer of the image. `uv lock --check` must pass before a build: the build
# reads uv.lock, not pyproject.toml.

FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git openssh-client ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.3 /uv /usr/local/bin/uv
# The system Python has no headers for the C++ extension of singlomers.
ENV UV_PYTHON_PREFERENCE=only-managed UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
RUN mkdir -p -m 0700 /root/.ssh && ssh-keyscan github.com >> /root/.ssh/known_hosts
WORKDIR /src
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
# examples/ comes from the commit of singlomers that uv.lock pins, so the library and the scripts are 1 commit.
RUN --mount=type=ssh --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-editable --python 3.12 && \
    ref="$(sed -n 's|.*jgornet/singlomers\.git?rev=[^#]*#\([0-9a-f]\{40\}\)".*|\1|p' uv.lock | head -n 1)" && \
    test -n "$ref" && \
    git init -q /opt/singlomers-src && cd /opt/singlomers-src && \
    git fetch -q --depth 1 git@github.com:jgornet/singlomers.git "$ref" && git checkout -q FETCH_HEAD && \
    mkdir -p /opt/singlomers/examples && cp -a examples/. /opt/singlomers/examples/ && \
    cd /src && rm -rf /opt/singlomers-src

FROM build AS weights
ARG MODEL_REPO
ARG MODEL_REVISION
RUN --mount=type=secret,id=hf_token,required=true \
    test -n "$MODEL_REPO" && test -n "$MODEL_REVISION" && \
    HF_TOKEN="$(cat /run/secrets/hf_token)" /opt/venv/bin/python -c \
      "import os; from huggingface_hub import snapshot_download; \
       snapshot_download(os.environ['MODEL_REPO'], revision=os.environ['MODEL_REVISION'], \
                         local_dir='/models/' + os.environ['MODEL_REPO'].split('/')[-1])" && \
    rm -rf /models/*/.cache

FROM ubuntu:24.04
# The C++ extension of singlomers links the OpenMP runtime of the system.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/python /opt/python
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/singlomers/examples /opt/singlomers/examples
COPY --from=weights /models /models
ARG MODEL_REPO
ENV PATH=/opt/venv/bin:$PATH MODEL_DIR=/models XLA_PYTHON_CLIENT_PREALLOCATE=false \
    SINGLOMERS_EXAMPLES_DIR=/opt/singlomers
RUN ln -s "/models/${MODEL_REPO##*/}" /models/current
# cedana-gpu's GPU dedup dlopens libnvrtc by name. The torch wheels keep it in the venv, outside the
# loader's search path, so a checkpoint with dedup on fails ("GpuMemHash unavailable") without this.
RUN echo /opt/venv/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib > /etc/ld.so.conf.d/cuda-nvrtc.conf \
    && ldconfig
EXPOSE 8000
ENTRYPOINT ["singlomers-serve", "--model", "/models/current"]

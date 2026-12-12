# EventSign (trajectory input): enroll / verify / demo in a container.
#
#   docker build -t eventsign .                                         # CPU (default)
#   docker build -t eventsign:gpu --build-arg TORCH_VARIANT=cu128 .     # NVIDIA GPU
#
#   docker run --rm eventsign demo
#   docker run --rm -v "$PWD":/work:ro -w /work -v "$PWD/profiles":/app/profiles \
#       eventsign enroll --user alice --password F8J2W7 a1.csv a2.csv a3.csv
#
# ./docker-run.sh wraps these commands (mounts, file ownership, GPU).
FROM python:3.11-slim

# cpu, or a CUDA build of torch 2.7.1: cu118, cu126, cu128
ARG TORCH_VARIANT=cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp

# gcc builds eventsign/csrc/dtw.c (the DTW used by the behavior model)
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --index-url "https://download.pytorch.org/whl/${TORCH_VARIANT}" torch==2.7.1 \
 && pip install -r requirements.txt

COPY . .
RUN python -c "from eventsign.native import lib; lib()" \
 && chmod +x eventsign.sh demo.sh docker-entrypoint.sh \
 && mkdir -p profiles && chmod 777 profiles

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["help"]

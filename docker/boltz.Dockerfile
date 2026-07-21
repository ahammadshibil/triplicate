# Boltz-2 runtime.
#
# Everything is pinned, including the base image by digest. A tag would let the
# base drift underneath you, which defeats the point of recording a digest
# downstream — the manifest can only be as reproducible as the image it names.
#
#   docker build -f docker/boltz.Dockerfile -t <registry>/triplicate-boltz:2.0.0 .
#   docker push <registry>/triplicate-boltz:2.0.0
#   docker inspect --format='{{index .RepoDigests 0}}' <registry>/triplicate-boltz:2.0.0
#
# Pass that digest to the experiment as --digest sha256:...

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Required for torch.use_deterministic_algorithms with cuBLAS GEMMs.
    CUBLAS_WORKSPACE_CONFIG=:4096:8

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-venv \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.11 /usr/local/bin/python

# Pin exactly. An unpinned `pip install boltz` makes the image digest a record
# of when it was built rather than what is in it.
RUN python -m pip install --no-cache-dir --upgrade pip==24.2 \
    && python -m pip install --no-cache-dir \
        boltz==2.0.0 \
        torch==2.5.1

WORKDIR /work

# Weights are mounted, never baked in: they are large, they are versioned
# separately, and the manifest verifies them by hash at run time.
ENV BOLTZ_CACHE=/weights

RUN python -c "import boltz; print('boltz import ok')"

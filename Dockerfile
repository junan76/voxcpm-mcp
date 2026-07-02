# Single base image for both CPU and GPU. PyTorch CUDA wheels bundle the CUDA
# runtime, so we only need the NVIDIA driver + nvidia-container-toolkit on the
# host (run with `--gpus all`); no nvidia/cuda base image required.
#
# Build CPU (works on amd64 and arm64 / Apple Silicon):
#   docker build -t voxcpm-mcp:cpu .
# Build GPU (amd64 only):
#   docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130 \
#                -t voxcpm-mcp:cuda .
FROM python:3.12-slim

# CPU wheels by default; override for CUDA (see header).
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_VERSION=torch
ARG TORCHAUDIO_VERSION=torchaudio
ARG TORCHCODEC_VERSION=torchcodec

# Build-time only, kept before the heavy layers so they stay cached.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Runtime libs: libsndfile for soundfile, ffmpeg for audio decoding.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install torch, torchaudio AND torchcodec from the same index so the torchcodec
# native libs match the torch build (CPU index -> +cpu; CUDA index -> CUDA). The
# default PyPI torchcodec is a CUDA build and fails on a CPU image (libnvrtc.so).
RUN pip install "${TORCH_VERSION}" "${TORCHAUDIO_VERSION}" "${TORCHCODEC_VERSION}" \
        --index-url "${TORCH_INDEX_URL}"

# Install our direct dependencies in their own layer (before copying source) so
# editing the source doesn't re-resolve/re-download the whole tree. This list
# must mirror [project.dependencies] in pyproject.toml (torch* already installed
# above); voxcpm's large transitive deps are pulled in and cached here too.
RUN pip install \
        "mcp>=1.10" \
        "voxcpm==2.0.3" \
        "numpy>=1.24" \
        "soundfile>=0.12" \
        "httpx>=0.27" \
        "python-multipart>=0.0.9"

# C compiler for torch.compile (only used when VOXCPM_OPTIMIZE=true). Placed
# after the heavy pip layers so adding it doesn't invalidate their cache.
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ \
    && rm -rf /var/lib/apt/lists/*

# Now the source; --no-deps installs only our package (fast; deps already present).
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

# Runtime config placed AFTER installs so tweaking it doesn't bust the dep cache.
ENV HF_HOME=/hf \
    VOXCPM_DATA_DIR=/data \
    VOXCPM_HOST=0.0.0.0 \
    VOXCPM_PORT=8000 \
    PYTORCH_ENABLE_MPS_FALLBACK=1

# Kept on mounted volumes, not baked into the image:
#   /hf   - HuggingFace model cache (HF_HOME)
#   /data - generated audio (output/) and the voice library (voices/)
VOLUME ["/hf", "/data"]
EXPOSE 8000

ENTRYPOINT ["voxcpm-mcp"]

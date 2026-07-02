# VoxCPM MCP Server

An [MCP](https://modelcontextprotocol.io) server for text-to-speech and voice
cloning built on [VoxCPM-0.5B](https://huggingface.co/openbmb/VoxCPM-0.5B).
It exposes tools over **Streamable HTTP** and returns **downloadable audio URLs**.

## Tools

| Tool | Description |
|------|-------------|
| `text_to_speech(text, voice_id?, cfg_value?, inference_timesteps?, normalize?)` | Synthesize speech. Long text is auto-split by sentence and merged into one file. Pass `voice_id` to use a cloned voice. Returns `{ audio_url, duration_sec, sample_rate, voice_id }`. |
| `create_voice_from_url(name, reference_text, reference_audio_url, description?)` | Clone a voice from an audio file at a **URL** (e.g. an internet resource). Returns the voice metadata incl. `voice_id`. |
| `how_to_create_voice()` | Returns instructions for creating a voice from a **local** file: the HTTP upload endpoint, fields and a `curl` example. (MCP can't carry files, so the client uploads directly — see `POST /voices`.) |
| `list_voices()` | List registered voices. |
| `delete_voice(voice_id)` | Delete a voice. |

Voice creation covers both cases: a URL is handled directly by `create_voice_from_url`;
a local file is uploaded via `POST /voices` (call `how_to_create_voice` for the recipe).

## HTTP endpoints

Besides the MCP protocol at `/mcp`, the server exposes plain HTTP routes:

| Route | Description |
|-------|-------------|
| `GET /audio/{filename}` | Download generated audio. |
| `GET /healthz` | Health/status. |
| `POST /voices` | **Create a voice by uploading an audio file directly** (multipart/form-data). Fields: `file`, `name`, `reference_text`, `description` (optional). |
| `GET /voices` | List voices. |
| `DELETE /voices/{voice_id}` | Delete a voice. |

Uploading a local voice file (the convenient path for humans; the MCP tool
`create_voice_from_url` covers audio that lives at a URL):

```bash
curl -F file=@reference.wav \
     -F name=alice \
     -F reference_text="the exact transcript of reference.wav" \
     -F description="calm female voice" \
     http://127.0.0.1:8000/voices
# -> {"voice_id": "...", ...}   then pass voice_id to text_to_speech
```

## Run with Docker

The model (~1–2 GB) downloads on first start into the `voxcpm-hf` volume (the
model cache) and is reused afterwards; generated audio and the voice library
live separately in `voxcpm-data`. Works with Docker or Podman (`docker` may be a
Podman alias).

### Build the images

```bash
# CPU image (portable; also runs on arm64 / Apple Silicon)  — validated
docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu \
             -t voxcpm-mcp:cpu .

# NVIDIA GPU image (amd64; CUDA wheels bundle the runtime).
# Pick the index matching your driver's CUDA version (cu130 for CUDA 13, etc.).
docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130 \
             -t voxcpm-mcp:cuda .
```

### Run

```bash
# CPU
docker run -d -p 8000:8000 -v voxcpm-hf:/hf -v voxcpm-data:/data voxcpm-mcp:cpu

# GPU — Docker
docker run -d --gpus all -p 8000:8000 -v voxcpm-hf:/hf -v voxcpm-data:/data voxcpm-mcp:cuda

# GPU — Podman (uses CDI; see one-time setup below)
docker run -d --device nvidia.com/gpu=all -p 8000:8000 \
  -v voxcpm-hf:/hf -v voxcpm-data:/data voxcpm-mcp:cuda
```

**GPU runtime prep (host, one-time):** install `nvidia-container-toolkit`, then
for Podman generate a CDI spec so `--device nvidia.com/gpu=all` works:

```bash
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
# verify the container sees the GPU:
docker run --rm --device nvidia.com/gpu=all voxcpm-mcp:cuda \
  python -c "import torch; print('cuda:', torch.cuda.is_available())"
```

Building the GPU image needs **no** GPU — only the right CUDA index
(`TORCH_INDEX_URL`) matching your driver. Running it needs the toolkit above.

Or via Compose (uses a named volume, so no SELinux relabeling needed):

```bash
docker compose --profile cpu up --build   # CPU
docker compose --profile gpu up --build   # NVIDIA GPU
```

Then point your MCP client at `http://<host>:8000/mcp`.

> **Status:** the CPU image is built and verified end-to-end (MCP handshake +
> synthesis). The GPU image builds from the same Dockerfile but has not been
> run-verified here (this host has no GPU container runtime configured).

### Reusing an existing model cache (skip the download)

If the model is already in your host HuggingFace cache, bind-mount it onto `/hf`
(the in-image `HF_HOME`) to skip the download:

```bash
docker run -d -p 8000:8000 \
  --security-opt label=disable \
  -v ~/.cache/huggingface:/hf:ro \
  -e VOXCPM_LOCAL_FILES_ONLY=true \
  -v voxcpm-data:/data \
  voxcpm-mcp:cpu

docker run -d -p 8000:8000 \
  --device nvidia.com/gpu=all \
  --security-opt label=disable \
  -v ~/.cache/huggingface:/hf:ro \
  -e VOXCPM_LOCAL_FILES_ONLY=true \
  -v voxcpm-data:/data \
  voxcpm-mcp:cuda
```

On **Fedora/SELinux** the `--security-opt label=disable` is required, otherwise
the container gets *permission denied* reading `/hf` and — with
`VOXCPM_LOCAL_FILES_ONLY=true` — fails with "cannot find a cached snapshot".
Alternatively relabel the mount with `-v ~/.cache/huggingface:/hf:ro,z` (this
changes the SELinux label of your real cache dir). Named volumes (`/data`) are
already labeled correctly by Podman, so they need neither.

> **Mac note:** Docker on macOS cannot access the Metal GPU, so on Apple Silicon
> the container runs on CPU (functional, just slower). GPU acceleration on the
> host requires a native (non-Docker) install using PyTorch's MPS backend.

## Configuration (environment variables)

| Var | Default | Description |
|-----|---------|-------------|
| `VOXCPM_HOST` / `VOXCPM_PORT` | `0.0.0.0` / `8000` | Bind address. |
| `VOXCPM_PUBLIC_BASE_URL` | *(auto)* | Base URL for returned audio links. If unset, it is derived per request from `X-Forwarded-Proto/Host` (behind a proxy) or the `Host` header — so LAN/cloud access "just works". Set it explicitly when the server is directly internet-exposed (Host/forwarded headers are then untrusted) or the external URL differs. |
| `VOXCPM_DEVICE` | `auto` | `auto` (cuda>mps>cpu), or force `cuda`/`cpu`/`mps`. |
| `VOXCPM_MODEL_ID` | `openbmb/VoxCPM-0.5B` | HF model id. |
| `HF_HOME` | `/hf` (in image) | **Standard HuggingFace** cache base; model is stored under `$HF_HOME/hub`. (Or use `HF_HUB_CACHE` to point directly at the hub dir.) |
| `VOXCPM_LOCAL_FILES_ONLY` | `false` | Never hit the network for the model. |
| `VOXCPM_LOAD_DENOISER` | `false` | Load the reference-audio denoiser (extra download). |
| `VOXCPM_OPTIMIZE` | `false` | `torch.compile` the model (CUDA only) for faster steady-state inference. The first request is slow (compile warmup); the image ships a C compiler so this works out of the box. |
| `VOXCPM_CFG_VALUE` | `2.0` | Default guidance scale. |
| `VOXCPM_INFERENCE_TIMESTEPS` | `10` | Default inference steps. |
| `VOXCPM_NORMALIZE` | `true` | Default text normalization. |
| `VOXCPM_MAX_CHUNK_CHARS` | `120` | Max chars per synthesis chunk. |
| `VOXCPM_GAP_SILENCE_SEC` | `0.25` | Silence inserted between chunks. |
| `VOXCPM_DATA_DIR` | `./data` | Root for `output/` and `voices/`. |
| `VOXCPM_OUTPUT_TTL_SEC` | `3600` | Delete generated audio older than this (0 = keep). |
| `VOXCPM_MAX_REF_AUDIO_MB` | `10` | Max reference-audio upload size. |

## Deploying to the cloud

The server can run in the cloud, but a few things must be added for a public
deployment:

- **TLS**: the app speaks plain HTTP. Terminate HTTPS at a reverse proxy / load
  balancer (nginx, Caddy, cloud LB) that forwards to port 8000 and sets
  `X-Forwarded-Proto`/`X-Forwarded-Host` (the audio URLs then come out as
  `https://your-domain/...` automatically).
- **Authentication**: there is **no auth** built in — anyone who can reach the
  port can synthesize speech and fetch audio. Put it behind an authenticating
  gateway/API key, or enable MCP auth, before exposing it publicly.
- **Base URL when directly exposed**: if the server is reachable without a
  trusted proxy, set `VOXCPM_PUBLIC_BASE_URL` explicitly — otherwise a client
  could spoof `Host`/`X-Forwarded-Host` to steer the returned audio URLs.
- **GPU**: use a GPU instance with the NVIDIA container runtime and the `:cuda`
  image for acceptable latency.
- **Scaling / multiple replicas**: inference is serialized per process (one
  model per replica). Running more than one replica behind a load balancer
  requires (a) sticky sessions or `stateless_http`, since Streamable HTTP is
  session-based, and (b) **shared storage** for `/data` (voices + audio) — a
  voice created on, or audio served by, one replica won't exist on another.
  A single GPU instance needs none of this.
- **Model provisioning**: persist the HuggingFace cache volume (`/hf`) so the
  model downloads once; or bake/pre-warm it.

Health endpoint `GET /healthz` is suitable for load-balancer / k8s probes.

## Local development

```bash
# In a Python 3.10–3.12 env with torch/torchaudio + voxcpm installed:
pip install -e .
PYTHONPATH=src python -m voxcpm_mcp
```

## License

GNU General Public License v3.0 or later (GPL-3.0-or-later). See [LICENSE](LICENSE).

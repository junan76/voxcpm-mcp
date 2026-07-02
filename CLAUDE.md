# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An MCP server exposing text-to-speech and voice cloning built on **VoxCPM-0.5B**.
It speaks **Streamable HTTP** (endpoint `/mcp`) and returns **downloadable audio
URLs** rather than inlining audio. Tools: `text_to_speech`, `create_voice_from_url`,
`how_to_create_voice`, `list_voices`, `delete_voice`. Plain HTTP routes complement
them: `GET /audio/{file}`, `GET /healthz`, `POST|GET /voices`, `DELETE /voices/{id}`.

## Commands

Local dev (needs a Python 3.10–3.12 env with `torch`, `torchaudio`, `torchcodec`,
`voxcpm` installed — this repo's validated env is conda `py312`):

```bash
pip install -e .
PYTHONPATH=src python -m voxcpm_mcp                    # starts the HTTP server
# reuse an already-downloaded model without network:
PYTHONPATH=src HF_HOME=~/.cache/huggingface VOXCPM_LOCAL_FILES_ONLY=true python -m voxcpm_mcp
```

Docker (single Dockerfile; CPU vs GPU differ only by the torch wheel index):

```bash
docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu   -t voxcpm-mcp:cpu .
docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130 -t voxcpm-mcp:cuda .   # match the host driver's CUDA
```

There is **no test suite**. Validate changes by driving the running server:
- MCP path: an `mcp.client.streamable_http.streamablehttp_client` + `ClientSession`
  that calls `list_tools` / `call_tool` (see the session pattern used during
  development). Pass custom headers (e.g. `X-Forwarded-Host`) to exercise URL
  resolution.
- HTTP path: `curl` against `/healthz`, `/audio/...`, and `POST /voices`.

## Architecture (`src/voxcpm_mcp/`)

- **`server.py`** — FastMCP instance, the tool definitions, the plain HTTP routes,
  and `main()` (runs `transport="streamable-http"`). Tools return **TypedDict**
  results (`SynthResult`, `VoiceInfo`, ...) — this is deliberate: FastMCP only
  emits `structuredContent` when the return type is structured, and MCP clients
  increasingly rely on it. A bare `dict` return silently loses `structuredContent`.
- **`engine.py`** — loads the model once (lazy, lock-guarded), resolves the device
  (`cuda > mps > cpu`), and runs inference. **All inference is serialized** through
  a `threading.Lock`; tools call it via `asyncio.to_thread` so the event loop stays
  free. Long text is split on sentence boundaries (`split_text`) and the per-chunk
  waveforms are concatenated with a short silence gap into one file.
- **`voices.py`** — the voice library: a JSON index (`voices/index.json`) plus one
  wav per voice. Writes are atomic (temp file + `os.replace`) under a lock.
- **`storage.py`** — writes output wavs (uuid filenames), resolves them for the
  `/audio` route (rejecting path traversal), and runs a TTL cleanup thread.
- **`config.py`** — all config via `VOXCPM_*` env vars. Also holds
  `base_url_from_request()` (see below).

## Key design decisions / gotchas

- **MCP cannot carry files.** Tool arguments are JSON, so audio can only enter as a
  string. Hence voice creation is split: `create_voice_from_url` (LLM-callable,
  clones from a URL) and `how_to_create_voice` (returns a recipe for the human/LLM
  to `POST /voices` a local file with their shell). There is intentionally **no**
  base64 tool.
- **Audio URL base is resolved per request** (`base_url_from_request`): explicit
  `VOXCPM_PUBLIC_BASE_URL` > `X-Forwarded-Proto/Host` (behind a proxy) > `Host`
  header > configured host:port. This makes LAN/cloud "just work"; set the env var
  explicitly when directly internet-exposed (headers are then spoofable). Tools get
  the request via a `ctx: Context` parameter (stripped from the input schema).
- **`torchcodec` must match the torch build.** It is installed from the *same*
  `TORCH_INDEX_URL` as torch — a CUDA `torchcodec` on a CPU image fails to load
  (`libnvrtc.so`). Never let it come from default PyPI on the CPU image.
- **`VOXCPM_OPTIMIZE`** toggles `torch.compile` (CUDA only). Default **off**: it
  needs a C compiler and makes the first request slow (compile warmup). The image
  ships `gcc/g++` so turning it on works out of the box.
- **Model cache** is the standard HuggingFace mechanism (`HF_HOME`, default `/hf`
  in the image) — do **not** reintroduce a `cache_dir` param; `from_pretrained`
  resolves it from the env.
- **Denoiser off by default** (`VOXCPM_LOAD_DENOISER=false`) — it pulls an extra
  ModelScope model and is unnecessary here.

## Docker specifics

- **Layer order matters for rebuild speed.** Direct deps are installed in their own
  layer *before* `COPY src`, then the package with `pip install --no-deps .`. Editing
  source then rebuilds in seconds. **The dep list in the Dockerfile must mirror
  `[project.dependencies]` in `pyproject.toml`.** Runtime `ENV`s sit *after* the pip
  layers so tweaking them doesn't bust the dependency cache.
- **Volumes:** `/hf` (model cache) and `/data` (generated audio + voice library) are
  kept separate; both are mounted volumes, not baked in.
- **Podman/Fedora:** `docker` is often a Podman alias. Bind mounts under SELinux need
  `--security-opt label=disable` (or `:z`), or they get *permission denied*; named
  volumes are labeled automatically. GPU runs use CDI: `--device nvidia.com/gpu=all`
  (not `--gpus all`) after `nvidia-ctk cdi generate`.

"""Environment-based configuration for the VoxCPM MCP server."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _get_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _get_float(name: str, default: float) -> float:
    val = os.getenv(name)
    return float(val) if val is not None else default


def _get_int(name: str, default: int) -> int:
    val = os.getenv(name)
    return int(val) if val is not None else default


@dataclass(frozen=True)
class Config:
    # --- network / transport ---
    host: str = os.getenv("VOXCPM_HOST", "0.0.0.0")
    port: int = _get_int("VOXCPM_PORT", 8000)
    # Base URL used to build downloadable audio links. Override when behind a
    # reverse proxy, e.g. "https://tts.example.com". Falls back to host:port.
    public_base_url: str = os.getenv("VOXCPM_PUBLIC_BASE_URL", "")

    # --- model ---
    model_id: str = os.getenv("VOXCPM_MODEL_ID", "openbmb/VoxCPM-0.5B")
    # "auto" -> cuda if available else cpu. Or force "cuda" / "cpu".
    device: str = os.getenv("VOXCPM_DEVICE", "auto")
    # Model cache location is controlled by the standard HuggingFace env vars
    # (HF_HOME, or HF_HUB_CACHE) — see huggingface_hub docs.
    local_files_only: bool = _get_bool("VOXCPM_LOCAL_FILES_ONLY", False)
    # Denoiser pulls an extra ModelScope model; off by default for robustness.
    load_denoiser: bool = _get_bool("VOXCPM_LOAD_DENOISER", False)
    # torch.compile the model (CUDA only). Off by default: it needs a C compiler
    # and makes the first request slow (compile warmup). Turn on for faster
    # steady-state inference on a long-running GPU server.
    optimize: bool = _get_bool("VOXCPM_OPTIMIZE", False)

    # --- generation defaults ---
    cfg_value: float = _get_float("VOXCPM_CFG_VALUE", 2.0)
    inference_timesteps: int = _get_int("VOXCPM_INFERENCE_TIMESTEPS", 10)
    normalize: bool = _get_bool("VOXCPM_NORMALIZE", True)

    # --- long-text handling ---
    max_chunk_chars: int = _get_int("VOXCPM_MAX_CHUNK_CHARS", 120)
    gap_silence_sec: float = _get_float("VOXCPM_GAP_SILENCE_SEC", 0.25)

    # --- storage ---
    data_dir: Path = Path(os.getenv("VOXCPM_DATA_DIR", "./data")).resolve()
    # Delete generated audio older than this many seconds. 0 disables cleanup.
    output_ttl_sec: int = _get_int("VOXCPM_OUTPUT_TTL_SEC", 3600)

    # --- limits ---
    max_ref_audio_mb: float = _get_float("VOXCPM_MAX_REF_AUDIO_MB", 10.0)

    @property
    def output_dir(self) -> Path:
        return self.data_dir / "output"

    @property
    def voices_dir(self) -> Path:
        return self.data_dir / "voices"

    def base_url(self) -> str:
        if self.public_base_url:
            return self.public_base_url.rstrip("/")
        host = "127.0.0.1" if self.host in {"0.0.0.0", ""} else self.host
        return f"http://{host}:{self.port}"


config = Config()


def base_url_from_request(request) -> str:
    """Resolve the base URL for building downloadable links.

    Priority:
      1. VOXCPM_PUBLIC_BASE_URL (explicit; required behind a proxy with a
         different external URL, or when Host headers can't be trusted).
      2. The incoming request's host — honoring X-Forwarded-Proto/Host set by a
         reverse proxy, else the Host header. This makes LAN/cloud "just work".
      3. Configured host:port (e.g. stdio transport, no request available).
    """
    if config.public_base_url:
        return config.public_base_url.rstrip("/")
    if request is not None:
        try:
            headers = request.headers
            host = headers.get("x-forwarded-host") or headers.get("host")
            if host:
                proto = headers.get("x-forwarded-proto") or getattr(
                    request.url, "scheme", "http"
                )
                # These headers may be comma-separated lists; take the first.
                host = host.split(",")[0].strip()
                proto = proto.split(",")[0].strip()
                return f"{proto}://{host}"
        except Exception:  # noqa: BLE001 - fall back on any header access issue
            pass
    return config.base_url()

"""VoxCPM model wrapper: device detection, inference, long-text handling.

Inference is CPU/GPU bound and the underlying model is not safe for concurrent
calls on a single device, so every ``generate`` is serialized by a lock. Tools
call these blocking methods via ``asyncio.to_thread`` so the event loop stays
responsive.
"""
from __future__ import annotations

import logging
import re
import threading
from typing import Optional

import numpy as np

from .config import config

logger = logging.getLogger(__name__)

# Sentence boundaries for both CJK and latin punctuation.
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？；.!?;\n])")


def _resolve_device(requested: str) -> str:
    import torch

    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    # MPS works only for native (non-Docker) macOS runs; harmless to probe.
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def split_text(text: str, max_chars: int) -> list[str]:
    """Split text into chunks no longer than ``max_chars``, on sentence bounds.

    A sentence longer than ``max_chars`` on its own is kept intact rather than
    cut mid-word, to avoid degrading synthesis quality.
    """
    text = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
    if not text:
        return []
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    chunks: list[str] = []
    buf = ""
    for sent in sentences:
        if not buf:
            buf = sent
        elif len(buf) + 1 + len(sent) <= max_chars:
            buf = f"{buf} {sent}"
        else:
            chunks.append(buf)
            buf = sent
    if buf:
        chunks.append(buf)
    return chunks


class VoxCPMEngine:
    def __init__(self) -> None:
        self._model = None
        self._sample_rate: int = 16000
        self._device: str = "cpu"
        self._infer_lock = threading.Lock()
        self._load_lock = threading.Lock()

    # -- lifecycle -------------------------------------------------------
    def load(self) -> None:
        """Load the model once. Safe to call multiple times."""
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            from voxcpm import VoxCPM

            device = _resolve_device(config.device)
            logger.info("Loading VoxCPM model %s on %s", config.model_id, device)
            # No cache_dir: let huggingface_hub resolve it from HF_HOME /
            # HF_HUB_CACHE (the standard env vars), which the Dockerfile sets.
            model = VoxCPM.from_pretrained(
                hf_model_id=config.model_id,
                local_files_only=config.local_files_only,
                load_denoiser=config.load_denoiser,
                optimize=config.optimize,
                device=device,
            )
            self._model = model
            self._device = device
            self._sample_rate = int(getattr(model.tts_model, "sample_rate", 16000))
            logger.info("Model ready (sample_rate=%d)", self._sample_rate)

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def device(self) -> str:
        return self._device

    # -- inference -------------------------------------------------------
    def _generate_one(
        self,
        text: str,
        prompt_wav_path: Optional[str],
        prompt_text: Optional[str],
        cfg_value: float,
        inference_timesteps: int,
        normalize: bool,
    ) -> np.ndarray:
        assert self._model is not None
        wav = self._model.generate(
            text=text,
            prompt_wav_path=prompt_wav_path,
            prompt_text=prompt_text,
            cfg_value=cfg_value,
            inference_timesteps=inference_timesteps,
            normalize=normalize,
        )
        return np.asarray(wav, dtype=np.float32).reshape(-1)

    def synthesize(
        self,
        text: str,
        prompt_wav_path: Optional[str] = None,
        prompt_text: Optional[str] = None,
        cfg_value: Optional[float] = None,
        inference_timesteps: Optional[int] = None,
        normalize: Optional[bool] = None,
    ) -> np.ndarray:
        """Synthesize (possibly long) text into a single waveform.

        Long text is split into chunks that are generated with the same
        prompt (voice) and concatenated with a short silence gap.
        """
        self.load()
        cfg_value = config.cfg_value if cfg_value is None else cfg_value
        inference_timesteps = (
            config.inference_timesteps if inference_timesteps is None else inference_timesteps
        )
        normalize = config.normalize if normalize is None else normalize

        chunks = split_text(text, config.max_chunk_chars)
        if not chunks:
            raise ValueError("text must be a non-empty string")

        gap = np.zeros(
            int(self._sample_rate * config.gap_silence_sec), dtype=np.float32
        )
        pieces: list[np.ndarray] = []
        with self._infer_lock:  # serialize all inference on the device
            for i, chunk in enumerate(chunks):
                logger.info("Synthesizing chunk %d/%d (%d chars)", i + 1, len(chunks), len(chunk))
                wav = self._generate_one(
                    chunk, prompt_wav_path, prompt_text,
                    cfg_value, inference_timesteps, normalize,
                )
                if i > 0:
                    pieces.append(gap)
                pieces.append(wav)
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)


engine = VoxCPMEngine()

"""Output audio storage: write wav files, resolve them for download, TTL cleanup."""
from __future__ import annotations

import logging
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import config

logger = logging.getLogger(__name__)


class OutputStore:
    def __init__(self) -> None:
        self.dir = config.output_dir
        self.dir.mkdir(parents=True, exist_ok=True)

    def save_wav(
        self, audio: np.ndarray, sample_rate: int, base_url: str | None = None
    ) -> tuple[str, str, float]:
        """Write a waveform to disk. Returns (filename, url, duration_sec)."""
        filename = f"{uuid.uuid4().hex}.wav"
        path = self.dir / filename
        sf.write(str(path), audio, sample_rate)
        duration = float(len(audio)) / sample_rate if sample_rate else 0.0
        base = (base_url or config.base_url()).rstrip("/")
        url = f"{base}/audio/{filename}"
        return filename, url, duration

    def resolve(self, filename: str) -> Path | None:
        """Resolve a filename to a path inside the output dir, or None if unsafe."""
        # Reject path traversal; only allow a bare filename.
        if "/" in filename or "\\" in filename or ".." in filename:
            return None
        path = (self.dir / filename).resolve()
        if path.parent != self.dir.resolve() or not path.is_file():
            return None
        return path

    def cleanup_once(self) -> int:
        ttl = config.output_ttl_sec
        if ttl <= 0:
            return 0
        cutoff = time.time() - ttl
        removed = 0
        for f in self.dir.glob("*.wav"):
            try:
                if f.stat().st_mtime < cutoff:
                    f.unlink()
                    removed += 1
            except OSError:
                pass
        if removed:
            logger.info("TTL cleanup removed %d expired audio file(s)", removed)
        return removed

    def start_cleanup_thread(self) -> None:
        if config.output_ttl_sec <= 0:
            return
        interval = max(60, config.output_ttl_sec // 2)

        def _loop() -> None:
            while True:
                time.sleep(interval)
                try:
                    self.cleanup_once()
                except Exception:  # noqa: BLE001 - never kill the janitor thread
                    logger.exception("cleanup thread error")

        threading.Thread(target=_loop, name="output-cleanup", daemon=True).start()


store = OutputStore()

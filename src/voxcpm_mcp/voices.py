"""Voice library: persist reference audio + text + description under an id.

Metadata lives in a single JSON index; each voice's reference audio is a
separate wav file. Writes are guarded by a lock and done atomically
(temp file + os.replace) so a crash mid-write cannot corrupt the index.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

import httpx
import soundfile as sf

from .config import config


class VoiceError(Exception):
    """Raised for invalid voice input or lookups."""


class VoiceLibrary:
    def __init__(self) -> None:
        self.dir = config.voices_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "index.json"
        self._lock = threading.Lock()
        if not self.index_path.exists():
            self._write_index({})

    # -- index io --------------------------------------------------------
    def _read_index(self) -> dict:
        try:
            return json.loads(self.index_path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _write_index(self, data: dict) -> None:
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
        os.replace(tmp, self.index_path)  # atomic on same filesystem

    # -- crud ------------------------------------------------------------
    def create_from_url(
        self,
        name: str,
        reference_text: str,
        reference_audio_url: str,
        description: str = "",
    ) -> dict:
        """Create a voice by downloading reference audio from a URL."""
        if not reference_audio_url:
            raise VoiceError("reference_audio_url must be non-empty")
        try:
            resp = httpx.get(reference_audio_url, timeout=30.0, follow_redirects=True)
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise VoiceError(f"failed to fetch reference_audio_url: {e}") from e
        return self.create_from_bytes(name, reference_text, resp.content, description)

    def create_from_bytes(
        self,
        name: str,
        reference_text: str,
        raw: bytes,
        description: str = "",
    ) -> dict:
        """Create a voice directly from raw audio bytes (HTTP upload path)."""
        if not name.strip():
            raise VoiceError("name must be non-empty")
        if not reference_text.strip():
            raise VoiceError("reference_text must be non-empty")
        limit = int(config.max_ref_audio_mb * 1024 * 1024)
        if len(raw) > limit:
            raise VoiceError(
                f"reference audio exceeds {config.max_ref_audio_mb} MB limit"
            )

        voice_id = uuid.uuid4().hex
        wav_path = self.dir / f"{voice_id}.wav"

        # Re-encode through soundfile so we store a canonical, valid wav and
        # fail fast on unreadable input.
        import io

        try:
            data, sr = sf.read(io.BytesIO(raw))
        except Exception as e:  # noqa: BLE001 - surface as a clean voice error
            raise VoiceError(f"could not decode reference audio: {e}") from e
        sf.write(str(wav_path), data, sr)

        record = {
            "voice_id": voice_id,
            "name": name,
            "description": description,
            "reference_text": reference_text,
            "wav_file": wav_path.name,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with self._lock:
            index = self._read_index()
            index[voice_id] = record
            self._write_index(index)
        return self._public(record)

    def list(self) -> list[dict]:
        index = self._read_index()
        records = sorted(index.values(), key=lambda r: r.get("created_at", ""))
        return [self._public(r) for r in records]

    def get(self, voice_id: str) -> dict:
        record = self._read_index().get(voice_id)
        if record is None:
            raise VoiceError(f"voice_id not found: {voice_id}")
        return record

    def wav_path(self, voice_id: str) -> str:
        record = self.get(voice_id)
        return str(self.dir / record["wav_file"])

    def delete(self, voice_id: str) -> None:
        with self._lock:
            index = self._read_index()
            record = index.pop(voice_id, None)
            if record is None:
                raise VoiceError(f"voice_id not found: {voice_id}")
            self._write_index(index)
        try:
            (self.dir / record["wav_file"]).unlink()
        except OSError:
            pass

    @staticmethod
    def _public(record: dict) -> dict:
        """Metadata safe to return to clients (omit internal file fields)."""
        return {
            "voice_id": record["voice_id"],
            "name": record["name"],
            "description": record.get("description", ""),
            "reference_text": record.get("reference_text", ""),
            "created_at": record.get("created_at", ""),
        }


library = VoiceLibrary()

"""VoxCPM MCP server: text-to-speech with a persistent voice library.

Transport: Streamable HTTP. Generated audio is served over the same server
via a ``/audio/{filename}`` route; tools return downloadable URLs.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Optional, TypedDict

from mcp.server.fastmcp import Context, FastMCP
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse

from .config import base_url_from_request, config
from .engine import engine
from .storage import store
from .voices import VoiceError, library

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger("voxcpm_mcp")

mcp = FastMCP(
    name="voxcpm-tts",
    instructions=(
        "Text-to-speech using VoxCPM-0.5B. Use text_to_speech to synthesize "
        "speech (optionally with a cloned voice via voice_id). Clone a voice "
        "from an audio URL with create_voice_from_url, or from a local file via "
        "how_to_create_voice; list_voices and delete_voice manage the library. "
        "Tools return a downloadable audio_url."
    ),
    host=config.host,
    port=config.port,
)


# --------------------------------------------------------------------------
# Typed tool results (so FastMCP emits a proper outputSchema + structuredContent)
# --------------------------------------------------------------------------
class SynthResult(TypedDict):
    audio_url: str
    duration_sec: float
    sample_rate: int
    voice_id: Optional[str]


class VoiceInfo(TypedDict):
    voice_id: str
    name: str
    description: str
    reference_text: str
    created_at: str


class DeleteResult(TypedDict):
    ok: bool
    voice_id: str


class CreateVoiceGuide(TypedDict):
    method: str
    url: str
    content_type: str
    required_fields: list[str]
    optional_fields: list[str]
    curl_example: str
    notes: str


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------
def _request_of(ctx: Optional[Context]):
    """Best-effort access to the incoming Starlette request (None on stdio)."""
    if ctx is None:
        return None
    try:
        return ctx.request_context.request
    except Exception:  # noqa: BLE001
        return None


@mcp.tool()
async def text_to_speech(
    text: str,
    voice_id: Optional[str] = None,
    cfg_value: Optional[float] = None,
    inference_timesteps: Optional[int] = None,
    normalize: Optional[bool] = None,
    ctx: Optional[Context] = None,
) -> SynthResult:
    """Synthesize speech from text and return a downloadable audio URL.

    Args:
        text: Text to speak. Long text is automatically split into sentences,
            synthesized with a consistent voice, and merged into one file.
        voice_id: Optional id of a voice from the library (see list_voices,
            create_voice_from_url). When omitted, the model's default voice is used.
        cfg_value: Optional guidance scale (default from server config).
        inference_timesteps: Optional number of inference steps.
        normalize: Optional text normalization toggle.

    Returns:
        dict with audio_url, duration_sec, sample_rate and voice_id.
    """
    prompt_wav_path = None
    prompt_text = None
    if voice_id:
        try:
            record = library.get(voice_id)
        except VoiceError as e:
            raise ValueError(str(e)) from e
        prompt_wav_path = library.wav_path(voice_id)
        prompt_text = record["reference_text"]

    audio = await asyncio.to_thread(
        engine.synthesize,
        text,
        prompt_wav_path,
        prompt_text,
        cfg_value,
        inference_timesteps,
        normalize,
    )
    base_url = base_url_from_request(_request_of(ctx))
    filename, url, duration = await asyncio.to_thread(
        store.save_wav, audio, engine.sample_rate, base_url
    )
    logger.info("Synthesized %.2fs audio -> %s", duration, filename)
    return {
        "audio_url": url,
        "duration_sec": round(duration, 3),
        "sample_rate": engine.sample_rate,
        "voice_id": voice_id,
    }


@mcp.tool()
async def create_voice_from_url(
    name: str,
    reference_text: str,
    reference_audio_url: str,
    description: str = "",
) -> VoiceInfo:
    """Register a cloned voice from an audio file at a URL.

    Use this to clone a voice from an audio resource on the internet. For a
    local audio file, call how_to_create_voice instead (upload via HTTP).

    Args:
        name: Human-readable voice name.
        reference_text: Exact transcript of the reference audio.
        reference_audio_url: URL of the reference audio (wav/mp3/flac...).
        description: Optional free-form description.

    Returns:
        The created voice metadata including its voice_id.
    """
    try:
        return await asyncio.to_thread(
            library.create_from_url, name, reference_text, reference_audio_url, description
        )
    except VoiceError as e:
        raise ValueError(str(e)) from e


@mcp.tool()
async def how_to_create_voice(ctx: Optional[Context] = None) -> CreateVoiceGuide:
    """Explain how to create a voice from a LOCAL audio file.

    A local file cannot be carried over the MCP protocol, so call this tool to
    get the HTTP upload endpoint and fields, then perform the upload yourself
    with your shell (e.g. `curl`). For an audio URL, use create_voice_from_url
    instead. Afterwards the returned voice_id can be passed to text_to_speech.
    """
    url = f"{base_url_from_request(_request_of(ctx))}/voices"
    curl_example = (
        f"curl -F file=@/path/to/reference.wav "
        f"-F name='<voice name>' "
        f"-F reference_text='<exact transcript of the audio>' "
        f"-F description='<optional description>' "
        f"{url}"
    )
    return {
        "method": "POST",
        "url": url,
        "content_type": "multipart/form-data",
        "required_fields": ["file", "name", "reference_text"],
        "optional_fields": ["description"],
        "curl_example": curl_example,
        "notes": (
            "Run the curl command with your shell. 'file' is a local audio file "
            "(wav/mp3/flac). 'reference_text' MUST be the exact transcript of that "
            "audio. The response JSON contains 'voice_id'; pass it to "
            "text_to_speech(voice_id=...) to synthesize in that voice."
        ),
    }


@mcp.tool()
async def list_voices() -> list[VoiceInfo]:
    """List all registered cloned voices."""
    return await asyncio.to_thread(library.list)


@mcp.tool()
async def delete_voice(voice_id: str) -> DeleteResult:
    """Delete a cloned voice by id."""
    try:
        await asyncio.to_thread(library.delete, voice_id)
    except VoiceError as e:
        raise ValueError(str(e)) from e
    return {"ok": True, "voice_id": voice_id}


# --------------------------------------------------------------------------
# HTTP routes for audio download
# --------------------------------------------------------------------------
@mcp.custom_route("/audio/{filename}", methods=["GET"])
async def get_audio(request: Request):
    filename = request.path_params["filename"]
    path = store.resolve(filename)
    if path is None:
        return PlainTextResponse("not found", status_code=404)
    return FileResponse(str(path), media_type="audio/wav", filename=filename)


@mcp.custom_route("/healthz", methods=["GET"])
async def healthz(_request: Request):
    return JSONResponse({"status": "ok", "device": engine.device})


# --------------------------------------------------------------------------
# HTTP routes for voice management (human-facing; direct file upload)
# --------------------------------------------------------------------------
@mcp.custom_route("/voices", methods=["POST"])
async def upload_voice(request: Request):
    """Create a voice by directly uploading an audio file (multipart/form-data).

    Form fields: file (the audio), name, reference_text, description (optional).
    Example:
        curl -F file=@ref.wav -F name=alice -F reference_text="..." \
             http://127.0.0.1:8000/voices
    """
    try:
        form = await request.form()
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"invalid form data: {e}"}, status_code=400)

    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "missing file upload field 'file'"}, status_code=400)
    name = str(form.get("name") or "").strip()
    reference_text = str(form.get("reference_text") or "").strip()
    description = str(form.get("description") or "")

    raw = await upload.read()
    try:
        result = await asyncio.to_thread(
            library.create_from_bytes, name, reference_text, raw, description
        )
    except VoiceError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return JSONResponse(result, status_code=201)


@mcp.custom_route("/voices", methods=["GET"])
async def list_voices_http(_request: Request):
    return JSONResponse(await asyncio.to_thread(library.list))


@mcp.custom_route("/voices/{voice_id}", methods=["DELETE"])
async def delete_voice_http(request: Request):
    voice_id = request.path_params["voice_id"]
    try:
        await asyncio.to_thread(library.delete, voice_id)
    except VoiceError as e:
        return JSONResponse({"error": str(e)}, status_code=404)
    return JSONResponse({"ok": True, "voice_id": voice_id})


def main() -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.voices_dir.mkdir(parents=True, exist_ok=True)
    store.start_cleanup_thread()
    logger.info("Starting VoxCPM MCP server on %s:%d", config.host, config.port)
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()

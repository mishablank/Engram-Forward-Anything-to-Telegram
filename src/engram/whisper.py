from __future__ import annotations

import logging
from pathlib import Path

import httpx
from openai import OpenAI, OpenAIError

from .openai_capture import openai_http

log = logging.getLogger(__name__)

MODEL = "whisper-1"


def transcribe(
    audio_path: Path,
    api_key: str,
    *,
    duration: float | None = None,
    client: OpenAI | None = None,
) -> str | None:
    models = ("gpt-4o-transcribe", MODEL) if duration and 0 < duration <= 60 else (MODEL,)
    for model in models:
        try:
            if client is None:
                client = OpenAI(api_key=api_key, http_client=openai_http())
            with audio_path.open("rb") as f:
                resp = client.audio.transcriptions.create(model=model, file=f)
            text = (resp.text or "").strip()
            if text:
                log.info("Transcribed with %s (%d chars)", model, len(text))
                return text
        except (OpenAIError, httpx.HTTPError, OSError, ValueError, RuntimeError) as exc:
            log.warning("Transcription failed for %s (%s)", model, type(exc).__name__)
    return None

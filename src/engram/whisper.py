from __future__ import annotations

import atexit
import logging
from functools import cache
from http.cookiejar import CookieJar, DefaultCookiePolicy
from pathlib import Path

import httpx
from openai import DefaultHttpxClient, OpenAI, OpenAIError

log = logging.getLogger(__name__)

MODEL = "whisper-1"


@cache
def _audio_http() -> httpx.Client:
    client = DefaultHttpxClient(
        limits=httpx.Limits(max_keepalive_connections=3, keepalive_expiry=60),
        cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=[])),
    )
    atexit.register(client.close)
    return client


def transcribe(audio_path: Path, api_key: str) -> str | None:
    try:
        client = OpenAI(api_key=api_key, http_client=_audio_http())
        with audio_path.open("rb") as f:
            resp = client.audio.transcriptions.create(model=MODEL, file=f)
        text = (resp.text or "").strip()
        if not text:
            return None
        log.info("Transcribed %s (%d chars)", audio_path.name, len(text))
        return text
    except (OpenAIError, httpx.HTTPError, OSError, ValueError, RuntimeError) as exc:
        log.warning("Whisper transcription failed (%s)", type(exc).__name__)
        return None

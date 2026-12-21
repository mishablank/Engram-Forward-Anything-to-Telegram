from __future__ import annotations

from openai import OpenAI

from .config import OPENAI_CAPTURE_MODEL


def complete(
    client: OpenAI,
    content: str | list[dict],
    *,
    limit: int,
    system: str = "",
    schema: dict | None = None,
) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": content})
    options = {}
    if schema is not None:
        options["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "capture", "strict": True, "schema": schema},
        }
    response = client.chat.completions.create(
        model=OPENAI_CAPTURE_MODEL,
        store=False,
        messages=messages,
        reasoning_effort="none",
        max_completion_tokens=limit,
        **options,
    )
    choice = response.choices[0]
    if choice.finish_reason != "stop" or not choice.message.content:
        raise ValueError("Incomplete capture response")
    return choice.message.content.strip()

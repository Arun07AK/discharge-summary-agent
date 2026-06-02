"""Thin OpenAI client wrapper. Centralizes model, temperature, timeout, JSON
mode, and image encoding so the rest of the code never touches the SDK directly.

Never logs the API key or full base64 image bytes.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any, Optional

from . import config


_client = None


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI  # imported lazily so tests need no SDK/key

        _client = OpenAI(
            api_key=config.require_api_key(),
            timeout=config.LLM_TIMEOUT_S,
            max_retries=config.LLM_MAX_RETRIES,
        )
    return _client


def _encode_image(png_path: Path) -> str:
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def chat_json(
    system: str,
    user_text: str,
    image_path: Optional[Path] = None,
    *,
    temperature: Optional[float] = None,
) -> dict[str, Any]:
    """Single JSON-returning chat call. Optionally includes one page image.

    Returns the parsed JSON dict. Raises on transport/parse failure so callers
    (tools) can convert into a ToolResult.failure — failures are never silent.
    """
    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    if image_path is not None:
        content.append(
            {"type": "image_url", "image_url": {"url": _encode_image(image_path), "detail": "high"}}
        )

    from openai import RateLimitError, APITimeoutError, APIConnectionError

    # Explicit backoff on rate limits: a TPM cap (e.g. 30k/min) needs seconds of
    # wait, longer than the SDK's default quick retries. We never proceed as if a
    # failed call succeeded — after exhausting retries the exception propagates
    # to the caller (the tool/agent), which records and recovers.
    last_exc: Optional[Exception] = None
    for attempt in range(config.LLM_BACKOFF_RETRIES + 1):
        try:
            resp = _get_client().chat.completions.create(
                model=config.MODEL,
                temperature=config.TEMPERATURE if temperature is None else temperature,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": content},
                ],
            )
            return json.loads(resp.choices[0].message.content)
        except (RateLimitError, APITimeoutError, APIConnectionError) as e:
            last_exc = e
            if attempt == config.LLM_BACKOFF_RETRIES:
                break
            # exponential backoff: 5s, 15s, 35s — comfortably clears a 1-min TPM window
            time.sleep(5 * (2 ** attempt) + 5 * attempt)
    raise last_exc  # type: ignore[misc]

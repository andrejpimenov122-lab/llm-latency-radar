"""Multi-provider Server-Sent Events (SSE) chunk parser for LLM streaming responses."""

from __future__ import annotations

import json
from typing import Any

SUPPORTED_PROVIDERS = frozenset({"openai", "groq", "anthropic", "gemini", "cohere"})


def _extract_openai_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if isinstance(choices, list):
        parts: list[str] = []
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                content = delta.get("content")
                if isinstance(content, str) and content:
                    parts.append(content)
                    continue
            text = choice.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
        if parts:
            return "".join(parts)

    if payload.get("type") == "response.output_text.delta":
        delta = payload.get("delta")
        if isinstance(delta, str) and delta:
            return delta

    return ""


def _extract_anthropic_text(payload: dict[str, Any]) -> str:
    event_type = payload.get("type")
    if event_type == "content_block_delta" or (event_type is None and "delta" in payload):
        delta = payload.get("delta")
        if isinstance(delta, dict):
            text = delta.get("text")
            if isinstance(text, str) and text:
                return text
    elif event_type == "completion":
        completion = payload.get("completion")
        if isinstance(completion, str) and completion:
            return completion
    return ""


def _extract_gemini_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        return ""

    parts_text: list[str] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        content = candidate.get("content")
        if not isinstance(content, dict):
            continue
        parts = content.get("parts")
        if not isinstance(parts, list):
            continue
        for part in parts:
            if isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str) and text:
                    parts_text.append(text)
    return "".join(parts_text)


def _extract_cohere_text(payload: dict[str, Any]) -> str:
    event_type = payload.get("event_type") or payload.get("type")
    if event_type in {"stream-end", "message-end"}:
        return ""

    delta = payload.get("delta")
    if isinstance(delta, dict):
        message = delta.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, dict):
                text = content.get("text")
                if isinstance(text, str) and text:
                    return text
        text = delta.get("text")
        if isinstance(text, str) and text:
            return text

    text = payload.get("text")
    if isinstance(text, str) and text:
        return text

    return ""


_EXTRACTORS = {
    "openai": _extract_openai_text,
    "groq": _extract_openai_text,
    "anthropic": _extract_anthropic_text,
    "gemini": _extract_gemini_text,
    "cohere": _extract_cohere_text,
}


def parse_sse_events(
    raw_lines: list[tuple[float, str]],
    provider: str = "openai",
) -> dict[str, Any]:
    """Parse timestamped SSE lines for a given LLM provider.

    Args:
        raw_lines: Sequence of ``(timestamp_ms, raw_line)`` tuples captured from
            an SSE stream.
        provider: Provider name (``'openai'``, ``'groq'``, ``'anthropic'``,
            ``'gemini'``, or ``'cohere'``).

    Returns:
        Dictionary containing:
        - ``text``: Concatenated text from all content chunks.
        - ``chunk_timestamps_ms``: Arrival timestamps (ms) for each non-empty text chunk.
        - ``chunk_count``: Total number of non-empty text chunks.
    """
    normalized_provider = provider.strip().lower()
    extractor = _EXTRACTORS.get(normalized_provider)
    if extractor is None:
        supported = ", ".join(sorted(SUPPORTED_PROVIDERS))
        raise ValueError(
            f"Unsupported provider {provider!r}; expected one of: {supported}"
        )

    chunks: list[str] = []
    chunk_timestamps_ms: list[float] = []

    for timestamp_ms, line in raw_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith(":"):
            continue

        if stripped.startswith("data:"):
            payload_str = stripped[5:].strip()
        elif stripped.startswith("{"):
            payload_str = stripped
        else:
            continue

        if not payload_str or payload_str == "[DONE]":
            continue

        try:
            payload = json.loads(payload_str)
        except json.JSONDecodeError:
            continue

        if not isinstance(payload, dict):
            continue

        text = extractor(payload)
        if text:
            chunks.append(text)
            chunk_timestamps_ms.append(float(timestamp_ms))

    return {
        "text": "".join(chunks),
        "chunk_timestamps_ms": chunk_timestamps_ms,
        "chunk_count": len(chunk_timestamps_ms),
    }

"""W3C HAR 1.2 importer for extracting LLM API streaming latency summaries."""

from __future__ import annotations

import json
import math
import re
from typing import Any
from urllib.parse import urlsplit

_GEMINI_MODEL_RE = re.compile(r"/models/([^/:?#]+)")

_PROVIDER_HOST_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("openai", ("api.openai.com", ".openai.com", ".openai.azure.com")),
    ("anthropic", ("api.anthropic.com", ".anthropic.com")),
    ("groq", ("api.groq.com", ".groq.com")),
    (
        "gemini",
        (
            "generativelanguage.googleapis.com",
            ".generativelanguage.googleapis.com",
            "gemini.googleapis.com",
        ),
    ),
    ("cohere", ("api.cohere.com", "api.cohere.ai", ".cohere.com", ".cohere.ai")),
)

_TIMING_KEYS = ("blocked", "dns", "connect", "send", "wait", "receive")


def _non_negative_ms(value: Any) -> float:
    """Normalize a HAR 1.2 timing value (ms), treating -1/missing/non-finite as 0.0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        return 0.0
    return numeric


def _match_provider(url: str) -> str | None:
    """Return the canonical LLM provider name for a request URL, or None."""
    if not isinstance(url, str) or not url:
        return None
    try:
        parsed = urlsplit(url)
    except ValueError:
        return None

    host = (parsed.hostname or "").lower()
    if not host:
        return None

    for provider, patterns in _PROVIDER_HOST_RULES:
        for pattern in patterns:
            if pattern.startswith("."):
                if host.endswith(pattern):
                    return provider
            elif host == pattern:
                return provider

    if host.endswith("aiplatform.googleapis.com") and "gemini" in parsed.path.lower():
        return "gemini"

    return None


def _parse_request_json(request: dict[str, Any]) -> dict[str, Any] | None:
    """Safely parse JSON from a HAR request.postData.text payload if present."""
    post_data = request.get("postData")
    if not isinstance(post_data, dict):
        return None
    text = post_data.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_model(provider: str, url: str, body: dict[str, Any] | None) -> str | None:
    """Extract the model name from request JSON or provider URL path."""
    if body is not None:
        model = body.get("model")
        if isinstance(model, str) and model.strip():
            return model.strip()

    if provider == "gemini":
        match = _GEMINI_MODEL_RE.search(urlsplit(url).path)
        if match:
            return match.group(1)

    return None


def _is_streaming_request(
    provider: str,
    url: str,
    body: dict[str, Any] | None,
    response: dict[str, Any],
) -> bool:
    """Determine whether the HAR entry represents a streaming LLM response."""
    content = response.get("content")
    if isinstance(content, dict):
        mime_type = content.get("mimeType")
        if isinstance(mime_type, str) and "text/event-stream" in mime_type.lower():
            return True

    if body is not None and body.get("stream") is True:
        return True

    if provider == "gemini" and "streamgeneratecontent" in url.lower():
        return True

    return False


def _summarize_entry(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Convert a single HAR 1.2 entry into a latency summary if it targets a supported LLM host."""
    request = entry.get("request")
    if not isinstance(request, dict):
        return None

    url = request.get("url")
    if not isinstance(url, str):
        return None

    provider = _match_provider(url)
    if provider is None:
        return None

    timings = entry.get("timings")
    timings_dict = timings if isinstance(timings, dict) else {}
    normalized_timings = {
        key: _non_negative_ms(timings_dict.get(key)) for key in _TIMING_KEYS
    }
    normalized_timings["ssl"] = _non_negative_ms(timings_dict.get("ssl"))

    wait_ms = normalized_timings["wait"]
    receive_ms = normalized_timings["receive"]

    raw_total = entry.get("time")
    if (
        not isinstance(raw_total, bool)
        and isinstance(raw_total, (int, float))
        and math.isfinite(float(raw_total))
        and float(raw_total) >= 0.0
    ):
        total_ms = float(raw_total)
    else:
        # In HAR 1.2, ssl is included in connect, so exclude ssl from the sum.
        total_ms = sum(normalized_timings[key] for key in _TIMING_KEYS)

    response = entry.get("response")
    response_dict = response if isinstance(response, dict) else {}
    raw_status = response_dict.get("status")
    status = raw_status if isinstance(raw_status, int) and not isinstance(raw_status, bool) else None

    method_raw = request.get("method")
    method = method_raw.upper() if isinstance(method_raw, str) else ""

    started_raw = entry.get("startedDateTime")
    started_at = started_raw if isinstance(started_raw, str) and started_raw else None

    body = _parse_request_json(request)
    model = _extract_model(provider, url, body)
    is_streaming = _is_streaming_request(provider, url, body, response_dict)

    return {
        "provider": provider,
        "url": url,
        "method": method,
        "status": status,
        "model": model,
        "is_streaming": is_streaming,
        "started_at": started_at,
        "wait_ms": wait_ms,
        "receive_ms": receive_ms,
        "ttft_ms": wait_ms,
        "total_ms": total_ms,
        "timings_ms": normalized_timings,
    }


def extract_llm_traces_from_har(har_data: dict) -> list[dict]:
    """Parse W3C HAR 1.2 entries for supported LLM hosts into latency summaries."""
    if not isinstance(har_data, dict):
        return []
    log = har_data.get("log")
    if not isinstance(log, dict):
        return []
    entries = log.get("entries")
    if not isinstance(entries, list):
        return []

    summaries: list[dict] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        summary = _summarize_entry(entry)
        if summary is not None:
            summaries.append(summary)
    return summaries

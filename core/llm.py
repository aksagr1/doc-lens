"""Resilient Gemini model selection with automatic 404 fallback."""

from __future__ import annotations

from typing import Any

DEFAULT_FLASH_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
)

_cached_working_model: str | None = None


def _is_fallback_error(exc: Exception) -> bool:
    """Return True if the error warrants trying another model (404, 503, 429)."""
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "404",
            "NOT_FOUND",
            "NO LONGER AVAILABLE",
            "503",
            "UNAVAILABLE",
            "HIGH DEMAND",
            "429",
            "RESOURCE_EXHAUSTED",
        )
    )


def _discover_flash_models(client: Any) -> list[str]:
    """Query the Gemini API for available generateContent models as a last-resort fallback."""
    try:
        discovered: list[str] = []
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            short = name.removeprefix("models/")
            actions = getattr(m, "supported_actions", None) or []
            if "flash" in short.lower() and (not actions or "generateContent" in actions):
                discovered.append(short)
        return discovered
    except Exception:  # noqa: BLE001
        return []


def generate_with_fallback(
    client: Any,
    contents: Any,
    config: Any = None,
    preferred_models: tuple[str, ...] = DEFAULT_FLASH_MODELS,
) -> Any:
    """Call client.models.generate_content, falling back automatically on 404 NOT_FOUND."""
    global _cached_working_model

    candidates: list[str] = []
    if _cached_working_model:
        candidates.append(_cached_working_model)
    for model_name in preferred_models:
        if model_name not in candidates:
            candidates.append(model_name)

    last_error: Exception | None = None
    for model_name in candidates:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            _cached_working_model = model_name
            return response
        except Exception as exc:  # noqa: BLE001
            if _is_fallback_error(exc):
                last_error = exc
                continue
            raise

    # Last-resort dynamic discovery if all static candidates returned 404/503
    for model_name in _discover_flash_models(client):
        if model_name in candidates:
            continue
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            _cached_working_model = model_name
            return response
        except Exception as exc:  # noqa: BLE001
            if _is_fallback_error(exc):
                last_error = exc
                continue
            raise

    raise RuntimeError(f"No available Gemini model succeeded: {last_error}") from last_error


def get_active_model() -> str:
    """Return the currently cached working Gemini model name."""
    return _cached_working_model or DEFAULT_FLASH_MODELS[0]

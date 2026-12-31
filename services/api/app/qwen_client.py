from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx

QWEN_SUPPORTED_CODES = {
    "zh", "en", "yue", "ar", "de", "fr", "es", "pt", "id", "it",
    "ko", "ru", "th", "vi", "ja", "tr", "hi", "ms", "nl", "sv",
    "da", "fi", "pl", "cs", "fil", "fa", "el", "hu", "mk", "ro",
}


def transcribe_with_qwen(
    file_path: str,
    filename: str,
    language: str,
    mode: str,
) -> dict[str, Any]:
    base_url = os.getenv("QWEN_ASR_URL", "").strip().rstrip("/")
    if not base_url:
        raise RuntimeError("QWEN_ASR_URL is not configured.")
    api_key = os.getenv("QWEN_ASR_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("QWEN_ASR_API_KEY is not configured.")
    timeout_seconds = max(120, int(os.getenv("QWEN_ASR_TIMEOUT_SECONDS", "900")))
    headers = {"Authorization": f"Bearer {api_key}"}

    try:
        with open(file_path, "rb") as audio_file:
            response = httpx.post(
                f"{base_url}/transcribe",
                headers=headers,
                data={"language": language or "auto", "mode": mode},
                files={"file": (Path(filename).name, audio_file, "application/octet-stream")},
                timeout=httpx.Timeout(timeout_seconds, connect=25.0),
            )
    except httpx.TimeoutException as exc:
        raise RuntimeError(
            f"Qwen GPU analysis exceeded the {timeout_seconds}-second server limit. "
            "Try a shorter recording or a faster GPU endpoint."
        ) from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Could not connect to the Qwen GPU engine: {type(exc).__name__}.") from exc

    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", "GPU transcription failed.")
        except (ValueError, AttributeError):
            detail = "GPU transcription failed."
        raise RuntimeError(f"Qwen GPU engine returned HTTP {response.status_code}: {detail}")

    try:
        result = response.json()
    except ValueError as exc:
        raise RuntimeError("Qwen GPU engine returned invalid JSON.") from exc

    if not isinstance(result, dict) or not isinstance(result.get("segments"), list) or "text" not in result:
        raise RuntimeError("Qwen GPU engine response is missing transcript fields.")

    result["filename"] = Path(filename).name
    result["task"] = "transcribe"
    result["mode"] = mode
    result["engine"] = "qwen3-asr"
    return result

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_MODEL = os.getenv("GROQ_ASR_MODEL", "whisper-large-v3")
MAX_GROQ_FILE_BYTES = 24 * 1024 * 1024
CHUNK_SECONDS = 90

LANGUAGE_ALIASES = {
    "english": "en", "turkish": "tr", "azerbaijani": "az", "russian": "ru",
    "korean": "ko", "japanese": "ja", "chinese": "zh", "cantonese": "yue",
    "arabic": "ar", "german": "de", "french": "fr", "spanish": "es",
    "portuguese": "pt", "italian": "it", "hindi": "hi", "dutch": "nl",
    "polish": "pl", "ukrainian": "uk", "persian": "fa", "thai": "th",
    "vietnamese": "vi", "indonesian": "id", "swedish": "sv", "danish": "da",
    "finnish": "fi", "greek": "el", "hebrew": "he", "czech": "cs",
    "romanian": "ro", "hungarian": "hu", "filipino": "tl",
}


def normalize_language(value: Any) -> str:
    raw = str(value or "").strip().lower()
    if len(raw) in (2, 3) and raw.isalpha():
        return raw
    return LANGUAGE_ALIASES.get(raw, "unknown")


def group_word_timestamps(words: list[dict[str, Any]], language: str, first_id: int = 0) -> list[dict[str, Any]]:
    if not words:
        return []
    grouped: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for word in words:
        pause = float(word["start"]) - float(current[-1]["end"]) if current else 0.0
        elapsed = float(word["end"]) - float(current[0]["start"]) if current else 0.0
        token = str(word["text"])
        sentence_end = token.rstrip().endswith((".", "?", "!", "。", "？", "！"))
        if current and (pause > 0.72 or elapsed >= 7.0 or len(current) >= 16 or (sentence_end and elapsed >= 1.2)):
            grouped.append(current)
            current = []
        current.append(word)
    if current:
        grouped.append(current)

    output = []
    no_space = language in {"zh", "ja", "yue"}
    for index, group in enumerate(grouped):
        joiner = "" if no_space else " "
        output.append({
            "id": first_id + index,
            "start": round(float(group[0]["start"]), 3),
            "end": round(float(group[-1]["end"]), 3),
            "text": joiner.join(str(item["text"]).strip() for item in group).strip(),
            "words": [
                {"text": str(item["text"]).strip(), "start": round(float(item["start"]), 3),
                 "end": round(float(item["end"]), 3), "probability": None}
                for item in group
            ],
            "word_timing_status": "word",
            "language": language,
            "language_probability": None,
            "language_source": "groq_whisper",
        })
    return output


def _prepare_chunks(file_path: str, workdir: str) -> list[tuple[str, float]]:
    # Analyze every song in independent windows to catch language changes
    # between verses, and stay below the provider's free upload-size ceiling.
    pattern = str(Path(workdir) / "part_%03d.flac")
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", file_path, "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "flac", "-f", "segment", "-segment_time", str(CHUNK_SECONDS),
        "-reset_timestamps", "1", pattern,
    ]
    subprocess.run(command, check=True, timeout=300)
    paths = sorted(Path(workdir).glob("part_*.flac"))
    if not paths:
        raise RuntimeError("Audio conversion did not produce any Groq-compatible chunks.")
    chunks: list[tuple[str, float]] = []
    for index, path in enumerate(paths):
        if path.stat().st_size > MAX_GROQ_FILE_BYTES:
            raise RuntimeError("A converted audio section still exceeds Groq's 25 MB free upload limit.")
        chunks.append((str(path), float(index * CHUNK_SECONDS)))
    return chunks


def _request_chunk(
    client: httpx.Client,
    path: str,
    language: str,
    prompt: str,
) -> dict[str, Any]:
    data = [
        ("model", GROQ_MODEL),
        ("response_format", "verbose_json"),
        ("temperature", "0"),
        ("timestamp_granularities[]", "word"),
        ("timestamp_granularities[]", "segment"),
    ]
    if language and language != "auto":
        data.append(("language", language))
    if prompt:
        data.append(("prompt", prompt[:900]))
    with open(path, "rb") as audio_file:
        response = client.post(
            GROQ_URL,
            data=data,
            files={"file": (Path(path).name, audio_file, "application/octet-stream")},
        )
    if response.status_code >= 400:
        try:
            detail = response.json().get("error", {}).get("message") or response.json().get("message")
        except (ValueError, AttributeError):
            detail = None
        if response.status_code == 429:
            raise RuntimeError("Groq free quota or rate limit reached. Wait for the quota to reset.")
        raise RuntimeError(f"Groq transcription failed (HTTP {response.status_code}): {detail or response.text[:240]}")
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError("Groq returned an invalid transcription response.")
    return payload


def transcribe_with_groq(
    file_path: str,
    filename: str,
    language: str,
    mode: str,
) -> dict[str, Any]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")
    requested_language = language.strip().lower() or "auto"
    if requested_language == "auto":
        requested_language = ""
    all_segments: list[dict[str, Any]] = []
    chunk_languages: list[str] = []
    transcript_parts: list[str] = []
    chunk_count = 0

    with tempfile.TemporaryDirectory(prefix="audiomind-groq-") as workdir:
        chunks = _prepare_chunks(file_path, workdir)
        timeout = httpx.Timeout(240.0, connect=20.0)
        with httpx.Client(
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        ) as client:
            last_request_at = 0.0
            for chunk_index, (chunk_path, offset) in enumerate(chunks):
                if last_request_at:
                    wait_for = 6.1 - (time.monotonic() - last_request_at)
                    if wait_for > 0:
                        time.sleep(wait_for)
                prompt = ("Transcribe the sung lyrics verbatim in the original language. Preserve multilingual code-switching. Do not translate, paraphrase, or invent words." if mode == "music" else "Transcribe speech verbatim in its original language.")
                payload = _request_chunk(client, chunk_path, requested_language, prompt)
                last_request_at = time.monotonic()
                chunk_count += 1
                code = normalize_language(payload.get("language"))
                if code != "unknown":
                    chunk_languages.append(code)
                text = str(payload.get("text") or "").strip()
                if text:
                    transcript_parts.append(text)

                words = []
                for item in payload.get("words") or []:
                    try:
                        start = float(item["start"]) + offset
                        end = float(item["end"]) + offset
                        token = str(item.get("word") or item.get("text") or "").strip()
                    except (KeyError, TypeError, ValueError):
                        continue
                    if token and end > start:
                        words.append({"text": token, "start": start, "end": end})

                if words:
                    all_segments.extend(group_word_timestamps(words, code, len(all_segments)))
                else:
                    for item in payload.get("segments") or []:
                        try:
                            start = float(item["start"]) + offset
                            end = float(item["end"]) + offset
                            segment_text = str(item.get("text") or "").strip()
                        except (KeyError, TypeError, ValueError):
                            continue
                        if segment_text and end > start:
                            all_segments.append({
                                "id": len(all_segments),
                                "start": round(start, 3),
                                "end": round(end, 3),
                                "text": segment_text,
                                "words": [],
                                "word_timing_status": "segment_only",
                                "language": code,
                                "language_probability": None,
                                "language_source": "groq_whisper",
                            })

    unique_languages = list(dict.fromkeys(chunk_languages))
    mixed = len(unique_languages) > 1 and requested_language == ""
    final_language = "mixed" if mixed else (unique_languages[0] if unique_languages else (requested_language or "unknown"))
    detected_languages = [
        {
            "code": code,
            "windows": chunk_languages.count(code),
            "average_probability": None,
            "segment_count": sum(1 for item in all_segments if item.get("language") == code),
            "source": "groq_whisper",
        }
        for code in unique_languages
    ]
    total_duration = max((item["end"] for item in all_segments), default=0.0)
    return {
        "filename": Path(filename).name,
        "language": final_language,
        "language_probability": None,
        "detected_languages": detected_languages,
        "language_mode": "mixed" if mixed else ("manual" if requested_language else ("single" if unique_languages else "uncertain")),
        "initial_language": unique_languages[0] if unique_languages else "unknown",
        "language_samples": [],
        "duration": round(total_duration, 3),
        "segments": all_segments,
        "word_timing_coverage": {
            "timestamped_segments": sum(1 for item in all_segments if item.get("words")),
            "total_segments": len(all_segments),
            "timestamped_words": sum(len(item.get("words") or []) for item in all_segments),
            "method": "groq_whisper_large_v3_word_timestamps",
        },
        "text": " ".join(transcript_parts).strip(),
        "model": GROQ_MODEL,
        "engine": "groq-whisper",
        "task": "transcribe",
        "mode": mode,
        "chunks": chunk_count,
    }

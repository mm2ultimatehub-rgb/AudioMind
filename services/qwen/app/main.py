from __future__ import annotations

import hmac
import logging
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile

APP_NAME = "AudioMind Qwen GPU Engine"
APP_VERSION = "1.0.0"
logger = logging.getLogger(APP_NAME)
API_TOKEN = os.getenv("QWEN_API_TOKEN", "")
ASR_MODEL_NAME = os.getenv("QWEN_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")
ALIGNER_MODEL_NAME = os.getenv("QWEN_ALIGNER_MODEL", "Qwen/Qwen3-ForcedAligner-0.6B")
MAX_UPLOAD_MB = max(1, int(os.getenv("MAX_UPLOAD_MB", "200")))
MAX_AUDIO_SECONDS = max(60, int(os.getenv("MAX_AUDIO_SECONDS", "1800")))
CHUNK_SECONDS = max(20, int(os.getenv("QWEN_CHUNK_SECONDS", "45")))
SAMPLE_RATE = 16000

LANGUAGE_NAMES = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese", "ar": "Arabic",
    "de": "German", "fr": "French", "es": "Spanish", "pt": "Portuguese",
    "id": "Indonesian", "it": "Italian", "ko": "Korean", "ru": "Russian",
    "th": "Thai", "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish",
    "hi": "Hindi", "ms": "Malay", "nl": "Dutch", "sv": "Swedish",
    "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
    "fil": "Filipino", "fa": "Persian", "el": "Greek", "hu": "Hungarian",
    "mk": "Macedonian", "ro": "Romanian",
}
LANGUAGE_CODES_BY_NAME = {value.casefold(): key for key, value in LANGUAGE_NAMES.items()}
ALIGNER_CODES = {"zh", "en", "yue", "fr", "de", "it", "ja", "ko", "pt", "ru", "es"}
LANGUAGE_ALIASES = {
    "chinese (mandarin)": "zh",
    "cantonese (hong kong accent)": "yue",
    "cantonese (guangdong accent)": "yue",
}
ALLOWED_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus",
    ".mp4", ".webm", ".mpeg", ".mpga", ".3gp", ".wma",
}

app = FastAPI(title=APP_NAME, version=APP_VERSION)
_model_lock = threading.Lock()
_inference_lock = threading.Lock()
_asr_model: Any = None
_aligner_model: Any = None


def language_code(value: Any) -> str | None:
    if not value:
        return None
    normalized = str(value).strip().casefold()
    if normalized in LANGUAGE_NAMES:
        return normalized
    return LANGUAGE_CODES_BY_NAME.get(normalized) or LANGUAGE_ALIASES.get(normalized)


def load_models() -> tuple[Any, Any]:
    global _asr_model, _aligner_model
    if _asr_model is not None and _aligner_model is not None:
        return _asr_model, _aligner_model

    with _model_lock:
        if _asr_model is not None and _aligner_model is not None:
            return _asr_model, _aligner_model

        import torch
        from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner

        if not torch.cuda.is_available():
            raise RuntimeError("Qwen GPU engine requires an NVIDIA CUDA GPU.")

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        logger.info("Loading %s and %s on %s", ASR_MODEL_NAME, ALIGNER_MODEL_NAME, torch.cuda.get_device_name(0))
        asr = Qwen3ASRModel.from_pretrained(
            ASR_MODEL_NAME,
            dtype=dtype,
            device_map="cuda:0",
            max_inference_batch_size=1,
            max_new_tokens=1024,
        )
        aligner = Qwen3ForcedAligner.from_pretrained(
            ALIGNER_MODEL_NAME,
            dtype=dtype,
            device_map="cuda:0",
        )
        _asr_model, _aligner_model = asr, aligner
        logger.info("Qwen ASR and forced aligner are ready.")
        return _asr_model, _aligner_model


def require_authorized(authorization: str | None) -> None:
    if not API_TOKEN:
        raise HTTPException(status_code=503, detail="GPU engine is not configured: QWEN_API_TOKEN is missing.")
    expected = f"Bearer {API_TOKEN}"
    if not authorization or not hmac.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Unauthorized GPU engine request.")


def convert_audio(source_path: str, destination_path: str) -> tuple[np.ndarray, int]:
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", source_path, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "wav", destination_path,
    ]
    subprocess.run(command, check=True, timeout=180)
    audio, sample_rate = sf.read(destination_path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1, dtype=np.float32)
    if int(sample_rate) != SAMPLE_RATE:
        raise RuntimeError(f"Audio conversion returned unexpected sample rate: {sample_rate}")
    return np.asarray(audio, dtype=np.float32), int(sample_rate)


def timestamp_item(item: Any, offset: float, chunk_duration: float) -> dict[str, Any] | None:
    try:
        text = str(item.text or "").strip()
        start = float(item.start_time)
        end = float(item.end_time)
    except (AttributeError, TypeError, ValueError):
        return None
    if not text or not np.isfinite(start) or not np.isfinite(end) or end <= start:
        return None
    start = min(chunk_duration, max(0.0, start))
    end = min(chunk_duration, max(start, end))
    if end <= start:
        return None
    return {"text": text, "start": round(offset + start, 3), "end": round(offset + end, 3)}


def group_timestamps(items: list[dict[str, Any]], language: str | None, first_id: int) -> list[dict[str, Any]]:
    if not items:
        return []

    grouped: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for item in items:
        pause = item["start"] - current[-1]["end"] if current else 0.0
        current_duration = item["end"] - current[0]["start"] if current else 0.0
        ends_sentence = item["text"].endswith((".", "?", "!", "。", "？", "！"))
        should_break = bool(current) and (
            pause > 0.72 or current_duration >= 7.0 or len(current) >= 16
            or (ends_sentence and current_duration >= 1.2)
        )
        if should_break:
            grouped.append(current)
            current = []
        current.append(item)
    if current:
        grouped.append(current)

    output: list[dict[str, Any]] = []
    for index, group in enumerate(grouped):
        joiner = "" if language in {"zh", "ja", "yue"} else " "
        text = joiner.join(item["text"] for item in group).strip()
        output.append({
            "id": first_id + index,
            "start": group[0]["start"],
            "end": group[-1]["end"],
            "text": text,
            "words": [
                {"text": item["text"], "start": item["start"], "end": item["end"], "probability": 0.0}
                for item in group
            ],
            "word_timing_status": "word",
            "language": language,
            "language_probability": None,
            "language_source": "qwen_asr",
        })
    return output


def transcribe_audio(audio: np.ndarray, sample_rate: int, language: str | None) -> dict[str, Any]:
    asr, aligner = load_models()
    duration = max(len(audio) / sample_rate, 0.1)
    chunk_length = CHUNK_SECONDS * sample_rate
    chunk_results: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    language_counts: dict[str, int] = {}
    timestamped_words = 0
    timestamped_segments = 0

    # Short independent windows let the model re-identify the language when a
    # song changes between verses, instead of imposing the opening language.
    for chunk_index, start_sample in enumerate(range(0, len(audio), chunk_length)):
        end_sample = min(len(audio), start_sample + chunk_length)
        chunk = audio[start_sample:end_sample]
        if len(chunk) < int(sample_rate * 1.0):
            continue
        offset = start_sample / sample_rate
        chunk_duration = len(chunk) / sample_rate
        logger.info("Transcribing chunk %s at %.2fs (%.2fs)", chunk_index + 1, offset, chunk_duration)

        recognized = asr.transcribe(audio=(chunk, sample_rate), language=language, return_time_stamps=False)
        if not recognized:
            continue
        result = recognized[0]
        text = str(result.text or "").strip()
        detected_name = str(result.language or "").strip()
        detected_code = language_code(detected_name) or (language if language else None)
        if detected_code:
            language_counts[detected_code] = language_counts.get(detected_code, 0) + 1
        chunk_results.append({
            "start": round(offset, 3),
            "end": round(offset + chunk_duration, 3),
            "language": detected_code,
            "text": text,
        })

        aligned_items: list[dict[str, Any]] = []
        if detected_code in ALIGNER_CODES and text:
            try:
                aligned = aligner.align(
                    audio=(chunk, sample_rate),
                    text=text,
                    language=LANGUAGE_NAMES[detected_code],
                )
                for item in (aligned[0] if aligned else []):
                    normalized = timestamp_item(item, offset, chunk_duration)
                    if normalized:
                        aligned_items.append(normalized)
            except Exception:
                logger.exception("Forced alignment failed for chunk %s; retaining transcript without word timings.", chunk_index + 1)

        if aligned_items:
            chunk_segments = group_timestamps(aligned_items, detected_code, len(segments))
            segments.extend(chunk_segments)
            timestamped_segments += len(chunk_segments)
            timestamped_words += sum(len(item["words"]) for item in chunk_segments)
        elif text:
            segments.append({
                "id": len(segments),
                "start": round(offset, 3),
                "end": round(offset + chunk_duration, 3),
                "text": text,
                "words": [],
                "word_timing_status": "segment_only",
                "language": detected_code,
                "language_probability": None,
                "language_source": "qwen_asr",
            })

    detected_languages = [
        {
            "code": code,
            "windows": count,
            "average_probability": None,
            "segment_count": sum(1 for item in segments if item.get("language") == code),
            "source": "qwen_asr",
        }
        for code, count in sorted(language_counts.items(), key=lambda item: item[1], reverse=True)
    ]
    codes = sorted(language_counts, key=language_counts.get, reverse=True)
    manual = language is not None
    total_language_windows = sum(language_counts.values())
    secondary_is_real = (
        len(codes) > 1
        and language_counts[codes[1]] >= 2
        and language_counts[codes[1]] / max(total_language_windows, 1) >= 0.15
    )
    mixed = secondary_is_real and not manual
    if mixed:
        final_language, language_mode = "mixed", "mixed"
    elif manual:
        final_language, language_mode = language_code(language) or "unknown", "manual"
    elif codes:
        final_language, language_mode = codes[0], "single"
    else:
        final_language, language_mode = "unknown", "uncertain"

    transcript_text = " ".join(item["text"] for item in chunk_results if item["text"]).strip()
    return {
        "language": final_language,
        "language_probability": None,
        "detected_languages": detected_languages,
        "language_mode": language_mode,
        "initial_language": codes[0] if codes else "unknown",
        "language_samples": [],
        "duration": round(duration, 3),
        "segments": segments,
        "word_timing_coverage": {
            "timestamped_segments": timestamped_segments,
            "total_segments": len(segments),
            "timestamped_words": timestamped_words,
            "method": "qwen3_forced_aligner_0.6b",
        },
        "text": transcript_text,
        "model": f"{ASR_MODEL_NAME} + {ALIGNER_MODEL_NAME}",
        "engine": "qwen3-asr",
        "task": "transcribe",
        "mode": "music",
        "chunks": len(chunk_results),
    }


@app.get("/")
def root() -> dict[str, str]:
    return {"name": APP_NAME, "version": APP_VERSION, "health": "/health"}


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "service": APP_NAME,
        "version": APP_VERSION,
        "engine": "qwen3-asr",
        "models_loaded": _asr_model is not None and _aligner_model is not None,
        "gpu_required": True,
        "asr_model": ASR_MODEL_NAME,
        "aligner_model": ALIGNER_MODEL_NAME,
    }


@app.post("/transcribe")
def transcribe(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    mode: str = Form("music"),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_authorized(authorization)
    suffix = Path(file.filename or "audio.bin").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Unsupported audio/video file type.")
    raw_path: str | None = None
    wav_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as raw:
            raw_path = raw.name
            size = 0
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_MB} MB.")
                raw.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as wav:
            wav_path = wav.name

        audio, sample_rate = convert_audio(raw_path, wav_path)
        duration = len(audio) / sample_rate
        if duration > MAX_AUDIO_SECONDS:
            raise HTTPException(status_code=413, detail=f"Audio exceeds the {MAX_AUDIO_SECONDS // 60}-minute analysis limit.")
        requested = language.strip().lower()
        qwen_language = None if requested in {"", "auto"} else LANGUAGE_NAMES.get(requested)
        if requested not in {"", "auto"} and qwen_language is None:
            raise HTTPException(status_code=422, detail=f"Qwen3-ASR does not support language code '{requested}'. Use automatic detection or select one of the 30 supported languages.")
        with _inference_lock:
            result = transcribe_audio(audio, sample_rate, qwen_language)
        result["mode"] = mode
        result["filename"] = Path(file.filename or "audio").name
        return result
    except HTTPException:
        raise
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=422, detail="Audio conversion took too long. Try a shorter or simpler audio file.") from exc
    except subprocess.CalledProcessError as exc:
        logger.exception("FFmpeg could not decode the uploaded audio.")
        raise HTTPException(status_code=415, detail="The uploaded file could not be decoded as audio.") from exc
    except Exception as exc:
        logger.exception("Qwen transcription failed.")
        raise HTTPException(status_code=500, detail=f"Qwen transcription failed ({type(exc).__name__}). Check GPU engine logs.") from exc
    finally:
        file.file.close()
        for path in (raw_path, wav_path):
            if path and os.path.exists(path):
                os.remove(path)

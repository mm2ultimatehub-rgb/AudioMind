from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel

APP_NAME = "AudioMind API"
APP_VERSION = "0.2.0"
MODEL_NAME = os.getenv("WHISPER_MODEL", "tiny")
DEVICE = os.getenv("WHISPER_DEVICE", "auto")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
MAX_UPLOAD_MB = max(1, int(os.getenv("MAX_UPLOAD_MB", "200")))
CHUNK_SIZE = 1024 * 1024
ALLOWED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".mp4", ".webm", ".mpeg", ".mpga", ".3gp", ".wma"}

app = FastAPI(title=APP_NAME, version=APP_VERSION)
origins = [item.strip() for item in os.getenv("CORS_ORIGINS", "*").split(",") if item.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False, allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["*"])

_model: WhisperModel | None = None
_model_lock = threading.Lock()


def get_model() -> WhisperModel:
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = WhisperModel(MODEL_NAME, device=DEVICE, compute_type=COMPUTE_TYPE, cpu_threads=1, num_workers=1)
    return _model


def save_upload(upload: UploadFile, suffix: str) -> str:
    total = 0
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            temp_path = tmp.name
            while chunk := upload.file.read(CHUNK_SIZE):
                total += len(chunk)
                if total > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(status_code=413, detail=f"File exceeds the {MAX_UPLOAD_MB} MB upload limit.")
                tmp.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        return temp_path
    except Exception:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        raise


@app.get("/")
def root() -> dict[str, str]:
    return {"name": APP_NAME, "version": APP_VERSION, "docs": "/docs", "health": "/health"}


@app.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "service": APP_NAME, "version": APP_VERSION, "model": MODEL_NAME, "device": DEVICE, "model_loaded": _model is not None, "max_upload_mb": MAX_UPLOAD_MB}


@app.post("/api/transcribe")
def transcribe(file: UploadFile = File(...), language: str = Form("auto"), task: str = Form("transcribe"), mode: str = Form("speech")) -> dict[str, Any]:
    suffix = Path(file.filename or "audio.bin").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Unsupported file type. Use MP3, WAV, M4A, AAC, FLAC, OGG, OPUS, MP4, or WEBM.")
    if task not in {"transcribe", "translate"}:
        raise HTTPException(status_code=400, detail="task must be transcribe or translate.")
    if mode not in {"speech", "music"}:
        raise HTTPException(status_code=400, detail="mode must be speech or music.")

    temp_path: str | None = None
    try:
        temp_path = save_upload(file, suffix)
        model = get_model()
        with _model_lock:
            segments_iter, info = model.transcribe(
                temp_path,
                language=None if language.strip().lower() == "auto" else language.strip().lower(),
                task=task,
                word_timestamps=True,
                vad_filter=(mode == "speech"),
                beam_size=1,
                best_of=1,
                condition_on_previous_text=True,
            )
            segments: list[dict[str, Any]] = []
            for segment in segments_iter:
                words = [
                    {"text": word.word, "start": round(float(word.start), 3), "end": round(float(word.end), 3), "probability": round(float(word.probability), 4)}
                    for word in (segment.words or [])
                ]
                segments.append({"id": len(segments), "start": round(float(segment.start), 3), "end": round(float(segment.end), 3), "text": segment.text.strip(), "words": words})
        return {
            "filename": Path(file.filename or "audio").name,
            "language": info.language,
            "language_probability": round(float(info.language_probability), 4),
            "duration": round(float(info.duration), 3),
            "segments": segments,
            "text": " ".join(item["text"] for item in segments).strip(),
            "model": MODEL_NAME,
            "task": task,
            "mode": mode,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Transcription failed ({type(exc).__name__}). Check the API logs.") from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        file.file.close()

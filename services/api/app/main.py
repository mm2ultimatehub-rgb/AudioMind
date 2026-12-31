from __future__ import annotations

import os
import tempfile
import threading
import time
import uuid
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




_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()


def update_job(job_id: str, **values: Any) -> None:
    with _jobs_lock:
        if job_id in _jobs:
            _jobs[job_id].update(values)
            _jobs[job_id]["updated_at"] = time.time()


def run_transcription_job(job_id: str, temp_path: str, filename: str, language: str, task: str, mode: str) -> None:
    try:
        update_job(job_id, status="processing", stage="model", progress=5, message="Yapay zekâ modeli hazırlanıyor. İlk çalıştırmada model yüklenmesi biraz sürebilir.")
        model = get_model()
        update_job(job_id, stage="decode", progress=12, message="Ses dosyası açılıyor ve ses kanalları çözümleniyor.")
        with _model_lock:
            segments_iter, info = model.transcribe(
                temp_path,
                language=None if language.strip().lower() == "auto" else language.strip().lower(),
                task=task,
                word_timestamps=True,
                vad_filter=(mode == "speech"),
                beam_size=1,
                best_of=1,
                condition_on_previous_text=(mode != "music"),
            )
            duration = max(float(info.duration or 0), 0.1)
            detected_language = str(info.language or "unknown")
            detected_probability = float(info.language_probability or 0)
            segments: list[dict[str, Any]] = []
            update_job(job_id, stage="transcribe", progress=15, message="Vokal ve konuşma analiz ediliyor; kelimelerin zamanları çıkarılıyor.", detected_language=detected_language, language_probability=round(detected_probability, 4), audio_duration=round(duration, 3))
            for segment in segments_iter:
                with _jobs_lock:
                    if _jobs.get(job_id, {}).get("cancel_requested"):
                        _jobs[job_id].update(status="cancelled", stage="cancelled", message="Analiz kullanıcı tarafından iptal edildi.", updated_at=time.time())
                        return
                words = [
                    {"text": word.word, "start": round(float(word.start), 3), "end": round(float(word.end), 3), "probability": round(float(word.probability), 4)}
                    for word in (segment.words or [])
                ]
                segments.append({"id": len(segments), "start": round(float(segment.start), 3), "end": round(float(segment.end), 3), "text": segment.text.strip(), "words": words})
                progress = min(92, 15 + int(77 * min(float(segment.end) / duration, 1)))
                update_job(job_id, progress=progress, message=f"Ses çözümleniyor: {min(100, int(float(segment.end) / duration * 100))}% · {len(segments)} bölüm işlendi.")
        update_job(job_id, stage="finalize", progress=96, message="Sözler düzenleniyor ve zaman damgaları hazırlanıyor.")
        result = {
            "filename": Path(filename).name,
            "language": detected_language,
            "language_probability": round(detected_probability, 4),
            "duration": round(duration, 3),
            "segments": segments,
            "text": " ".join(item["text"] for item in segments).strip(),
            "model": MODEL_NAME,
            "task": task,
            "mode": mode,
        }
        update_job(job_id, status="completed", stage="completed", progress=100, message="Analiz tamamlandı. Sözler ve zaman damgaları hazır.", result=result)
    except Exception as exc:
        update_job(job_id, status="failed", stage="failed", progress=0, message="Analiz sırasında sunucu hatası oluştu.", error=f"Transcription failed ({type(exc).__name__}). Check the API logs.")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/api/transcribe/start")
def start_transcription(file: UploadFile = File(...), language: str = Form("tr"), task: str = Form("transcribe"), mode: str = Form("speech")) -> dict[str, str]:
    suffix = Path(file.filename or "audio.bin").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Unsupported file type.")
    if task not in {"transcribe", "translate"}:
        raise HTTPException(status_code=400, detail="task must be transcribe or translate.")
    if mode not in {"speech", "music"}:
        raise HTTPException(status_code=400, detail="mode must be speech or music.")
    temp_path = save_upload(file, suffix)
    job_id = uuid.uuid4().hex
    with _jobs_lock:
        _jobs[job_id] = {
            "id": job_id, "status": "queued", "stage": "queued", "progress": 2,
            "message": "Dosya sunucuya ulaştı. Analiz sırasına alındı.",
            "created_at": time.time(), "updated_at": time.time(), "result": None,
            "error": None, "cancel_requested": False,
        }
    worker = threading.Thread(target=run_transcription_job, args=(job_id, temp_path, file.filename or "audio", language, task, mode), daemon=True)
    worker.start()
    file.file.close()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_transcription_job(job_id: str) -> dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Analysis job not found or expired. Please start again.")
        return {key: value for key, value in job.items() if key not in {"cancel_requested", "created_at", "updated_at"}}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_transcription_job(job_id: str) -> dict[str, str]:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Analysis job not found.")
        if job.get("status") in {"completed", "failed", "cancelled"}:
            return {"status": str(job.get("status"))}
        job["cancel_requested"] = True
        job["message"] = "İptal isteği alındı; çalışan analiz güvenli şekilde durduruluyor."
    return {"status": "cancelling"}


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

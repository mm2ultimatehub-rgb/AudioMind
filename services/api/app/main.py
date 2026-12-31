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
from faster_whisper.audio import decode_audio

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
        update_job(job_id, status="processing", stage="model", progress=4, message="Whisper modeli hazırlanıyor; ilk açılışta model belleğe yükleniyor.")
        model = get_model()
        update_job(job_id, stage="decode", progress=9, message="Ses dosyası çözümleniyor ve dil taraması için hazırlanıyor.")
        audio = decode_audio(temp_path, sampling_rate=16000)
        duration = max(len(audio) / 16000, 0.1)

        manual_language = language.strip().lower() not in {"", "auto"}
        language_votes: dict[str, list[float]] = {}
        language_windows: list[dict[str, Any]] = []
        mixed_language = False
        selected_language: str | None = language.strip().lower() if manual_language else None

        with _model_lock:
            if not manual_language:
                update_job(job_id, stage="language_scan", progress=12, message="Şarkının farklı noktalarından ses örnekleri alınıyor; olası diller karşılaştırılıyor.", audio_duration=round(duration, 3))
                sample_seconds = min(12.0, duration)
                sample_length = max(1, int(sample_seconds * 16000))
                if duration <= sample_seconds:
                    sample_starts = [0]
                else:
                    max_start = max(0, len(audio) - sample_length)
                    sample_starts = sorted(set(int(max_start * ratio) for ratio in (0.03, 0.32, 0.64, 0.94)))
                for index, sample_start in enumerate(sample_starts):
                    with _jobs_lock:
                        if _jobs.get(job_id, {}).get("cancel_requested"):
                            _jobs[job_id].update(status="cancelled", stage="cancelled", message="Analiz kullanıcı tarafından iptal edildi.", updated_at=time.time())
                            return
                    sample = audio[sample_start:sample_start + sample_length]
                    if len(sample) < 16000:
                        continue
                    detected, probability, all_probs = model.detect_language(
                        audio=sample,
                        language_detection_segments=1,
                        language_detection_threshold=0.35,
                    )
                    detected = str(detected or "unknown")
                    probability = float(probability or 0.0)
                    language_votes.setdefault(detected, []).append(probability)
                    language_windows.append({
                        "start": round(sample_start / 16000, 2),
                        "end": round((sample_start + len(sample)) / 16000, 2),
                        "language": detected,
                        "probability": round(probability, 4),
                        "alternatives": [
                            {"code": str(code), "probability": round(float(score), 4)}
                            for code, score in (all_probs or [])[:3]
                        ],
                    })
                    update_job(
                        job_id,
                        stage="language_scan",
                        progress=12 + int(8 * (index + 1) / max(len(sample_starts), 1)),
                        message=f"Şarkı dili taranıyor: {index + 1}/{len(sample_starts)} ses örneği kontrol edildi. Son örnekte {detected.upper()} olasılığı %{int(probability * 100)}.",
                        language_samples=language_windows,
                    )

                ordered_votes = sorted(language_votes.items(), key=lambda item: (len(item[1]), sum(item[1]) / len(item[1])), reverse=True)
                total_votes = max(1, len(language_windows))
                dominant = ordered_votes[0] if ordered_votes else None
                secondary = ordered_votes[1] if len(ordered_votes) > 1 else None
                if dominant and len(dominant[1]) / total_votes >= 0.60:
                    selected_language = dominant[0]
                elif dominant and secondary and len(dominant[1]) >= 2 and len(secondary[1]) >= 2:
                    mixed_language = True
                    selected_language = None
                else:
                    selected_language = None

                detected_languages = [
                    {
                        "code": code,
                        "windows": len(scores),
                        "average_probability": round(sum(scores) / len(scores), 4),
                    }
                    for code, scores in ordered_votes
                ]
                if mixed_language:
                    decision_message = "Birden fazla dil işareti bulundu. Şarkı çok dilli olarak çözümlenecek; dil pencerelere göre değişebilir."
                elif selected_language:
                    decision_message = f"Ana dil {selected_language.upper()} olarak belirlendi. Şarkının farklı bölümlerinden gelen örnekler karşılaştırıldı."
                else:
                    decision_message = "Dil örnekleri kesin bir karara yetmedi. Tek dil zorlamak yerine çok dilli otomatik çözümleme kullanılacak."
                update_job(
                    job_id,
                    stage="language_decision",
                    progress=22,
                    message=decision_message,
                    detected_languages=detected_languages,
                    language_mode="mixed" if mixed_language else "single" if selected_language else "uncertain",
                )
            else:
                detected_languages = [{"code": selected_language, "windows": 0, "average_probability": 1.0, "source": "manual"}]
                update_job(job_id, stage="language_decision", progress=22, message=f"Kullanıcının seçtiği {selected_language.upper()} dili kullanılacak.", detected_languages=detected_languages, language_mode="manual")

            update_job(job_id, stage="transcribe", progress=25, message="Vokal çözümlemesi başlıyor; kelime ve zaman damgaları çıkarılıyor.")
            segments_iter, info = model.transcribe(
                audio,
                language=selected_language,
                task=task,
                word_timestamps=True,
                vad_filter=(mode == "speech"),
                beam_size=1,
                best_of=1,
                condition_on_previous_text=(mode != "music"),
                multilingual=not manual_language,
                language_detection_threshold=0.35,
                language_detection_segments=1,
            )
            info_duration = max(float(info.duration or duration), 0.1)
            segments: list[dict[str, Any]] = []
            segment_language_votes: dict[str, list[float]] = {}
            segment_language_cache: dict[int, tuple[str | None, float]] = {}
            for segment in segments_iter:
                with _jobs_lock:
                    if _jobs.get(job_id, {}).get("cancel_requested"):
                        _jobs[job_id].update(status="cancelled", stage="cancelled", message="Analiz kullanıcı tarafından iptal edildi.", updated_at=time.time())
                        return
                words = [
                    {"text": word.word, "start": round(float(word.start), 3), "end": round(float(word.end), 3), "probability": round(float(word.probability), 4)}
                    for word in (segment.words or [])
                ]

                segment_language = None
                segment_language_probability = 0.0
                segment_language_source = None

                if manual_language:
                    segment_language = selected_language
                    segment_language_probability = 1.0
                    segment_language_source = "manual"
                else:
                    # Probe an 8-second audio context around the lyric line. Nearby
                    # Whisper segments share one cached context to avoid repeatedly
                    # running language identification on almost identical audio.
                    midpoint = (float(segment.start) + float(segment.end)) / 2
                    bucket = int(max(0.0, midpoint) // 6.0)
                    if bucket not in segment_language_cache:
                        center = (bucket + 0.5) * 6.0
                        probe_start = max(0.0, center - 4.0)
                        probe_end = min(duration, center + 4.0)
                        probe_audio = audio[int(probe_start * 16000):int(probe_end * 16000)]
                        local_code = None
                        local_probability = 0.0
                        if len(probe_audio) >= int(3.0 * 16000):
                            try:
                                local_code, local_probability, local_probs = model.detect_language(
                                    audio=probe_audio,
                                    language_detection_segments=1,
                                    language_detection_threshold=0.35,
                                )
                                local_probability = float(local_probability or 0.0)
                                alternatives = [
                                    float(score) for code, score in (local_probs or [])
                                    if str(code) != str(local_code)
                                ]
                                second_probability = max(alternatives, default=0.0)
                                # A high top score alone can still be misleading in
                                # singing; require a minimum lead over the runner-up.
                                confident = (
                                    bool(local_code)
                                    and local_probability >= 0.42
                                    and (not alternatives or local_probability - second_probability >= 0.08)
                                )
                                if not confident:
                                    local_code = None
                            except Exception:
                                # Language probing is optional; never fail lyric extraction.
                                local_code = None
                                local_probability = 0.0
                        segment_language_cache[bucket] = (
                            str(local_code) if local_code else None,
                            local_probability if local_code else 0.0,
                        )
                        if local_code:
                            segment_language_votes.setdefault(str(local_code), []).append(local_probability)

                    segment_language, segment_language_probability = segment_language_cache[bucket]
                    if segment_language:
                        segment_language_source = "segment_audio"
                    elif selected_language and not mixed_language:
                        # This is a song-level fallback, not a line-level detection.
                        segment_language = selected_language
                        segment_language_probability = (
                            sum(language_votes.get(selected_language, [])) / len(language_votes[selected_language])
                            if language_votes.get(selected_language) else 0.0
                        )
                        segment_language_source = "song_estimate"

                segments.append({
                    "id": len(segments),
                    "start": round(float(segment.start), 3),
                    "end": round(float(segment.end), 3),
                    "text": segment.text.strip(),
                    "words": words,
                    "language": segment_language,
                    "language_probability": round(segment_language_probability, 4),
                    "language_source": segment_language_source,
                })
                progress = min(93, 25 + int(68 * min(float(segment.end) / info_duration, 1)))
                update_job(
                    job_id,
                    progress=progress,
                    message=f"Vokal çözülüyor: {min(100, int(float(segment.end) / info_duration * 100))}% · {len(segments)} söz bölümü tamamlandı; bölüm dilleri kontrol ediliyor.",
                )

        update_job(job_id, stage="finalize", progress=96, message="Son sözler birleştiriliyor; zaman damgaları ve dil özeti hazırlanıyor.")
        # Combine the broad song scan with per-segment language probes.
        # Keep short/uncertain segments unlabelled rather than guessing.
        if not manual_language and segment_language_votes:
            segment_counts: dict[str, int] = {}
            for segment_item in segments:
                code = segment_item.get("language")
                if code and segment_item.get("language_source") == "segment_audio":
                    segment_counts[code] = segment_counts.get(code, 0) + 1

            segment_language_summary = [
                {
                    "code": code,
                    "windows": len(scores),
                    "segment_count": segment_counts.get(code, 0),
                    "average_probability": round(sum(scores) / len(scores), 4),
                    "source": "segment_audio",
                }
                for code, scores in sorted(
                    segment_language_votes.items(),
                    key=lambda item: (len(item[1]), sum(item[1]) / len(item[1])),
                    reverse=True,
                )
            ]
            known_codes = {item["code"] for item in detected_languages}
            for item in segment_language_summary:
                if item["code"] in known_codes:
                    existing = next(language_item for language_item in detected_languages if language_item["code"] == item["code"])
                    existing["segment_count"] = item["segment_count"]
                    existing["segment_windows"] = item["windows"]
                    existing["segment_probability"] = item["average_probability"]
                    existing["source"] = "window_and_segment"
                else:
                    detected_languages.append(item)

            # Call a song multilingual only when at least two languages recur in
            # independent local windows. One isolated uncertain window is not enough.
            recurring_local_languages = [
                code for code, scores in segment_language_votes.items()
                if (len(scores) >= 2 and (sum(scores) / len(scores)) >= 0.50)
                or (len(scores) == 1 and scores[0] >= 0.68)
            ]
            if len(recurring_local_languages) >= 2:
                mixed_language = True
                selected_language = None
                # A late multilingual decision invalidates any earlier song-wide
                # fallback labels; leave those lines unlabelled rather than wrong.
                for segment_item in segments:
                    if segment_item.get("language_source") == "song_estimate":
                        segment_item["language"] = None
                        segment_item["language_probability"] = 0.0
                        segment_item["language_source"] = None
        info_language = str(info.language or "unknown")
        final_language = "mixed" if mixed_language else selected_language or info_language
        confidence = (
            sum(language_votes.get(final_language, [])) / len(language_votes.get(final_language, []))
            if language_votes.get(final_language)
            else float(info.language_probability or 0)
        )
        result = {
            "filename": Path(filename).name,
            "language": final_language,
            "language_probability": round(float(confidence), 4),
            "detected_languages": detected_languages,
            "language_mode": "mixed" if mixed_language else "manual" if manual_language else "single" if selected_language else "uncertain",
            "language_samples": language_windows,
            "duration": round(info_duration, 3),
            "segments": segments,
            "text": " ".join(item["text"] for item in segments).strip(),
            "model": MODEL_NAME,
            "task": task,
            "mode": mode,
        }
        update_job(job_id, status="completed", stage="completed", progress=100, message="Analiz tamamlandı. Dil özeti ve söz zamanları hazır.", result=result)
    except Exception as exc:
        update_job(job_id, status="failed", stage="failed", progress=0, message="Analiz sırasında sunucu hatası oluştu.", error=f"Transcription failed ({type(exc).__name__}). Check the API logs.")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/api/transcribe/start")
def start_transcription(file: UploadFile = File(...), language: str = Form("auto"), task: str = Form("transcribe"), mode: str = Form("speech")) -> dict[str, str]:
    suffix = Path(file.filename or "audio.bin").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Unsupported file type.")
    if task not in {"transcribe", "translate"}:
        raise HTTPException(status_code=400, detail="task must be transcribe or translate.")
    if mode not in {"speech", "music"}:
        raise HTTPException(status_code=400, detail="mode must be speech or music.")
    temp_path = save_upload(file, suffix)
    job_id = uuid.uuid4().hex
    now = time.time()
    with _jobs_lock:
        # Keep completed job results bounded on the small free API instance.
        for old_id, old_job in list(_jobs.items()):
            if now - float(old_job.get("updated_at", now)) > 3600:
                _jobs.pop(old_id, None)
        _jobs[job_id] = {
            "id": job_id, "status": "queued", "stage": "queued", "progress": 2,
            "message": "Dosya sunucuya ulaştı. Analiz sırasına alındı.",
            "created_at": now, "updated_at": now, "result": None,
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

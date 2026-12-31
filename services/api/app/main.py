from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import BatchedInferencePipeline, WhisperModel
from faster_whisper.audio import decode_audio
from faster_whisper.tokenizer import _LANGUAGE_CODES as WHISPER_LANGUAGE_CODES

from .qwen_client import QWEN_SUPPORTED_CODES, transcribe_with_qwen
from .groq_client import transcribe_with_groq

from .language_detection import (
    build_language_sample_starts,
    build_transcription_clip_timestamps,
    classify_segment_language,
    normalize_word_timestamps,
)

APP_NAME = "AudioMind API"
APP_VERSION = "0.6.0"
logger = logging.getLogger(APP_NAME)
MODEL_NAME = os.getenv("WHISPER_MODEL", "tiny")
DEVICE = os.getenv("WHISPER_DEVICE", "auto")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
QWEN_ASR_URL = os.getenv("QWEN_ASR_URL", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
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
    return {"ok": True, "service": APP_NAME, "version": APP_VERSION, "model": MODEL_NAME, "device": DEVICE, "model_loaded": _model is not None, "engine": "groq-whisper-large-v3" if GROQ_API_KEY else ("qwen3-asr" if QWEN_ASR_URL else "faster-whisper"), "groq_configured": bool(GROQ_API_KEY), "qwen_configured": bool(QWEN_ASR_URL), "max_upload_mb": MAX_UPLOAD_MB}


@app.get("/api/languages")
def supported_languages() -> list[dict[str, str]]:
    """Return every language exposed by the installed Faster-Whisper tokenizer."""
    return [{"code": code, "name": code.upper()} for code in WHISPER_LANGUAGE_CODES]




_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()


def update_job(job_id: str, **values: Any) -> None:
    with _jobs_lock:
        if job_id in _jobs:
            _jobs[job_id].update(values)
            _jobs[job_id]["updated_at"] = time.time()


def run_transcription_job(job_id: str, temp_path: str, filename: str, language: str, task: str, mode: str) -> None:
    try:
        requested_language = language.strip().lower()
        if GROQ_API_KEY and task == "transcribe":
            update_job(
                job_id,
                status="processing",
                stage="groq_whisper",
                progress=8,
                message="Groq Whisper Large v3 ücretsiz kotasıyla şarkı bölümleri ve kelime zamanları analiz ediliyor.",
            )
            try:
                result = transcribe_with_groq(temp_path, filename, language, mode)
                update_job(
                    job_id,
                    status="completed",
                    stage="completed",
                    progress=100,
                    message="Whisper Large v3 analizi tamamlandı. Şarkı bölümleri ve kelime zamanları hazır.",
                    result=result,
                )
                return
            except Exception as groq_error:
                logger.warning("Groq free transcription unavailable; using local fallback: %s", groq_error)
                update_job(
                    job_id,
                    stage="local_fallback",
                    progress=12,
                    message="Ücretsiz Groq kotası veya bağlantısı kullanılamadı; yerel Whisper yedeğine geçiliyor.",
                )
        use_qwen = bool(QWEN_ASR_URL) and task == "transcribe" and (
            requested_language in {"", "auto"} or requested_language in QWEN_SUPPORTED_CODES
        )
        if use_qwen:
            update_job(
                job_id,
                status="processing",
                stage="qwen_gpu",
                progress=8,
                message="Qwen3-ASR 1.7B GPU motoru hazırlanıyor; şarkı kısa bölümlerde ayrı ayrı dinleniyor.",
            )
            result = transcribe_with_qwen(temp_path, filename, language, mode)
            update_job(
                job_id,
                status="completed",
                stage="completed",
                progress=100,
                message="Qwen3-ASR analizi tamamlandı. Şarkı bölümleri ve mevcut kelime zamanları hazır.",
                result=result,
            )
            return
        if QWEN_ASR_URL and task == "transcribe" and requested_language not in {"", "auto"}:
            update_job(
                job_id,
                stage="whisper_fallback",
                progress=4,
                message="Seçilen dil Qwen3-ASR listesinde bulunmuyor; mevcut Whisper motoruna geçiliyor.",
            )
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
                sample_starts_seconds = build_language_sample_starts(
                    duration,
                    sample_seconds=sample_seconds,
                    target_spacing_seconds=20.0,
                    max_windows=24,
                )
                sample_starts = [int(round(start * 16000)) for start in sample_starts_seconds]
                if not sample_starts:
                    sample_starts = [0]
                if len(sample_starts) > 1:
                    max_spacing = max(
                        (sample_starts[i + 1] - sample_starts[i]) / 16000
                        for i in range(len(sample_starts) - 1)
                    )
                else:
                    max_spacing = duration
                coverage_radius = min(90.0, max(18.0, max_spacing / 2 + sample_seconds / 2))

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
                        language_detection_threshold=0.50,
                    )
                    ranked_probs = sorted(
                        ((str(code), float(score)) for code, score in (all_probs or [])),
                        key=lambda item: item[1],
                        reverse=True,
                    )
                    if ranked_probs:
                        detected = ranked_probs[0][0]
                        probability = ranked_probs[0][1]
                        second_probability = ranked_probs[1][1] if len(ranked_probs) > 1 else 0.0
                        margin = max(0.0, probability - second_probability)
                    else:
                        detected = str(detected or "unknown")
                        probability = float(probability or 0.0)
                        margin = probability

                    # Only confident, well-separated predictions count as language evidence.
                    if probability >= 0.54 and margin >= 0.08 and detected != "unknown":
                        language_votes.setdefault(detected, []).append(probability)

                    language_windows.append({
                        "start": round(sample_start / 16000, 2),
                        "end": round((sample_start + len(sample)) / 16000, 2),
                        "language": detected,
                        "probability": round(probability, 4),
                        "margin": round(margin, 4),
                        "coverage_radius": round(coverage_radius, 2),
                        "alternatives": [
                            {"code": code, "probability": round(score, 4)}
                            for code, score in ranked_probs[:3]
                        ],
                    })
                    update_job(
                        job_id,
                        stage="language_scan",
                        progress=12 + int(8 * (index + 1) / max(len(sample_starts), 1)),
                        message=f"Şarkı dili taranıyor: {index + 1}/{len(sample_starts)} ses örneği kontrol edildi. Son örnekte {detected.upper()} olasılığı %{int(probability * 100)}.",
                        language_samples=language_windows,
                    )

                ordered_votes = sorted(
                    language_votes.items(),
                    key=lambda item: (len(item[1]), sum(item[1]) / len(item[1])),
                    reverse=True,
                )
                total_votes = sum(len(scores) for _, scores in ordered_votes)
                dominant = ordered_votes[0] if ordered_votes else None
                secondary = ordered_votes[1] if len(ordered_votes) > 1 else None

                if (
                    dominant
                    and secondary
                    and len(secondary[1]) >= 2
                    and len(secondary[1]) / max(total_votes, 1) >= 0.16
                ):
                    mixed_language = True
                    selected_language = None
                elif (
                    dominant
                    and len(dominant[1]) >= 2
                    and len(dominant[1]) / max(total_votes, 1) >= 0.60
                ):
                    selected_language = dominant[0]
                elif dominant and total_votes == 1 and dominant[1][0] >= 0.78:
                    selected_language = dominant[0]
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
                    decision_message = "Birden fazla güçlü dil bölgesi bulundu. Ses pencereleri ayrı ayrı izlenecek."
                elif selected_language:
                    decision_message = f"Baskın dil {selected_language.upper()} olarak belirlendi. Farklı zaman noktaları karşılaştırıldı."
                else:
                    decision_message = "Ses örnekleri kesin bir karara yetmedi. Dil zorlanmayacak; belirsiz satırlar etiketsiz kalabilir."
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
            # BatchedInferencePipeline performs a language decision for each
            # encoded 30-second batch when multilingual=True. batch_size=1 keeps
            # peak decode memory bounded on the small Render instance.
            batch_pipeline = BatchedInferencePipeline(model=model)
            transcription_options: dict[str, Any] = {
                "language": selected_language,
                "task": task,
                "word_timestamps": True,
                "vad_filter": mode == "speech",
                "beam_size": 1,
                "best_of": 1,
                "multilingual": not manual_language,
                "language_detection_threshold": 0.35,
                "language_detection_segments": 1,
                "batch_size": 1,
            }
            if mode == "music":
                # Preserve musical vocals: do not run speech VAD here.
                # Explicit balanced clips let multilingual decoding inspect
                # every part of the recording without a tiny final window.
                transcription_options["clip_timestamps"] = build_transcription_clip_timestamps(
                    duration,
                    max_clip_seconds=30.0,
                )
            segments_iter, info = batch_pipeline.transcribe(audio, **transcription_options)
            info_duration = max(float(info.duration or duration), 0.1)
            segments: list[dict[str, Any]] = []
            # Reuse the distributed language-scan windows for display labels.
            # Batch decoding also performs its own per-clip language selection,
            # without an extra encoder pass for every lyric segment.
            for segment in segments_iter:
                with _jobs_lock:
                    if _jobs.get(job_id, {}).get("cancel_requested"):
                        _jobs[job_id].update(status="cancelled", stage="cancelled", message="Analiz kullanıcı tarafından iptal edildi.", updated_at=time.time())
                        return
                words = normalize_word_timestamps(
                    segment.words or [],
                    duration=duration,
                )

                segment_language = selected_language if manual_language else None
                segment_language_probability = 1.0 if manual_language else 0.0
                segment_language_source = "manual" if manual_language else None

                if not manual_language:
                    midpoint = (float(segment.start) + float(segment.end)) / 2
                    segment_language, segment_language_probability, segment_language_source = classify_segment_language(
                        segment.text,
                        midpoint,
                        language_windows,
                    )
                    if segment_language is None and selected_language and not mixed_language:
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
                    "word_timing_status": "word" if words else "segment_only",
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
        # Summarize only languages supported by confident windows or clear writing systems.
        if not manual_language:
            segment_stats: dict[str, dict[str, Any]] = {}
            for segment_item in segments:
                code = segment_item.get("language")
                if not code:
                    continue
                stats = segment_stats.setdefault(
                    code,
                    {"segment_count": 0, "probabilities": [], "sources": set()},
                )
                stats["segment_count"] += 1
                stats["probabilities"].append(float(segment_item.get("language_probability") or 0.0))
                stats["sources"].add(segment_item.get("language_source"))

            script_codes = {
                code for code, stats in segment_stats.items()
                if "text_script" in stats["sources"]
            }
            qualifying_codes = {
                code for code, stats in segment_stats.items()
                if stats["segment_count"] >= 2 or code in script_codes
            }
            if len(qualifying_codes) >= 2:
                mixed_language = True
                selected_language = None
            elif not selected_language and len(qualifying_codes) == 1:
                selected_language = next(iter(qualifying_codes))

            window_stats: dict[str, list[float]] = {}
            for window in language_windows:
                if float(window.get("probability", 0.0)) >= 0.54 and float(window.get("margin", 0.0)) >= 0.08:
                    code = str(window.get("language") or "")
                    if code and code != "unknown":
                        window_stats.setdefault(code, []).append(float(window["probability"]))

            summary_codes = set(window_stats) | set(segment_stats)
            detected_languages = []
            for code in sorted(
                summary_codes,
                key=lambda item: (
                    int(segment_stats.get(item, {}).get("segment_count", 0)),
                    len(window_stats.get(item, [])),
                ),
                reverse=True,
            ):
                window_probabilities = window_stats.get(code, [])
                segment_probabilities = segment_stats.get(code, {}).get("probabilities", [])
                probabilities = window_probabilities or segment_probabilities
                sources = segment_stats.get(code, {}).get("sources", set())
                detected_languages.append({
                    "code": code,
                    "windows": len(window_probabilities),
                    "average_probability": round(
                        sum(probabilities) / len(probabilities) if probabilities else 0.0,
                        4,
                    ),
                    "segment_count": int(segment_stats.get(code, {}).get("segment_count", 0)),
                    "source": "text_script" if sources == {"text_script"} else "audio",
                })
        else:
            for language_item in detected_languages:
                language_item["segment_count"] = sum(
                    1 for segment_item in segments
                    if segment_item.get("language") == language_item["code"]
                )

        info_language = str(info.language or "unknown")
        if mixed_language:
            final_mode = "mixed"
            final_language = "mixed"
            confidence = 0.0
        elif manual_language:
            final_mode = "manual"
            final_language = selected_language or info_language
            confidence = 1.0
        elif selected_language:
            final_mode = "single"
            final_language = selected_language
            selected_scores = language_votes.get(selected_language, [])
            if selected_scores:
                confidence = sum(selected_scores) / len(selected_scores)
            else:
                line_scores = [
                    float(item.get("language_probability") or 0.0)
                    for item in segments if item.get("language") == selected_language
                ]
                confidence = sum(line_scores) / len(line_scores) if line_scores else 0.0
        else:
            final_mode = "uncertain"
            # Do not present Whisper's first-window guess as the language of the whole song.
            final_language = "unknown"
            confidence = float(info.language_probability or 0.0)
        result = {
            "filename": Path(filename).name,
            "language": final_language,
            "language_probability": round(float(confidence), 4),
            "detected_languages": detected_languages,
            "language_mode": final_mode,
            "initial_language": info_language,
            "language_samples": language_windows,
            "duration": round(info_duration, 3),
            "segments": segments,
            "word_timing_coverage": {
                "timestamped_segments": sum(1 for item in segments if item.get("words")),
                "total_segments": len(segments),
                "timestamped_words": sum(len(item.get("words") or []) for item in segments),
                "method": "faster_whisper_word_timestamps",
            },
            "text": " ".join(item["text"] for item in segments).strip(),
            "model": MODEL_NAME,
            "task": task,
            "mode": mode,
        }
        update_job(job_id, status="completed", stage="completed", progress=100, message="Analiz tamamlandı. Dil özeti ve söz zamanları hazır.", result=result)
    except Exception as exc:
        logger.exception("Transcription job %s failed", job_id)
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

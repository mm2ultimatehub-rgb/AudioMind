import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.main import app

client = TestClient(app)


def test_health_does_not_load_model():
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["service"] == "AudioMind API"
    assert payload["model_loaded"] is False


def test_rejects_unsupported_file_extension():
    response = client.post(
        "/api/transcribe",
        files={"file": ("notes.txt", b"not audio", "text/plain")},
    )
    assert response.status_code == 415


def test_rejects_invalid_task_before_model_load():
    response = client.post(
        "/api/transcribe",
        data={"task": "summarize"},
        files={"file": ("voice.mp3", b"placeholder audio bytes", "audio/mpeg")},
    )
    assert response.status_code == 400
    assert "task" in response.json()["detail"]


def test_rejects_invalid_mode_before_model_load():
    response = client.post(
        "/api/transcribe",
        data={"mode": "podcast"},
        files={"file": ("voice.mp3", b"placeholder audio bytes", "audio/mpeg")},
    )
    assert response.status_code == 400
    assert "mode" in response.json()["detail"]


def test_rejects_empty_audio_before_model_load():
    response = client.post(
        "/api/transcribe",
        files={"file": ("empty.mp3", b"", "audio/mpeg")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()



def test_languages_endpoint_exposes_full_whisper_language_catalog():
    response = client.get("/api/languages")
    assert response.status_code == 200
    payload = response.json()
    codes = {item["code"] for item in payload}
    assert len(codes) >= 90
    assert {"en", "tr", "az", "ru", "ko", "zh", "yue"}.issubset(codes)

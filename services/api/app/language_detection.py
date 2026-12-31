from __future__ import annotations

import math
from typing import Any

CYRILLIC_CODES = {"ru", "uk", "bg", "mk", "sr", "be", "kk", "ky", "tg", "tt", "ba", "mn"}


def detect_script_language(text: str, audio_language: str | None = None) -> tuple[str, float] | None:
    """Use Unicode script only when it uniquely identifies a language.

    Scripts shared by many languages (Latin, Arabic, Devanagari, Cyrillic,
    Han, Bengali) are disambiguated by the acoustic model instead of guessing.
    """
    value = str(text or "")
    letters = [char for char in value if char.isalpha()]
    if not letters:
        return None

    total = len(letters)

    def count_ranges(*ranges: tuple[int, int]) -> int:
        return sum(
            1 for char in letters
            if any(start <= ord(char) <= end for start, end in ranges)
        )

    hangul = count_ranges((0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7AF))
    kana = count_ranges((0x3040, 0x30FF), (0x31F0, 0x31FF))
    cyrillic = count_ranges((0x0400, 0x052F))
    arabic = count_ranges((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))
    devanagari = count_ranges((0x0900, 0x097F))
    thai = count_ranges((0x0E00, 0x0E7F))
    greek = count_ranges((0x0370, 0x03FF))
    hebrew = count_ranges((0x0590, 0x05FF))
    han = count_ranges((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF))
    armenian = count_ranges((0x0530, 0x058F))
    georgian = count_ranges((0x10A0, 0x10FF), (0x2D00, 0x2D2F))
    ethiopic = count_ranges((0x1200, 0x137F))
    lao = count_ranges((0x0E80, 0x0EFF))
    myanmar = count_ranges((0x1000, 0x109F), (0xA9E0, 0xA9FF), (0xAA60, 0xAA7F))
    khmer = count_ranges((0x1780, 0x17FF))
    tibetan = count_ranges((0x0F00, 0x0FFF))
    mongolian = count_ranges((0x1800, 0x18AF))
    gurmukhi = count_ranges((0x0A00, 0x0A7F))
    gujarati = count_ranges((0x0A80, 0x0AFF))
    tamil = count_ranges((0x0B80, 0x0BFF))
    telugu = count_ranges((0x0C00, 0x0C7F))
    kannada = count_ranges((0x0C80, 0x0CFF))
    malayalam = count_ranges((0x0D00, 0x0D7F))
    sinhala = count_ranges((0x0D80, 0x0DFF))

    if hangul / total >= 0.12:
        return "ko", 0.98
    if kana / total >= 0.10:
        return "ja", 0.98
    if greek / total >= 0.25:
        return "el", 0.97
    if hebrew / total >= 0.25:
        return "he", 0.97
    if thai / total >= 0.20:
        return "th", 0.96
    if armenian / total >= 0.25:
        return "hy", 0.96
    if georgian / total >= 0.25:
        return "ka", 0.96
    if ethiopic / total >= 0.25:
        return "am", 0.95
    if lao / total >= 0.20:
        return "lo", 0.95
    if myanmar / total >= 0.20:
        return "my", 0.95
    if khmer / total >= 0.20:
        return "km", 0.95
    if tibetan / total >= 0.20:
        return "bo", 0.95
    if mongolian / total >= 0.20:
        return "mn", 0.95
    if gurmukhi / total >= 0.20:
        return "pa", 0.95
    if gujarati / total >= 0.20:
        return "gu", 0.95
    if tamil / total >= 0.20:
        return "ta", 0.95
    if telugu / total >= 0.20:
        return "te", 0.95
    if kannada / total >= 0.20:
        return "kn", 0.95
    if malayalam / total >= 0.20:
        return "ml", 0.95
    if sinhala / total >= 0.20:
        return "si", 0.95

    lowered = value.lower()
    if cyrillic / total >= 0.20:
        if any(char in lowered for char in "іїєґ"):
            return "uk", 0.96
        if "ў" in lowered:
            return "be", 0.96
        if any(char in lowered for char in "љњћђџ"):
            return "sr", 0.95
        if any(char in lowered for char in "ѓќѕ"):
            return "mk", 0.95
        if audio_language in CYRILLIC_CODES:
            return audio_language, 0.88
        return None

    if arabic / total >= 0.20:
        if audio_language in {"ar", "fa", "ur", "ps", "sd"}:
            return audio_language, 0.86
        return None

    if devanagari / total >= 0.20:
        if audio_language in {"hi", "mr", "ne", "sa"}:
            return audio_language, 0.86
        return None

    if han / total >= 0.25 and audio_language in {"zh", "ja", "yue"}:
        return audio_language, 0.85

    if count_ranges((0x0980, 0x09FF)) / total >= 0.20 and audio_language in {"bn", "as"}:
        return audio_language, 0.86

    return None


def build_language_sample_starts(
    duration_seconds: float,
    sample_seconds: float = 12.0,
    target_spacing_seconds: float = 45.0,
    max_windows: int = 20,
) -> list[float]:
    """Return evenly distributed sample starts with a bounded inference budget."""
    duration = max(0.0, float(duration_seconds))
    sample_length = min(max(0.1, float(sample_seconds)), duration)
    if duration <= 0:
        return []
    if duration <= sample_length * 1.5:
        return [0.0]

    spacing = max(10.0, float(target_spacing_seconds))
    limit = max(1, int(max_windows))
    count = min(limit, max(3, int(math.ceil(duration / spacing))))
    span = max(0.0, duration - sample_length)
    if count == 1:
        return [0.0]
    return sorted({round(span * index / (count - 1), 2) for index in range(count)})


def detect_script_language(text: str, audio_language: str | None = None) -> tuple[str, float] | None:
    """Identify scripts that are distinctive enough to label without another model call."""
    value = str(text or "")
    letters = [char for char in value if char.isalpha()]
    if not letters:
        return None

    total = len(letters)

    def count_range(start: int, end: int) -> int:
        return sum(start <= ord(char) <= end for char in letters)

    hangul = count_range(0x1100, 0x11FF) + count_range(0x3130, 0x318F) + count_range(0xAC00, 0xD7AF)
    kana = count_range(0x3040, 0x30FF) + count_range(0x31F0, 0x31FF)
    cyrillic = count_range(0x0400, 0x052F)
    arabic = count_range(0x0600, 0x06FF) + count_range(0x0750, 0x077F) + count_range(0x08A0, 0x08FF)
    devanagari = count_range(0x0900, 0x097F)
    thai = count_range(0x0E00, 0x0E7F)
    greek = count_range(0x0370, 0x03FF)
    hebrew = count_range(0x0590, 0x05FF)
    han = count_range(0x3400, 0x4DBF) + count_range(0x4E00, 0x9FFF) + count_range(0xF900, 0xFAFF)

    if hangul / total >= 0.12:
        return "ko", 0.98
    if kana / total >= 0.10:
        return "ja", 0.98
    if greek / total >= 0.25:
        return "el", 0.97
    if hebrew / total >= 0.25:
        return "he", 0.97
    if thai / total >= 0.20:
        return "th", 0.96

    lowered = value.lower()
    if cyrillic / total >= 0.20:
        if any(char in lowered for char in "іїєґ"):
            return "uk", 0.96
        if "ў" in lowered:
            return "be", 0.96
        if any(char in lowered for char in "љњћђџ"):
            return "sr", 0.95
        if any(char in lowered for char in "ѓќѕ"):
            return "mk", 0.95
        if audio_language in CYRILLIC_CODES:
            return audio_language, 0.88
        words = set(re.findall(r"[^\W\d_]+", lowered, flags=re.UNICODE))
        if words.intersection(RUSSIAN_WORD_MARKERS) or any(char in lowered for char in "ёыэ"):
            return "ru", 0.91
        return None

    if arabic / total >= 0.20:
        if audio_language in {"ar", "fa", "ur"}:
            return audio_language, 0.86
        return None

    if devanagari / total >= 0.20:
        if audio_language in {"hi", "mr", "ne"}:
            return audio_language, 0.86
        return None

    if han / total >= 0.25 and audio_language in {"zh", "ja"}:
        return audio_language, 0.85

    return None


def language_at_time(
    midpoint: float,
    windows: list[dict[str, Any]],
    confidence_threshold: float = 0.54,
    margin_threshold: float = 0.08,
) -> dict[str, Any] | None:
    """Choose a nearby high-confidence acoustic window, avoiding uncertain boundaries."""
    if not windows:
        return None

    ordered = sorted(
        windows,
        key=lambda item: (float(item.get("start", 0)) + float(item.get("end", 0))) / 2,
    )
    centers = [
        (float(item.get("start", 0)) + float(item.get("end", 0))) / 2
        for item in ordered
    ]
    nearest_index = min(range(len(ordered)), key=lambda index: abs(centers[index] - midpoint))
    nearest = ordered[nearest_index]
    distance = abs(centers[nearest_index] - midpoint)
    coverage = max(0.0, float(nearest.get("coverage_radius", 18.0)))
    if distance > coverage:
        return None

    probability = float(nearest.get("probability", 0.0))
    margin = float(nearest.get("margin", 0.0))
    if margin <= 0:
        alternatives = nearest.get("alternatives") or []
        if len(alternatives) >= 2:
            margin = float(alternatives[0].get("probability", 0.0)) - float(alternatives[1].get("probability", 0.0))
        elif probability >= 0.75:
            margin = probability
    if probability < confidence_threshold or margin < margin_threshold:
        return None

    before = [index for index, center in enumerate(centers) if center <= midpoint]
    after = [index for index, center in enumerate(centers) if center >= midpoint]
    if before and after:
        left_index, right_index = before[-1], after[0]
        if left_index != right_index:
            left_code = ordered[left_index].get("language")
            right_code = ordered[right_index].get("language")
            boundary = (centers[left_index] + centers[right_index]) / 2
            if left_code and right_code and left_code != right_code and abs(midpoint - boundary) <= 4.0:
                return None

    code = str(nearest.get("language") or "")
    if not code or code == "unknown":
        return None
    return {"code": code, "probability": probability, "source": "segment_audio"}


def classify_segment_language(
    text: str,
    midpoint: float,
    windows: list[dict[str, Any]],
) -> tuple[str | None, float, str | None]:
    """Combine cheap script evidence with nearby acoustic evidence."""
    audio_guess = language_at_time(midpoint, windows)
    script_guess = detect_script_language(
        text,
        audio_language=audio_guess["code"] if audio_guess else None,
    )
    if script_guess:
        return script_guess[0], script_guess[1], "text_script"
    if audio_guess:
        return audio_guess["code"], float(audio_guess["probability"]), "segment_audio"
    return None, 0.0, None


def build_transcription_clip_timestamps(
    duration_seconds: float,
    max_clip_seconds: float = 30.0,
) -> list[dict[str, float]]:
    """Split a full recording into contiguous, balanced clips no longer than 30s.

    Balanced sizing avoids a tiny final clip that could produce unreliable
    language detection. Timestamps are seconds, as expected by Faster-Whisper.
    """
    duration = max(0.0, float(duration_seconds))
    maximum = max(1.0, float(max_clip_seconds))
    if duration <= 0:
        return []

    clip_count = max(1, int(math.ceil(duration / maximum)))
    clip_size = duration / clip_count
    clips: list[dict[str, float]] = []
    for index in range(clip_count):
        start = index * clip_size
        end = duration if index == clip_count - 1 else (index + 1) * clip_size
        clips.append({"start": round(start, 3), "end": round(end, 3)})
    return clips



def normalize_word_timestamps(
    words: Any,
    duration: float,
) -> list[dict[str, Any]]:
    """Keep valid model word timings inside the recording and in chronological order.

    Missing timestamps are deliberately not fabricated from line duration: a
    segment without word alignment stays segment-only instead of looking precise.
    """
    total_duration = max(0.0, float(duration))
    normalized: list[dict[str, Any]] = []
    previous_start = 0.0

    for word in words or []:
        text = str(getattr(word, "word", "") or "").strip()
        if not text:
            continue
        try:
            start = float(getattr(word, "start"))
            end = float(getattr(word, "end"))
            probability = float(getattr(word, "probability", 0.0) or 0.0)
        except (TypeError, ValueError, AttributeError):
            continue
        if not math.isfinite(start) or not math.isfinite(end):
            continue

        start = min(total_duration, max(0.0, start))
        end = min(total_duration, max(start, end))
        start = max(previous_start, start)
        if end <= start:
            continue

        normalized.append({
            "text": text,
            "start": round(start, 3),
            "end": round(end, 3),
            "probability": round(min(1.0, max(0.0, probability)), 4),
        })
        previous_start = start

    return normalized

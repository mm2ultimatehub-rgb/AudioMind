from app.groq_client import group_word_timestamps, normalize_language


def test_normalize_groq_language_names():
    assert normalize_language("English") == "en"
    assert normalize_language("Turkish") == "tr"
    assert normalize_language("Azerbaijani") == "az"
    assert normalize_language("Russian") == "ru"
    assert normalize_language("Korean") == "ko"


def test_group_word_timestamps_splits_lines_and_preserves_times():
    words = [
        {"text": " Hello", "start": 0.1, "end": 0.4},
        {"text": " world.", "start": 0.41, "end": 0.8},
        {"text": " Again", "start": 2.0, "end": 2.4},
    ]
    lines = group_word_timestamps(words, "en")
    assert len(lines) == 2
    assert lines[0]["text"] == "Hello world."
    assert lines[0]["words"][0]["start"] == 0.1
    assert lines[1]["start"] == 2.0
    assert lines[0]["language_source"] == "groq_whisper"


def test_group_word_timestamps_does_not_add_spaces_to_cjk():
    words = [
        {"text": "你", "start": 0.0, "end": 0.2},
        {"text": "好", "start": 0.2, "end": 0.4},
    ]
    assert group_word_timestamps(words, "zh")[0]["text"] == "你好"

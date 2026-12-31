from types import SimpleNamespace

from app.main import group_timestamps, language_code, timestamp_item


def test_language_names_and_aliases():
    assert language_code("Turkish") == "tr"
    assert language_code("English") == "en"
    assert language_code("Russian") == "ru"
    assert language_code("Korean") == "ko"
    assert language_code("Cantonese (Hong Kong accent)") == "yue"


def test_timestamp_item_applies_chunk_offset():
    item = SimpleNamespace(text="hello", start_time=1.25, end_time=1.8)
    normalized = timestamp_item(item, offset=24.0, chunk_duration=24.0)
    assert normalized == {"text": "hello", "start": 25.25, "end": 25.8}


def test_timestamp_item_rejects_invalid_intervals():
    item = SimpleNamespace(text="broken", start_time=2.0, end_time=1.0)
    assert timestamp_item(item, offset=0.0, chunk_duration=5.0) is None


def test_group_timestamps_splits_on_long_pause_and_preserves_words():
    items = [
        {"text": "Hello", "start": 0.1, "end": 0.4},
        {"text": "world.", "start": 0.42, "end": 0.8},
        {"text": "Again", "start": 2.0, "end": 2.4},
    ]
    segments = group_timestamps(items, language="en", first_id=7)
    assert len(segments) == 2
    assert segments[0]["id"] == 7
    assert segments[0]["text"] == "Hello world."
    assert len(segments[0]["words"]) == 2
    assert segments[1]["start"] == 2.0


def test_group_timestamps_does_not_add_spaces_between_cjk_characters():
    items = [
        {"text": "你", "start": 0.0, "end": 0.2},
        {"text": "好", "start": 0.2, "end": 0.4},
    ]
    segments = group_timestamps(items, language="zh", first_id=0)
    assert segments[0]["text"] == "你好"

import unittest

from app.language_detection import (
    build_language_sample_starts,
    build_transcription_clip_timestamps,
    classify_segment_language,
    detect_script_language,
    language_at_time,
    normalize_word_timestamps,
)


class LanguageDetectionTests(unittest.TestCase):
    def test_faster_whisper_batch_pipeline_api_is_available(self):
        from inspect import signature
        from faster_whisper import BatchedInferencePipeline

        parameters = signature(BatchedInferencePipeline.transcribe).parameters
        self.assertIn("multilingual", parameters)
        self.assertIn("clip_timestamps", parameters)
        self.assertIn("batch_size", parameters)

    def test_word_timestamps_are_clamped_and_kept_in_order(self):
        from types import SimpleNamespace

        words = [
            SimpleNamespace(word=" first", start=-0.4, end=0.5, probability=1.2),
            SimpleNamespace(word=" second", start=0.4, end=1.1, probability=0.8),
            SimpleNamespace(word=" invalid", start=3.0, end=3.0, probability=0.7),
        ]
        normalized = normalize_word_timestamps(words, duration=2.0)
        self.assertEqual([item["text"] for item in normalized], ["first", "second"])
        self.assertEqual(normalized[0]["start"], 0.0)
        self.assertEqual(normalized[0]["probability"], 1.0)
        self.assertGreaterEqual(normalized[1]["start"], normalized[0]["start"])
        self.assertLessEqual(normalized[-1]["end"], 2.0)

    def test_missing_word_timestamps_are_not_synthesized(self):
        self.assertEqual(normalize_word_timestamps([], duration=42.0), [])

    def test_short_audio_uses_one_sample(self):
        self.assertEqual(build_language_sample_starts(12.0), [0.0])

    def test_long_audio_samples_cover_start_and_end_with_budget(self):
        starts = build_language_sample_starts(480.0)
        self.assertLessEqual(len(starts), 20)
        self.assertGreaterEqual(len(starts), 10)
        self.assertEqual(starts[0], 0.0)
        self.assertAlmostEqual(starts[-1], 468.0, places=1)
        self.assertEqual(starts, sorted(starts))

    def test_transcription_clips_cover_recording_without_gaps(self):
        clips = build_transcription_clip_timestamps(91.0)
        self.assertEqual(clips[0]["start"], 0.0)
        self.assertEqual(clips[-1]["end"], 91.0)
        self.assertTrue(all(clip["end"] - clip["start"] <= 30.0 for clip in clips))
        for previous, current in zip(clips, clips[1:]):
            self.assertAlmostEqual(previous["end"], current["start"], places=3)

    def test_transcription_clips_do_not_create_tiny_tail(self):
        clips = build_transcription_clip_timestamps(31.0)
        self.assertEqual(len(clips), 2)
        self.assertGreaterEqual(clips[-1]["end"] - clips[-1]["start"], 10.0)

    def test_korean_hangul_is_detected_without_audio_inference(self):
        self.assertEqual(detect_script_language("사랑해 오늘도 너를"), ("ko", 0.98))

    def test_cyrillic_script_is_not_guessed_without_acoustic_evidence(self):
        self.assertIsNone(detect_script_language("Я люблю тебя"))

    def test_cyrillic_script_uses_acoustic_language_to_disambiguate(self):
        self.assertEqual(detect_script_language("Я люблю тебя", audio_language="ru"), ("ru", 0.88))

    def test_ukrainian_specific_letters_take_priority(self):
        self.assertEqual(detect_script_language("Я їду додому"), ("uk", 0.96))

    def test_unique_armenian_script_is_detected(self):
        self.assertEqual(detect_script_language("Ես սիրում եմ քեզ"), ("hy", 0.96))

    def test_unique_georgian_script_is_detected(self):
        self.assertEqual(detect_script_language("მე შენ მიყვარხარ"), ("ka", 0.96))

    def test_arabic_script_is_not_assigned_to_a_specific_language_without_audio(self):
        self.assertIsNone(detect_script_language("أحبك كثيراً"))

    def test_ambiguous_short_latin_line_is_not_guessed(self):
        self.assertIsNone(detect_script_language("oh oh yeah"))

    def test_low_margin_audio_window_is_rejected(self):
        windows = [{
            "start": 0, "end": 12, "language": "en",
            "probability": 0.58, "margin": 0.02, "coverage_radius": 20,
        }]
        self.assertIsNone(language_at_time(6, windows))

    def test_confident_audio_window_labels_latin_line(self):
        windows = [{
            "start": 0, "end": 12, "language": "en",
            "probability": 0.78, "margin": 0.42, "coverage_radius": 20,
        }]
        self.assertEqual(
            classify_segment_language("I miss you tonight", 6, windows),
            ("en", 0.78, "segment_audio"),
        )

    def test_korean_script_overrides_nearby_latin_audio_guess(self):
        windows = [{
            "start": 0, "end": 12, "language": "en",
            "probability": 0.82, "margin": 0.5, "coverage_radius": 20,
        }]
        self.assertEqual(
            classify_segment_language("네가 보고 싶어", 6, windows),
            ("ko", 0.98, "text_script"),
        )


if __name__ == "__main__":
    unittest.main()

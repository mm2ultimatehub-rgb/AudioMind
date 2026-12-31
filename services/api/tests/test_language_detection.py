import unittest

from app.language_detection import (
    build_language_sample_starts,
    classify_segment_language,
    detect_script_language,
    language_at_time,
)


class LanguageDetectionTests(unittest.TestCase):
    def test_short_audio_uses_one_sample(self):
        self.assertEqual(build_language_sample_starts(12.0), [0.0])

    def test_long_audio_samples_cover_start_and_end_with_budget(self):
        starts = build_language_sample_starts(480.0)
        self.assertLessEqual(len(starts), 20)
        self.assertGreaterEqual(len(starts), 10)
        self.assertEqual(starts[0], 0.0)
        self.assertAlmostEqual(starts[-1], 468.0, places=1)
        self.assertEqual(starts, sorted(starts))

    def test_korean_hangul_is_detected_without_audio_inference(self):
        self.assertEqual(detect_script_language("사랑해 오늘도 너를"), ("ko", 0.98))

    def test_russian_lyrics_are_detected_from_script_and_words(self):
        self.assertEqual(detect_script_language("Я люблю тебя"), ("ru", 0.91))

    def test_ukrainian_specific_letters_take_priority(self):
        self.assertEqual(detect_script_language("Я їду додому"), ("uk", 0.96))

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

"""Offline tests for the English-first African AI Stories TTS adapter."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts.english_story_audio import (
    DEFAULT_API_URL,
    DEFAULT_MODEL,
    DEFAULT_VOICE,
    EnglishTtsError,
    generate_english_tts,
)


class EnglishTtsTests(unittest.TestCase):
    def test_posts_expected_payload_and_writes_mp3(self):
        audio = b"ID3" + b"x" * 200
        response = Mock(
            ok=True,
            headers={"Content-Type": "audio/mpeg"},
            content=audio,
        )
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "english.mp3"
            with patch(
                "scripts.english_story_audio.requests.post", return_value=response
            ) as post:
                result = generate_english_tts(
                    "  The last rain is coming.  ",
                    target,
                    api_key="test-secret",
                )
            self.assertEqual(result.read_bytes(), audio)
            args, kwargs = post.call_args
            self.assertEqual(args[0], DEFAULT_API_URL)
            self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-secret")
            self.assertEqual(kwargs["json"]["model"], DEFAULT_MODEL)
            self.assertEqual(kwargs["json"]["voice"], DEFAULT_VOICE)
            self.assertEqual(kwargs["json"]["input"], "The last rain is coming.")
            self.assertEqual(kwargs["json"]["response_format"], "mp3")

    def test_empty_text_rejected_before_network(self):
        with patch("scripts.english_story_audio.requests.post") as post:
            with self.assertRaises(ValueError):
                generate_english_tts("  ", Path("unused.mp3"), api_key="secret")
            post.assert_not_called()

    def test_missing_key_rejected_before_network(self):
        with patch("scripts.english_story_audio.requests.post") as post:
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                generate_english_tts("Hello world.", Path("unused.mp3"), api_key="")
            post.assert_not_called()

    def test_too_long_text_rejected_before_network(self):
        with patch("scripts.english_story_audio.requests.post") as post:
            with self.assertRaisesRegex(ValueError, "4096"):
                generate_english_tts("a" * 4097, Path("unused.mp3"), api_key="secret")
            post.assert_not_called()

    def test_provider_error_is_reported_without_writing_file(self):
        response = Mock(ok=False, status_code=401, text="invalid API key")
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "english.mp3"
            with patch(
                "scripts.english_story_audio.requests.post", return_value=response
            ):
                with self.assertRaisesRegex(EnglishTtsError, "HTTP 401"):
                    generate_english_tts("Hello.", target, api_key="secret")
            self.assertFalse(target.exists())

    def test_non_audio_response_is_rejected(self):
        response = Mock(
            ok=True,
            headers={"Content-Type": "application/json"},
            content=b'{"error":"not audio"}',
        )
        with tempfile.TemporaryDirectory() as temp:
            with patch(
                "scripts.english_story_audio.requests.post", return_value=response
            ):
                with self.assertRaisesRegex(EnglishTtsError, "not audio"):
                    generate_english_tts(
                        "Hello.", Path(temp) / "english.mp3", api_key="secret"
                    )

    def test_timeout_must_be_positive(self):
        with patch("scripts.english_story_audio.requests.post") as post:
            with self.assertRaisesRegex(ValueError, "positive"):
                generate_english_tts(
                    "Hello.", Path("unused.mp3"), api_key="secret", timeout_seconds=0
                )
            post.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)

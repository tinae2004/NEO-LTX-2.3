"""Offline tests for the local Kokoro English TTS adapter."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.english_story_audio import (
    DEFAULT_VOICE,
    DEFAULT_MODEL_URL,
    DEFAULT_VOICES_URL,
    generate_english_tts,
)


class EnglishTtsTests(unittest.TestCase):
    def _fake_dependencies(self):
        calls = {}

        class FakeKokoro:
            def __init__(self, model_path, voices_path):
                calls["model_path"] = model_path
                calls["voices_path"] = voices_path

            def create(self, text, *, voice, speed, lang):
                calls["create"] = {
                    "text": text, "voice": voice, "speed": speed, "lang": lang
                }
                return [0.1, -0.1, 0.05, -0.05], 24000

        kokoro_module = types.ModuleType("kokoro_onnx")
        kokoro_module.Kokoro = FakeKokoro
        soundfile_module = types.ModuleType("soundfile")

        def fake_write(path, samples, sample_rate, subtype):
            calls["write"] = {
                "path": path, "samples": samples,
                "sample_rate": sample_rate, "subtype": subtype
            }
            Path(path).write_bytes(b"RIFF" + b"x" * 80)

        soundfile_module.write = fake_write
        return calls, kokoro_module, soundfile_module

    def test_generates_wav_without_any_api_key(self):
        calls, kokoro_module, soundfile_module = self._fake_dependencies()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "model.onnx"
            voices = root / "voices.bin"
            model.write_bytes(b"model")
            voices.write_bytes(b"voices")
            target = root / "english.wav"
            with patch.dict(sys.modules, {
                "kokoro_onnx": kokoro_module,
                "soundfile": soundfile_module,
            }):
                result = generate_english_tts(
                    "  The last rain is coming.  ",
                    target,
                    model_path=model,
                    voices_path=voices,
                )

            self.assertEqual(result, target)
            self.assertTrue(target.is_file())
            self.assertEqual(calls["create"]["text"], "The last rain is coming.")
            self.assertEqual(calls["create"]["voice"], DEFAULT_VOICE)
            self.assertEqual(calls["create"]["lang"], "en-us")
            self.assertEqual(calls["create"]["speed"], 1.0)
            self.assertEqual(calls["write"]["sample_rate"], 24000)
            self.assertEqual(calls["write"]["subtype"], "PCM_16")

    def test_downloads_model_assets_only_when_missing(self):
        calls, kokoro_module, soundfile_module = self._fake_dependencies()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "cache" / "kokoro.onnx"
            voices = root / "cache" / "voices.bin"

            def fake_download(url, target, timeout):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"downloaded model asset")
                calls.setdefault("downloads", []).append((url, timeout))
                return target

            with patch(
                "scripts.english_story_audio._download_asset",
                side_effect=fake_download,
            ) as downloader, patch.dict(sys.modules, {
                "kokoro_onnx": kokoro_module,
                "soundfile": soundfile_module,
            }):
                generate_english_tts(
                    "A new story begins.",
                    root / "result.wav",
                    model_path=model,
                    voices_path=voices,
                )

            self.assertEqual(downloader.call_count, 2)
            self.assertEqual(calls["downloads"][0][0], DEFAULT_MODEL_URL)
            self.assertEqual(calls["downloads"][1][0], DEFAULT_VOICES_URL)

    def test_empty_text_is_rejected_before_download_or_import(self):
        with patch("scripts.english_story_audio._download_asset") as download:
            with self.assertRaisesRegex(ValueError, "cannot be empty"):
                generate_english_tts("  ", Path("unused.wav"))
            download.assert_not_called()

    def test_invalid_speed_is_rejected_before_download(self):
        with patch("scripts.english_story_audio._download_asset") as download:
            with self.assertRaisesRegex(ValueError, "Speed"):
                generate_english_tts("Hello.", Path("unused.wav"), speed=0)
            download.assert_not_called()

    def test_mp3_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "model.onnx"
            voices = root / "voices.bin"
            model.write_bytes(b"model")
            voices.write_bytes(b"voices")
            with self.assertRaisesRegex(ValueError, r"\.wav"):
                generate_english_tts(
                    "Hello.",
                    root / "english.mp3",
                    model_path=model,
                    voices_path=voices,
                )

    def test_narration_length_limit_is_enforced(self):
        with patch("scripts.english_story_audio._download_asset") as download:
            with self.assertRaisesRegex(ValueError, "12000"):
                generate_english_tts("a" * 12001, Path("unused.wav"))
            download.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)

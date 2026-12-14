"""Offline tests for the African AI Stories Shona audio adapter."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from scripts.african_story_audio import (
    DEFAULT_TTS_BASE_URL, PipelineError, build_musetalk_command,
    build_musetalk_config, generate_shona_tts, yaml_quote,
)

class ShonaTtsTests(unittest.TestCase):
    def test_tts_posts_expected_payload_and_writes_wav(self):
        response = Mock(ok=True, headers={"Content-Type": "audio/wav"},
                        content=b"RIFF" + b"x" * 60)
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "voice.wav"
            with patch("scripts.african_story_audio.requests.post", return_value=response) as post:
                result = generate_shona_tts(
                    "  Mhoroi, makadii henyu.  ", target, api_key="test-secret",
                    voice="rufaro", seed="42",
                )
            self.assertEqual(result.read_bytes(), response.content)
            args, kwargs = post.call_args
            self.assertEqual(args[0], DEFAULT_TTS_BASE_URL + "/tts")
            self.assertEqual(kwargs["json"], {
                "text": "Mhoroi, makadii henyu.", "voice": "rufaro",
                "format": "wav", "prepare": True, "seed": "42",
            })
            self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-secret")

    def test_empty_text_rejected_before_network(self):
        with patch("scripts.african_story_audio.requests.post") as post:
            with self.assertRaises(ValueError):
                generate_shona_tts(" ", Path("unused.wav"), api_key="secret")
            post.assert_not_called()

    def test_missing_key_rejected_before_network(self):
        with patch("scripts.african_story_audio.requests.post") as post:
            with self.assertRaises(ValueError):
                generate_shona_tts("Mhoro", Path("unused.wav"), api_key="")
            post.assert_not_called()

    def test_provider_error_is_reported_without_writing_file(self):
        response = Mock(ok=False, status_code=402, text="quota exceeded")
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "voice.wav"
            with patch("scripts.african_story_audio.requests.post", return_value=response):
                with self.assertRaisesRegex(PipelineError, "HTTP 402"):
                    generate_shona_tts("Mhoro", target, api_key="secret")
            self.assertFalse(target.exists())

    def test_non_audio_provider_response_is_rejected(self):
        response = Mock(ok=True, headers={"Content-Type": "application/json"},
                        content=b'{"error":"not audio"}')
        with tempfile.TemporaryDirectory() as temp:
            with patch("scripts.african_story_audio.requests.post", return_value=response):
                with self.assertRaisesRegex(PipelineError, "not WAV/audio"):
                    generate_shona_tts("Mhoro", Path(temp) / "voice.wav", api_key="secret")

class MuseTalkAdapterTests(unittest.TestCase):
    def test_yaml_config_quotes_paths_and_keeps_task_shape(self):
        config = build_musetalk_config(
            Path("/tmp/a video.mp4"), Path("/tmp/shona.wav"), bbox_shift=-7
        )
        self.assertIn("task_0:", config)
        self.assertIn('video_path: "/tmp/a video.mp4"', config)
        self.assertIn('audio_path: "/tmp/shona.wav"', config)
        self.assertIn("bbox_shift: -7", config)

    def test_yaml_quote_escapes_quotes(self):
        self.assertEqual(yaml_quote('a "quoted" path'), '"a \\"quoted\\" path"')

    def test_command_uses_official_musetalk_15_entrypoint(self):
        command = build_musetalk_command(
            "/opt/musetalk/bin/python", Path("/tmp/inference.yaml"), Path("/tmp/results"),
            unet_model_path=Path("/models/musetalkV15/unet.pth"),
            unet_config=Path("/models/musetalkV15/musetalk.json"),
        )
        self.assertEqual(command[:3], ["/opt/musetalk/bin/python", "-m", "scripts.inference"])
        self.assertEqual(command[-1], "v15")
        self.assertIn("/models/musetalkV15/unet.pth", command)

    def test_existing_audio_requires_video_for_lipsync(self):
        from argparse import Namespace
        from scripts.african_story_audio import main
        with tempfile.TemporaryDirectory() as temp:
            audio = Path(temp) / "dialogue.wav"
            audio.write_bytes(b"RIFF" + b"x" * 50)
            args = Namespace(
                timeout=1800, audio=audio, text=None, video=None,
                output=Path(temp) / "output.mp4", voice="rufaro", seed=None,
                musetalk_dir=Path("."), musetalk_python="python",
                bbox_shift=-7, keep_workdir=False,
            )
            with patch("scripts.african_story_audio.parse_args", return_value=args):
                with self.assertRaisesRegex(SystemExit, "--video is required"):
                    main()

if __name__ == "__main__":
    unittest.main(verbosity=2)

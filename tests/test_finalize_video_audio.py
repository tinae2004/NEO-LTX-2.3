"""Offline checks for final MP4 video+audio muxing."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts.finalize_video_audio import mux


class FinalizeVideoAudioTests(unittest.TestCase):
    def test_mux_verifies_video_and_audio_streams(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video, audio, output = root/"raw.mp4", root/"voice.wav", root/"final.mp4"
            video.write_bytes(b"video")
            audio.write_bytes(b"RIFF" + b"x"*50)

            def fake_run(command, **kwargs):
                if command[0] == "ffmpeg":
                    Path(command[-1]).write_bytes(b"final-video-with-audio")
                    return type("Result", (), {"stdout": "", "stderr": ""})()
                return type("Result", (), {
                    "stdout": json.dumps({
                        "format": {"duration": "6.0", "size": "123"},
                        "streams": [
                            {"codec_type": "video", "codec_name": "h264", "duration": "6.0"},
                            {"codec_type": "audio", "codec_name": "aac", "duration": "6.0"},
                        ],
                    }),
                    "stderr": "",
                })()

            with patch("scripts.finalize_video_audio.shutil.which", return_value="/usr/bin/ffmpeg"), \
                 patch("scripts.finalize_video_audio.subprocess.run", side_effect=fake_run):
                result = mux(video, audio, output)

            self.assertTrue(output.is_file())
            self.assertEqual(result["status"], "verified")
            self.assertEqual(result["audio_method"], "Free Piper English TTS WAV muxed as AAC; no lip-sync claim")
            self.assertTrue(output.with_suffix(".validation.json").is_file())

    def test_missing_video_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root/"voice.wav"
            audio.write_bytes(b"RIFF" + b"x"*50)
            with self.assertRaises(FileNotFoundError):
                mux(root/"missing.mp4", audio, root/"final.mp4")


if __name__ == "__main__":
    unittest.main(verbosity=2)

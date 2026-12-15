"""Offline tests for the English TTS -> MuseTalk pipeline."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.english_story_pipeline import create_english_lipsynced_video


def write_wav(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF" + (36).to_bytes(4, "little") + b"WAVE" + b"x" * 80)
    return path


class EnglishStoryPipelineTests(unittest.TestCase):
    def test_text_creates_local_wav_then_calls_musetalk(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / "hunyuan.mp4"
            video.write_bytes(b"fake mp4")
            output = root / "final.mp4"
            captured = {}

            def fake_tts(text, target, **kwargs):
                captured["text"] = text
                captured["tts_kwargs"] = kwargs
                write_wav(target)
                return target

            def fake_musetalk(video_path, audio_path, output_path, **kwargs):
                captured["video"] = video_path
                captured["audio_exists_during_render"] = audio_path.is_file()
                captured["audio_header"] = audio_path.read_bytes()[:12]
                captured["musetalk_kwargs"] = kwargs
                output_path.write_bytes(b"final mp4")
                return output_path

            with patch(
                "scripts.english_story_pipeline.generate_english_tts",
                side_effect=fake_tts,
            ) as tts, patch(
                "scripts.english_story_pipeline.run_musetalk",
                side_effect=fake_musetalk,
            ) as lip_sync:
                result = create_english_lipsynced_video(
                    video,
                    output,
                    text="The village is waking.",
                    voice="af_heart",
                    speed=0.95,
                    musetalk_dir=root / "MuseTalk",
                    musetalk_python="/opt/musetalk/bin/python",
                    bbox_shift=-7,
                    timeout_seconds=600,
                )

            self.assertEqual(result, output.resolve())
            self.assertEqual(captured["text"], "The village is waking.")
            self.assertTrue(captured["audio_exists_during_render"])
            self.assertEqual(captured["audio_header"][:4], b"RIFF")
            self.assertEqual(captured["tts_kwargs"]["voice"], "af_heart")
            self.assertEqual(captured["tts_kwargs"]["speed"], 0.95)
            self.assertEqual(captured["musetalk_kwargs"]["python_executable"], "/opt/musetalk/bin/python")
            self.assertEqual(captured["musetalk_kwargs"]["timeout_seconds"], 600)
            self.assertFalse(tts.call_args.args[1].exists(), "temporary WAV should be cleaned")
            lip_sync.assert_called_once()

    def test_existing_wav_is_reused_and_never_deleted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / "hunyuan.mp4"
            video.write_bytes(b"fake mp4")
            audio = write_wav(root / "dialogue.wav")
            output = root / "final.mp4"

            def fake_musetalk(video_path, audio_path, output_path, **kwargs):
                output_path.write_bytes(b"mp4")
                return output_path

            with patch("scripts.english_story_pipeline.generate_english_tts") as tts, patch(
                "scripts.english_story_pipeline.run_musetalk",
                side_effect=fake_musetalk,
            ) as lip_sync:
                result = create_english_lipsynced_video(
                    video, output, audio_path=audio
                )

            self.assertEqual(result, output.resolve())
            tts.assert_not_called()
            self.assertTrue(audio.is_file())
            self.assertEqual(lip_sync.call_args.args[1], audio.resolve())

    def test_requires_exactly_one_audio_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / "hunyuan.mp4"
            video.write_bytes(b"fake mp4")
            with self.assertRaisesRegex(ValueError, "exactly one"):
                create_english_lipsynced_video(video, root / "out.mp4")
            with self.assertRaisesRegex(ValueError, "exactly one"):
                create_english_lipsynced_video(
                    video, root / "out.mp4", text="Hello", audio_path=root / "x.wav"
                )
            with self.assertRaisesRegex(ValueError, "exactly one"):
                create_english_lipsynced_video(video, root / "out.mp4", text="  ")

    def test_missing_video_rejected_before_tts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch("scripts.english_story_pipeline.generate_english_tts") as tts:
                with self.assertRaisesRegex(FileNotFoundError, "Input video"):
                    create_english_lipsynced_video(
                        root / "missing.mp4", root / "out.mp4", text="Hello"
                    )
                tts.assert_not_called()

    def test_non_wav_audio_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / "hunyuan.mp4"
            video.write_bytes(b"fake mp4")
            bad_audio = root / "not_audio.wav"
            bad_audio.write_bytes(b"not a wav file")
            with patch("scripts.english_story_pipeline.generate_english_tts") as tts, patch(
                "scripts.english_story_pipeline.run_musetalk"
            ) as lip_sync:
                with self.assertRaisesRegex(ValueError, "RIFF/WAVE"):
                    create_english_lipsynced_video(
                        video, root / "out.mp4", audio_path=bad_audio
                    )
                tts.assert_not_called()
                lip_sync.assert_not_called()

    def test_output_must_be_mp4(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / "hunyuan.mp4"
            video.write_bytes(b"fake mp4")
            with self.assertRaisesRegex(ValueError, r"\.mp4"):
                create_english_lipsynced_video(
                    video, root / "out.wav", text="Hello"
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)

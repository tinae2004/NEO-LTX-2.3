import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts.english_voice import generate

class EnglishVoiceTests(unittest.TestCase):
    def test_rejects_empty_text(self):
        with self.assertRaises(ValueError):
            generate("  ", Path("unused.wav"))

    def test_rejects_non_english_voice(self):
        with self.assertRaises(ValueError):
            generate("Hello", Path("unused.wav"), "rufaro")

    def test_calls_piper_and_validates_wav(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "voice.wav"
            def fake_run(command, **kwargs):
                output.write_bytes(b"RIFF" + b"\x00" * 80)
            with patch("scripts.english_voice.shutil.which", return_value="/usr/bin/piper"), patch(
                "scripts.english_voice.subprocess.run", side_effect=fake_run
            ) as run:
                result = generate("Hello there.", output)
            self.assertEqual(result, output.resolve())
            self.assertEqual(run.call_args.args[0][0], "/usr/bin/piper")
            self.assertIn("en_US-lessac-medium", run.call_args.args[0])

if __name__ == "__main__":
    unittest.main(verbosity=2)

from pathlib import Path

import pytest

from neo_video_gen.shona.tts import validate_tts_inputs


def test_validate_tts_inputs_accepts_existing_audio(tmp_path: Path) -> None:
    audio = tmp_path / "reference.wav"
    audio.write_bytes(b"fake audio")
    validate_tts_inputs(audio, "Mangwanani", "Mhoroi mose.")


def test_validate_tts_inputs_rejects_missing_audio(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        validate_tts_inputs(tmp_path / "missing.wav", "Mangwanani", "Mhoroi.")


def test_validate_tts_inputs_rejects_empty_transcript(tmp_path: Path) -> None:
    audio = tmp_path / "reference.wav"
    audio.write_bytes(b"fake audio")
    with pytest.raises(ValueError, match="exact transcript"):
        validate_tts_inputs(audio, " ", "Mhoroi.")


def test_validate_tts_inputs_rejects_long_requests(tmp_path: Path) -> None:
    audio = tmp_path / "reference.wav"
    audio.write_bytes(b"fake audio")
    with pytest.raises(ValueError, match="2,000 characters"):
        validate_tts_inputs(audio, "Mangwanani", "a" * 2001)

"""Run one Shona F5-TTS inference request in a CI runner.

The reference audio is downloaded from a private Hugging Face dataset by the
workflow. Never commit personal voice recordings to this public repository.
"""
from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import hf_hub_download

from neo_video_gen.shona.tts import generate_shona_audio


def main() -> None:
    token = os.environ["HF_TOKEN"]
    repo_id = os.environ["HF_DATASET_REPO"]
    filename = os.environ["AUDIO_FILENAME"]
    reference_text = os.environ["REFERENCE_TEXT"]
    target_text = os.environ["TARGET_TEXT"]

    reference_audio = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=filename,
        token=token,
    )
    output = generate_shona_audio(
        reference_audio=reference_audio,
        reference_text=reference_text,
        target_text=target_text,
    )

    destination = Path("shona-output/narration.wav")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(Path(output).read_bytes())
    print(f"Generated {destination} ({destination.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

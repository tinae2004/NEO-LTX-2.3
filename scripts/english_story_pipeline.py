#!/usr/bin/env python3
"""English-first African AI Stories pipeline: Kokoro TTS -> MuseTalk -> MP4."""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

from scripts.african_story_audio import PipelineError, run_musetalk
from scripts.english_story_audio import (
    DEFAULT_SPEED,
    DEFAULT_VOICE,
    EnglishTtsError,
    generate_english_tts,
)


def _validate_wav(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"English WAV audio does not exist: {resolved}")
    with resolved.open("rb") as audio_file:
        header = audio_file.read(12)
    if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        raise ValueError(f"Audio must be a valid RIFF/WAVE file: {resolved}")
    return resolved


def create_english_lipsynced_video(
    video_path: Path,
    output_path: Path,
    *,
    text: str | None = None,
    audio_path: Path | None = None,
    voice: str = DEFAULT_VOICE,
    speed: float = DEFAULT_SPEED,
    model_path: Path | None = None,
    voices_path: Path | None = None,
    musetalk_dir: Path = Path("."),
    musetalk_python: str = sys.executable,
    bbox_shift: int = -7,
    timeout_seconds: int = 1800,
) -> Path:
    """Generate or reuse English WAV speech, lip-sync a video, and mux the WAV."""
    clean_text = text.strip() if text is not None else None
    if bool(clean_text) == (audio_path is not None):
        raise ValueError("Provide exactly one non-empty --text or --audio input.")

    source_video = Path(video_path).expanduser().resolve()
    if not source_video.is_file():
        raise FileNotFoundError(f"Input video does not exist: {source_video}")

    target = Path(output_path).expanduser().resolve()
    if target.suffix.lower() != ".mp4":
        raise ValueError("Final English lip-synced output must use an .mp4 extension.")
    target.parent.mkdir(parents=True, exist_ok=True)

    def render(audio: Path) -> Path:
        return run_musetalk(
            source_video,
            audio,
            target,
            musetalk_dir=musetalk_dir,
            python_executable=musetalk_python,
            bbox_shift=bbox_shift,
            timeout_seconds=timeout_seconds,
        )

    if audio_path is not None:
        return render(_validate_wav(audio_path))

    with tempfile.TemporaryDirectory(
        prefix="neo_english_tts_", dir=str(target.parent)
    ) as temporary_directory:
        generated_audio = Path(temporary_directory) / "english_narration.wav"
        generate_english_tts(
            clean_text or "",
            generated_audio,
            voice=voice,
            speed=speed,
            model_path=model_path,
            voices_path=voices_path,
        )
        _validate_wav(generated_audio)
        return render(generated_audio)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate English narration and lip-sync a video with MuseTalk 1.5."
    )
    parser.add_argument("--video", type=Path, required=True, help="Input Hunyuan/LTX MP4.")
    parser.add_argument("--output", type=Path, required=True, help="Final lip-synced MP4.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="English narration/dialogue to synthesize locally.")
    source.add_argument("--audio", type=Path, help="Existing English WAV to reuse.")
    parser.add_argument("--voice", default=os.getenv("ENGLISH_TTS_VOICE", DEFAULT_VOICE))
    parser.add_argument(
        "--speed", type=float,
        default=float(os.getenv("ENGLISH_TTS_SPEED", str(DEFAULT_SPEED))),
    )
    parser.add_argument("--model-path", type=Path, help="Optional cached Kokoro ONNX model.")
    parser.add_argument("--voices-path", type=Path, help="Optional cached Kokoro voice pack.")
    parser.add_argument(
        "--musetalk-dir",
        type=Path,
        default=Path(os.getenv("MUSETALK_DIR", ".")),
        help="Prepared MuseTalk 1.5 checkout containing scripts/inference.py and weights.",
    )
    parser.add_argument(
        "--musetalk-python",
        default=os.getenv("MUSETALK_PYTHON", sys.executable),
        help="Python executable from the prepared MuseTalk environment.",
    )
    parser.add_argument("--bbox-shift", type=int, default=-7)
    parser.add_argument("--timeout", type=int, default=1800)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.timeout <= 0:
        raise SystemExit("--timeout must be positive.")
    try:
        result = create_english_lipsynced_video(
            args.video,
            args.output,
            text=args.text,
            audio_path=args.audio,
            voice=args.voice,
            speed=args.speed,
            model_path=args.model_path,
            voices_path=args.voices_path,
            musetalk_dir=args.musetalk_dir,
            musetalk_python=args.musetalk_python,
            bbox_shift=args.bbox_shift,
            timeout_seconds=args.timeout,
        )
    except (EnglishTtsError, PipelineError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

    print(f"ENGLISH_LIPSYNC_VIDEO_READY={result}", flush=True)
    print("AUDIO_SOURCE=Kokoro local WAV (no paid TTS API)", flush=True)
    print("AI-generated voice: disclose this to viewers/listeners.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Local, API-free English TTS for NEO African AI Stories.

Uses Kokoro-82M through ONNX Runtime. The model and voice pack are downloaded
from the public upstream release on first use, cached locally, and reused.
No API key or hosted inference service is involved.
"""
from __future__ import annotations

import argparse
import os
import shutil
import urllib.request
from pathlib import Path

DEFAULT_VOICE = "af_heart"
DEFAULT_SPEED = 1.0
DEFAULT_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.1/kokoro-v1.0.onnx"
)
DEFAULT_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.1/voices-v1.0.bin"
)
MAX_TEXT_CHARACTERS = 12000


class EnglishTtsError(RuntimeError):
    """Raised when local English speech synthesis fails."""


def _download_asset(url: str, target: Path, timeout_seconds: int) -> Path:
    """Download one public model asset atomically, without API credentials."""
    target = target.expanduser()
    if target.is_file() and target.stat().st_size > 0:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    request = urllib.request.Request(
        url, headers={"User-Agent": "NEO-African-AI-Stories/1.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            with temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise EnglishTtsError(f"Downloaded model asset is empty: {target.name}")
        os.replace(temporary, target)
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        if isinstance(exc, EnglishTtsError):
            raise
        raise EnglishTtsError(
            f"Could not download {target.name} from the public Kokoro release: {exc}"
        ) from exc
    return target


def _default_model_paths() -> tuple[Path, Path]:
    cache_root = Path(
        os.getenv("NEO_TTS_CACHE_DIR", str(Path.home() / ".cache" / "neo-kokoro"))
    ).expanduser()
    return cache_root / "kokoro-v1.0.onnx", cache_root / "voices-v1.0.bin"


def generate_english_tts(
    text: str,
    output_path: Path,
    *,
    voice: str = DEFAULT_VOICE,
    speed: float = DEFAULT_SPEED,
    model_path: Path | None = None,
    voices_path: Path | None = None,
    download_timeout_seconds: int = 900,
) -> Path:
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("English narration cannot be empty.")
    if len(clean_text) > MAX_TEXT_CHARACTERS:
        raise ValueError(
            f"Narration is too long for one request (max {MAX_TEXT_CHARACTERS} characters). "
            "Split a long story into scene-sized narration sections."
        )
    if not voice.strip():
        raise ValueError("Kokoro voice ID must not be empty.")
    if speed <= 0 or speed > 2.0:
        raise ValueError("Speed must be greater than 0 and no more than 2.0.")
    if download_timeout_seconds <= 0:
        raise ValueError("download_timeout_seconds must be positive.")

    default_model, default_voices = _default_model_paths()
    resolved_model = Path(model_path).expanduser() if model_path else default_model
    resolved_voices = Path(voices_path).expanduser() if voices_path else default_voices

    resolved_model = _download_asset(
        os.getenv("KOKORO_MODEL_URL", DEFAULT_MODEL_URL),
        resolved_model,
        download_timeout_seconds,
    )
    resolved_voices = _download_asset(
        os.getenv("KOKORO_VOICES_URL", DEFAULT_VOICES_URL),
        resolved_voices,
        download_timeout_seconds,
    )

    try:
        from kokoro_onnx import Kokoro
        import soundfile as sf
    except ImportError as exc:
        raise EnglishTtsError(
            "Local TTS dependencies are missing. Install with: "
            "python -m pip install -r requirements-english-audio.txt"
        ) from exc

    try:
        engine = Kokoro(str(resolved_model), str(resolved_voices))
        samples, sample_rate = engine.create(
            clean_text,
            voice=voice.strip(),
            speed=float(speed),
            lang="en-us",
        )
        if samples is None or len(samples) == 0:
            raise EnglishTtsError("Kokoro returned no audio samples.")

        target = Path(output_path).expanduser()
        if target.suffix.lower() != ".wav":
            raise ValueError("Kokoro local output must use a .wav file extension.")
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(target), samples, int(sample_rate), subtype="PCM_16")
        if not target.is_file() or target.stat().st_size <= 44:
            raise EnglishTtsError("Kokoro did not produce a valid WAV audio file.")
        return target
    except EnglishTtsError:
        raise
    except Exception as exc:
        raise EnglishTtsError(f"Local Kokoro speech generation failed: {exc}") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate an English WAV voice track locally with Kokoro-82M."
    )
    parser.add_argument("--text", required=True, help="Exact English narration/dialogue.")
    parser.add_argument("--output", type=Path, required=True, help="Output WAV path.")
    parser.add_argument(
        "--voice", default=os.getenv("ENGLISH_TTS_VOICE", DEFAULT_VOICE),
        help="Kokoro voice ID (default: af_heart).",
    )
    parser.add_argument(
        "--speed", type=float,
        default=float(os.getenv("ENGLISH_TTS_SPEED", str(DEFAULT_SPEED))),
    )
    parser.add_argument("--model-path", type=Path, help="Optional existing Kokoro ONNX file.")
    parser.add_argument("--voices-path", type=Path, help="Optional existing Kokoro voice pack.")
    parser.add_argument("--download-timeout", type=int, default=900)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = generate_english_tts(
            args.text,
            args.output,
            voice=args.voice,
            speed=args.speed,
            model_path=args.model_path,
            voices_path=args.voices_path,
            download_timeout_seconds=args.download_timeout,
        )
    except (EnglishTtsError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    print(f"ENGLISH_AUDIO_READY={result}", flush=True)
    print("TTS_ENGINE=Kokoro-82M ONNX (local inference; no paid TTS API)", flush=True)
    print("AI-generated voice: disclose this to viewers/listeners.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

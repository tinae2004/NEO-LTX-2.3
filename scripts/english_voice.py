#!/usr/bin/env python3
"""Generate a free offline English WAV with Piper TTS."""
from __future__ import annotations
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

def generate(text: str, output: Path, voice: str = "en_US-lessac-medium") -> Path:
    clean = text.strip()
    if not clean:
        raise ValueError("English dialogue cannot be empty.")
    if not voice.startswith(("en_US-", "en_GB-")):
        raise ValueError("Only English Piper voices are allowed in this workflow.")
    cli = shutil.which("piper")
    if not cli:
        raise RuntimeError("Piper CLI is missing; install piper-tts before voice generation.")
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    voice_dir = output.parent / "piper-voices"
    voice_dir.mkdir(parents=True, exist_ok=True)
    model_path = voice_dir / f"{voice}.onnx"
    config_path = voice_dir / f"{voice}.onnx.json"
    if not model_path.is_file() or not config_path.is_file():
        subprocess.run(
            [sys.executable, "-m", "piper.download_voices", voice, "--data-dir", str(voice_dir)],
            check=True, timeout=300, capture_output=True, text=True,
        )
    if not model_path.is_file() or not config_path.is_file():
        raise RuntimeError(f"Piper voice download incomplete: {model_path} and {config_path} are required.")
    command = [cli, "--model", voice, "--data-dir", str(voice_dir),
               "--output_file", str(output), "--", clean]
    subprocess.run(command, check=True, timeout=300, capture_output=True, text=True)
    if not output.is_file() or output.stat().st_size < 44:
        raise RuntimeError("Piper did not produce a valid WAV file.")
    with output.open("rb") as wav:
        if wav.read(4) != b"RIFF":
            raise RuntimeError("Piper output is not a RIFF/WAV file.")
    return output

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voice", default="en_US-lessac-medium")
    args = parser.parse_args()
    result = generate(args.text, args.output, args.voice)
    print(f"FREE_ENGLISH_AUDIO_READY={result}", flush=True)
    print(f"FREE_ENGLISH_AUDIO_BYTES={result.stat().st_size}", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

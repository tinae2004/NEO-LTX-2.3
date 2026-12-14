#!/usr/bin/env python3
"""Shona dialogue generation and MuseTalk 1.5 lip-sync adapter for NEO.

Optional post-processing stage. It never imports or changes Hunyuan/LTX environments.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Sequence
import requests

DEFAULT_TTS_BASE_URL = "https://shona-studio.co.zw/api/v1/portal"
DEFAULT_VOICE = "rufaro"

class PipelineError(RuntimeError):
    """Raised when speech generation or lip-sync processing fails."""

def generate_shona_tts(text: str, output_path: Path, *, api_key: str,
                       voice: str = DEFAULT_VOICE, seed: str | None = None,
                       base_url: str = DEFAULT_TTS_BASE_URL,
                       timeout_seconds: int = 120) -> Path:
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("Shona dialogue text cannot be empty.")
    if not api_key.strip():
        raise ValueError("SHONA_API_KEY is required for TTS generation.")
    if not voice.strip():
        raise ValueError("Voice ID cannot be empty.")
    payload: dict[str, object] = {
        "text": clean_text, "voice": voice.strip(), "format": "wav", "prepare": True,
    }
    if seed is not None:
        payload["seed"] = str(seed)
    try:
        response = requests.post(
            f"{base_url.rstrip('/')}/tts",
            headers={"Authorization": f"Bearer {api_key.strip()}",
                     "Content-Type": "application/json", "Accept": "audio/wav"},
            json=payload, timeout=timeout_seconds,
        )
    except requests.RequestException as exc:
        raise PipelineError(f"Shona TTS request failed: {exc}") from exc
    if not response.ok:
        detail = response.text[:500] if response.text else "No error details returned."
        raise PipelineError(f"Shona TTS returned HTTP {response.status_code}: {detail}")
    content_type = response.headers.get("Content-Type", "").lower()
    if "audio" not in content_type and not response.content.startswith(b"RIFF"):
        raise PipelineError(
            "TTS provider response was not WAV/audio. "
            f"Content-Type={content_type or 'missing'}"
        )
    if len(response.content) < 44:
        raise PipelineError("TTS provider returned an empty or truncated audio file.")
    output_path = output_path.expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(response.content)
    return output_path

def yaml_quote(value: str) -> str:
    """JSON strings are valid YAML scalars and safely quote paths."""
    return json.dumps(str(value), ensure_ascii=False)

def build_musetalk_config(video_path: Path, audio_path: Path, bbox_shift: int = -7) -> str:
    return (
        "task_0:\n"
        f"  video_path: {yaml_quote(str(video_path.resolve()))}\n"
        f"  audio_path: {yaml_quote(str(audio_path.resolve()))}\n"
        f"  bbox_shift: {int(bbox_shift)}\n"
    )

def build_musetalk_command(python_executable: str, config_path: Path, result_dir: Path,
                           *, unet_model_path: Path, unet_config: Path) -> list[str]:
    return [
        python_executable, "-m", "scripts.inference",
        "--inference_config", str(config_path), "--result_dir", str(result_dir),
        "--unet_model_path", str(unet_model_path), "--unet_config", str(unet_config),
        "--version", "v15",
    ]

def _run(command: Sequence[str], *, cwd: Path, timeout_seconds: int) -> None:
    try:
        subprocess.run(list(command), cwd=str(cwd), check=True, timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        raise PipelineError(f"Command timed out after {timeout_seconds}s: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        raise PipelineError(
            f"Command failed with exit code {exc.returncode}: {' '.join(command[:4])}"
        ) from exc

def run_musetalk(video_path: Path, audio_path: Path, output_path: Path, *,
                 musetalk_dir: Path, python_executable: str, bbox_shift: int = -7,
                 timeout_seconds: int = 1800, keep_workdir: bool = False) -> Path:
    """Run official MuseTalk 1.5 inference and mux the exact source WAV."""
    video_path = video_path.expanduser().resolve()
    audio_path = audio_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    musetalk_dir = musetalk_dir.expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {video_path}")
    if not audio_path.is_file():
        raise FileNotFoundError(f"Input audio does not exist: {audio_path}")
    if not (musetalk_dir / "scripts" / "inference.py").is_file():
        raise FileNotFoundError("MUSETALK_DIR must contain scripts/inference.py.")
    model_dir = musetalk_dir / "models" / "musetalkV15"
    unet_model, unet_config = model_dir / "unet.pth", model_dir / "musetalk.json"
    if not unet_model.is_file() or not unet_config.is_file():
        raise FileNotFoundError(
            f"MuseTalk 1.5 weights missing; expected {unet_model} and {unet_config}."
        )
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError("ffmpeg is required and must be available on PATH.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="neo_musetalk_", dir=str(output_path.parent)))
    try:
        normalized_video = work_dir / "input_25fps.mp4"
        _run(["ffmpeg", "-y", "-i", str(video_path), "-vf", "fps=25", "-an",
              "-c:v", "libx264", "-pix_fmt", "yuv420p", str(normalized_video)],
             cwd=work_dir, timeout_seconds=timeout_seconds)
        config_path = work_dir / "inference.yaml"
        config_path.write_text(
            build_musetalk_config(normalized_video, audio_path, bbox_shift), encoding="utf-8"
        )
        result_dir = work_dir / "results"
        result_dir.mkdir()
        command = build_musetalk_command(
            python_executable, config_path, result_dir,
            unet_model_path=unet_model, unet_config=unet_config,
        )
        _run(command, cwd=musetalk_dir, timeout_seconds=timeout_seconds)
        candidates = [p for p in result_dir.rglob("*.mp4") if p.is_file() and p.stat().st_size]
        if not candidates:
            raise PipelineError(f"MuseTalk completed without an MP4 in {result_dir}.")
        generated_video = max(candidates, key=lambda p: p.stat().st_mtime)
        _run(["ffmpeg", "-y", "-i", str(generated_video), "-i", str(audio_path),
              "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
              "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(output_path)],
             cwd=work_dir, timeout_seconds=timeout_seconds)
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise PipelineError("Final mux did not produce a non-empty output video.")
        return output_path
    finally:
        if keep_workdir:
            print(f"NEO_MUSETALK_WORKDIR={work_dir}", flush=True)
        else:
            shutil.rmtree(work_dir, ignore_errors=True)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Shona dialogue and optionally lip-sync a Hunyuan video with MuseTalk 1.5."
    )
    parser.add_argument("--text", help="Shona dialogue to synthesize.")
    parser.add_argument("--audio", type=Path, help="Use an existing WAV instead of calling TTS.")
    parser.add_argument("--video", type=Path, help="Hunyuan MP4 to lip-sync.")
    parser.add_argument("--output", type=Path, required=True, help="Output WAV or MP4.")
    parser.add_argument("--voice", default=os.getenv("SHONA_TTS_VOICE", DEFAULT_VOICE))
    parser.add_argument("--seed", help="Optional stable TTS take seed.")
    parser.add_argument("--musetalk-dir", type=Path, default=Path(os.getenv("MUSETALK_DIR", ".")))
    parser.add_argument("--musetalk-python", default=os.getenv("MUSETALK_PYTHON", sys.executable))
    parser.add_argument("--bbox-shift", type=int, default=-7)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--keep-workdir", action="store_true")
    return parser.parse_args()

def main() -> int:
    args = parse_args()
    if args.timeout <= 0:
        raise SystemExit("--timeout must be positive.")
    if args.audio is None and not args.text:
        raise SystemExit("Provide --text for TTS or --audio to use an existing recording.")
    if args.audio is not None:
        audio_path = args.audio.expanduser().resolve()
        if not audio_path.is_file():
            raise SystemExit(f"Audio file does not exist: {audio_path}")
    elif args.video is None:
        try:
            audio_path = generate_shona_tts(
                args.text, args.output, api_key=os.getenv("SHONA_API_KEY", ""),
                voice=args.voice, seed=args.seed,
                base_url=os.getenv("SHONA_TTS_BASE_URL", DEFAULT_TTS_BASE_URL),
                timeout_seconds=min(args.timeout, 300),
            )
        except (PipelineError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(f"SHONA_AUDIO_READY={audio_path}", flush=True)
        return 0
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        audio_path = args.output.with_name(args.output.stem + ".shona.wav")
        try:
            generate_shona_tts(
                args.text, audio_path, api_key=os.getenv("SHONA_API_KEY", ""),
                voice=args.voice, seed=args.seed,
                base_url=os.getenv("SHONA_TTS_BASE_URL", DEFAULT_TTS_BASE_URL),
                timeout_seconds=min(args.timeout, 300),
            )
        except (PipelineError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
    if args.video is None:
        raise SystemExit("--video is required when --audio is supplied for lip-sync.")
    try:
        result = run_musetalk(
            args.video, audio_path, args.output, musetalk_dir=args.musetalk_dir,
            python_executable=args.musetalk_python, bbox_shift=args.bbox_shift,
            timeout_seconds=args.timeout, keep_workdir=args.keep_workdir,
        )
    except (PipelineError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
    finally:
        if args.audio is None:
            audio_path.unlink(missing_ok=True)
    print(f"AFRICAN_AI_STORY_READY={result}", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
